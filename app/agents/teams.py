"""Multi-agent teams (Phase 5.8): a Researcher, a Critic and a Writer around a shared scratchpad.

A team is configured in YAML (stored per workspace): its roles, what each may do, how many steps
and rounds it gets.

    name: report-team
    description: Researches a question and writes a cited report
    max_rounds: 2
    roles:
      - {name: Researcher, kind: researcher, tools: [search_collection, read_document],
         max_steps: 4}
      - {name: Critic, kind: critic}
      - {name: Writer, kind: writer, instructions: "Write a structured report with headings."}

The run goes: the **Researcher** gathers evidence with tools (a small loop in which the model picks
a tool call or says it is done); the **Critic** judges whether the evidence is enough and, if not,
names the gaps, which send the Researcher out again (up to `max_rounds`); the **Writer** writes the
report from the sources gathered, through the same grounded, cited, verified generation as every
other answer. The **scratchpad** is the shared state: what was searched, what was found, what the
Critic said; every entry is also a step of the run.

Roles are limited by the tools they are given and by the same budget, guardrails and workspace
policy as any other run. Only sources the Researcher actually retrieved can be cited.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.agents import grading
from app.agents.agent import parse_json
from app.agents.blocks import identity, read_block, relabel, sql_block, web_block
from app.agents.budget import Budget, budgeted_providers
from app.agents.recorder import Recorder
from app.agents.tools import ToolContext, ToolRegistry
from app.core.config import Settings
from app.generate import prompts
from app.generate.service import AnswerService, Gathered, Prepared
from app.providers.base import ChatMessage
from app.providers.errors import ProviderError
from app.providers.registry import Providers
from app.retrieve.types import ContextBlock, Hit
from app.storage import BlobStore

MAX_YAML_BYTES = 20_000
MAX_NOTES_CHARS = 3000


class Role(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=60)
    kind: Literal["researcher", "critic", "writer"]
    instructions: str = Field("", max_length=1500)
    tools: list[str] | None = Field(None, max_length=10, description="Researcher only")
    max_steps: int = Field(4, ge=1, le=8, description="Researcher only: most tool calls per round")


class TeamConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    description: str = Field("", max_length=500)
    max_rounds: int = Field(2, ge=1, le=3, description="Research rounds the critic may ask for")
    roles: list[Role] = Field(min_length=2, max_length=6)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()

    @model_validator(mode="after")
    def _roles(self) -> TeamConfig:
        names = [r.name.casefold() for r in self.roles]
        if len(set(names)) != len(names):
            raise ValueError("role names must be unique")
        kinds = [r.kind for r in self.roles]
        if (
            kinds.count("researcher") != 1
            or kinds.count("writer") != 1
            or kinds.count("critic") > 1
        ):
            raise ValueError(
                "a team needs exactly one researcher and one writer, and at most one critic"
            )
        return self

    def role(self, kind: str) -> Role | None:
        return next((r for r in self.roles if r.kind == kind), None)


TEMPLATE = """\
name: report-team
description: Researches a question in the workspace's documents and writes a cited report
max_rounds: 2
roles:
  - name: Researcher
    kind: researcher
    instructions: Find the passages that answer the task. Search for each part of it separately.
    tools: [search_collection, read_document, sql_query, calculator]
    max_steps: 4
  - name: Critic
    kind: critic
    instructions: Be strict. Ask for another search if a part of the task has no evidence.
  - name: Writer
    kind: writer
    instructions: Write a structured Markdown report with a short summary and headed sections.
"""


def parse_team(source: str, known_tools: list[str] | None = None) -> TeamConfig:
    """Parse and validate a team's YAML. Raises ValueError with a message fit for the user."""
    if len(source.encode("utf-8")) > MAX_YAML_BYTES:
        raise ValueError(f"the team is larger than {MAX_YAML_BYTES} bytes")
    try:
        data = yaml.safe_load(source)
    except yaml.YAMLError as exc:
        line = getattr(getattr(exc, "problem_mark", None), "line", None)
        raise ValueError(
            f"not valid YAML{f' (line {line + 1})' if line is not None else ''}"
        ) from None
    if not isinstance(data, dict):
        raise ValueError("a team is a YAML mapping with a name and roles")
    try:
        config = TeamConfig.model_validate(data)
    except ValidationError as exc:
        raise ValueError(
            "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        ) from None
    if known_tools is not None:
        for role in config.roles:
            unknown = [t for t in role.tools or [] if t not in known_tools]
            if unknown:
                raise ValueError(f"role {role.name!r} names unknown tools: {', '.join(unknown)}")
    return config


@dataclass
class Scratchpad:
    """What the team shares: the sources found, and a log of who did what."""

    blocks: list[ContextBlock] = field(default_factory=list)
    hits: dict[uuid.UUID, Hit] = field(default_factory=dict)
    notes: list[tuple[str, str]] = field(default_factory=list)  # (role, text)
    traces: list[dict] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)

    def add(self, role: str, text: str) -> None:
        self.notes.append((role, text))

    def render(self) -> str:
        lines = [f"[{role}] {text}" for role, text in self.notes] or ["(nothing yet)"]
        return "\n".join(lines)[-MAX_NOTES_CHARS:]

    def accept(self, blocks: list[ContextBlock]) -> int:
        known = {identity(b) for b in self.blocks}
        fresh = [b for b in blocks if identity(b) not in known]
        for block in fresh:
            self.blocks.append(relabel(block, f"S{len(self.blocks) + 1}"))
        return len(fresh)


def blocks_from(tool: str, data: dict[str, Any]) -> list[ContextBlock]:
    if tool == "search_collection":
        return list(data.get("blocks", []))
    if tool == "read_document":
        return [read_block("C1", data)]
    if tool == "sql_query" and data.get("rows") is not None and data.get("documents"):
        return [sql_block("C1", data)]
    if tool == "web_search":
        return [web_block(f"C{i}", r) for i, r in enumerate(data.get("results", []), 1)]
    return []


async def run_team(
    *,
    config: TeamConfig,
    service: AnswerService,
    providers: Providers,
    blobs: BlobStore,
    settings: Settings,
    registry: ToolRegistry,
    session,
    workspace_id: uuid.UUID,
    task: str,
    prepared: Prepared,
    policy,
    facts: list[str],
    recorder: Recorder,
    progress,
    max_llm_calls: int = 40,
    timeout_s: float = 240.0,
    permitted: list[str] | None = None,
) -> dict[str, Any]:
    """Run the team on `task`; the result is an answer-shaped payload (the Writer's report)."""
    budget = Budget(
        max_llm_calls=max_llm_calls,
        max_tool_calls=60,
        max_tokens=600_000,
        max_iterations=100,
        timeout_s=timeout_s,
    )
    work, final = budgeted_providers(providers, budget)
    ctx = service.begin(session, workspace_id, task, prepared, policy, [], "", facts)
    if ctx.refusal is not None:
        return ctx.refusal
    pad = Scratchpad()
    researcher, critic, writer = (
        config.role("researcher"),
        config.role("critic"),
        config.role("writer"),
    )

    wanted = researcher.tools
    if permitted is not None:
        wanted = permitted if wanted is None else [t for t in wanted if t in permitted]
    tools = registry.names(settings, wanted)
    tool_ctx = ToolContext(
        session=session,
        providers=work,
        blobs=blobs,
        settings=settings,
        workspace_id=workspace_id,
        collections=prepared.collections,
    )

    queries = [task]
    for round_no in range(1, config.max_rounds + 1):
        pad.add("Team", f"Round {round_no}: researching {'; '.join(queries)}")
        for query in queries:
            await research_one(
                researcher,
                query,
                task,
                pad,
                registry,
                tool_ctx,
                tools,
                work.llm,
                budget,
                recorder,
                settings,
            )
        await progress(10 + 50 * round_no // config.max_rounds)
        if critic is None or round_no == config.max_rounds:
            break
        started = recorder.timer()
        verdict, gaps, notes = await review(critic, task, pad, work.llm)
        await recorder.record(
            "critic",
            f"The {critic.name} said {verdict}: {notes or 'no comment'}"
            + (f" (gaps: {'; '.join(gaps)})" if gaps else ""),
            started=started,
            data={"verdict": verdict, "gaps": gaps},
        )
        pad.add(critic.name, f"{verdict}. {notes} " + ("Gaps: " + "; ".join(gaps) if gaps else ""))
        if verdict == "ok" or not gaps or budget.check(llm=True):
            break
        queries = gaps
    await progress(65)

    started = recorder.timer()
    gathered = Gathered(
        blocks=pad.blocks,
        hits=[pad.hits[c] for b in pad.blocks for c in b.chunk_ids if c in pad.hits],
        trace={
            "schema_version": 1,
            "kind": "team",
            "team": config.name,
            "retrievals": pad.traces,
            "chunks": {k: v for t in pad.traces for k, v in t.get("chunks", {}).items()},
            "scratchpad": [{"role": r, "text": t} for r, t in pad.notes],
        },
    )
    instruction = (
        f"As the {writer.name}: {writer.instructions or 'write a clear, structured report.'}"
    )
    events = [
        e
        async for e in AnswerService(final, blobs, settings).respond(
            ctx, gathered, hold_tokens=True, task=instruction
        )
    ]
    done = events[-1].data
    await recorder.record(
        "write",
        f"The {writer.name} wrote the report from {len(pad.blocks)} source(s)",
        started=started,
        result_size=len(done["answer"]),
        data={"abstained": done["abstained"]},
    )
    if budget.exhausted:
        done["warnings"] = [
            *done.get("warnings", []),
            "The team was cut short (" + ", ".join(budget.exhausted) + " limit)",
        ]
    done["team"] = {
        "name": config.name,
        "roles": [r.name for r in config.roles],
        "rounds": min(config.max_rounds, max(1, sum(1 for r, _ in pad.notes if r == "Team"))),
        "scratchpad": [{"role": r, "text": t} for r, t in pad.notes],
        "budget": budget.snapshot(),
    }
    return done


async def research_one(
    role: Role,
    query: str,
    task: str,
    pad: Scratchpad,
    registry,
    tool_ctx,
    tools,
    llm,
    budget,
    recorder,
    settings,
) -> None:
    """The Researcher's loop for one query: pick a tool, run it, note the result, until it says it
    has enough or runs out of steps. If the model cannot be steered, fall back to one search."""
    for step in range(role.max_steps):
        started = recorder.timer()
        action = None
        if not budget.check(llm=True):
            prompt = prompts.get("react").render(
                role=role.name,
                instructions=role.instructions or "Gather the evidence needed.",
                tools="\n".join(
                    f"- {s['name']}: {s['description']} "
                    f"{json.dumps(s['parameters'].get('properties', {}))}"
                    for s in registry.specs(settings, tools)
                ),
                task=query,
                notes=pad.render(),
                remaining=str(role.max_steps - step),
            )
            try:
                response = await llm.complete(
                    [ChatMessage("user", prompt)], temperature=0.1, max_tokens=300
                )
                action = parse_json(response.text)
            except ProviderError:
                action = None
        if not isinstance(action, dict) or action.get("action") not in ("tool", "finish"):
            if step == 0 and not pad.blocks:  # the model gave nothing usable: do the obvious thing
                action = {"action": "tool", "tool": "search_collection", "args": {"query": query}}
            else:
                return
        if action["action"] == "finish":
            pad.add(role.name, str(action.get("summary", "done"))[:300])
            await recorder.record(
                "research",
                f"The {role.name} is done: {str(action.get('summary', ''))[:200]}",
                started=started,
            )
            return
        name = str(action.get("tool", ""))
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        if budget.check(tool=True):
            return
        budget.tool_calls += 1
        result = await registry.call(name, args, tool_ctx, tools)
        gained = 0
        if result.ok:
            pad.hits.update({h.chunk_id: h for h in result.data.get("hits", [])})
            if result.data.get("trace") is not None:
                pad.traces.append(result.data["trace"].to_dict())
            found = blocks_from(name, result.data)
            if name == "search_collection" and found:
                grades, _ = await grading.grade_blocks(llm, query, found)
                found = [b for b, g in zip(found, grades, strict=True) if g.relevant]
            gained = pad.accept(found)
        pad.queries.append(
            str(args.get("query") or args.get("sql") or args.get("expression") or name)
        )
        pad.add(
            role.name,
            f"{name}({json.dumps(args)[:120]}): "
            + (f"{gained} new source(s)" if result.ok else result.content[:120]),
        )
        if result.ok and name == "calculator":
            pad.add(role.name, f"calculation: {result.content}")
        await recorder.record(
            "research",
            f"The {role.name} used {name}: "
            + (f"{gained} new source(s)" if result.ok else result.content[:150]),
            started=started,
            tool=name,
            input=args,
            result_size=gained,
            data={"ok": result.ok},
        )


async def review(critic: Role, task: str, pad: Scratchpad, llm) -> tuple[str, list[str], str]:
    """(verdict, gaps, notes) from the Critic; with no usable reply, judged by what was found."""
    evidence = (
        "\n".join(
            f"[{b.label}] {b.title}: {' '.join(b.text.split())[:240]}" for b in pad.blocks[:12]
        )
        or "(none)"
    )
    try:
        response = await llm.complete(
            [
                ChatMessage(
                    "user",
                    prompts.get("critic").render(
                        role=critic.name,
                        instructions=critic.instructions or "Review the evidence.",
                        task=task,
                        evidence=evidence,
                    ),
                )
            ],
            temperature=0.0,
            max_tokens=300,
        )
        data = parse_json(response.text) or {}
        verdict = str(data.get("verdict", "")).lower()
        if verdict in ("ok", "needs_more"):
            gaps = [
                " ".join(g.split())[:200]
                for g in data.get("gaps", [])
                if isinstance(g, str) and g.strip()
            ][:3]
            return verdict, gaps, str(data.get("notes", ""))[:300]
    except ProviderError:
        pass
    if pad.blocks:
        return "ok", [], "sources were found"
    return "needs_more", [task], "nothing relevant was found yet"
