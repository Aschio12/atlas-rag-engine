"""The agent loop (Phases 5.2 to 5.4): plan, retrieve, grade, rewrite, answer, verify.

    plan -> retrieve -> grade --enough--> advance --more steps--> retrieve ...
                          |                  \\--done--> answer -> verify --ok--> end
                          \\--poor--> rewrite -> retrieve         \\--problems--> answer (once more)

It is a state graph defined the way LangGraph defines them (see `flow`): the nodes below are plain
async methods that return partial state updates, and the conditional edges are the three `after_*`
functions. Each node records a step
(see `recorder`), so a run can be shown as a timeline.

* **plan**: break the question into a few lookups (the router's sub-questions, or a model's plan).
* **retrieve**: run the step's tool: a hybrid search, a SQL query over the CSV tables, or a
  document read.
* **grade** (corrective RAG): judge each passage; keep the relevant ones as sources.
* **rewrite**: when a step found too little, try again differently: a better query, then a wider
  search (all collections), then the web if a web search is configured and permitted.
* **answer**: the grounded answer of Phase 4, written from every relevant source gathered.
* **verify** (Self-RAG style): check each claim against its citation; rewrite the answer once with
  the problems pointed out, then flag whatever is still unsupported instead of hiding it.

Limits (`budget`) end a run gracefully: when one is hit the agent stops exploring and answers with
what it has. The answer is held back until verification has run, so the user never sees a draft
that is about to be replaced.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

from app.agents import grading
from app.agents.blocks import identity, read_block, relabel, sql_block, web_block
from app.agents.budget import Budget, budgeted_providers
from app.agents.flow import END, START, StateGraph
from app.agents.options import AgentOptions
from app.agents.recorder import Recorder
from app.agents.router import RouteDecision, split_sub_questions
from app.agents.tools import ToolContext, ToolRegistry
from app.agents.verify import verify_answer
from app.core.config import Settings
from app.core.pricing import cost_of
from app.generate import confidence as conf
from app.generate import prompts
from app.generate.citations import ground
from app.generate.confidence import content_terms
from app.generate.events import Event
from app.generate.service import (
    AnswerContext,
    AnswerService,
    Gathered,
    confidence_dict,
    stage_latencies,
)
from app.providers.base import ChatMessage
from app.providers.errors import ProviderError
from app.providers.registry import Providers
from app.retrieve.types import ContextBlock, Hit
from app.storage import BlobStore

MAX_STEP_QUESTION = 400


class AgentState(TypedDict, total=False):
    plan: list[dict[str, Any]]
    step: int  # index into plan
    attempts: int  # corrective attempts made on this step
    no_retry: bool  # the last rewrite found nothing new to try
    step_known: list  # passages this step found that an earlier step had already collected
    query: str | None  # the query to use instead of the step's question, after a rewrite
    scope_all: bool  # search every collection, not only the requested ones
    tried: list[str]  # queries already tried on this step
    step_blocks: list[ContextBlock]  # retrieved for this step, not yet judged
    step_accepted: int  # relevant sources this step has found so far
    blocks: list[ContextBlock]  # the sources kept so far, labelled S1..
    stop: str | None  # why exploring ended early
    draft: dict[str, Any] | None
    draft_events: list[Event]
    feedback: str
    regenerations: int
    retry: bool
    verification: dict[str, Any] | None


@dataclass
class AgentResult:
    done: dict[str, Any]  # the answer payload (as the simple pipeline's, plus `agent`)
    events: list[Event]  # the final answer's retrieval/token/citation events


def heuristic_plan(question: str, route: RouteDecision, tables: bool, max_steps: int) -> list[dict]:
    """A plan without a model: the router's sub-questions, one search each, else the question."""
    subs = route.sub_questions or split_sub_questions(question)
    steps = [
        {"question": s[:MAX_STEP_QUESTION], "tool": "search_collection"} for s in subs[:max_steps]
    ]
    if not steps:
        steps = [{"question": question[:MAX_STEP_QUESTION], "tool": "search_collection"}]
    if route.route.value == "aggregation" and tables and len(steps) < max_steps:
        steps.insert(0, {"question": question[:MAX_STEP_QUESTION], "tool": "sql_query"})
    return steps[:max_steps]


def keyword_query(question: str, avoid: list[str]) -> str:
    """A different query from the same question: its key words alone, or its longest ones."""
    words = [w for w in re.findall(r"[\w'-]+", question) if content_terms(w)]
    candidates = [" ".join(words), " ".join(sorted(words, key=len, reverse=True)[:4])]
    for candidate in candidates:
        if candidate and candidate.casefold() not in {a.casefold() for a in avoid}:
            return candidate
    return question


def parse_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


class AgentRunner:
    def __init__(
        self,
        *,
        providers: Providers,
        blobs: BlobStore,
        settings: Settings,
        ctx: AnswerContext,
        route: RouteDecision,
        options: AgentOptions,
        registry: ToolRegistry,
        permitted: list[str] | None,
        emit: Callable[[Event], None],
        on_step=None,
        step_offset: int = 0,
    ):
        self.opts = options
        self.route = route
        self.ctx = ctx
        self.registry = registry
        self.settings = settings
        self.blobs = blobs
        self.budget = Budget(
            max_llm_calls=options.max_llm_calls,
            max_tool_calls=options.max_tool_calls,
            max_tokens=options.max_tokens,
            max_iterations=options.max_iterations,
            timeout_s=options.timeout_s,
        )
        self.recorder = Recorder(emit, on_step, offset=step_offset)
        # Everything the run asks of the model is counted. Exploration is limited; the final
        # answer is only counted, so a run that ran out of budget can still say something.
        self.work_providers, self.final_providers = budgeted_providers(providers, self.budget)
        self.work_llm = self.work_providers.llm
        self.final_service = AnswerService(self.final_providers, blobs, settings)
        wanted = options.tools
        if permitted is not None:  # the workspace policy narrows what the request asked for
            wanted = permitted if wanted is None else [t for t in wanted if t in permitted]
        self.permitted = registry.names(settings, wanted)
        self.retrievals: list[dict] = []  # the pipeline trace of every search
        self.hits: dict[uuid.UUID, Hit] = {}
        self.notes: list[str] = []
        self.tool_ctx = ToolContext(
            session=ctx.session,
            providers=self.work_providers,
            blobs=blobs,
            settings=settings,
            workspace_id=ctx.workspace_id,
            collections=ctx.prepared.collections,
        )

    # -- graph ------------------------------------------------------------------------------

    def build(self):
        graph = StateGraph()
        for name in ("plan", "retrieve", "grade", "rewrite", "advance", "answer", "verify"):
            graph.add_node(name, getattr(self, f"n_{name}"))
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            self.after_grade,
            {"rewrite": "rewrite", "advance": "advance", "answer": "answer"},
        )
        graph.add_conditional_edges(
            "rewrite", self.after_rewrite, {"retrieve": "retrieve", "advance": "advance"}
        )
        graph.add_conditional_edges(
            "advance", self.after_advance, {"retrieve": "retrieve", "answer": "answer"}
        )
        graph.add_edge("answer", "verify")
        graph.add_conditional_edges("verify", self.after_verify, {"answer": "answer", "end": END})
        return graph.compile()

    async def run(self) -> AgentResult:
        initial: AgentState = {
            "step": 0,
            "attempts": 0,
            "query": None,
            "scope_all": False,
            "tried": [],
            "step_blocks": [],
            "step_accepted": 0,
            "blocks": [],
            "stop": None,
            "regenerations": 0,
            "retry": False,
            "feedback": "",
        }
        final = await self.build().ainvoke(dict(initial), max_steps=200)
        return self.assemble(final)

    # -- helpers ----------------------------------------------------------------------------

    def tokens(self) -> dict[str, int]:
        return {"prompt": self.budget.prompt_tokens, "completion": self.budget.completion_tokens}

    def _stop_reason(self, **needs: bool) -> str | None:
        what = self.budget.check(**needs)
        if what:
            self.budget.note(what)
        return what

    def tables_available(self) -> bool:
        return "sql_query" in self.permitted

    async def _tool(self, name: str, args: dict[str, Any]):
        self.budget.tool_calls += 1
        return await self.registry.call(name, args, self.tool_ctx, self.permitted)

    # -- nodes ------------------------------------------------------------------------------

    async def n_plan(self, state: AgentState) -> dict:
        started = self.recorder.timer()
        steps = heuristic_plan(
            self.ctx.asked, self.route, self.tables_available(), self.opts.max_steps
        )
        source = "the router's sub-questions" if self.route.sub_questions else "a single search"
        if not self.route.sub_questions and not self._stop_reason(llm=True):
            tools = "\n".join(
                f"- {s['name']}: {s['description']}"
                for s in self.registry.specs(self.settings, self.permitted)
            )
            hints = f"route: {self.route.route.value}; {self.route.reason}"
            prompt = prompts.get("plan").render(
                tools=tools,
                max_steps=str(self.opts.max_steps),
                question=self.ctx.asked,
                hints=hints,
            )
            try:
                response = await self.work_llm.complete(
                    [ChatMessage("user", prompt)], temperature=0.0, max_tokens=400
                )
                data = parse_json(response.text) or {}
                planned = []
                for raw in data.get("steps") or []:
                    if isinstance(raw, dict) and isinstance(raw.get("question"), str):
                        tool = (
                            raw.get("tool")
                            if raw.get("tool") in self.permitted
                            else "search_collection"
                        )
                        planned.append(
                            {"question": raw["question"].strip()[:MAX_STEP_QUESTION], "tool": tool}
                        )
                if planned:
                    steps, source = planned[: self.opts.max_steps], "the model's plan"
            except ProviderError:
                pass
        await self.recorder.record(
            "plan",
            f"Planned {len(steps)} step(s) from {source}: "
            + "; ".join(s["question"] for s in steps),
            started=started,
            tokens=self.tokens(),
            data={"steps": steps, "route": self.route.route.value},
        )
        return {"plan": steps, "step": 0}

    async def n_retrieve(self, state: AgentState) -> dict:
        started = self.recorder.timer()
        self.budget.iterations += 1
        if what := self._stop_reason(tool=True):
            await self.recorder.record("stop", f"Stopped exploring: the {what} limit was reached")
            return {"step_blocks": [], "stop": f"{what} limit"}
        step = state["plan"][state["step"]]
        query = state.get("query") or step["question"]
        tool = step.get("tool", "search_collection")
        blocks: list[ContextBlock] = []
        summary, ok = "", True
        if tool == "sql_query":
            blocks, summary, ok = await self._sql(step, state)
        elif tool == "read_document":
            blocks, summary, ok = await self._read(step)
        elif tool == "web_search":
            blocks, summary, ok = await self._web(query)
        else:
            tool = "search_collection"
            scope = None if state.get("scope_all") else self._scope_names()
            result = await self._tool(
                tool, {"query": query, "top_k": self.opts.top_k, "collection": scope}
            )
            ok = result.ok
            if result.ok:
                for hit in result.data.get("hits", []):
                    self.hits[hit.chunk_id] = hit
                if result.data.get("trace") is not None:
                    self.retrievals.append(result.data["trace"].to_dict())
                blocks = list(result.data.get("blocks", []))
            summary = f"Searched for {query!r}: {len(blocks)} passage(s)" + (
                "" if ok else f" ({result.content})"
            )
        collected = {identity(b): b for b in state.get("blocks", [])}
        fresh = [b for b in blocks if identity(b) not in collected]
        again = [collected[identity(b)] for b in blocks if identity(b) in collected]
        fresh = [relabel(b, f"C{i}") for i, b in enumerate(fresh, 1)]
        await self.recorder.record(
            "search" if tool == "search_collection" else tool.split("_")[0],
            summary
            + (f", {len(blocks) - len(fresh)} already known" if len(fresh) != len(blocks) else ""),
            started=started,
            tool=tool,
            input={"query": query, "step": step["question"]},
            result_size=len(fresh),
            tokens=self.tokens(),
            data={"ok": ok, "titles": sorted({b.title for b in fresh})[:6]},
        )
        return {
            "step_blocks": fresh,
            "step_known": again,
            "tried": [*state.get("tried", []), query],
        }

    def _scope_names(self) -> str | None:
        wanted = self.ctx.prepared.options.collection_ids
        if wanted and len(self.ctx.prepared.collections) == 1:
            return str(self.ctx.prepared.collections[0].id)
        return None  # several collections: the tool searches the ones in its context

    async def _sql(self, step: dict, state: AgentState):
        described = await self._tool("sql_query", {"describe": True})
        if not described.ok:
            return [], f"No tables to query ({described.content})", False
        error = ""
        for _ in range(2):
            if self._stop_reason(llm=True):
                break
            prompt = prompts.get("sql").render(
                schema=described.content, question=step["question"], error=error
            )
            try:
                response = await self.work_llm.complete(
                    [ChatMessage("user", prompt)], temperature=0.0, max_tokens=300
                )
            except ProviderError:
                break
            sql = (parse_json(response.text) or {}).get("sql")
            if not isinstance(sql, str):
                error = 'Reply with JSON like {"sql": "SELECT ..."}.'
                continue
            result = await self._tool("sql_query", {"sql": sql})
            if result.ok:
                block = sql_block("C1", result.data)
                return (
                    [block],
                    f"Ran SQL over {', '.join(result.data['tables'])}: "
                    f"{len(result.data['rows'])} row(s)",
                    True,
                )
            error = f"Your previous query failed: {result.content}. Fix it."
        return [], "Could not produce a working SQL query", False

    async def _read(self, step: dict):
        result = await self._tool("read_document", {"document": step["question"]})
        if not result.ok:
            return [], f"Could not read the document ({result.content})", False
        return [read_block("C1", result.data)], f"Read {result.data['document'].title}", True

    async def _web(self, query: str):
        result = await self._tool("web_search", {"query": query})
        if not result.ok:
            return [], f"Web search failed ({result.content})", False
        blocks = [web_block(f"C{i}", r) for i, r in enumerate(result.data.get("results", []), 1)]
        return blocks, f"Searched the web for {query!r}: {len(blocks)} result(s)", True

    async def n_grade(self, state: AgentState) -> dict:
        started = self.recorder.timer()
        step = state["plan"][state["step"]]
        blocks = state.get("step_blocks", [])
        known = state.get("step_known", [])
        # Passages an earlier step collected count for this one too if they answer its question
        # (one passage often covers two parts of a comparison); they are not added twice.
        grades, _ = await grading.grade_blocks(self.work_llm, step["question"], [*blocks, *known])
        kept = state.get("blocks", [])
        accepted = []
        for block, grade in zip(blocks, grades, strict=False):
            if grade.relevant:
                labelled = relabel(block, f"S{len(kept) + len(accepted) + 1}")
                accepted.append(labelled)
        reused = sum(1 for g in grades[len(blocks) :] if g.relevant)
        total = state.get("step_accepted", 0) + len(accepted) + reused
        method = "model" if any(g.method == "model" for g in grades) else "lexical"
        await self.recorder.record(
            "grade",
            f"Judged {len(blocks) + len(known)} passage(s) for {step['question']!r}: "
            f"{len(accepted) + reused} relevant ({method})"
            + (f", {reused} already collected" if reused else ""),
            started=started,
            result_size=len(accepted),
            tokens=self.tokens(),
            data={"scores": [round(g.score, 2) for g in grades], "method": method},
        )
        return {
            "blocks": [*kept, *accepted],
            "step_accepted": total,
            "step_blocks": [],
            "step_known": [],
        }

    def after_grade(self, state: AgentState) -> str:
        if state.get("stop"):
            return "answer"
        if state.get("step_accepted", 0) >= self.opts.min_relevant:
            return "advance"
        if state["plan"][state["step"]].get("tool") in ("sql_query", "read_document"):
            return "advance"  # rewording a search query would not change what a query or file gives
        if (
            self.opts.corrective
            and state.get("attempts", 0) < self.opts.max_corrections
            and not self._stop_reason(iteration=True)
        ):
            return "rewrite"
        return "advance"

    async def n_rewrite(self, state: AgentState) -> dict:
        started = self.recorder.timer()
        attempts = state.get("attempts", 0) + 1
        step = state["plan"][state["step"]]
        tried = state.get("tried", [])
        # attempt 1: a better query. Later (or if there is none): a wider search, or the web.
        if attempts == 1 or not (self._can_widen(state) or self._can_web(step)):
            query = await self._better_query(step["question"], tried)
            if query is not None:
                await self.recorder.record(
                    "rewrite",
                    f"Rewrote the query to {query!r} because the results were poor",
                    started=started,
                    tokens=self.tokens(),
                    data={"attempt": attempts},
                )
                return {"attempts": attempts, "query": query, "no_retry": False}
        if self._can_widen(state):
            await self.recorder.record(
                "widen",
                "Widened the search to every collection",
                started=started,
                data={"attempt": attempts},
            )
            return {"attempts": attempts, "scope_all": True, "query": None, "no_retry": False}
        if self._can_web(step):  # last resort: the web, standing in for this step
            plan = list(state["plan"])
            plan[state["step"]] = {"question": step["question"], "tool": "web_search"}
            await self.recorder.record(
                "fallback",
                "Falling back to a web search",
                started=started,
                data={"attempt": attempts},
            )
            return {
                "attempts": attempts,
                "plan": plan,
                "query": state.get("query"),
                "no_retry": False,
            }
        await self.recorder.record(
            "rewrite",
            "No different query left to try; moving on with what was found",
            started=started,
            data={"attempt": attempts},
        )
        return {"attempts": attempts, "no_retry": True}

    def after_rewrite(self, state: AgentState) -> str:
        return "advance" if state.get("no_retry") else "retrieve"

    def _can_web(self, step: dict) -> bool:
        return "web_search" in self.permitted and step.get("tool") != "web_search"

    def _can_widen(self, state: AgentState) -> bool:
        return not state.get("scope_all") and bool(self.ctx.prepared.options.collection_ids)

    async def _better_query(self, question: str, tried: list[str]) -> str | None:
        """A query not tried yet, or None if the question offers no new angle."""
        if not self._stop_reason(llm=True):
            prompt = prompts.get("rewrite_query").render(
                question=question,
                tried="\n".join(f"- {t}" for t in tried) or "(none)",
                titles="(not available)",
            )
            try:
                response = await self.work_llm.complete(
                    [ChatMessage("user", prompt)], temperature=0.3, max_tokens=120
                )
                query = (parse_json(response.text) or {}).get("query")
                if isinstance(query, str) and 3 <= len(query.strip()) <= 300:
                    if query.strip().casefold() not in {t.casefold() for t in tried}:
                        return query.strip()
            except ProviderError:
                pass
        query = keyword_query(question, tried)
        return None if query.casefold() in {t.casefold() for t in tried} else query

    async def n_advance(self, state: AgentState) -> dict:
        step = state["step"] + 1
        if step < len(state["plan"]) and self._stop_reason(iteration=True):
            return {"step": step, "stop": f"{self.budget.exhausted[-1]} limit"}
        return {
            "step": step,
            "attempts": 0,
            "query": None,
            "scope_all": False,
            "tried": [],
            "step_accepted": 0,
            "no_retry": False,
        }

    def after_advance(self, state: AgentState) -> str:
        if state.get("stop") or state["step"] >= len(state["plan"]):
            return "answer"
        return "retrieve"

    # -- answering and verifying --------------------------------------------------------------

    def trace(self, state: AgentState) -> dict[str, Any]:
        cards: dict[str, Any] = {}
        for t in self.retrievals:
            cards.update(t.get("chunks", {}))
        return {
            "schema_version": 1,
            "kind": "agent",
            "route": self.route.route.value,
            "plan": state.get("plan", []),
            "retrievals": self.retrievals,
            "chunks": cards,
        }

    async def n_answer(self, state: AgentState) -> dict:
        started = self.recorder.timer()
        blocks = state.get("blocks", [])
        hits = [self.hits[i] for b in blocks for i in b.chunk_ids if self.hits.get(i)]
        gathered = Gathered(
            blocks=blocks,
            hits=hits,
            trace=self.trace(state),
            retrieved_ms=self.budget.elapsed * 1000,
        )
        self.ctx.guardrails["injection"].clear()
        events = [
            e
            async for e in self.final_service.respond(
                self.ctx, gathered, hold_tokens=True, feedback=state.get("feedback", "")
            )
        ]
        done = events[-1].data
        await self.recorder.record(
            "answer",
            (
                "Rewrote the answer after verification"
                if state.get("feedback")
                else "Wrote the answer"
            )
            + f" from {len(blocks)} source(s)",
            started=started,
            result_size=len(done.get("answer", "")),
            tokens=self.tokens(),
            data={"abstained": done.get("abstained"), "citations": len(done.get("citations", []))},
        )
        return {"draft": done, "draft_events": events, "retry": False}

    async def n_verify(self, state: AgentState) -> dict:
        started = self.recorder.timer()
        draft = state["draft"]
        regenerations = state.get("regenerations", 0)
        if (
            not self.opts.verify
            or draft.get("abstained")
            or draft.get("refused")
            or not draft.get("citations")
            and not state.get("blocks")
        ):
            return {"verification": None}
        blocks = state.get("blocks", [])
        text = draft["answer"]
        disclaimer = self.ctx.policy.disclaimer
        if disclaimer and text.endswith(disclaimer):
            text = text[: -len(disclaimer)].rstrip()
        grounding = ground(text, blocks)
        verification = await verify_answer(
            None if self._stop_reason(llm=True) else self.work_llm, grounding, blocks
        )
        data = {
            "checked": len(verification.checks),
            "problems": [
                {"claim": c.text, "verdict": c.verdict, "reason": c.reason}
                for c in verification.problems
            ],
            "method": sorted({c.method for c in verification.checks}),
        }
        can_retry = (
            not verification.ok
            and regenerations < self.opts.max_regenerations
            and not self._stop_reason(llm=True)
        )
        await self.recorder.record(
            "verify",
            f"Checked {len(verification.checks)} claim(s): "
            + (
                "all supported"
                if verification.ok
                else f"{len(verification.problems)} not supported"
            )
            + (", rewriting the answer" if can_retry else ""),
            started=started,
            tokens=self.tokens(),
            data=data,
        )
        if can_retry:
            return {
                "retry": True,
                "feedback": verification.feedback(),
                "regenerations": regenerations + 1,
                "verification": data,
            }
        return {"retry": False, "verification": data}

    def after_verify(self, state: AgentState) -> str:
        return "answer" if state.get("retry") else "end"

    # -- the result ---------------------------------------------------------------------------

    def assemble(self, state: AgentState) -> AgentResult:
        done = dict(state["draft"])
        verification = state.get("verification")
        if verification and verification["problems"] and not done.get("abstained"):
            done["warnings"] = [
                *done.get("warnings", []),
                f"{len(verification['problems'])} claim(s) could not be verified against "
                "the sources",
            ]
            c = done["confidence"]
            share = 1 - len(verification["problems"]) / max(verification["checked"], 1)
            score = max(0.0, c["score"] * (0.5 + 0.5 * share))
            done["confidence"] = confidence_dict(
                conf.Confidence(
                    score,
                    conf.level_of(score, self.ctx.prepared.abstain_below),
                    c["signals"],
                    [*c["reasons"], f"{len(verification['problems'])} claim(s) not verified"],
                )
            )
        done["verification"] = verification
        done["agent"] = {
            "route": self.route.route.value,
            "strategy": "agent",
            "plan": state.get("plan", []),
            "iterations": self.budget.iterations,
            "regenerated": state.get("regenerations", 0) > 0,
            "stopped_early": state.get("stop"),
            "budget": self.budget.snapshot(),
            "tools": self.permitted,
        }
        done["usage"] = {
            **done.get("usage", {}),
            "agent_llm_calls": self.budget.llm_calls,
            "agent_tool_calls": self.budget.tool_calls,
            "agent_prompt_tokens": self.budget.prompt_tokens,
            "agent_completion_tokens": self.budget.completion_tokens,
        }
        llm = self.final_providers.llm
        # the budget counted every call of the run, the final answer included
        done["usage"]["cost"] = cost_of(
            self.settings.model_prices, llm.name, llm.model,
            self.budget.prompt_tokens, self.budget.completion_tokens,
        )  # fmt: skip
        done["usage"]["stages_ms"] = stage_latencies(done.get("retrieval_trace"))
        if not state.get("stop") and self.budget.exhausted:
            done["warnings"] = [
                *done.get("warnings", []),
                f"The agent reached its {', '.join(self.budget.exhausted)} limit, so it used "
                "simpler checks for the rest of the run",
            ]
        if state.get("stop"):
            done["warnings"] = [
                *done.get("warnings", []),
                f"The agent stopped exploring early ({state['stop']}) and answered with what "
                "it had",
            ]
        events = [*state["draft_events"][:-1], Event("done", done)]
        return AgentResult(done, events)
