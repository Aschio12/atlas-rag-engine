"""Deep research (Phase 5.9): a long-running job that turns one big question into a cited report.

    plan -> search every sub-question in parallel -> one shared, numbered source list
         -> write each section from its sources -> write the summary
         -> assemble and check the report

The slow parts run concurrently (bounded), progress is reported as it happens (the run's steps are
stored one by one, and its progress counter moves), and the whole job has a time and model-call
budget: when it runs out, sections not yet started are skipped and the report says which.

Citations stay honest across sections because there is a single source list for the whole report:
every distinct passage gets one label (S1, S2, ...) however many sub-questions found it, each
section is written from the sources its own search found, and the finished report is validated once,
against the full list. Nothing in the report is cited that was not retrieved.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

from app.agents import grading
from app.agents.agent import keyword_query, parse_json
from app.agents.blocks import identity, relabel
from app.agents.budget import Budget, budgeted_providers
from app.agents.recorder import Recorder
from app.agents.router import split_sub_questions
from app.agents.tools import ToolContext, ToolRegistry
from app.core.config import Settings
from app.generate import confidence as conf
from app.generate import prompts
from app.generate.citations import ground
from app.generate.service import (
    AnswerService,
    Gathered,
    Prepared,
    citation_dict,
    confidence_dict,
    grounding_dict,
    source_dict,
)
from app.providers.base import ChatMessage
from app.providers.errors import ProviderError
from app.providers.registry import Providers
from app.retrieve.types import ContextBlock, Hit
from app.storage import BlobStore

MAX_QUESTION = 400


class ResearchOptions(BaseModel):
    max_subquestions: int = Field(5, ge=1, le=10, description="Most sections in the report")
    concurrency: int = Field(3, ge=1, le=6, description="Sub-questions searched at once")
    top_k: int = Field(5, ge=1, le=10, description="Passages taken per search")
    timeout_s: float = Field(300.0, ge=10, le=1800)
    max_llm_calls: int = Field(60, ge=4, le=200)
    corrective: bool = Field(
        True, description="Search again, differently, when a sub-question finds little"
    )
    tools: list[str] | None = Field(
        None, description="Tools the run may use; default: all permitted"
    )


async def search_and_grade(
    *,
    registry: ToolRegistry,
    tool_ctx: ToolContext,
    permitted: list[str],
    work_llm,
    question: str,
    top_k: int,
    corrective: bool,
    budget: Budget,
) -> tuple[list[ContextBlock], dict[uuid.UUID, Hit], list[dict], list[str]]:
    """Search for `question`, keep the relevant passages, and once more (differently) if too few
    were found. Returns (relevant blocks, hits by chunk id, pipeline traces, queries tried)."""
    kept: list[ContextBlock] = []
    hits: dict[uuid.UUID, Hit] = {}
    traces: list[dict] = []
    tried: list[str] = []
    query = question
    for attempt in range(2 if corrective else 1):
        tried.append(query)
        budget.tool_calls += 1
        result = await registry.call(
            "search_collection", {"query": query, "top_k": top_k}, tool_ctx, permitted
        )
        if result.ok:
            hits.update({h.chunk_id: h for h in result.data.get("hits", [])})
            if result.data.get("trace") is not None:
                traces.append(result.data["trace"].to_dict())
            known = {identity(b) for b in kept}
            fresh = [
                relabel(b, f"C{i}")
                for i, b in enumerate(
                    (b for b in result.data.get("blocks", []) if identity(b) not in known), 1
                )
            ]
            grades, _ = await grading.grade_blocks(work_llm, question, fresh)
            kept += [b for b, g in zip(fresh, grades, strict=True) if g.relevant]
        if (
            grading.assess(
                [grading.Grade(b.label, True, 1.0, "lexical") for b in kept], min_relevant=1
            ).enough
            or attempt
        ):
            break
        query = keyword_query(question, tried)
        if query.casefold() == question.casefold():
            break
    return kept, hits, traces, tried


async def plan_questions(work_llm, question: str, limit: int) -> tuple[str, list[str], str]:
    """(report title, sub-questions, how they were found)."""
    try:
        response = await work_llm.complete(
            [
                ChatMessage(
                    "user",
                    prompts.get("research_plan").render(
                        max_questions=str(limit), question=question
                    ),
                )
            ],
            temperature=0.2,
            max_tokens=400,
        )
        data = parse_json(response.text) or {}
        questions = [
            " ".join(q.split())[:MAX_QUESTION]
            for q in data.get("questions") or []
            if isinstance(q, str) and len(q.split()) >= 2
        ][:limit]
        if questions:
            title = " ".join(str(data.get("title", "")).split())[:120] or question[:80]
            return title, questions, "the model"
    except ProviderError:
        pass
    parts = split_sub_questions(question)[:limit]
    return question[:80], parts or [question[:MAX_QUESTION]], "the question's own parts"


def section_id(n: int) -> str:
    return f"section-{n}"


async def run_research(
    *,
    service: AnswerService,
    providers: Providers,
    blobs: BlobStore,
    settings: Settings,
    registry: ToolRegistry,
    session,
    workspace_id: uuid.UUID,
    question: str,
    prepared: Prepared,
    policy,
    facts: list[str],
    opts: ResearchOptions,
    recorder: Recorder,
    progress: Callable[[int], Awaitable[None]],
    permitted: list[str] | None = None,
) -> dict[str, Any]:
    """Research `question` and return the report as an answer-shaped payload."""
    budget = Budget(
        max_llm_calls=opts.max_llm_calls,
        max_tool_calls=200,
        max_tokens=800_000,
        max_iterations=100,
        timeout_s=opts.timeout_s,
    )
    work, final = budgeted_providers(providers, budget)
    allowed = opts.tools
    if permitted is not None:
        allowed = permitted if allowed is None else [t for t in allowed if t in permitted]
    names = registry.names(settings, allowed)
    tool_ctx = ToolContext(
        session=session,
        providers=work,
        blobs=blobs,
        settings=settings,
        workspace_id=workspace_id,
        collections=prepared.collections,
    )
    final_service = AnswerService(final, blobs, settings)
    ctx = service.begin(session, workspace_id, question, prepared, policy, [], "", facts)
    if ctx.refusal is not None:
        return ctx.refusal

    # 1. plan
    started = recorder.timer()
    title, questions, how = await plan_questions(work.llm, question, opts.max_subquestions)
    await recorder.record(
        "plan",
        f"Planned {len(questions)} section(s) from {how}: " + "; ".join(questions),
        started=started,
        data={"title": title, "questions": questions},
    )
    await progress(5)

    # 2. search every sub-question, a few at a time
    gate = asyncio.Semaphore(opts.concurrency)
    finished = 0
    found: list[tuple[list[ContextBlock], dict, list, list]] = [([], {}, [], [])] * len(questions)

    async def search(i: int, q: str) -> None:
        nonlocal finished
        async with gate:
            t = recorder.timer()
            if what := budget.check():
                budget.note(what)
                await recorder.record(
                    "skip", f"Skipped searching {q!r}: the {what} limit was reached"
                )
                return
            blocks, hits, traces, tried = await search_and_grade(
                registry=registry,
                tool_ctx=tool_ctx,
                permitted=names,
                work_llm=work.llm,
                question=q,
                top_k=opts.top_k,
                corrective=opts.corrective,
                budget=budget,
            )
            found[i] = (blocks, hits, traces, tried)
            finished += 1
            await recorder.record(
                "search",
                f"Searched {q!r}: {len(blocks)} relevant passage(s)"
                + (f" (after trying {len(tried)} queries)" if len(tried) > 1 else ""),
                started=t,
                tool="search_collection",
                input={"question": q},
                result_size=len(blocks),
                data={"queries": tried},
            )
            await progress(5 + 60 * finished // len(questions))

    await asyncio.gather(*(search(i, q) for i, q in enumerate(questions)))

    # 3. one numbered source list for the whole report
    registry_blocks: list[ContextBlock] = []
    index: dict[tuple, str] = {}
    all_hits: dict[uuid.UUID, Hit] = {}
    labels_for: list[list[str]] = []
    for blocks, hits, _, _ in found:
        all_hits.update(hits)
        mine = []
        for block in blocks:
            key = identity(block)
            if key not in index:
                index[key] = f"S{len(registry_blocks) + 1}"
                registry_blocks.append(relabel(block, index[key]))
            mine.append(index[key])
        labels_for.append(mine)
    by_label = {b.label: b for b in registry_blocks}
    traces = [t for _, _, ts, _ in found for t in ts]
    cards: dict[str, Any] = {}
    for t in traces:
        cards.update(t.get("chunks", {}))
    trace = {
        "schema_version": 1,
        "kind": "research",
        "title": title,
        "questions": questions,
        "retrievals": traces,
        "chunks": cards,
    }

    if not registry_blocks:
        gathered = Gathered(blocks=[], hits=[], trace=trace)
        done = [e async for e in final_service.respond(ctx, gathered, hold_tokens=True)][-1].data
        done["research"] = {"title": title, "questions": questions, "sections": [], "skipped": []}
        return done

    # 4. write the sections, then the summary
    sections: list[dict[str, Any]] = [{} for _ in questions]
    skipped: list[str] = []

    async def write(i: int, q: str) -> None:
        async with gate:
            if not labels_for[i]:
                skipped.append(q)
                return
            t = recorder.timer()
            sub_ctx = service.begin(session, workspace_id, q, prepared, policy, [], "", facts)
            blocks = [by_label[label] for label in labels_for[i]]
            gathered = Gathered(
                blocks=blocks,
                hits=[all_hits[c] for b in blocks for c in b.chunk_ids if c in all_hits],
                trace=trace,
            )
            events = [
                e
                async for e in final_service.respond(
                    sub_ctx,
                    gathered,
                    hold_tokens=True,
                    task="Answer as one section of a research report: a few focused sentences "
                    "or a short list, with citations.",
                )
            ]
            done = events[-1].data
            sections[i] = {
                "question": q,
                "answer": done["answer"],
                "abstained": done["abstained"],
                "confidence": done["confidence"],
                "sources": labels_for[i],
            }
            await recorder.record(
                "section",
                f"Wrote the section for {q!r}",
                started=t,
                result_size=len(done["answer"]),
                data={"abstained": done["abstained"], "sources": labels_for[i]},
            )

    await asyncio.gather(*(write(i, q) for i, q in enumerate(questions)))
    await progress(80)
    written = [s for s in sections if s and not s["abstained"]]

    summary_text = ""
    if len(written) > 1:
        t = recorder.timer()
        gathered = Gathered(blocks=registry_blocks, hits=list(all_hits.values()), trace=trace)
        events = [
            e
            async for e in final_service.respond(
                ctx,
                gathered,
                hold_tokens=True,
                task="Write an executive summary of 3 to 5 sentences covering: "
                + "; ".join(s["question"] for s in written)
                + ".",
            )
        ]
        summary = events[-1].data
        if not summary["abstained"]:
            summary_text = summary["answer"]
        await recorder.record(
            "summary", "Wrote the executive summary", started=t, result_size=len(summary_text)
        )

    # 5. assemble and check the report
    parts = [f"# {title}"]
    if summary_text:
        parts += ["## Summary", summary_text]
    for s in sections:
        if s:
            parts += [
                f"## {s['question']}",
                s["answer"] if not s["abstained"] else "_The sources do not answer this._",
            ]
    for q in skipped:
        parts += [f"## {q}", "_No relevant sources were found._"]
    body = "\n\n".join(parts)
    grounding = ground(body, registry_blocks)
    used = {c.label for c in grounding.citations}
    if used:
        parts += ["## Sources"] + [
            f"- [{b.label}] {b.title}"
            + (f", page {b.page}" if b.page else "")
            + (f" ({b.url})" if b.url else "")
            for b in registry_blocks
            if b.label in used
        ]
    report = "\n\n".join(parts)
    scores = [s["confidence"]["score"] for s in written]
    mean = sum(scores) / len(scores) if scores else 0.0
    confidence = conf.Confidence(
        mean,
        conf.level_of(mean, prepared.abstain_below),
        {"sections": len(written)},
        [f"{len(written)} of {len(questions)} section(s) answered from the sources"]
        + ([f"{len(skipped)} had no relevant sources"] if skipped else []),
    )
    warnings = list(ctx.warnings)
    if budget.exhausted:
        warnings.append("The research was cut short (" + ", ".join(budget.exhausted) + " limit)")
    await progress(98)
    return {
        **ctx.base,
        "warnings": warnings,
        "answer": report,
        "abstained": False,
        "refused": False,
        "reason": None,
        "citations": [citation_dict(c) for c in grounding.citations],
        "grounding": grounding_dict(grounding),
        "confidence": confidence_dict(confidence),
        "sources": [source_dict(b) for b in registry_blocks],
        "related": [],
        "inferred_filters": [],
        "usage": {
            "agent_llm_calls": budget.llm_calls,
            "agent_tool_calls": budget.tool_calls,
            "agent_prompt_tokens": budget.prompt_tokens,
            "agent_completion_tokens": budget.completion_tokens,
        },
        "retrieval_trace": trace,
        "research": {
            "title": title,
            "questions": questions,
            "skipped": skipped,
            "budget": budget.snapshot(),
            "sections": [
                {k: v for k, v in s.items() if k != "answer"} | {"answer_chars": len(s["answer"])}
                for s in sections
                if s
            ],
        },
    }
