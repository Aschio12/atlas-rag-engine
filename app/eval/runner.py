"""Running an evaluation (Phase 6.4): every question through retrieval and, if asked, answering.

For each question:

1. **Retrieval** (answerable questions): search with the configuration's retrieval options and
   score the ranked passages against the evidence (recall, precision, MRR, nDCG, hit).
2. **Answer** (if `answer.enabled`): answer it with the configured strategy (simple, auto or
   agent), exactly as the API would, and score the answer: abstention behaviour for every
   question; faithfulness, relevancy, context and citation quality and correctness for the
   answerable ones that were answered.

Retrieval metrics describe the retriever; answer metrics describe the whole pipeline, including
the router and the agent when those are on. One question's failure is recorded on that question
(`error`) and never stops the run.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.service import AgenticAnswerService
from app.core.config import Settings
from app.db.models import Collection
from app.eval import gen_metrics as gm
from app.eval.config import EvalConfig
from app.eval.golden import EvalItem
from app.eval.judges import LexicalJudge, LLMJudge
from app.eval.report import EvalReport, ItemResult
from app.generate.options import AnswerOptions
from app.generate.policy import WorkspacePolicy
from app.generate.service import AnswerService
from app.providers.errors import ProviderError
from app.providers.registry import Providers
from app.retrieve.bench import judge as judge_hits
from app.retrieve.bench import score_query
from app.retrieve.metrics import precision_at_k
from app.retrieve.pipeline import RetrievalPipeline
from app.storage import BlobStore

Progress = Callable[[int, int], Awaitable[None]]


@dataclass
class EvalEnv:
    """Where an evaluation runs: a workspace whose collections hold the documents."""

    session: AsyncSession
    providers: Providers
    blobs: BlobStore
    settings: Settings
    workspace_id: uuid.UUID
    collections: list[Collection]
    policy: WorkspacePolicy = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.policy is None:
            self.policy = WorkspacePolicy()

    def describe(self) -> dict[str, str]:
        p = self.providers
        return {
            "llm": f"{p.llm.name}:{p.llm.model}",
            "embedding": f"{p.embedder.name}:{p.embedder.model}",
            "reranker": f"{p.reranker.name}:{p.reranker.model}" if p.reranker else "none",
            "vector store": p.vector_store.name,
        }


def _choose_judge(env: EvalEnv, config: EvalConfig) -> LexicalJudge | LLMJudge:
    if config.answer.judge == "llm":
        return LLMJudge(env.providers.llm, env.providers.embedder)
    return LexicalJudge(env.providers.embedder)


async def evaluate(
    env: EvalEnv,
    items: list[EvalItem],
    config: EvalConfig,
    *,
    meta: dict[str, Any] | None = None,
    progress: Progress | None = None,
) -> EvalReport:
    if not items:
        raise ValueError("the golden set is empty")
    judge = _choose_judge(env, config)
    results: list[ItemResult] = []
    for number, item in enumerate(items, start=1):
        results.append(await _evaluate_item(env, item, config, judge))
        if progress is not None:
            await progress(number, len(items))
    return EvalReport(
        meta={**(meta or {}), **env.describe()},
        config=config.describe(),
        results=results,
        ks=config.effective_ks,
        judge_fallbacks=getattr(judge, "fallbacks", 0),
    )


async def _evaluate_item(
    env: EvalEnv, item: EvalItem, config: EvalConfig, judge: LexicalJudge | LLMJudge
) -> ItemResult:
    result = ItemResult(
        id=item.id,
        tag=item.tag,
        question=item.question,
        answerable=item.answerable,
        reviewed=item.reviewed,
    )
    try:
        if item.answerable:
            await _retrieval(env, item, config, result)
        if config.answer.enabled:
            await _answer(env, item, config, judge, result)
    except ProviderError as exc:
        result.error = f"{exc.provider}: {exc}"[:300]
    except Exception as exc:  # one bad question must not lose the rest of the run
        result.error = f"{type(exc).__name__}: {exc}"[:300]
    return result


async def _retrieval(env: EvalEnv, item: EvalItem, config: EvalConfig, result: ItemResult) -> None:
    pipeline = RetrievalPipeline(env.session, env.providers, env.blobs)
    started = time.perf_counter()
    found = await pipeline.run(item.question, env.workspace_id, env.collections, config.retrieval)
    elapsed = (time.perf_counter() - started) * 1000
    ks = config.effective_ks
    scored = score_query(item.golden(), found.hits, ks, elapsed)
    relevance, _ = judge_hits(found.hits, item.golden())
    metrics = dict(scored.metrics)
    for k in ks:
        metrics[f"precision@{k}"] = precision_at_k(relevance, k)
    result.retrieval = metrics
    result.first_relevant_rank = scored.first_relevant_rank


def _answer_options(env: EvalEnv, config: EvalConfig) -> AnswerOptions:
    return AnswerOptions(
        retrieval=config.retrieval,
        collection_ids=[c.id for c in env.collections],
        temperature=config.answer.temperature,
        max_tokens=config.answer.max_tokens,
        strategy=config.answer.strategy,
        agent=config.answer.agent,
        rewrite_follow_ups=False,
    )


async def _run_answer(env: EvalEnv, config: EvalConfig, question: str) -> dict[str, Any]:
    service: AnswerService | AgenticAnswerService
    if config.answer.strategy == "simple":
        service = AnswerService(env.providers, env.blobs, env.settings)
    else:
        service = AgenticAnswerService(env.providers, env.blobs, env.settings)
    prepared = await service.prepare(
        env.session, env.workspace_id, _answer_options(env, config), env.policy
    )
    done: dict[str, Any] | None = None
    async for event in service.run(env.session, env.workspace_id, question, prepared, env.policy):
        if event.name == "error":
            raise ProviderError(
                event.data.get("provider") or "answer", event.data.get("message", "failed")
            )
        if event.name == "done":
            done = event.data
    if done is None:
        raise RuntimeError("the answer ended without a result")
    return done


async def _answer(
    env: EvalEnv,
    item: EvalItem,
    config: EvalConfig,
    judge: LexicalJudge | LLMJudge,
    result: ItemResult,
) -> None:
    done = await _run_answer(env, config, item.question)
    abstained = bool(done.get("abstained") or done.get("refused"))
    result.answered = not abstained
    result.abstained = bool(done.get("abstained"))
    result.refused = bool(done.get("refused"))
    result.answer = done.get("answer", "")
    result.confidence = {
        k: done["confidence"].get(k) for k in ("level", "score") if done.get("confidence")
    } or None
    usage = done.get("usage") or {}
    latency = usage.get("latency_ms") or {}
    result.latency_ms = {k: float(v) for k, v in latency.items() if isinstance(v, int | float)}
    # an agent's totals already include its final answer; a plain answer has only its own
    result.tokens = {
        "prompt": int(usage.get("agent_prompt_tokens") or usage.get("prompt_tokens") or 0),
        "completion": int(
            usage.get("agent_completion_tokens") or usage.get("completion_tokens") or 0
        ),
    }
    cost = usage.get("cost") or {}
    result.cost_usd = cost.get("total") if cost.get("known") else None
    if abstained or not item.answerable:
        return
    sources = done.get("sources", [])
    texts = [s.get("text", "") for s in sources]
    faith = await judge.faithfulness(done["answer"], texts)
    relevancy = await judge.relevancy(item.question, done["answer"])
    scores: dict[str, float] = {
        "answer_relevancy": relevancy.score,
        "context_precision": gm.context_precision(sources, item.evidence),
        "context_recall": gm.context_recall(sources, item.evidence),
        "answer_correctness": gm.token_f1(done["answer"], item.reference_text),
    }
    if faith.score is not None:
        scores["faithfulness"] = faith.score
    cites = gm.citation_scores(done, item.evidence)
    if cites is not None:
        scores["citation_precision"], scores["citation_recall"] = cites
    result.generation = scores
    result.judge_methods = {"faithfulness": faith.method, "answer_relevancy": relevancy.method}
    result.unsupported_claims = list(faith.unsupported)
