"""What an evaluation produces (Phase 6.4): per-question results, their averages, and the report.

`EvalReport.to_dict()` is what is stored (`eval_runs.report`) and written as JSON; `to_markdown()`
is the human version, ready to paste into a README. Every number says how many questions it is
over, because an average over 3 questions and over 60 are not the same kind of claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.retrieve.metrics import mean, percentile

RETRIEVAL_KEYS = ("recall", "precision", "mrr", "ndcg", "hit")
GENERATION_KEYS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "citation_precision",
    "citation_recall",
    "answer_correctness",
)
HEADLINE = ("recall@5", "mrr", "faithfulness", "citation_recall", "abstention_rate")


@dataclass
class ItemResult:
    id: str
    tag: str
    question: str
    answerable: bool
    reviewed: bool = True
    retrieval: dict[str, float] = field(default_factory=dict)  # answerable questions only
    first_relevant_rank: int | None = None
    answered: bool | None = None  # None: answers were not generated
    abstained: bool = False
    refused: bool = False
    error: str | None = None
    generation: dict[str, float] = field(default_factory=dict)  # answered, answerable only
    judge_methods: dict[str, str] = field(default_factory=dict)
    unsupported_claims: list[str] = field(default_factory=list)
    confidence: dict[str, Any] | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    cost_usd: float | None = None
    answer: str = ""

    def to_dict(self) -> dict[str, Any]:
        def r(d: dict[str, float]) -> dict[str, float]:
            return {k: round(v, 4) for k, v in d.items()}

        return {
            "id": self.id,
            "tag": self.tag,
            "question": self.question,
            "answerable": self.answerable,
            "reviewed": self.reviewed,
            "retrieval": r(self.retrieval),
            "first_relevant_rank": self.first_relevant_rank,
            "answered": self.answered,
            "abstained": self.abstained,
            "refused": self.refused,
            "error": self.error,
            "generation": r(self.generation),
            "judge_methods": self.judge_methods,
            "unsupported_claims": self.unsupported_claims[:5],
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "answer": self.answer[:400],
        }


def _avg(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({k for row in rows for k in row})
    return {k: mean([row[k] for row in rows if k in row]) for k in keys}


def summarise(results: list[ItemResult]) -> dict[str, Any]:
    """The averages: one flat dict of metrics, and the number of questions behind each group."""
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    generated = [r for r in results if r.answered is not None]
    answered = [r for r in answerable if r.answered]
    metrics: dict[str, float] = _avg([r.retrieval for r in answerable if r.retrieval])
    metrics.update(_avg([r.generation for r in answered]))
    counts: dict[str, int] = {
        "questions": len(results),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answered": len(answered),
        "errors": sum(1 for r in results if r.error),
    }
    if generated:
        if answerable:
            metrics["answer_rate"] = mean([1.0 if r.answered else 0.0 for r in answerable])
            metrics["false_abstention_rate"] = 1.0 - metrics["answer_rate"]
        if unanswerable:
            metrics["abstention_rate"] = mean([0.0 if r.answered else 1.0 for r in unanswerable])
        times = [r.latency_ms["total"] for r in generated if "total" in r.latency_ms]
        if times:
            metrics["latency_mean_ms"] = mean(times)
            metrics["latency_p50_ms"] = percentile(times, 50)
            metrics["latency_p95_ms"] = percentile(times, 95)
        metrics["prompt_tokens_mean"] = mean([r.tokens.get("prompt", 0) for r in generated])
        metrics["completion_tokens_mean"] = mean([r.tokens.get("completion", 0) for r in generated])
        costs = [r.cost_usd for r in generated]
        if costs and all(c is not None for c in costs):
            metrics["cost_usd_total"] = float(sum(c for c in costs if c is not None))
            metrics["cost_usd_per_question"] = metrics["cost_usd_total"] / len(costs)
    return {"metrics": {k: round(v, 6) for k, v in metrics.items()}, "counts": counts}


@dataclass
class EvalReport:
    meta: dict[str, Any]
    config: dict[str, Any]
    results: list[ItemResult]
    ks: tuple[int, ...]
    judge_fallbacks: int = 0

    @property
    def summary(self) -> dict[str, Any]:
        return summarise(self.results)

    @property
    def metrics(self) -> dict[str, float]:
        return self.summary["metrics"]

    def by_tag(self) -> dict[str, dict[str, Any]]:
        tags = sorted({r.tag for r in self.results if r.tag})
        return {t: summarise([r for r in self.results if r.tag == t]) for t in tags}

    def to_dict(self, detail: bool = True) -> dict[str, Any]:
        summary = self.summary
        out: dict[str, Any] = {
            "meta": self.meta,
            "config": self.config,
            "counts": summary["counts"],
            "metrics": summary["metrics"],
            "by_tag": {t: s["metrics"] for t, s in self.by_tag().items()},
            "judge_fallbacks": self.judge_fallbacks,
        }
        if detail:
            out["items"] = [r.to_dict() for r in self.results]
        return out

    def problems(self) -> dict[str, list[ItemResult]]:
        """The questions worth looking at first."""
        top = self.ks[-1]
        return {
            "not found in the top results": [
                r
                for r in self.results
                if r.answerable
                and r.retrieval
                and (r.first_relevant_rank is None or r.first_relevant_rank > top)
            ],
            "wrongly answered (should have abstained)": [
                r for r in self.results if not r.answerable and r.answered
            ],
            "wrongly abstained": [r for r in self.results if r.answerable and r.answered is False],
            "unsupported claims": [r for r in self.results if r.unsupported_claims],
            "errors": [r for r in self.results if r.error],
        }

    def to_markdown(self) -> str:
        summary = self.summary
        m, c = summary["metrics"], summary["counts"]
        lines = [f"# Evaluation: {self.meta.get('suite', '')} / {self.config.get('name', '')}", ""]
        for key, value in self.meta.items():
            if key not in ("suite", "golden"):
                lines.append(f"- **{key}**: {value}")
        lines += [
            f"- **questions**: {c['questions']} ({c['answerable']} answerable, "
            f"{c['unanswerable']} unanswerable, {c['errors']} errors)",
            "",
        ]
        ks = self.ks
        lines += ["## Retrieval", "", f"Over the {c['answerable']} answerable questions.", ""]
        head = ["", *[f"@{k}" for k in ks]]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for label, key in (("recall", "recall"), ("precision", "precision"), ("nDCG", "ndcg")):
            cells = [f"{m[f'{key}@{k}']:.3f}" if f"{key}@{k}" in m else "-" for k in ks]
            lines.append("| " + " | ".join([label, *cells]) + " |")
        lines += ["", f"MRR **{m.get('mrr', 0):.3f}**, hit@1 {m.get('hit@1', 0):.3f}", ""]
        if "answer_rate" in m or "abstention_rate" in m:
            lines += ["## Answers", ""]
            n = c["answered"]
            lines += [
                f"Quality metrics are over the {n} answerable questions that were answered.",
                "",
            ]
            lines += ["| metric | value |", "|---|---|"]
            for key in GENERATION_KEYS:
                if key in m:
                    lines.append(f"| {key.replace('_', ' ')} | {m[key]:.3f} |")
            if "answer_rate" in m:
                lines.append(f"| answered when answerable | {m['answer_rate']:.3f} |")
            if "abstention_rate" in m:
                lines.append(f"| abstained when unanswerable | {m['abstention_rate']:.3f} |")
            lines += ["", "## Cost and latency", ""]
            lines += ["| metric | value |", "|---|---|"]
            for key, label in (
                ("latency_p50_ms", "latency p50 (ms)"),
                ("latency_p95_ms", "latency p95 (ms)"),
                ("prompt_tokens_mean", "prompt tokens / question"),
                ("completion_tokens_mean", "completion tokens / question"),
                ("cost_usd_per_question", "cost / question (USD)"),
            ):
                if key in m:
                    lines.append(f"| {label} | {m[key]:.4g} |")
            if "cost_usd_per_question" not in m:
                lines.append(
                    "| cost / question | not known (no prices configured for this model) |"
                )
        tags = self.by_tag()
        if tags:
            lines += ["", "## By question type", ""]
            cols = [
                k
                for k in ("mrr", "recall@5", "faithfulness", "abstention_rate")
                if any(k in s["metrics"] for s in tags.values())
            ]
            lines += ["| type | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
            for tag, s in tags.items():
                cells = [f"{s['metrics'][k]:.2f}" if k in s["metrics"] else "-" for k in cols]
                lines.append(f"| {tag} | {s['counts']['questions']} | " + " | ".join(cells) + " |")
        for title, rows in self.problems().items():
            if rows:
                lines += ["", f"## Look at: {title} ({len(rows)})", ""]
                lines += [f"- `{r.id}` ({r.tag}): {r.question}" for r in rows[:15]]
                if len(rows) > 15:
                    lines.append(f"- … and {len(rows) - 15} more")
        if self.judge_fallbacks:
            lines += [
                "",
                f"The model judge fell back to the lexical judge {self.judge_fallbacks} time(s).",
            ]
        return "\n".join(lines) + "\n"
