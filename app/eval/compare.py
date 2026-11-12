"""Comparing two evaluation reports (Phase 6.4): which metrics moved, and which way."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.eval.gate import GATED

LOWER_IS_BETTER = {"false_abstention_rate", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms"}
LOWER_IS_BETTER |= {"prompt_tokens_mean", "completion_tokens_mean", "cost_usd_total"}
LOWER_IS_BETTER |= {"cost_usd_per_question"}


@dataclass(frozen=True)
class Delta:
    metric: str
    base: float | None
    head: float | None

    @property
    def change(self) -> float | None:
        if self.base is None or self.head is None:
            return None
        return self.head - self.base

    @property
    def verdict(self) -> str:
        change = self.change
        if change is None:
            return "only in one run"
        if abs(change) < 1e-9:
            return "same"
        better = change < 0 if self.metric in LOWER_IS_BETTER else change > 0
        return "better" if better else "worse"


def compare(base: dict[str, Any], head: dict[str, Any]) -> list[Delta]:
    """Every metric either report has, headline metrics first."""
    keys = set(base["metrics"]) | set(head["metrics"])
    ordered = [k for k in GATED if k in keys] + sorted(keys - set(GATED))
    return [Delta(k, base["metrics"].get(k), head["metrics"].get(k)) for k in ordered]


def to_markdown(deltas: list[Delta], base_name: str = "base", head_name: str = "head") -> str:
    lines = [f"| metric | {base_name} | {head_name} | change | |", "|---|---|---|---|---|"]
    for d in deltas:
        a = "-" if d.base is None else f"{d.base:.4g}"
        b = "-" if d.head is None else f"{d.head:.4g}"
        c = "-" if d.change is None else f"{d.change:+.4g}"
        lines.append(f"| {d.metric} | {a} | {b} | {c} | {d.verdict} |")
    return "\n".join(lines) + "\n"
