"""The regression gate (Phase 6.6): fail a change that makes the answers measurably worse.

A baseline is a committed JSON file holding the headline metrics of a known-good run of the small
smoke suite, and how much each may move before the gate fails:

    {"suite": "kestrel-docs", "config": "hybrid-rerank", "questions": 24,
     "metrics": {"recall@5": 0.91, "faithfulness": 0.88, ...},
     "tolerance": {"recall@5": 0.06, "faithfulness": 0.06, ...}}

`check` compares a fresh report with it. For most metrics a *drop* beyond the tolerance fails; for
`false_abstention_rate` a *rise* does. Improvements never fail, but are reported so the baseline can
be refreshed (`atlas eval baseline`). The gate also fails when the suite no longer has the same
questions as the baseline, since the numbers would not be comparable.

Why a tolerance at all: with the fake providers, equal scores are ordered by random chunk ids, so a
question or two can flip between runs. The tolerances are set above that measured wobble, and a
real regression (several questions) is larger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# metric -> (better, default tolerance)
GATED: dict[str, tuple[str, float]] = {
    "recall@5": ("higher", 0.06),
    "mrr": ("higher", 0.06),
    "faithfulness": ("higher", 0.06),
    "citation_recall": ("higher", 0.06),
    "context_recall": ("higher", 0.06),
    "abstention_rate": ("higher", 0.15),
    "false_abstention_rate": ("lower", 0.10),
}


@dataclass(frozen=True)
class Check:
    metric: str
    baseline: float
    current: float | None
    tolerance: float
    better: str

    @property
    def worse_by(self) -> float | None:
        if self.current is None:
            return None
        move = (
            self.baseline - self.current
            if self.better == "higher"
            else self.current - self.baseline
        )
        return move

    @property
    def ok(self) -> bool:
        worse = self.worse_by
        return worse is not None and worse <= self.tolerance + 1e-9

    @property
    def improved(self) -> bool:
        worse = self.worse_by
        return worse is not None and worse < -self.tolerance


@dataclass(frozen=True)
class GateResult:
    checks: list[Check]
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems and all(c.ok for c in self.checks)

    def to_markdown(self) -> str:
        lines = ["# Regression gate: " + ("passed" if self.ok else "FAILED"), ""]
        lines += [f"- {p}" for p in self.problems]
        lines += [
            "",
            "| metric | baseline | now | change | allowed | |",
            "|---|---|---|---|---|---|",
        ]
        for c in self.checks:
            now = "missing" if c.current is None else f"{c.current:.3f}"
            change = (
                "-"
                if c.worse_by is None
                else f"{(-c.worse_by) + 0.0:+.3f}".replace("-0.000", "+0.000")
            )
            mark = "ok" if c.ok else "FAIL"
            if c.improved:
                mark = "better (refresh the baseline?)"
            sign = "-" if c.better == "higher" else "+"
            allowed = f"{sign}{c.tolerance:.2f}"
            lines.append(
                f"| {c.metric} | {c.baseline:.3f} | {now} | {change} | {allowed} | {mark} |"
            )
        return "\n".join(lines) + "\n"


def make_baseline(
    report: dict[str, Any], tolerance: dict[str, float] | None = None
) -> dict[str, Any]:
    """A baseline from a report (`EvalReport.to_dict()`): the gated metrics it contains."""
    metrics = {k: round(report["metrics"][k], 4) for k in GATED if k in report["metrics"]}
    if not metrics:
        raise ValueError("the report has none of the gated metrics")
    tol = {k: (tolerance or {}).get(k, GATED[k][1]) for k in metrics}
    return {
        "suite": report["meta"].get("suite"),
        "config": report["config"].get("name"),
        "questions": report["counts"]["questions"],
        "providers": {k: report["meta"].get(k) for k in ("llm", "embedding", "reranker")},
        "metrics": metrics,
        "tolerance": tol,
    }


def check(report: dict[str, Any], baseline: dict[str, Any]) -> GateResult:
    problems = []
    if baseline.get("suite") != report["meta"].get("suite"):
        problems.append(
            f"the baseline is for suite {baseline.get('suite')!r}, "
            f"not {report['meta'].get('suite')!r}"
        )
    if baseline.get("config") != report["config"].get("name"):
        problems.append(
            f"the baseline is for configuration {baseline.get('config')!r}, "
            f"not {report['config'].get('name')!r}"
        )
    if baseline.get("questions") != report["counts"]["questions"]:
        problems.append(
            f"the suite has {report['counts']['questions']} questions but the baseline was made "
            f"with {baseline.get('questions')}: refresh it with `atlas eval baseline`"
        )
    if report["counts"].get("errors"):
        problems.append(f"{report['counts']['errors']} question(s) failed with an error")
    checks = []
    for metric, base in baseline["metrics"].items():
        better, default = GATED.get(metric, ("higher", 0.06))
        tolerance = baseline.get("tolerance", {}).get(metric, default)
        checks.append(Check(metric, base, report["metrics"].get(metric), tolerance, better))
    return GateResult(checks, problems)
