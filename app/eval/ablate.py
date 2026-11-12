"""The ablation matrix (Phase 6.5): which choices actually matter?

A matrix file names a base configuration and some *axes*, each a list of named variants that
override part of it. Every combination of one variant per axis is a cell; every cell is
evaluated on the same suite, and the output is the table that goes in a README plus, for each
variant, its average over all the cells it appears in ("what is this choice worth, on average,
whatever else is set").

    name: readme
    base: {retrieval: {top_k: 8}, chunking: {target_tokens: 128, overlap_tokens: 16}}
    axes:
      chunker:   {fixed: {chunking_strategy: fixed}, recursive: {chunking_strategy: recursive}}
      retriever: {dense: {retrieval: {mode: dense}}, hybrid: {retrieval: {mode: hybrid}}}
      reranker:  {off: {retrieval: {rerank: {enabled: false}}},
                  on: {retrieval: {rerank: {enabled: true}}}}
      agent:     {off: {answer: {strategy: simple}}, on: {answer: {strategy: agent}}}

Chunking changes how the corpus is indexed, so cells that differ only in the other axes share one
index: the corpus is indexed once per chunker variant, not once per cell.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from app.core.config import Settings
from app.eval.config import EvalConfig
from app.eval.report import EvalReport
from app.eval.runner import evaluate
from app.eval.scratch import scratch_env
from app.eval.suite import Suite, suite_meta

MAX_CELLS = 200
COLUMNS = (
    ("recall@5", "R@5"),
    ("mrr", "MRR"),
    ("faithfulness", "faith"),
    ("citation_recall", "cite R"),
    ("abstention_rate", "abstain"),
    ("false_abstention_rate", "false abst"),
    ("latency_p95_ms", "p95 ms"),
)


@dataclass(frozen=True)
class Matrix:
    name: str
    description: str
    base: dict[str, Any]
    axes: dict[str, dict[str, dict[str, Any]]]

    def cells(self) -> list[tuple[dict[str, str], EvalConfig]]:
        names = list(self.axes)
        cells = []
        for combo in itertools.product(*(self.axes[a].items() for a in names)):
            labels = {axis: variant for axis, (variant, _) in zip(names, combo, strict=True)}
            merged = dict(self.base)
            for _, override in combo:
                merged = deep_merge(merged, override)
            merged["name"] = "+".join(f"{variant}" for variant, _ in combo)
            cells.append((labels, EvalConfig.model_validate(merged)))
        return cells


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _name(key: Any) -> str:
    """YAML 1.1 reads a bare off/on/yes/no as a boolean; for a variant name keep the word."""
    if isinstance(key, bool):
        return "on" if key else "off"
    return str(key)


def parse_matrix(source: str) -> Matrix:
    try:
        data = yaml.safe_load(source)
    except yaml.YAMLError:
        raise ValueError("the matrix is not valid YAML") from None
    if not isinstance(data, dict) or not isinstance(data.get("axes"), dict) or not data["axes"]:
        raise ValueError("a matrix has a name and at least one axis")
    axes: dict[str, dict[str, dict[str, Any]]] = {}
    for axis, variants in data["axes"].items():
        if not isinstance(variants, dict) or not variants:
            raise ValueError(f"axis {axis!r} needs at least one named variant")
        axes[_name(axis)] = {}
        for variant, override in variants.items():
            if not isinstance(override, dict):
                raise ValueError(f"variant {axis}/{variant} must be a mapping of settings")
            axes[_name(axis)][_name(variant)] = override
    total = 1
    for variants in axes.values():
        total *= len(variants)
    if total > MAX_CELLS:
        raise ValueError(f"the matrix has {total} cells; the limit is {MAX_CELLS}")
    base = data.get("base") or {}
    if not isinstance(base, dict):
        raise ValueError("base must be a mapping of settings")
    matrix = Matrix(str(data.get("name", "ablation")), str(data.get("description", "")), base, axes)
    matrix.cells()  # every combination must make a valid configuration
    return matrix


def load_matrix(path: Path) -> Matrix:
    try:
        return parse_matrix(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from None
    except Exception as exc:  # a configuration that does not validate
        raise ValueError(f"{path.name}: {exc}") from None


@dataclass
class Cell:
    labels: dict[str, str]
    config: EvalConfig
    report: EvalReport


@dataclass
class AblationResult:
    matrix: Matrix
    meta: dict[str, Any]
    cells: list[Cell]

    def marginals(self) -> dict[str, dict[str, dict[str, float]]]:
        """For every axis and variant, the average of each metric over the cells that use it."""
        out: dict[str, dict[str, dict[str, float]]] = {}
        for axis in self.matrix.axes:
            out[axis] = {}
            for variant in self.matrix.axes[axis]:
                rows = [c.report.metrics for c in self.cells if c.labels[axis] == variant]
                keys = sorted({k for r in rows for k in r})
                out[axis][variant] = {
                    k: sum(r[k] for r in rows if k in r) / sum(1 for r in rows if k in r)
                    for k in keys
                }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": self.matrix.name,
            "meta": self.meta,
            "axes": {a: list(v) for a, v in self.matrix.axes.items()},
            "cells": [
                {
                    "labels": c.labels,
                    "metrics": c.report.metrics,
                    "counts": c.report.summary["counts"],
                }
                for c in self.cells
            ],
            "marginals": {
                a: {v: {k: round(x, 4) for k, x in m.items()} for v, m in vs.items()}
                for a, vs in self.marginals().items()
            },
        }

    def to_markdown(self, sort_by: str = "mrr", top: int | None = None) -> str:
        axes = list(self.matrix.axes)
        lines = [f"# Ablation: {self.matrix.name}", ""]
        if self.matrix.description:
            lines += [self.matrix.description.strip(), ""]
        for key, value in self.meta.items():
            lines.append(f"- **{key}**: {value}")
        lines.append(f"- **cells**: {len(self.cells)}")
        lines += ["", "## Every configuration", ""]
        head = [*axes, *[label for _, label in COLUMNS]]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        ranked = sorted(self.cells, key=lambda c: -c.report.metrics.get(sort_by, 0.0))
        for cell in ranked[:top]:
            m = cell.report.metrics
            values = [_fmt(m.get(key), key) for key, _ in COLUMNS]
            lines.append("| " + " | ".join([*[cell.labels[a] for a in axes], *values]) + " |")
        lines += ["", f"Sorted by {sort_by}.", "", "## What each choice is worth on average", ""]
        lines += ["Each row averages every configuration that uses that choice.", ""]
        head = ["axis", "choice", *[label for _, label in COLUMNS]]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for axis, variants in self.marginals().items():
            for variant, m in variants.items():
                values = [_fmt(m.get(key), key) for key, _ in COLUMNS]
                lines.append("| " + " | ".join([axis, variant, *values]) + " |")
        best = ranked[0] if ranked else None
        if best is not None:
            chosen = ", ".join(f"{a}={v}" for a, v in best.labels.items())
            score = _fmt(best.report.metrics.get(sort_by), sort_by)
            lines += ["", f"Best by {sort_by}: **{chosen}** ({score})."]
        return "\n".join(lines) + "\n"


def _fmt(value: float | None, key: str) -> str:
    if value is None:
        return "-"
    return f"{value:.0f}" if key.endswith("_ms") else f"{value:.3f}"


async def run_matrix(
    matrix: Matrix,
    suite: Suite,
    *,
    smoke: bool = False,
    reviewed_only: bool = False,
    use_env: bool = False,
    settings: Settings | None = None,
    on_cell: Callable[[int, int, str], Awaitable[None]] | None = None,
) -> AblationResult:
    items = suite.select(smoke=smoke, reviewed_only=reviewed_only)
    cells = matrix.cells()
    # one index per distinct chunking, shared by every cell that uses it
    groups: dict[str, list[tuple[dict[str, str], EvalConfig]]] = {}
    for labels, config in cells:
        key = json.dumps(
            [
                config.chunking_strategy.value if config.chunking_strategy else None,
                config.chunking.model_dump() if config.chunking else None,
            ],
            sort_keys=True,
        )
        groups.setdefault(key, []).append((labels, config))
    done: list[Cell] = []
    meta = suite_meta(suite, items, smoke)
    for group in groups.values():
        async with scratch_env(
            suite.corpus, group[0][1], use_env=use_env, settings=settings
        ) as env:
            for labels, config in group:
                report = await evaluate(env, items, config, meta=meta)
                done.append(Cell(labels, config, report))
                if on_cell is not None:
                    await on_cell(len(done), len(cells), config.name)
    order = {tuple(labels.items()): i for i, (labels, _) in enumerate(cells)}
    done.sort(key=lambda c: order[tuple(c.labels.items())])
    return AblationResult(matrix, {k: v for k, v in meta.items() if k != "golden"}, done)
