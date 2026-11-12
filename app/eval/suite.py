"""A suite: a corpus of documents plus a golden set about them (Phase 6.1, 6.4).

    benchmarks/suites/kestrel-docs/
        suite.yaml      name, description, corpus (a folder, relative to this file), golden file
        golden.jsonl    the questions (see `golden`)

`run_suite` builds a throwaway workspace from the corpus, indexes it with the configuration's
chunking and evaluates the configuration on the suite's questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from app.core.config import Settings
from app.eval import golden
from app.eval.config import EvalConfig
from app.eval.golden import EvalItem
from app.eval.report import EvalReport
from app.eval.runner import Progress, evaluate
from app.eval.scratch import corpus_files, scratch_env


@dataclass(frozen=True)
class Suite:
    name: str
    description: str
    corpus: Path
    items: list[EvalItem]
    root: Path

    def select(self, *, smoke: bool = False, reviewed_only: bool = False) -> list[EvalItem]:
        return golden.select(self.items, smoke=smoke, reviewed_only=reviewed_only)

    def problems(self) -> list[str]:
        return golden.check_against_corpus(self.items, self.corpus)


def load_suite(path: Path) -> Suite:
    manifest = path / "suite.yaml" if path.is_dir() else path
    if not manifest.is_file():
        raise ValueError(f"no suite.yaml in {path}")
    try:
        data: Any = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError(f"{manifest} is not valid YAML") from None
    if not isinstance(data, dict) or not all(
        isinstance(data.get(k), str) for k in ("name", "corpus", "golden")
    ):
        raise ValueError(f"{manifest} needs a name, a corpus folder and a golden file")
    root = manifest.parent
    corpus = (root / data["corpus"]).resolve()
    if not corpus.is_dir():
        raise ValueError(f"the corpus folder {corpus} does not exist")
    items = golden.load_items((root / data["golden"]).resolve())
    return Suite(data["name"], str(data.get("description", "")), corpus, items, root)


async def run_suite(
    suite: Suite,
    config: EvalConfig,
    *,
    smoke: bool = False,
    reviewed_only: bool = False,
    use_env: bool = False,
    settings: Settings | None = None,
    progress: Progress | None = None,
) -> EvalReport:
    items = suite.select(smoke=smoke, reviewed_only=reviewed_only)
    async with scratch_env(suite.corpus, config, use_env=use_env, settings=settings) as env:
        return await evaluate(
            env, items, config, meta=suite_meta(suite, items, smoke), progress=progress
        )


def suite_meta(suite: Suite, items: list[EvalItem], smoke: bool) -> dict[str, Any]:
    return {
        "suite": suite.name,
        "corpus": f"{len(corpus_files(suite.corpus))} documents from {suite.corpus.name}",
        "subset": "smoke" if smoke else "all questions",
        "golden": golden.summarise(items),
    }
