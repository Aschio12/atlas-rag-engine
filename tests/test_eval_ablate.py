"""Running an ablation matrix: shared indexes, the table, and what each choice is worth."""

import json

import pytest
from eval_helpers import write_suite

from app.eval import ablate
from app.eval.ablate import load_matrix, parse_matrix, run_matrix
from app.eval.suite import load_suite

MATRIX = """\
name: tiny
description: two chunkers, two retrievers
base:
  retrieval: {top_k: 5, rerank: {enabled: true}}
  chunking: {target_tokens: 64, overlap_tokens: 8, max_tokens: 128}
axes:
  chunker:
    fixed: {chunking_strategy: fixed}
    recursive: {chunking_strategy: recursive}
  retriever:
    dense: {retrieval: {mode: dense}}
    hybrid: {retrieval: {mode: hybrid}}
"""


@pytest.fixture
def suite(tmp_path):
    return load_suite(write_suite(tmp_path / "s"))


async def test_every_cell_is_evaluated_and_each_chunking_is_indexed_once(suite, monkeypatch):
    builds = []
    real = ablate.scratch_env

    def counting(corpus, config, **kw):
        builds.append(config.chunking_strategy.value)
        return real(corpus, config, **kw)

    monkeypatch.setattr(ablate, "scratch_env", counting)
    seen = []

    async def on_cell(done, total, name):
        seen.append((done, total, name))

    result = await run_matrix(parse_matrix(MATRIX), suite, on_cell=on_cell)
    assert sorted(builds) == ["fixed", "recursive"]  # 4 cells, 2 indexes
    assert [c.config.name for c in result.cells] == [
        "fixed+dense", "fixed+hybrid", "recursive+dense", "recursive+hybrid",
    ]  # fmt: skip
    assert [s[:2] for s in seen] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    for cell in result.cells:
        assert cell.report.summary["counts"]["questions"] == 4 and cell.report.metrics["mrr"] > 0
        assert cell.report.config["retrieval"]["mode"] == cell.labels["retriever"]


async def test_the_smoke_subset_and_reviewed_filter_apply_to_every_cell(suite):
    result = await run_matrix(parse_matrix(MATRIX), suite, smoke=True)
    assert {c.report.summary["counts"]["questions"] for c in result.cells} == {3}
    assert result.meta["subset"] == "smoke"


async def test_marginals_average_each_choice_over_the_cells_that_use_it(suite):
    result = await run_matrix(parse_matrix(MATRIX), suite)
    marginals = result.marginals()
    assert set(marginals) == {"chunker", "retriever"} and set(marginals["retriever"]) == {
        "dense",
        "hybrid",
    }
    dense = [c.report.metrics["mrr"] for c in result.cells if c.labels["retriever"] == "dense"]
    assert marginals["retriever"]["dense"]["mrr"] == pytest.approx(sum(dense) / len(dense))


async def test_the_markdown_table_and_json_have_everything_a_readme_needs(suite):
    result = await run_matrix(parse_matrix(MATRIX), suite)
    text = result.to_markdown(sort_by="mrr")
    assert text.startswith("# Ablation: tiny") and "two chunkers, two retrievers" in text
    assert "| chunker | retriever | R@5 | MRR |" in text and "## What each choice is worth" in text
    assert text.count("| fixed |") + text.count("| recursive |") >= 4 and "Best by mrr:" in text
    rows = [line for line in text.splitlines() if line.startswith(("| fixed | ", "| recursive | "))]
    first_mrr = [float(r.split("|")[4]) for r in rows[:4]]
    assert first_mrr == sorted(first_mrr, reverse=True)  # best first
    assert len(result.to_markdown(top=2).split("## What each")[0].splitlines()) < len(
        text.splitlines()
    )
    data = result.to_dict()
    assert (
        data["matrix"] == "tiny"
        and len(data["cells"]) == 4
        and data["axes"]["chunker"] == ["fixed", "recursive"]
    )
    assert data["cells"][0]["labels"] == {"chunker": "fixed", "retriever": "dense"}
    json.dumps(data)  # serialisable


def test_a_matrix_file_that_is_missing_or_wrong_names_the_file(tmp_path):
    bad = tmp_path / "m.yaml"
    bad.write_text("name: x\naxes: {a: {v: {retrieval: {top_k: 0}}}}\n")
    with pytest.raises(ValueError, match="m.yaml: "):
        load_matrix(bad)
    bad.write_text("axes: {}")
    with pytest.raises(ValueError, match="m.yaml: a matrix has"):
        load_matrix(bad)
