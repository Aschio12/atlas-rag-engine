"""Evaluation configurations and matrices."""

import pytest
from eval_helpers import config  # noqa: I001

from app.eval.ablate import deep_merge, parse_matrix
from app.eval.config import EvalConfig, parse_config


def test_a_configuration_needs_only_a_name_and_has_sensible_defaults():
    c = parse_config("name: plain")
    assert c.retrieval.mode == "hybrid" and c.retrieval.top_k == 8 and c.answer.strategy == "simple"
    assert c.answer.enabled and c.answer.judge == "lexical" and c.chunking is None
    assert c.effective_ks == (1, 3, 5)  # no cut-off beyond the 8 results asked for


def test_the_cut_offs_never_exceed_the_results_requested():
    assert config(retrieval={"top_k": 2}).effective_ks == (1,)
    assert config(retrieval={"top_k": 20}).effective_ks == (1, 3, 5, 10)
    assert config(retrieval={"top_k": 1}).effective_ks == (1,)
    assert config(retrieval={"top_k": 4}, ks=[5, 10]).effective_ks == (
        4,
    )  # nothing fits: use top_k


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("", "mapping"),
        ("- a", "mapping"),
        ("name: [unclosed", "not valid YAML"),
        ("name: ' '", "must not be blank"),
        ("retrieval: {top_k: 5}", "name"),
        ("name: x\nmystery: 1", "mystery"),
        ("name: x\nks: [5, 3]", "increasing"),
        ("name: x\nks: [0]", "increasing"),
        ("name: x\nks: [1, 99]", "up to 50"),
        ("name: x\nanswer: {strategy: psychic}", "strategy"),
        ("name: x\nanswer: {judge: oracle}", "judge"),
        ("name: x\nretrieval: {top_k: 0}", "top_k"),
        ("name: x\nchunking: {target_tokens: 10}", "target_tokens"),
        ("name: x\nchunking_strategy: tarot", "chunking_strategy"),
    ],
)
def test_bad_configurations_say_what_is_wrong(source, message):
    with pytest.raises(ValueError, match=message):
        parse_config(source)


def test_the_description_is_what_a_report_records():
    d = config(description="hi").describe()
    assert (
        d["name"] == "test" and d["retrieval"]["mode"] == "hybrid" and "chunking_strategy" not in d
    )
    assert EvalConfig.model_validate(d).describe() == d  # it can be read back


# ---- matrices -------------------------------------------------------------------------------


def test_deep_merge_overrides_nested_settings_without_touching_the_rest():
    base = {"retrieval": {"top_k": 8, "rerank": {"enabled": True}}, "name": "x"}
    merged = deep_merge(
        base, {"retrieval": {"rerank": {"enabled": False}}, "answer": {"judge": "llm"}}
    )
    assert merged == {
        "retrieval": {"top_k": 8, "rerank": {"enabled": False}},
        "name": "x",
        "answer": {"judge": "llm"},
    }
    assert base["retrieval"]["rerank"]["enabled"] is True  # the input is untouched


MATRIX = """\
name: m
base: {retrieval: {top_k: 5}}
axes:
  chunker:
    fixed: {chunking_strategy: fixed}
    recursive: {chunking_strategy: recursive}
  reranker:
    off: {retrieval: {rerank: {enabled: false}}}
    on: {retrieval: {rerank: {enabled: true}}}
"""


def test_a_matrix_is_the_product_of_its_axes_and_yaml_booleans_keep_their_names():
    m = parse_matrix(MATRIX)
    cells = m.cells()
    assert len(cells) == 4
    assert [c.name for _, c in cells] == [
        "fixed+off", "fixed+on", "recursive+off", "recursive+on",
    ]  # fmt: skip
    labels, cfg = cells[1]
    assert labels == {"chunker": "fixed", "reranker": "on"}
    assert cfg.chunking_strategy.value == "fixed" and cfg.retrieval.rerank.enabled
    assert cfg.retrieval.top_k == 5  # from the base


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("name: x", "at least one axis"),
        ("axes: {}", "at least one axis"),
        ("axes: {a: []}", "at least one named variant"),
        ("axes: {a: {v: 5}}", "must be a mapping"),
        ("base: 5\naxes: {a: {v: {}}}", "base must be a mapping"),
        ("axes: {a: {v: {retrieval: {top_k: 0}}}}", "top_k"),
        ("axes: [x", "not valid YAML"),
        ("axes:\n" + "".join(f"  a{i}: {{x: {{}}, y: {{}}}}\n" for i in range(8)), "limit is 200"),
    ],
)
def test_bad_matrices_are_rejected_before_anything_runs(source, message):
    with pytest.raises(ValueError, match=message):
        parse_matrix(source)
