"""The regression gate and the report comparison."""

import pytest

from app.eval import compare, gate


def report(metrics, *, suite="kestrel", config="base", questions=24, errors=0):
    return {
        "meta": {"suite": suite, "llm": "fake:fake-llm", "embedding": "fake:e", "reranker": "none"},
        "config": {"name": config},
        "counts": {"questions": questions, "errors": errors},
        "metrics": metrics,
    }


GOOD = {
    "recall@5": 0.9, "mrr": 0.8, "faithfulness": 0.95, "citation_recall": 0.9,
    "context_recall": 0.9, "abstention_rate": 0.8, "false_abstention_rate": 0.0,
}  # fmt: skip


def baseline(**kw):
    return gate.make_baseline(report(GOOD, **kw))


def test_a_baseline_keeps_the_gated_metrics_and_their_tolerances():
    b = baseline()
    assert b["suite"] == "kestrel" and b["config"] == "base" and b["questions"] == 24
    assert set(b["metrics"]) == set(gate.GATED) and b["tolerance"]["recall@5"] == 0.06
    partial = gate.make_baseline(report({"recall@5": 0.5, "extra": 1.0}), {"recall@5": 0.2})
    assert partial["metrics"] == {"recall@5": 0.5} and partial["tolerance"] == {"recall@5": 0.2}
    with pytest.raises(ValueError, match="none of the gated metrics"):
        gate.make_baseline(report({"extra": 1.0}))


def test_an_identical_run_passes():
    result = gate.check(report(GOOD), baseline())
    assert result.ok and not result.problems and all(c.ok for c in result.checks)


def test_a_drop_within_the_tolerance_passes_and_beyond_it_fails():
    ok = gate.check(report({**GOOD, "recall@5": 0.9 - 0.06}), baseline())
    assert ok.ok
    bad = gate.check(report({**GOOD, "recall@5": 0.9 - 0.07, "faithfulness": 0.5}), baseline())
    assert not bad.ok
    failed = {c.metric for c in bad.checks if not c.ok}
    assert failed == {"recall@5", "faithfulness"}


def test_for_false_abstention_a_rise_is_the_regression():
    up = gate.check(report({**GOOD, "false_abstention_rate": 0.25}), baseline())
    assert not up.ok and [c.metric for c in up.checks if not c.ok] == ["false_abstention_rate"]
    down = gate.check(report({**GOOD, "false_abstention_rate": 0.0, "recall@5": 1.0}), baseline())
    assert down.ok


def test_improvements_never_fail_but_are_flagged():
    result = gate.check(report({**GOOD, "mrr": 0.95}), baseline())
    assert result.ok
    mrr = next(c for c in result.checks if c.metric == "mrr")
    assert mrr.improved and "better" in result.to_markdown()


def test_a_missing_metric_fails():
    metrics = {k: v for k, v in GOOD.items() if k != "faithfulness"}
    result = gate.check(report(metrics), baseline())
    assert not result.ok and "missing" in result.to_markdown()


def test_a_changed_suite_or_config_or_question_count_or_errors_make_the_numbers_incomparable():
    assert "suite" in gate.check(report(GOOD, suite="other"), baseline()).problems[0]
    assert "configuration" in gate.check(report(GOOD, config="other"), baseline()).problems[0]
    changed = gate.check(report(GOOD, questions=30), baseline())
    assert not changed.ok and "refresh it" in changed.problems[0]
    errors = gate.check(report(GOOD, errors=2), baseline())
    assert not errors.ok and "2 question(s) failed" in errors.problems[0]


def test_the_markdown_says_whether_the_gate_passed():
    assert (
        gate.check(report(GOOD), baseline()).to_markdown().startswith("# Regression gate: passed")
    )
    failing = gate.check(report({**GOOD, "mrr": 0.1}), baseline()).to_markdown()
    assert (
        failing.startswith("# Regression gate: FAILED")
        and "| mrr |" in failing
        and "FAIL" in failing
    )


def test_comparing_two_reports_says_which_way_each_metric_moved():
    a = report(
        {"recall@5": 0.8, "false_abstention_rate": 0.1, "latency_p95_ms": 100.0, "only_a": 1.0}
    )
    b = report(
        {"recall@5": 0.9, "false_abstention_rate": 0.2, "latency_p95_ms": 100.0, "only_b": 2.0}
    )
    by = {d.metric: d for d in compare.compare(a, b)}
    assert by["recall@5"].verdict == "better" and by["recall@5"].change == pytest.approx(0.1)
    assert by["false_abstention_rate"].verdict == "worse"  # lower is better
    assert by["latency_p95_ms"].verdict == "same"
    assert by["only_a"].verdict == "only in one run" and by["only_b"].base is None
    assert list(by)[0] == "recall@5"  # headline metrics first
    table = compare.to_markdown(list(by.values()), "old", "new")
    assert "| metric | old | new |" in table and "| recall@5 | 0.8 | 0.9 | +0.1 | better |" in table
