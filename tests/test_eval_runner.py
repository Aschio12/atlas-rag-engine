"""Running an evaluation: retrieval and answer scoring, aggregation, errors, and the report."""

from pathlib import Path  # noqa: I001

import pytest
from answer_helpers import SpyLLM
from eval_helpers import DOCS, Judging, config, items, write_suite

from app.eval import gate
from app.eval import runner as runner_module
from app.eval.golden import parse_item
from app.eval.report import EvalReport, ItemResult, summarise
from app.eval.runner import evaluate
from app.eval.scratch import scratch_env
from app.eval.suite import load_suite, run_suite
from app.providers.errors import ProviderError

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "suites" / "kestrel-docs"


@pytest.fixture
def corpus(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    for name, text in DOCS.items():
        (folder / name).write_text(text)
    return folder


async def run(corpus, cfg=None, which=None, **kw):
    cfg = cfg or config()
    chosen = [i for i in items() if which is None or i.id in which]
    async with scratch_env(corpus, cfg) as env:
        return await evaluate(env, chosen, cfg, meta={"suite": "tiny"}, **kw)


async def test_an_answerable_question_is_scored_on_retrieval_and_on_its_answer(corpus):
    report = await run(corpus, which={"a1"})
    (r,) = report.results
    assert r.error is None and r.answerable and r.answered is True
    assert (
        r.first_relevant_rank == 1 and r.retrieval["mrr"] == 1.0 and r.retrieval["recall@1"] == 1.0
    )
    assert {"precision@1", "precision@3", "ndcg@5", "hit@1"} <= set(r.retrieval)
    g = r.generation
    assert g["faithfulness"] == 1.0 and g["citation_recall"] == 1.0 and g["context_recall"] == 1.0
    assert 0 < g["answer_relevancy"] <= 1 and g["answer_correctness"] > 0.5
    assert r.judge_methods == {"faithfulness": "lexical", "answer_relevancy": "lexical"}
    assert "30 days" in r.answer and r.tokens["prompt"] > 0 and r.latency_ms["total"] > 0
    assert r.confidence["level"] in {"high", "medium", "low"}


async def test_an_unanswerable_question_is_scored_on_whether_it_abstains(corpus):
    report = await run(corpus, which={"u1"})
    (r,) = report.results
    assert not r.answerable and r.retrieval == {} and r.generation == {}
    assert r.answered is False and r.abstained  # nothing in the pages answers it
    m = report.metrics
    assert m["abstention_rate"] == 1.0 and "answer_rate" not in m


async def test_the_report_averages_each_metric_over_the_right_questions(corpus):
    report = await run(corpus)
    c = report.summary["counts"]
    assert c == {"questions": 4, "answerable": 3, "unanswerable": 1, "answered": 3, "errors": 0}
    m = report.metrics
    assert (
        m["answer_rate"] == 1.0
        and m["false_abstention_rate"] == 0.0
        and m["abstention_rate"] == 1.0
    )
    assert 0 < m["mrr"] <= 1 and m["recall@5"] > 0.5 and "precision@3" in m
    by_tag = report.by_tag()
    assert set(by_tag) == {"paraphrase", "keyword", "multi", "unanswerable"}
    assert by_tag["unanswerable"]["metrics"]["abstention_rate"] == 1.0
    assert by_tag["unanswerable"]["counts"]["questions"] == 1
    assert report.ks == (1, 3, 5)


async def test_retrieval_only_runs_skip_the_answers(corpus):
    report = await run(corpus, config(answer={"enabled": False}))
    assert all(r.answered is None and r.generation == {} for r in report.results)
    m = report.metrics
    assert (
        "mrr" in m
        and "faithfulness" not in m
        and "answer_rate" not in m
        and "latency_p95_ms" not in m
    )
    assert "## Answers" not in report.to_markdown()


async def test_the_cut_offs_follow_top_k(corpus):
    report = await run(corpus, config(retrieval={"mode": "hybrid", "top_k": 3}), which={"a1"})
    assert report.ks == (1, 3) and "recall@5" not in report.metrics and "recall@3" in report.metrics


async def test_every_strategy_can_be_evaluated(corpus):
    for strategy in ("auto", "agent"):
        report = await run(corpus, config(answer={"strategy": strategy}), which={"a1", "a2"})
        assert [r.error for r in report.results] == [None, None], strategy
        assert all(r.answered for r in report.results) and "30 days" in report.results[0].answer


async def test_one_question_failing_is_recorded_and_the_rest_still_run(corpus, monkeypatch):
    original = runner_module._run_answer

    async def flaky(env, cfg, question):
        if "Rotterdam" in question:
            raise RuntimeError("boom")
        if "capital" in question:
            raise ProviderError("llm", "HTTP 503")
        return await original(env, cfg, question)

    monkeypatch.setattr(runner_module, "_run_answer", flaky)
    report = await run(corpus)
    errors = {r.id: r.error for r in report.results if r.error}
    assert errors["a2"] == "RuntimeError: boom" and "503" in errors["u1"] and len(errors) == 2
    assert report.summary["counts"]["errors"] == 2 and report.metrics["mrr"] > 0
    assert "## Look at: errors (2)" in report.to_markdown()


async def test_progress_is_reported_after_every_question(corpus):
    seen = []

    async def progress(done, total):
        seen.append((done, total))

    await run(corpus, progress=progress)
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


async def test_an_empty_golden_set_is_an_error(corpus):
    cfg = config()
    async with scratch_env(corpus, cfg) as env:
        with pytest.raises(ValueError, match="empty"):
            await evaluate(env, [], cfg)


async def test_the_model_judge_can_replace_the_lexical_one(corpus):
    cfg = config(answer={"judge": "llm"})
    async with scratch_env(corpus, cfg) as env:
        env.providers._llm = Judging("unsupported")
        report = await evaluate(env, [i for i in items() if i.id == "a1"], cfg)
    (r,) = report.results
    assert r.generation["faithfulness"] == 0.0 and r.judge_methods["faithfulness"] == "llm"
    assert (
        r.unsupported_claims and report.judge_fallbacks == 1
    )  # the relevancy prompt got no questions
    assert "fell back to the lexical judge 1 time" in report.to_markdown()


async def test_the_workspace_policy_applies_to_evaluated_answers(corpus):
    from app.generate.policy import WorkspacePolicy

    cfg = config()
    async with scratch_env(corpus, cfg) as env:
        env.policy = WorkspacePolicy(blocked_terms=["refund"])
        report = await evaluate(env, [i for i in items() if i.id == "a1"], cfg)
    (r,) = report.results
    assert r.refused and r.answered is False  # a blocked question counts as not answered


async def test_cost_is_reported_only_when_the_model_has_a_known_price(corpus):
    report = await run(corpus, which={"a1"})
    assert report.results[0].cost_usd is None and "cost_usd_per_question" not in report.metrics
    assert "not known" in report.to_markdown()


# ---- summarising and the report text (no providers needed) ----------------------------------


def result(id, *, answerable=True, answered=True, retrieval=None, generation=None, **kw):
    return ItemResult(
        id=id, tag=kw.pop("tag", "t"), question=f"question {id}?", answerable=answerable,
        answered=answered, retrieval=retrieval or {}, generation=generation or {}, **kw,
    )  # fmt: skip


def test_summaries_average_over_the_questions_each_metric_applies_to():
    rows = [
        result(
            "a",
            retrieval={"mrr": 1.0},
            generation={"faithfulness": 1.0},
            latency_ms={"total": 10.0},
        ),
        result(
            "b",
            retrieval={"mrr": 0.5},
            generation={"faithfulness": 0.5},
            latency_ms={"total": 30.0},
        ),
        result("c", retrieval={"mrr": 0.0}, answered=False, latency_ms={"total": 20.0}),
        result("u1", answerable=False, answered=False),
        result("u2", answerable=False, answered=True),
    ]
    s = summarise(rows)
    m, c = s["metrics"], s["counts"]
    assert m["mrr"] == pytest.approx(0.5)  # over the three answerable questions
    assert m["faithfulness"] == pytest.approx(0.75)  # over the two that were answered
    assert m["answer_rate"] == pytest.approx(2 / 3) and m["false_abstention_rate"] == pytest.approx(
        1 / 3
    )
    assert m["abstention_rate"] == 0.5
    assert c == {"questions": 5, "answerable": 3, "unanswerable": 2, "answered": 2, "errors": 0}
    assert summarise([])["metrics"] == {}


def test_cost_is_summed_only_when_every_answer_has_one():
    priced = [result("a", cost_usd=0.002), result("b", cost_usd=0.004)]
    assert summarise(priced)["metrics"]["cost_usd_per_question"] == pytest.approx(0.003)
    assert "cost_usd_total" not in summarise([*priced, result("c", cost_usd=None)])["metrics"]


def test_the_report_lists_the_questions_worth_a_look():
    rows = [
        result("a", retrieval={"mrr": 0.0}, first_relevant_rank=None),
        result("b", retrieval={"mrr": 1.0}, first_relevant_rank=1, unsupported_claims=["x y z w"]),
        result("c", answered=False),
        result("u", answerable=False, answered=True),
    ]
    rep = EvalReport({"suite": "s"}, {"name": "cfg"}, rows, (1, 5))
    text = rep.to_markdown()
    for heading in (
        "not found in the top results (1)", "wrongly answered (should have abstained) (1)",
        "wrongly abstained (1)", "unsupported claims (1)",
    ):  # fmt: skip
        assert heading in text
    assert "# Evaluation: s / cfg" in text and "`u` (t): question u?" in text
    detail = rep.to_dict()
    assert detail["items"][0]["id"] == "a" and "items" not in rep.to_dict(detail=False)
    assert len(ItemResult("x", "t", "q?", True, answer="a" * 900).to_dict()["answer"]) == 400


# ---- whole suites ---------------------------------------------------------------------------


async def test_a_suite_runs_end_to_end_and_can_be_limited(tmp_path):
    suite = load_suite(write_suite(tmp_path / "s"))
    assert suite.problems() == []
    full = await run_suite(suite, config())
    smoke = await run_suite(suite, config(), smoke=True)
    reviewed = await run_suite(suite, config(), reviewed_only=True)
    assert full.summary["counts"]["questions"] == 4
    assert smoke.summary["counts"]["questions"] == 3 and smoke.meta["subset"] == "smoke"
    assert reviewed.summary["counts"]["questions"] == 3  # a3 is unreviewed
    assert full.meta["suite"] == "tiny" and full.meta["corpus"] == "2 documents from corpus"
    assert full.meta["llm"] == "fake:fake-llm" and full.meta["golden"]["unanswerable"] == 1


async def test_a_document_the_server_rejects_is_an_error_naming_the_file(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "bad.csv").write_bytes(b"\x00\x01")  # not a table
    with pytest.raises(RuntimeError, match="bad.csv was rejected"):
        async with scratch_env(folder, config()):
            pass


async def test_an_empty_corpus_folder_is_an_error(tmp_path):
    (tmp_path / "notes.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="no documents"):
        async with scratch_env(tmp_path, config()):
            pass


async def test_the_committed_smoke_run_still_meets_the_committed_baseline():
    """This is what the CI gate runs: if retrieval or answering gets worse, it fails here too."""
    import json

    from app.eval.config import load_config

    suite = load_suite(ROOT)
    cfg = load_config(ROOT.parents[1] / "configs" / "hybrid-rerank.yaml")
    report = await run_suite(suite, cfg, smoke=True)
    baseline = json.loads((ROOT.parents[1] / "baselines" / "smoke.json").read_text())
    result = gate.check(report.to_dict(detail=False), baseline)
    assert result.ok, result.to_markdown()
    assert report.summary["counts"]["errors"] == 0


_ = (SpyLLM, parse_item)
