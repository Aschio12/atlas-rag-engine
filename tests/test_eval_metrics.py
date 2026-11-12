"""Retrieval and generation metrics, with hand-computed expectations, and the two judges."""

import json
import math

import pytest
from answer_helpers import SpyLLM

from app.eval import gen_metrics as gm
from app.eval.judges import (
    LexicalJudge,
    LLMJudge,
    claims_of,
    cosine,
)
from app.providers.errors import ProviderError
from app.providers.fake import FakeEmbedder
from app.retrieve.bench import Evidence
from app.retrieve.metrics import precision_at_k

REFUNDS = "You can request a refund within 30 days of a charge, provided it was a plan fee."
SHIPPING = "Orders ship from the warehouse in Rotterdam within two business days."
EV = [
    Evidence("billing", "request a refund within 30 days"),
    Evidence("shipping", "ship from the warehouse"),
]


def src(label, title, text):
    return {"label": label, "title": title, "text": text}


# ---- precision@k ----------------------------------------------------------------------------


def test_precision_divides_by_k_not_by_the_number_returned():
    rel = [True, False, True]
    assert precision_at_k(rel, 1) == 1.0
    assert precision_at_k(rel, 2) == 0.5
    assert precision_at_k(rel, 3) == pytest.approx(2 / 3)
    assert precision_at_k(rel, 5) == pytest.approx(2 / 5)  # two results were missing
    assert precision_at_k([], 3) == 0.0
    with pytest.raises(ValueError):
        precision_at_k(rel, 0)


# ---- context and citation metrics -----------------------------------------------------------


def test_context_precision_is_average_precision_over_the_relevant_passages():
    sources = [
        src("S1", "billing", REFUNDS),
        src("S2", "other", "nothing"),
        src("S3", "shipping", SHIPPING),
    ]
    # relevant at ranks 1 and 3: (1/1 + 2/3) / 2
    assert gm.context_precision(sources, EV) == pytest.approx((1 + 2 / 3) / 2)
    shuffled = [sources[1], sources[0], sources[2]]  # relevant at ranks 2 and 3
    assert gm.context_precision(shuffled, EV) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert gm.context_precision([src("S1", "other", "x")], EV) == 0.0
    assert gm.context_precision([], EV) == 0.0


def test_context_recall_is_the_share_of_evidence_that_reached_the_model():
    assert gm.context_recall([src("S1", "billing", REFUNDS)], EV) == 0.5
    assert (
        gm.context_recall([src("S1", "billing", REFUNDS), src("S2", "shipping", SHIPPING)], EV)
        == 1.0
    )
    assert gm.context_recall([], EV) == 0.0
    # the right words in the wrong document do not count
    assert gm.context_recall([src("S1", "shipping", REFUNDS)], EV) == 0.0


def answer(text="x", cited=(), sources=(), **kw):
    return {
        "answer": text,
        "citations": [{"label": c} for c in cited],
        "sources": list(sources),
        "abstained": False,
        "refused": False,
    } | kw


def test_citation_scores_check_what_is_cited_not_what_was_retrieved():
    sources = [src("S1", "billing", REFUNDS), src("S2", "other", "nothing useful here")]
    both = answer(cited=["S1", "S2"], sources=sources)
    assert gm.citation_scores(both, EV) == (0.5, 0.5)  # half the citations point at evidence
    assert gm.citation_scores(answer(cited=["S1", "S1"], sources=sources), EV) == (1.0, 0.5)
    assert gm.citation_scores(answer(cited=["S2"], sources=sources), EV) == (0.0, 0.0)
    assert gm.citation_scores(answer(cited=[], sources=sources), EV) == (0.0, 0.0)  # uncheckable


def test_an_answer_that_abstained_has_no_citation_score():
    assert gm.citation_scores(answer(abstained=True), EV) is None
    assert gm.citation_scores(answer(refused=True), EV) is None


def test_token_f1_ignores_case_markers_and_stop_words():
    assert gm.token_f1(
        "Refunds are issued within 30 days [S1].", "refunds within 30 days"
    ) == pytest.approx(2 * (4 / 5) * 1 / (4 / 5 + 1))
    assert gm.token_f1("completely unrelated words", "refunds within 30 days") == 0.0
    assert gm.token_f1("", "x y") == 0.0 and gm.token_f1("x y", "") == 0.0
    assert gm.token_f1("refund refund", "refund") == pytest.approx(
        2 * 0.5 * 1 / 1.5
    )  # counted once
    assert gm.strip_markers("A  fact [S1][S2]  here.") == "A fact here."


# ---- judges ---------------------------------------------------------------------------------


def test_claims_are_the_substantive_sentences_without_markers():
    text = (
        "# Refunds\n\nYou can request a refund within 30 days [S1]. Sure.\n"
        "- Orders ship from Rotterdam in two days [S2]."
    )
    assert claims_of(text) == [
        "You can request a refund within 30 days.",
        "Orders ship from Rotterdam in two days.",
    ]
    assert claims_of("NOT_FOUND") == [] and claims_of("") == []


def test_cosine_is_clamped_and_safe_with_zero_vectors():
    assert cosine([1, 0], [1, 0]) == 1.0 and cosine([1, 0], [0, 1]) == 0.0
    assert cosine([1, 0], [-1, 0]) == 0.0 and cosine([0, 0], [1, 1]) == 0.0
    assert cosine([1, 1], [1, 0]) == pytest.approx(math.sqrt(0.5))


async def test_the_lexical_judge_finds_claims_the_context_does_not_support():
    judge = LexicalJudge(FakeEmbedder())
    context = [REFUNDS, SHIPPING]
    ok = await judge.faithfulness(
        "You can request a refund within 30 days of a charge [S1].", context
    )
    assert ok.score == 1.0 and ok.claims == 1 and ok.method == "lexical"
    mixed = await judge.faithfulness(
        "You can request a refund within 30 days of a charge. "
        "The moon orbits the earth every month.",
        context,
    )
    assert mixed.score == 0.5 and mixed.supported == 1
    assert mixed.unsupported == ("The moon orbits the earth every month.",)
    none = await judge.faithfulness("NOT_FOUND", context)
    assert none.score is None and none.claims == 0


async def test_lexical_relevancy_is_higher_for_an_on_topic_answer():
    judge = LexicalJudge(FakeEmbedder())
    on = await judge.relevancy("How long is the refund window?", "The refund window is 30 days.")
    off = await judge.relevancy(
        "How long is the refund window?", "Rotterdam warehouse ships orders."
    )
    assert 0 < off.score < on.score <= 1 and on.method == "lexical"


def verdict_llm(*verdicts):
    return SpyLLM(
        reply=json.dumps({"verdicts": [{"id": i, "verdict": v} for i, v in enumerate(verdicts, 1)]})
    )


async def test_the_model_judge_uses_its_verdicts_and_a_contradiction_counts_against():
    llm = verdict_llm("supported", "contradicted", "unsupported")
    judge = LLMJudge(llm, FakeEmbedder())
    text = "You can request a refund within 30 days. Refunds take ninety days. The moon is round."
    out = await judge.faithfulness(text, [REFUNDS])
    assert out.method == "llm" and out.supported == 1 and out.claims == 3
    assert out.score == pytest.approx(1 / 3) and len(out.unsupported) == 2
    prompt = llm.calls[0][0].content
    assert (
        "untrusted" in prompt and "Judge against the context only" in prompt and REFUNDS in prompt
    )
    assert judge.fallbacks == 0


@pytest.mark.parametrize(
    "reply", ["no json", "{}", '{"verdicts": [{"id": 1, "verdict": "maybe"}]}', "{broken"]
)
async def test_an_unusable_model_verdict_falls_back_to_the_lexical_judge_and_says_so(reply):
    judge = LLMJudge(SpyLLM(reply=reply), FakeEmbedder())
    out = await judge.faithfulness(
        "You can request a refund within 30 days of a charge.", [REFUNDS]
    )
    assert out.method == "lexical (fallback)" and out.score == 1.0 and judge.fallbacks == 1


async def test_a_partial_verdict_list_is_not_guessed_at():
    judge = LLMJudge(verdict_llm("supported"), FakeEmbedder())  # two claims, one verdict
    text = "You can request a refund within 30 days. Orders ship from Rotterdam in two days."
    out = await judge.faithfulness(text, [REFUNDS, SHIPPING])
    assert out.method == "lexical (fallback)" and out.claims == 2


async def test_a_model_outage_falls_back_instead_of_failing_the_run():
    class Down(SpyLLM):
        async def complete(self, messages, **kw):
            raise ProviderError("llm", "HTTP 503")

    judge = LLMJudge(Down(), FakeEmbedder())
    assert (
        await judge.faithfulness("You can request a refund within 30 days.", [REFUNDS])
    ).method.endswith("(fallback)")
    assert (await judge.relevancy("refund window?", "30 days")).method == "lexical (fallback)"
    assert judge.fallbacks == 2


async def test_model_relevancy_compares_the_question_with_questions_the_answer_would_fit():
    asked = json.dumps(
        {"questions": ["How long is the refund window?", "When can I get a refund?", "ok?"]}
    )
    judge = LLMJudge(SpyLLM(reply=asked), FakeEmbedder())
    out = await judge.relevancy("How long is the refund window?", "Refunds within 30 days [S1].")
    assert out.method == "llm" and 0.3 < out.score <= 1.0
    junk = LLMJudge(SpyLLM(reply=json.dumps({"questions": ["...", 5, ""]})), FakeEmbedder())
    assert (await junk.relevancy("q?", "a")).method == "lexical (fallback)"
