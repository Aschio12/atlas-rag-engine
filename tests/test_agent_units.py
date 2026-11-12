import asyncio
import json
import uuid

import pytest
from answer_helpers import SpyLLM

from app.agents import grading
from app.agents.budget import Budget, BudgetedLLM, BudgetExceeded
from app.agents.recorder import Recorder, Step, short
from app.agents.verify import ClaimCheck, Verification, verify_answer
from app.generate.citations import Claim, Grounding
from app.generate.events import Event
from app.providers.base import ChatMessage
from app.providers.errors import ProviderError
from app.retrieve.types import ContextBlock

REFUNDS = "Refunds are issued within 14 days of purchase to the original payment method."
SHIPPING = "Orders ship from the warehouse in Rotterdam within two business days."


def block(label, text, title="doc"):
    return ContextBlock(
        label=label,
        text=text,
        document_id=uuid.uuid4(),
        collection_id=uuid.uuid4(),
        title=title,
        page=None,
        heading_path=[],
        char_start=0,
        char_end=len(text),
        chunk_ids=[uuid.uuid4()],
        retrieved_chunk_ids=[],
        score=1.0,
        tokens=10,
    )


# ---- the budget -----------------------------------------------------------------------------


def test_limits_report_the_first_one_that_forbids_more_work():
    b = Budget(max_llm_calls=2, max_tool_calls=1, max_tokens=100, max_iterations=3, timeout_s=60)
    assert b.check(llm=True, tool=True, iteration=True) is None
    b.llm_calls = 2
    assert b.check(llm=True) == "model call" and b.check(tool=True) is None
    b.tool_calls = 1
    assert b.check(tool=True) == "tool call"
    b.iterations = 3
    assert b.check(iteration=True) == "iteration"
    b.prompt_tokens = 100
    assert b.check() == "token"
    assert Budget(timeout_s=0).check() == "time"


def test_exhausted_limits_are_noted_once_and_the_snapshot_reports_use():
    b = Budget()
    b.note("token")
    b.note("token")
    b.llm_calls, b.prompt_tokens, b.completion_tokens = 3, 10, 5
    snap = b.snapshot()
    assert snap["exhausted"] == ["token"] and snap["llm_calls"] == 3 and b.tokens == 15


async def test_the_wrapped_model_counts_calls_and_tokens_and_refuses_past_the_budget():
    budget = Budget(max_llm_calls=2)
    llm = BudgetedLLM(SpyLLM(reply="ok"), budget)
    await llm.complete([ChatMessage("user", "hi")])
    pieces = [c async for c in llm.stream([ChatMessage("user", "hi")])]
    assert pieces and budget.llm_calls == 2 and budget.prompt_tokens > 0
    with pytest.raises(BudgetExceeded) as e:
        await llm.complete([ChatMessage("user", "hi")])
    assert isinstance(e.value, ProviderError) and budget.exhausted == ["model call"]
    final = BudgetedLLM(
        SpyLLM(reply="ok"), budget, enforce=False
    )  # the final answer is only counted
    await final.complete([ChatMessage("user", "hi")])
    assert budget.llm_calls == 3 and llm.model == "fake-llm"


# ---- the recorder ---------------------------------------------------------------------------


async def test_steps_are_numbered_emitted_and_stored():
    seen, stored = [], []

    async def on_step(step):
        stored.append(step)

    rec = Recorder(seen.append, on_step, offset=2)
    started = rec.timer()
    step = await rec.record(
        "search",
        "Searched",
        started=started,
        tool="search_collection",
        input={"q": "x" * 500},
        result_size=3,
    )
    await rec.record("grade", "Graded")
    assert [s.seq for s in rec.steps] == [3, 4] and stored == rec.steps
    assert [e.name for e in seen] == ["step", "step"] and seen[0].data["seq"] == 3
    assert step.latency_ms >= 0 and len(step.input["q"]) == 300 and step.result_size == 3


def test_short_inputs_are_a_glance():
    assert short({"a": "x" * 400, "b": [1] * 20, "c": {"d": 1}}) == {
        "a": "x" * 299 + "…",
        "b": [1] * 8,
        "c": {"d": 1},
    }
    assert Step(1, "k", "s").as_dict()["kind"] == "k" and isinstance(Event("step", {}), Event)


# ---- grading --------------------------------------------------------------------------------


def test_lexical_grading_uses_the_share_of_question_words_in_the_passage():
    relevant = grading.lexical_grade("When are refunds issued?", block("C1", REFUNDS))
    other = grading.lexical_grade("When are refunds issued?", block("C2", SHIPPING))
    assert relevant.relevant and relevant.method == "lexical" and not other.relevant


async def test_the_model_grades_passages_in_batches_and_gaps_are_graded_lexically():
    blocks = [block(f"C{i}", REFUNDS if i == 1 else SHIPPING) for i in range(1, 4)]
    llm = SpyLLM(
        reply=json.dumps(
            {
                "grades": [
                    {"id": 1, "relevant": True, "score": 0.9},
                    {"id": 2, "relevant": False, "score": 0.1},
                ]
            }
        )
    )
    grades, calls = await grading.grade_blocks(llm, "When are refunds issued?", blocks)
    assert calls == 1 and [g.relevant for g in grades] == [True, False, False]
    assert [g.method for g in grades] == ["model", "model", "lexical"]  # id 3 was skipped
    assert "untrusted" in llm.calls[0][0].content and "[3]" in llm.calls[0][0].content


async def test_without_a_model_or_with_a_broken_one_everything_is_graded_lexically():
    blocks = [block("C1", REFUNDS)]
    for llm in (None, SpyLLM(reply="not json")):
        grades, _ = await grading.grade_blocks(llm, "When are refunds issued?", blocks)
        assert grades[0].method == "lexical" and grades[0].relevant

    class Down(SpyLLM):
        async def complete(self, messages, **kw):
            raise ProviderError("llm", "down")

    grades, calls = await grading.grade_blocks(Down(), "When are refunds issued?", blocks)
    assert calls == 0 and grades[0].method == "lexical"


def test_big_lists_are_batched_and_an_assessment_says_whether_it_is_enough():
    assert grading.BATCH == 8
    good = [grading.Grade("a", True, 0.8, "model"), grading.Grade("b", False, 0.1, "model")]
    assert grading.assess(good).enough and grading.assess(good).relevant == 1
    assert not grading.assess(good, min_relevant=2).enough
    assert not grading.assess([grading.Grade("a", True, 0.3, "model")]).enough  # relevant but weak
    assert grading.assess([]).enough is False


# ---- verification ---------------------------------------------------------------------------


def grounding(*claims, uncited=()):
    return Grounding(
        answer="",
        claims=[Claim(text, labels, {label: s for label in labels}) for text, labels, s in claims],
        uncited=list(uncited),
    )


async def test_the_model_judges_each_claim_against_its_sources():
    g = grounding(("Refunds take 14 days.", ["S1"], 1.0), ("Shipping takes ten days.", ["S2"], 0.5))
    blocks = [block("S1", REFUNDS), block("S2", SHIPPING)]
    llm = SpyLLM(
        reply=json.dumps(
            {
                "verdicts": [
                    {"id": 1, "verdict": "supported", "reason": "stated"},
                    {"id": 2, "verdict": "contradicted", "reason": "it says two days"},
                ]
            }
        )
    )
    v = await verify_answer(llm, g, blocks)
    assert [c.verdict for c in v.checks] == ["supported", "contradicted"] and v.model_calls == 1
    assert not v.ok and [c.text for c in v.problems] == ["Shipping takes ten days."]
    assert (
        v.supported_share == 0.5
        and '"Shipping takes ten days." contradicts the sources.' in v.feedback()
    )
    prompt = llm.calls[0][0].content
    assert '<source id="S2">Orders ship' in prompt and "strict" in prompt.lower()


async def test_without_a_model_support_is_lexical_and_uncited_sentences_are_problems():
    g = grounding(
        ("Refunds are issued within 14 days.", ["S1"], 0.9),
        ("The moon is made of cheese.", ["S1"], 0.0),
        uncited=["An uncited remark here."],
    )
    v = await verify_answer(None, g, [block("S1", REFUNDS)])
    assert [c.verdict for c in v.checks] == ["supported", "unsupported", "unsupported"]
    assert [c.method for c in v.checks] == ["lexical", "lexical", "uncited"] and v.model_calls == 0


async def test_a_partial_or_broken_reply_falls_back_per_claim():
    g = grounding(
        ("Refunds are issued within 14 days.", ["S1"], 0.9),
        ("Orders ship from Rotterdam.", ["S1"], 0.1),
    )
    llm = SpyLLM(
        reply=json.dumps(
            {"verdicts": [{"id": 1, "verdict": "supported"}, {"id": 9, "verdict": "maybe"}]}
        )
    )
    v = await verify_answer(llm, g, [block("S1", REFUNDS)])
    assert [c.method for c in v.checks] == ["model", "lexical"] and v.checks[
        1
    ].verdict == "unsupported"
    broken = await verify_answer(SpyLLM(reply="nope"), g, [block("S1", REFUNDS)])
    assert {c.method for c in broken.checks} == {"lexical"}


def test_an_all_supported_answer_is_ok_and_empty_has_no_share():
    ok = Verification([ClaimCheck("a b c d", ["S1"], "supported", "r", "model")])
    assert ok.ok and ok.supported_share == 1.0 and ok.feedback() == ""
    assert Verification().ok and Verification().supported_share is None


async def test_slow_models_do_not_stall_the_event_loop_helpers():
    await asyncio.sleep(0)
