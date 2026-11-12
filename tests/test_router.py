import json

import pytest
from answer_helpers import SpyLLM

from app.agents.router import (
    OUT_OF_SCOPE_MIN_CONFIDENCE,
    REPLIES,
    Route,
    Strategy,
    heuristic_route,
    quick_route,
    route_question,
    split_sub_questions,
    template_reply,
)
from app.providers.errors import ProviderError


def reply(route, confidence=0.9, reason="r", subs=()):
    return json.dumps(
        {"route": route, "confidence": confidence, "reason": reason, "sub_questions": list(subs)}
    )


# ---- rules ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("hi", "greeting"),
        ("Hello!", "greeting"),
        ("hey there", "greeting"),
        ("Good morning", "greeting"),
        ("HELLO ATLAS.", "greeting"),
        ("thanks", "thanks"),
        ("Thank you so much!", "thanks"),
        ("thx", "thanks"),
        ("bye", "bye"),
        ("goodbye!", "bye"),
        ("see you later", "bye"),
        ("how are you?", "how_are_you"),
        ("what's up", "how_are_you"),
        ("who are you?", "who_are_you"),
        ("what can you do", "who_are_you"),
    ],
)
def test_small_talk_gets_a_canned_reply_and_no_retrieval(text, key):
    assert template_reply(text) == REPLIES[key]
    decision = quick_route(text)
    assert decision.route is Route.CHITCHAT and decision.strategy is Strategy.DIRECT
    assert decision.source == "rules" and decision.confidence > 0.9


@pytest.mark.parametrize(
    "text",
    [
        "hello, what is the refund policy?",
        "thanks for nothing, where is my refund",
        "hi refunds",
        "what are you doing with my data",
        "how are refunds handled",
        "Who are the board members?",
        "What can you tell me about shipping?",
    ],
)
def test_real_questions_that_start_like_small_talk_are_not_chitchat(text):
    assert template_reply(text) is None and quick_route(text) is None


# ---- cues -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("What is the refund window?", Route.LOOKUP),
        ("Summarise the security page", Route.LOOKUP),
        ("Compare the Free and Pro plans", Route.COMPARISON),
        ("What is the difference between spot and regular instances?", Route.COMPARISON),
        ("Pro vs Enterprise support response times", Route.COMPARISON),
        ("How many instance types are there?", Route.AGGREGATION),
        ("What is the average revenue per region?", Route.AGGREGATION),
        ("List all regions", Route.AGGREGATION),
        ("What is the total of the Q3 sales?", Route.AGGREGATION),
        ("How long do refunds take? And who approves them?", Route.MULTI_HOP),
        ("Find the author of the report and then list their other papers", Route.MULTI_HOP),
    ],
)
def test_keyword_cues_pick_a_sensible_route(question, route):
    decision = heuristic_route(question)
    assert decision.route is route and decision.source == "cues"


def test_the_strategy_follows_the_route():
    expected = {
        Route.CHITCHAT: Strategy.DIRECT,
        Route.LOOKUP: Strategy.SIMPLE,
        Route.MULTI_HOP: Strategy.AGENT,
        Route.COMPARISON: Strategy.AGENT,
        Route.AGGREGATION: Strategy.AGENT,
        Route.OUT_OF_SCOPE: Strategy.REFUSE,
    }
    for route, strategy in expected.items():
        assert heuristic_route("x").__class__(route, 1.0, "", "cues").strategy is strategy


def test_compound_questions_are_split_into_searchable_parts():
    assert split_sub_questions("How long do refunds take? And who approves them?") == [
        "How long do refunds take?",
        "And who approves them?",
    ]
    assert split_sub_questions("Compare the Free plan and the Pro plan") == [
        "the Free plan",
        "the Pro plan",
    ]
    assert (
        split_sub_questions("What is the difference between spot and regular instances?")[0]
        == "spot"
    )
    assert split_sub_questions("A single plain question?") == []
    assert len(split_sub_questions("a? b? c? d? e? f?")) == 4


# ---- the model --------------------------------------------------------------------------------


async def test_the_model_classifies_and_its_reply_is_validated():
    llm = SpyLLM(
        reply=reply(
            "multi_hop", 0.85, "needs two lookups", ["who owns billing?", "who manages them?"]
        )
    )
    out = await route_question(
        llm,
        "Who manages the team that owns billing?",
        history=[("user", "hello"), ("assistant", "hi")],
        collections=[("Handbook", "policies"), ("Menu", "")],
    )
    assert out.route is Route.MULTI_HOP and out.strategy is Strategy.AGENT and out.source == "model"
    assert out.reason == "needs two lookups" and out.sub_questions == [
        "who owns billing?",
        "who manages them?",
    ]
    prompt = llm.calls[0][0].content
    assert "- Handbook: policies" in prompt and "- Menu: no description" in prompt
    assert (
        "user: hello" in prompt
        and "<question>Who manages the team that owns billing?</question>" in prompt
    )


async def test_small_talk_never_reaches_the_model():
    llm = SpyLLM(reply=reply("lookup"))
    out = await route_question(llm, "hi")
    assert out.route is Route.CHITCHAT and llm.calls == []


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[1]",
        '{"route": "poetry"}',
        '{"route": 5}',
        "{broken",
        '{"confidence": 0.9}',
        "",
    ],
)
async def test_an_unusable_reply_falls_back_to_the_cues(bad):
    out = await route_question(SpyLLM(reply=bad), "Compare the Free and Pro plans")
    assert out.route is Route.COMPARISON and out.source == "cues"


async def test_a_model_outage_falls_back_to_the_cues():
    class Down(SpyLLM):
        async def complete(self, messages, **kw):
            raise ProviderError("llm", "HTTP 503")

    out = await route_question(Down(), "How many regions are there?")
    assert out.route is Route.AGGREGATION and out.source == "cues"


async def test_without_a_model_the_cues_decide():
    assert (await route_question(None, "What is the refund window?")).route is Route.LOOKUP


async def test_an_unsure_model_defers_to_the_cues():
    out = await route_question(SpyLLM(reply=reply("multi_hop", 0.3)), "What is the refund window?")
    assert out.route is Route.LOOKUP and out.source == "cues"


async def test_out_of_scope_needs_high_confidence_or_it_becomes_a_lookup():
    sure = await route_question(
        SpyLLM(reply=reply("out_of_scope", 0.95)), "What is the capital of France?"
    )
    assert sure.route is Route.OUT_OF_SCOPE and sure.strategy is Strategy.REFUSE
    unsure = await route_question(
        SpyLLM(reply=reply("out_of_scope", 0.6)), "What is the capital of France?"
    )
    assert unsure.route is Route.LOOKUP and unsure.strategy is Strategy.SIMPLE
    assert OUT_OF_SCOPE_MIN_CONFIDENCE > 0.6


async def test_sub_questions_come_from_the_cues_when_the_model_gives_none():
    out = await route_question(
        SpyLLM(reply=reply("comparison", 0.9)), "Compare the Free plan and the Pro plan"
    )
    assert out.route is Route.COMPARISON and out.sub_questions == ["the Free plan", "the Pro plan"]


async def test_model_output_is_cleaned():
    messy = reply(
        "lookup",
        7,
        "x" * 500,
        ["ok question here", "x", 3, "another real question", "a b", "c d", "e f"],
    )
    out = await route_question(SpyLLM(reply=messy), "What is the refund window?")
    assert (
        out.confidence == 1.0
        and len(out.reason) == 200
        and out.sub_questions
        == [
            "ok question here",
            "another real question",
            "a b",
            "c d",
        ]
    )
    bad_conf = await route_question(
        SpyLLM(reply='{"route": "lookup", "confidence": "high"}'), "What is the refund window?"
    )
    assert (
        bad_conf.route is Route.LOOKUP and bad_conf.confidence == 0.7 and bad_conf.source == "model"
    )
