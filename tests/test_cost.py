"""Cost and latency accounting: prices come from configuration, unknown means unknown."""

import pytest
from answer_helpers import add_doc, ask

from app.core.pricing import cost_of, find_price

PRICES = {
    "gpt-x": {"input_per_1m": 2.0, "output_per_1m": 8.0},
    "openai:gpt-x": {"input_per_1m": 3.0, "output_per_1m": 9.0},
    "ollama:*": {"input_per_1m": 0.0, "output_per_1m": 0.0},
    "cached": {"input_per_1m": 10.0, "output_per_1m": 20.0, "cached_input_per_1m": 1.0},
    "half": {"input_per_1m": 1.0},
}


def test_the_most_specific_price_wins():
    assert find_price(PRICES, "openai", "gpt-x")["input_per_1m"] == 3.0  # provider:model
    assert find_price(PRICES, "azure", "gpt-x")["input_per_1m"] == 2.0  # model alone
    assert find_price(PRICES, "ollama", "anything")["input_per_1m"] == 0.0  # provider:*
    assert find_price(PRICES, "openai", "other") is None


def test_cost_is_tokens_times_the_price_per_million():
    c = cost_of(PRICES, "azure", "gpt-x", 1_500_000, 500_000)
    assert c == {
        "currency": "USD", "known": True, "input": 3.0, "output": 4.0, "total": 7.0,
        "model": "gpt-x",
    }  # fmt: skip
    small = cost_of(PRICES, "azure", "gpt-x", 1000, 200)
    assert small["total"] == pytest.approx(0.002 + 0.0016)


def test_cached_prompt_tokens_use_the_cached_price_when_there_is_one():
    c = cost_of(PRICES, "p", "cached", 1_000_000, 0, cached_tokens=600_000)
    assert c["input"] == pytest.approx(0.4 * 10 + 0.6 * 1)
    plain = cost_of(PRICES, "azure", "gpt-x", 1_000_000, 0, cached_tokens=600_000)
    assert plain["input"] == 2.0  # no cached price: everything is full price
    assert cost_of(PRICES, "p", "cached", 100, 0, cached_tokens=999)["input"] == pytest.approx(
        100 * 1 / 1e6
    )


def test_a_model_without_a_complete_price_has_an_unknown_cost_not_a_zero_one():
    for model in ("unpriced", "half"):
        c = cost_of(PRICES, "p", model, 1000, 1000)
        assert c["known"] is False and c["total"] is None and c["input"] is None
    assert cost_of({}, "fake", "fake-llm", 1, 1)["known"] is False
    assert (
        cost_of(PRICES, "ollama", "llama3", 5000, 500)["total"] == 0.0
    )  # priced at zero on purpose


async def test_every_answer_reports_tokens_stage_times_and_an_unknown_cost_by_default(
    client, app, space
):
    await add_doc(client, app, space)
    usage = (await ask(client, space, "When are refunds issued?"))["usage"]
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0
    assert usage["cost"]["known"] is False and usage["cost"]["total"] is None
    lat = usage["latency_ms"]
    assert (
        lat["total"] >= lat["retrieval"] > 0
        and lat["generation"] >= 0
        and lat["first_token"] is not None
    )
    stages = usage["stages_ms"]
    assert {"embed_query", "fusion", "context"} <= set(stages) and all(
        v >= 0 for v in stages.values()
    )
    assert (
        sum(stages.values()) <= lat["retrieval"] * 1.5 + 5
    )  # the stages account for the retrieval time


async def test_a_configured_price_turns_the_tokens_into_money(client, app, space):
    await add_doc(client, app, space)
    app.state.settings.model_prices = {"fake:*": {"input_per_1m": 1000.0, "output_per_1m": 2000.0}}
    usage = (await ask(client, space, "When are refunds issued?"))["usage"]
    c = usage["cost"]
    assert c["known"] and c["currency"] == "USD" and c["model"] == "fake-llm"
    expected = (usage["prompt_tokens"] * 1000 + usage["completion_tokens"] * 2000) / 1e6
    assert c["total"] == pytest.approx(expected) and c["input"] > 0 and c["output"] > 0


async def test_an_agent_answer_is_costed_over_everything_the_run_asked_of_the_model(
    client, app, space
):
    await add_doc(client, app, space)
    app.state.settings.model_prices = {"fake:*": {"input_per_1m": 1000.0, "output_per_1m": 1000.0}}
    out = await ask(client, space, "Compare refunds and shipping", strategy="agent")
    u = out["usage"]
    total_tokens = u["agent_prompt_tokens"] + u["agent_completion_tokens"]
    assert u["cost"]["total"] == pytest.approx(total_tokens * 1000 / 1e6)
    assert (
        u["agent_prompt_tokens"] >= u["prompt_tokens"]
    )  # the run's total includes the final answer
    assert {"embed_query", "fusion"} <= set(u["stages_ms"])  # summed over the agent's searches


async def test_a_refusal_reports_usage_too(client, app, space):
    await add_doc(client, app, space)
    await client.put(
        f"/v1/workspaces/{space['ws']}/policy",
        json={"blocked_terms": ["zebra"]},
        headers=space["headers"],
    )
    out = await ask(client, space, "tell me about the zebra")
    assert out["refused"] and out["usage"]["cost"]["known"] is False
    assert out["usage"]["prompt_tokens"] == 0 and out["usage"]["stages_ms"] == {}


async def test_the_usage_is_saved_with_a_conversation_message(client, app, space):
    await add_doc(client, app, space)
    base = f"/v1/workspaces/{space['ws']}/conversations"
    cid = (await client.post(base, json={}, headers=space["headers"])).json()["id"]
    r = await client.post(
        f"{base}/{cid}/messages",
        json={"content": "When are refunds issued?"},
        headers=space["headers"],
    )
    saved = (await client.get(f"{base}/{cid}", headers=space["headers"])).json()["messages"][1]
    assert saved["usage"]["cost"]["known"] is False and "stages_ms" in saved["usage"]
    assert saved["usage"]["prompt_tokens"] == r.json()["answer"]["usage"]["prompt_tokens"]


def test_prices_can_come_from_the_environment(monkeypatch):
    from app.core.config import Settings

    monkeypatch.setenv("MODEL_PRICES", '{"m": {"input_per_1m": 1.5, "output_per_1m": 6}}')
    assert Settings(_env_file=None).model_prices == {
        "m": {"input_per_1m": 1.5, "output_per_1m": 6.0}
    }
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:6006")
    s = Settings(_env_file=None)
    assert (
        s.otel_exporter_otlp_endpoint == "http://collector:6006"
        and s.otel_service_name == "atlas-engine"
    )
