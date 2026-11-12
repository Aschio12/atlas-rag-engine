"""Tracing: off means free, on means a span per request, answer, stage and agent step, and no
question or answer text is ever attached."""

import sys

import pytest
from answer_helpers import add_doc, ask
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from app.core import tracing

QUESTION = "When are refunds issued?"


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.use_provider(provider)
    yield exporter
    tracing.reset()


def by_name(exporter):
    out = {}
    for s in exporter.get_finished_spans():
        out.setdefault(s.name, []).append(s)
    return out


def test_with_no_exporter_every_call_is_a_harmless_no_op():
    assert not tracing.enabled() and tracing.current_trace_id() is None
    with tracing.span("x", a=1) as s:
        s.set(b=2)
        s.child("c", 5.0)
        assert s.trace_id is None
    handle = tracing.start_span("y")
    handle.set(a=1)
    handle.child("z", 1.0)
    handle.fail(ValueError("x"))
    handle.end()
    handle.end()  # ending twice is fine


def test_setup_needs_an_endpoint_and_the_exporter_package(monkeypatch, caplog):
    assert tracing.setup("") is False and not tracing.enabled()
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", None)
    assert tracing.setup("http://localhost:6006") is False  # not installed: says so, stays off
    assert "pip install .[otel]" in caplog.text and not tracing.enabled()


def test_spans_nest_carry_attributes_and_keep_only_simple_values(spans):
    with tracing.span("outer", n=1) as outer:
        outer.set(ok=True, text="hi", nothing=None, bad=object())
        outer.child("inner", 25.0, kind="stage")
    got = by_name(spans)
    out, inner = got["outer"][0], got["inner"][0]
    assert dict(out.attributes) == {"n": 1, "ok": True, "text": "hi"}  # None and objects dropped
    assert inner.parent.span_id == out.context.span_id and inner.attributes["kind"] == "stage"
    assert 24 <= (inner.end_time - inner.start_time) / 1e6 <= 26  # a child lasts what it was told
    assert tracing.enabled()


def test_a_failing_block_marks_its_span_as_an_error(spans):
    with pytest.raises(ValueError), tracing.span("boom"):
        raise ValueError("nope")
    assert by_name(spans)["boom"][0].status.status_code == StatusCode.ERROR


def test_a_started_span_is_ended_by_its_owner_and_not_changed_afterwards(spans):
    handle = tracing.start_span("held", a=1)
    assert handle.trace_id and len(handle.trace_id) == 32 and spans.get_finished_spans() == ()
    handle.end()
    handle.set(late=True)  # ignored: the span is over
    assert "late" not in by_name(spans)["held"][0].attributes


async def test_an_answer_leaves_a_request_span_an_answer_span_and_a_span_per_stage(
    client, app, space, spans
):
    await add_doc(client, app, space)
    spans.clear()
    out = await ask(client, space, QUESTION)
    got = by_name(spans)
    (answer,) = got["atlas.answer"]
    a = dict(answer.attributes)
    assert (
        a["strategy"] == "simple"
        and a["abstained"] is False
        and a["confidence"] in {"high", "medium", "low"}
    )
    assert (
        a["sources"] >= 1
        and a["citations"] >= 1
        and a["prompt_tokens"] > 0
        and a["question_chars"] == len(QUESTION)
    )
    stages = [n for n in got if n.startswith("atlas.retrieve.")]
    assert {"atlas.retrieve.embed_query", "atlas.retrieve.context"} <= set(stages)
    (gen,) = got["atlas.generate"]
    assert gen.attributes["provider"] == "fake" and gen.attributes["prompt_tokens"] > 0
    for name in [*stages, "atlas.generate"]:
        assert got[name][0].parent.span_id == answer.context.span_id, name
    (http,) = [s for s in got["http.request"] if s.attributes["http.route"].endswith("/answer")]
    assert http.attributes["http.status_code"] == 200 and http.attributes["http.method"] == "POST"
    assert answer.parent is not None and answer.parent.span_id == http.context.span_id
    assert out["answer"]


async def test_no_question_or_answer_text_is_ever_attached_to_a_span(client, app, space, spans):
    await add_doc(client, app, space)
    out = await ask(client, space, QUESTION, strategy="agent")
    for span in spans.get_finished_spans():
        for key, value in span.attributes.items():
            assert QUESTION.lower() not in str(value).lower(), (span.name, key)
            assert "14 days" not in str(value), (span.name, key)
        assert QUESTION not in span.name
    assert out["answer"]


async def test_an_agent_run_has_a_span_per_step(client, app, space, spans):
    await add_doc(client, app, space)
    out = await ask(client, space, "Compare refunds and shipping", strategy="agent")
    got = by_name(spans)
    (answer,) = got["atlas.answer"]
    assert answer.attributes["strategy"] == "agent" and answer.attributes["route"] == "multi_hop"
    steps = [n for n in got if n.startswith("atlas.agent.")]
    assert {
        "atlas.agent.route",
        "atlas.agent.plan",
        "atlas.agent.search",
        "atlas.agent.answer",
    } <= set(steps)
    assert all(got[n][0].parent.span_id == answer.context.span_id for n in steps)
    assert got["atlas.generate"][0].parent.span_id == answer.context.span_id
    assert out["agent"]["strategy"] == "agent"


async def test_a_routed_simple_answer_has_one_answer_span_not_two(client, app, space, spans):
    await add_doc(client, app, space)
    await ask(client, space, QUESTION, strategy="auto")
    assert len(by_name(spans)["atlas.answer"]) == 1


async def test_a_refused_answer_still_closes_its_span(client, app, space, spans):
    await add_doc(client, app, space)
    await client.put(
        f"/v1/workspaces/{space['ws']}/policy",
        json={"blocked_terms": ["zebra"]},
        headers=space["headers"],
    )
    out = await ask(client, space, "tell me about the zebra")
    (answer,) = by_name(spans)["atlas.answer"]
    assert out["refused"] and answer.attributes["refused"] is True


async def test_ingesting_a_document_traces_every_stage(client, app, space, spans):
    await add_doc(client, app, space)
    names = {n for n in by_name(spans) if n.startswith("atlas.ingest.")}
    assert names == {
        "atlas.ingest.parsing",
        "atlas.ingest.chunking",
        "atlas.ingest.enriching",
        "atlas.ingest.embedding",
        "atlas.ingest.indexing",
    }
    sample = next(s for s in spans.get_finished_spans() if s.name.startswith("atlas.ingest."))
    assert "document_id" in sample.attributes


async def test_nothing_is_recorded_when_tracing_is_off(client, app, space):
    await add_doc(client, app, space)
    out = await ask(client, space, QUESTION)
    assert out["citations"] and not tracing.enabled()
