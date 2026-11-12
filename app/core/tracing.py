"""Tracing with OpenTelemetry (Phase 6.7): a span for the request, the answer, every retrieval
stage, the generation and each agent step, so a slow or wrong answer can be followed in a trace UI.

Off by default and free when off: with no exporter configured every function here does nothing and
`opentelemetry` is not even imported. To turn it on:

    pip install -e ".[otel]"
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006     # any OTLP/HTTP collector
    OTEL_EXPORTER_OTLP_HEADERS="authorization=Basic ..."  # if it needs them (e.g. Langfuse)

Phoenix and Langfuse both accept OTLP, so either is a dashboard for these traces (`docker compose
--profile observability up` starts Phoenix). Setup problems never stop the server: the reason is
logged and tracing stays off.

What goes into a span is deliberately small: durations, counts, model names, the confidence level,
whether the answer abstained. **Questions, answers and passage text are never attached**: a trace
backend is another place data would live, and it would not follow the workspace's PII rules.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger("atlas.tracing")

_tracer: Any = None  # an opentelemetry Tracer, or None when tracing is off
_provider: Any = None


def enabled() -> bool:
    return _tracer is not None


def setup(endpoint: str, service_name: str = "atlas-engine", headers: str = "") -> bool:
    """Start exporting to an OTLP/HTTP endpoint. Returns whether tracing is now on."""
    global _tracer, _provider
    if not endpoint:
        return False
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("OTLP endpoint set but OpenTelemetry is not installed: pip install .[otel]")
        return False
    try:
        base = endpoint.rstrip("/")
        url = base if base.endswith("/v1/traces") else base + "/v1/traces"
        parsed = dict(
            pair.split("=", 1) for pair in headers.split(",") if "=" in pair and pair.strip()
        )
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        exporter = OTLPSpanExporter(endpoint=url, headers=parsed or None, timeout=5)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    except Exception:
        log.exception("could not start tracing")
        return False
    use_provider(provider)
    log.info("tracing to %s", url)
    return True


def use_provider(provider: Any) -> None:
    """Send spans through this TracerProvider (setup does this; tests pass an in-memory one)."""
    global _tracer, _provider
    _provider = provider
    _tracer = provider.get_tracer("atlas")


def reset() -> None:
    """Switch tracing off, flushing what is queued."""
    global _tracer, _provider
    if _provider is not None and hasattr(_provider, "shutdown"):
        try:
            _provider.shutdown()
        except Exception:
            log.debug("tracing shutdown failed", exc_info=True)
    _tracer = _provider = None


def _clean(attrs: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v for k, v in attrs.items() if isinstance(v, str | bool | int | float) and v is not None
    }


class Span:
    """A span that can be annotated and given children that already finished. A no-op when
    tracing is off, so callers never check."""

    def __init__(self, raw: Any = None):
        self._raw = raw
        self._ended = False

    def set(self, **attrs: Any) -> None:
        if self._raw is not None and not self._ended:
            for key, value in _clean(attrs).items():
                self._raw.set_attribute(key, value)

    def child(self, name: str, took_ms: float, *, end_ns: int | None = None, **attrs: Any) -> None:
        """Record a step that took `took_ms` and ended at `end_ns` (default: now)."""
        if self._raw is None or _tracer is None:
            return
        from opentelemetry import trace

        end = end_ns or time.time_ns()
        start = end - int(max(took_ms, 0.0) * 1_000_000)
        child = _tracer.start_span(
            name, context=trace.set_span_in_context(self._raw), start_time=start
        )
        for key, value in _clean(attrs).items():
            child.set_attribute(key, value)
        child.end(end_time=end)

    def fail(self, exc: BaseException) -> None:
        if self._raw is not None and not self._ended:
            from opentelemetry.trace import Status, StatusCode

            self._raw.set_status(Status(StatusCode.ERROR, type(exc).__name__))

    def end(self) -> None:
        if self._raw is not None and not self._ended:
            self._ended = True
            self._raw.end()

    @property
    def trace_id(self) -> str | None:
        if self._raw is None:
            return None
        return format(self._raw.get_span_context().trace_id, "032x")


def start_span(name: str, **attrs: Any) -> Span:
    """Start a span under whatever span is current. The caller ends it (`Span.end`), which makes it
    safe to hold across the `yield`s of an async generator."""
    if _tracer is None:
        return Span()
    raw = _tracer.start_span(name)
    span = Span(raw)
    span.set(**attrs)
    return span


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[Span]:
    """A span around a block of ordinary (non-generator) code; it is the current span inside."""
    if _tracer is None:
        yield Span()
        return
    with _tracer.start_as_current_span(name) as raw:
        handle = Span(raw)
        handle.set(**attrs)
        try:
            yield handle
        except BaseException as exc:
            handle.fail(exc)
            raise


def current_trace_id() -> str | None:
    if _tracer is None:
        return None
    from opentelemetry import trace

    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None
