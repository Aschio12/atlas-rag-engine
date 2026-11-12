"""Recording what an agent does (Phase 5.10), for live events and for the UI timeline.

Every step gets a short human summary ("Searched for 'refund window': 5 passages, 3 relevant"),
the tool it used, how large the result was, how long it took and what it cost in tokens. Summaries
are written by the agent's own code from facts it knows; raw model reasoning is never stored, which
keeps the trace honest, small and free of anything a model was merely asked to think about.

Steps are numbered, emitted as `step` events as they happen and kept for persistence. Callers who
need them durable as they happen (a long research run) pass `on_step`, which stores each one.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from app.generate.events import Event

MAX_INPUT_CHARS = 300


@dataclass
class Step:
    seq: int
    kind: str
    summary: str
    tool: str | None = None
    input: dict[str, Any] = field(default_factory=dict)
    result_size: int = 0
    latency_ms: float = 0.0
    tokens: dict[str, int] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def short(value: Any) -> Any:
    """Inputs are stored as a glance, not as full documents."""
    if isinstance(value, str):
        return value if len(value) <= MAX_INPUT_CHARS else value[: MAX_INPUT_CHARS - 1] + "…"
    if isinstance(value, dict):
        return {k: short(v) for k, v in list(value.items())[:12]}
    if isinstance(value, list):
        return [short(v) for v in value[:8]]
    return value


class Recorder:
    def __init__(
        self,
        emit: Callable[[Event], None] | None = None,
        on_step: Callable[[Step], Awaitable[None]] | None = None,
        offset: int = 0,
    ):
        self.steps: list[Step] = []
        self._offset = offset  # steps already recorded elsewhere in the same run
        self._emit = emit
        self._on_step = on_step

    def timer(self) -> float:
        return time.perf_counter()

    async def record(
        self,
        kind: str,
        summary: str,
        *,
        started: float | None = None,
        tool: str | None = None,
        input: dict[str, Any] | None = None,
        result_size: int = 0,
        tokens: dict[str, int] | None = None,
        data: dict[str, Any] | None = None,
    ) -> Step:
        step = Step(
            seq=self._offset + len(self.steps) + 1,
            kind=kind,
            summary=summary,
            tool=tool,
            input=short(input or {}),
            result_size=result_size,
            latency_ms=round((time.perf_counter() - started) * 1000, 1) if started else 0.0,
            tokens=tokens or {},
            data=data or {},
        )
        self.steps.append(step)
        if self._emit is not None:
            self._emit(Event("step", step.as_dict()))
        if self._on_step is not None:
            await self._on_step(step)
        return step
