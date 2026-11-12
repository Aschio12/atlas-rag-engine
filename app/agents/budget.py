"""Limits on an agent run (Phase 5.2): it must always finish, and finish cheaply.

Agents loop, and loops need ceilings. A run has limits on iterations (retrieve-grade-rewrite
cycles), model calls, tool calls, tokens and wall-clock time. Hitting a limit never fails the run:
the agent stops exploring and answers with what it has, and the answer says it was cut short.

Model calls are counted by wrapping the LLM (`BudgetedLLM`), so everything that calls the model on
the run's behalf (grading, query rewriting, verification, even the retrieval pipeline's own query
transforms) is counted without each caller cooperating. A wrapper that is out of budget raises
`BudgetExceeded`, a `ProviderError`, which every caller already handles by degrading (grading and
verification fall back to lexical checks, the router to keyword cues). The final answer is made
with an unrestricted wrapper that only counts, so a run can always say something.
"""

from __future__ import annotations

import copy
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.providers.base import LLM, ChatMessage, LLMResponse, StreamChunk
from app.providers.errors import ProviderError
from app.providers.registry import Providers


class BudgetExceeded(ProviderError):
    def __init__(self, what: str):
        super().__init__("budget", f"the run's {what} limit was reached")
        self.what = what


@dataclass
class Budget:
    max_llm_calls: int = 14
    max_tool_calls: int = 10
    max_tokens: int = 40_000
    max_iterations: int = 6
    timeout_s: float = 90.0
    llm_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    iterations: int = 0
    started: float = field(default_factory=time.monotonic)
    exhausted: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def check(
        self, *, llm: bool = False, tool: bool = False, iteration: bool = False
    ) -> str | None:
        """The name of the first limit that forbids the next unit of work, or None."""
        if self.elapsed >= self.timeout_s:
            return "time"
        if self.tokens >= self.max_tokens:
            return "token"
        if llm and self.llm_calls >= self.max_llm_calls:
            return "model call"
        if tool and self.tool_calls >= self.max_tool_calls:
            return "tool call"
        if iteration and self.iterations >= self.max_iterations:
            return "iteration"
        return None

    def note(self, what: str) -> None:
        if what not in self.exhausted:
            self.exhausted.append(what)

    def snapshot(self) -> dict:
        return {
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "iterations": self.iterations,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_s": round(self.elapsed, 2),
            "exhausted": list(self.exhausted),
        }


class BudgetedLLM(LLM):
    """Counts the calls and tokens of the LLM it wraps and refuses once the budget is spent."""

    def __init__(self, inner: LLM, budget: Budget, *, enforce: bool = True):
        self._inner, self._budget, self._enforce = inner, budget, enforce
        self.name, self.model = inner.name, inner.model

    def _gate(self) -> None:
        if self._enforce and (what := self._budget.check(llm=True)):
            self._budget.note(what)
            raise BudgetExceeded(what)
        self._budget.llm_calls += 1

    async def complete(
        self, messages: list[ChatMessage], *, temperature: float = 0.2, max_tokens: int = 1024
    ) -> LLMResponse:
        self._gate()
        response = await self._inner.complete(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        self._budget.prompt_tokens += response.usage.prompt_tokens
        self._budget.completion_tokens += response.usage.completion_tokens
        return response

    async def stream(
        self, messages: list[ChatMessage], *, temperature: float = 0.2, max_tokens: int = 1024
    ) -> AsyncIterator[StreamChunk]:
        self._gate()
        async for chunk in self._inner.stream(
            messages, temperature=temperature, max_tokens=max_tokens
        ):
            if chunk.usage is not None:
                self._budget.prompt_tokens += chunk.usage.prompt_tokens
                self._budget.completion_tokens += chunk.usage.completion_tokens
            yield chunk


def budgeted_providers(providers: Providers, budget: Budget) -> tuple[Providers, Providers]:
    """Two views of the providers for one run: `work`, whose model refuses once the budget is
    spent (grading, rewriting, verifying, the retrieval pipeline's own calls), and `final`, which
    only counts (the answer itself, so a run that ran out of budget can still say something)."""
    for shared in (
        providers.embedder,
        providers.vector_store,
        providers.reranker,
        providers.rerank_cache,
    ):
        _ = shared  # build the shared pieces once so both copies use the same ones
    real = providers.llm
    work, final = copy.copy(providers), copy.copy(providers)
    work._llm = BudgetedLLM(real, budget)
    final._llm = BudgetedLLM(real, budget, enforce=False)
    return work, final
