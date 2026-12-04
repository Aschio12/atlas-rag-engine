"""When the language model is down (Phase 10.5): retry once, then use a second model.

Only failures that another attempt could fix are passed on to the fallback. A request the
provider rejected as malformed would fail there too, and an answer that has already started
streaming is never restarted with a different model halfway through.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from app.providers.base import LLM, ChatMessage, LLMResponse, StreamChunk
from app.providers.errors import ProviderError

log = logging.getLogger("atlas.providers")

OUR_FAULT = {400, 413, 422}


def transient(error: ProviderError) -> bool:
    return error.status is None or error.status == 429 or error.status >= 500


class _Clients:
    """Lets the provider registry close both models' HTTP clients."""

    def __init__(self, *llms: LLM):
        self._llms = llms

    async def aclose(self) -> None:
        for llm in self._llms:
            client = getattr(llm, "_client", None)
            if client is not None:
                await client.aclose()


class FallbackLLM(LLM):
    def __init__(self, primary: LLM, fallback: LLM, *, retry_delay_s: float = 0.5):
        self.name, self.model = primary.name, primary.model
        self._primary, self._fallback = primary, fallback
        self._delay = retry_delay_s
        self._client = _Clients(primary, fallback)
        self.used_fallback = 0

    def _switch(self, error: ProviderError) -> None:
        self.used_fallback += 1
        log.warning("using the fallback model %s: %s", self._fallback.model, error)

    async def complete(
        self, messages: list[ChatMessage], *, temperature: float = 0.2, max_tokens: int = 1024
    ) -> LLMResponse:
        options = {"temperature": temperature, "max_tokens": max_tokens}
        try:
            try:
                return await self._primary.complete(messages, **options)
            except ProviderError as exc:
                if not transient(exc):
                    raise
                await asyncio.sleep(self._delay)
                return await self._primary.complete(messages, **options)
        except ProviderError as exc:
            if exc.status in OUR_FAULT:
                raise
            self._switch(exc)
            return await self._fallback.complete(messages, **options)

    async def stream(
        self, messages: list[ChatMessage], *, temperature: float = 0.2, max_tokens: int = 1024
    ) -> AsyncIterator[StreamChunk]:
        options = {"temperature": temperature, "max_tokens": max_tokens}
        started = False
        try:
            async for chunk in self._primary.stream(messages, **options):
                started = True
                yield chunk
            return
        except ProviderError as exc:
            if started or exc.status in OUR_FAULT:
                raise
            self._switch(exc)
        async for chunk in self._fallback.stream(messages, **options):
            yield chunk
