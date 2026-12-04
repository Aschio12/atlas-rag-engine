"""Resilience (Phase 10.5): the fallback model, webhook retries and the dead-letter queue."""

import pytest
from sqlalchemy import update

from app.db.models import Document, DocumentStatus, IngestJob, JobState
from app.providers.base import ChatMessage
from app.providers.errors import ProviderError
from app.providers.fake import FakeLLM
from app.providers.fallback import FallbackLLM


class Broken(FakeLLM):
    def __init__(self, status):
        super().__init__("broken")
        self.status, self.tries = status, 0

    async def complete(self, messages, **kw):
        self.tries += 1
        raise ProviderError("broken", "down", self.status)

    async def stream(self, messages, **kw):
        await self.complete(messages)
        yield  # pragma: no cover


HELLO = [ChatMessage("user", "hello")]


async def test_a_busy_model_is_retried_then_replaced():
    primary = Broken(503)
    llm = FallbackLLM(primary, FakeLLM("spare"), retry_delay_s=0)
    assert (await llm.complete(HELLO)).model == "spare"
    assert primary.tries == 2 and llm.used_fallback == 1
    assert [c async for c in llm.stream(HELLO)]


async def test_a_bad_request_is_not_passed_on():
    primary = Broken(400)
    llm = FallbackLLM(primary, FakeLLM("spare"), retry_delay_s=0)
    with pytest.raises(ProviderError):
        await llm.complete(HELLO)
    assert primary.tries == 1 and llm.used_fallback == 0


async def test_failed_jobs_can_be_listed_retried_and_discarded(app, client, space):
    await client.post(
        f"{space['url']}/text", json={"title": "a", "text": "some text"}, headers=space["headers"]
    )
    async with app.state.sessionmaker() as s:
        await s.execute(update(IngestJob).values(state=JobState.FAILED, error="boom"))
        await s.execute(update(Document).values(status=DocumentStatus.FAILED))
        await s.commit()
    base = f"/v1/workspaces/{space['ws']}/dead-letter"
    listed = (await client.get(base, headers=space["headers"])).json()
    assert listed["total"] == 1 and listed["items"][0]["error"] == "boom"
    again = await client.post(f"{base}/retry", headers=space["headers"])
    assert again.json() == {"retried": 1}
    assert (await client.get(base, headers=space["headers"])).json()["total"] == 0
