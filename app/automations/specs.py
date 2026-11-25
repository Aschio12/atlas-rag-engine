"""The shapes of an automation's trigger and action, as stored and as sent to the API."""

from __future__ import annotations

import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScheduleTrigger(_Spec):
    type: Literal["schedule"]
    cron: str = Field(min_length=9, max_length=120, examples=["0 8 * * 1-5"])
    timezone: str = Field("UTC", max_length=64)


class NewDocumentTrigger(_Spec):
    type: Literal["new_document"]
    collection_id: uuid.UUID | None = Field(None, description="Default: any collection")


class WebhookTrigger(_Spec):
    type: Literal["webhook"]


Trigger = Annotated[
    ScheduleTrigger | NewDocumentTrigger | WebhookTrigger, Field(discriminator="type")
]


class RunAgentAction(_Spec):
    type: Literal["run_agent"]
    agent_id: uuid.UUID
    prompt: Prompt


class PostSummaryAction(_Spec):
    type: Literal["post_summary"]
    agent_id: uuid.UUID
    prompt: Prompt
    channel: Literal["slack", "webhook", "email"]
    url: str | None = Field(None, max_length=2000, description="Slack or webhook address")
    to: str | None = Field(None, max_length=320, description="Email: a member of the workspace")


class RefreshSourceAction(_Spec):
    type: Literal["refresh_source"]
    source_id: uuid.UUID


Action = Annotated[
    RunAgentAction | PostSummaryAction | RefreshSourceAction, Field(discriminator="type")
]
TRIGGER = TypeAdapter(Trigger)
ACTION = TypeAdapter(Action)
