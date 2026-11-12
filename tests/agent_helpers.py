"""Helpers for the agent tests: a model that plays a script, one reply per kind of prompt."""

import json
import uuid

from answer_helpers import SpyLLM

KINDS = {
    "route": "You decide how a question should be answered",
    "plan": "You plan how to answer a question",
    "grade": "For each numbered passage decide",
    "verify": "You check whether the claims in an answer",
    "rewrite": "A search for the question below did not",
    "sql": "You write one SQLite SELECT query",
    "research_plan": "You plan a research report",
    "react": "Tools you may call",
    "critic": "Decide whether this evidence is enough",
    "chitchat": "You are Atlas, a friendly assistant",
    "keywords": "Extract search keywords from the question",
}


def kind_of(messages) -> str:
    text = messages[-1].content
    for kind, marker in KINDS.items():
        if marker in text:
            return kind
    return "answer" if "<sources>" in text else "other"


class Scripted(SpyLLM):
    """`replies` maps a kind of prompt to what the model says: a string, a dict or list (sent as
    JSON), a function of the prompt text, or a list of those to use one after another (the last
    repeats). Kinds without a reply behave like the fake model. `kinds` records the order of the
    calls, so a test can see what the agent asked for."""

    def __init__(self, **replies):
        super().__init__()
        self.replies = replies
        self.kinds: list[str] = []
        self.seen: dict[str, int] = {}

    def _text(self, messages):
        kind = kind_of(messages)
        self.kinds.append(kind)
        if kind not in self.replies:
            return super()._text(messages)
        reply = self.replies[kind]
        if isinstance(reply, tuple):  # a sequence of replies
            n = self.seen.get(kind, 0)
            self.seen[kind] = n + 1
            reply = reply[min(n, len(reply) - 1)]
        if callable(reply):
            reply = reply(messages[-1].content)
        return reply if isinstance(reply, str) else json.dumps(reply)

    def count(self, kind: str) -> int:
        return self.kinds.count(kind)


def route(name: str, confidence: float = 0.95, subs=()):
    return {
        "route": name,
        "confidence": confidence,
        "reason": "scripted",
        "sub_questions": list(subs),
    }


def plan(*questions: str):
    return {"steps": [{"question": q, "tool": "search_collection"} for q in questions]}


def all_irrelevant(_prompt):
    return {"grades": [{"id": i, "relevant": False, "score": 0.0} for i in range(1, 9)]}


def all_relevant(_prompt):
    return {"grades": [{"id": i, "relevant": True, "score": 0.9} for i in range(1, 9)]}


def verdicts(kind: str):
    return {"verdicts": [{"id": i, "verdict": kind, "reason": "scripted"} for i in range(1, 9)]}


def runs_url(space, suffix=""):
    return f"/v1/workspaces/{space['ws']}/runs{suffix}"


async def get_runs(client, space, **params):
    r = await client.get(runs_url(space), params=params, headers=space["headers"])
    assert r.status_code == 200, r.text
    return r.json()


async def get_run(client, space, run_id):
    r = await client.get(runs_url(space, f"/{run_id}"), headers=space["headers"])
    assert r.status_code == 200, r.text
    return r.json()


async def finish(app, run_id):
    await app.state.run_manager.wait(uuid.UUID(run_id))
