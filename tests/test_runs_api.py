"""Run records: listing, reading the timeline, ownership, the live event stream, cancelling."""

import uuid

import pytest
from agent_helpers import Scripted, finish, get_run, get_runs, runs_url
from answer_helpers import add_doc, add_member, ask, sse_events, use_llm

from app.db.models import Role

Q = "Compare refunds and shipping"


@pytest.fixture
async def docs(client, app, space):
    await add_doc(client, app, space)
    return space


async def test_runs_are_listed_newest_first_with_filters_and_paging(client, docs):
    await ask(client, docs, "Hello!", strategy="auto")
    await ask(client, docs, Q, strategy="agent")
    everything = await get_runs(client, docs)
    assert everything["total"] == 2
    assert [r["route"] for r in everything["items"]] == ["multi_hop", "chitchat"]
    first = everything["items"][0]
    assert first["kind"] == "agent" and first["status"] == "done" and first["progress"] == 100
    assert (
        first["question"] == Q and first["finished_at"] and first["usage"]["agent_llm_calls"] >= 1
    )
    assert (await get_runs(client, docs, kind="research"))["total"] == 0
    assert (await get_runs(client, docs, status="done"))["total"] == 2
    assert (await get_runs(client, docs, status="failed"))["total"] == 0
    page = await get_runs(client, docs, limit=1, offset=1)
    assert page["total"] == 2 and [r["route"] for r in page["items"]] == ["chitchat"]


async def test_a_run_shows_its_options_result_and_every_step(client, docs):
    out = await ask(client, docs, Q, strategy="agent", agent={"max_steps": 3})
    run = await get_run(client, docs, out["run_id"])
    assert run["options"]["agent"]["max_steps"] == 3 and run["result"]["answer"] == out["answer"]
    assert all("text" not in s for s in run["result"]["sources"])  # the stored copy is lean
    step = next(s for s in run["steps"] if s["kind"] == "search")
    assert (
        step["tool"] == "search_collection" and step["input"]["query"] and step["latency_ms"] >= 0
    )
    assert set(step["tokens"]) == {"prompt", "completion"} and step["result_size"] >= 0
    assert step["created_at"]


async def test_unknown_runs_are_not_found(client, docs):
    for method in ("get", "delete"):
        r = await getattr(client, method)(
            runs_url(docs, f"/{uuid.uuid4()}"), headers=docs["headers"]
        )
        assert r.status_code == 404
    r = await client.get(runs_url(docs, f"/{uuid.uuid4()}/events"), headers=docs["headers"])
    assert r.status_code == 404
    r = await client.post(runs_url(docs, f"/{uuid.uuid4()}/cancel"), headers=docs["headers"])
    assert r.status_code == 404


async def test_people_see_their_own_runs_and_admins_see_all(client, app, docs):
    member = await add_member(client, app, docs, "mia@example.com", Role.MEMBER)
    mine = await ask(client, docs, "Hello!", strategy="auto")
    hers = await ask(client, member, "Hi there", strategy="auto")
    assert [r["id"] for r in (await get_runs(client, member))["items"]] == [hers["run_id"]]
    assert (await get_runs(client, docs))["total"] == 2  # the owner is an admin
    other = await client.get(runs_url(member, f"/{mine['run_id']}"), headers=member["headers"])
    assert other.status_code == 404  # not even a hint that it exists
    assert (
        await client.get(runs_url(docs, f"/{hers['run_id']}"), headers=docs["headers"])
    ).status_code == 200
    assert (
        await client.delete(runs_url(member, f"/{mine['run_id']}"), headers=member["headers"])
    ).status_code == 404


async def test_runs_do_not_cross_workspaces(client, docs):
    out = await ask(client, docs, "Hello!", strategy="auto")
    other = (
        await client.post("/v1/workspaces", json={"name": "Other"}, headers=docs["headers"])
    ).json()["id"]
    r = await client.get(f"/v1/workspaces/{other}/runs/{out['run_id']}", headers=docs["headers"])
    assert r.status_code == 404


async def test_deleting_a_run_removes_it_and_its_steps(client, app, docs):
    from sqlalchemy import func, select

    from app.db.models import AgentStep

    out = await ask(client, docs, Q, strategy="agent")
    r = await client.delete(runs_url(docs, f"/{out['run_id']}"), headers=docs["headers"])
    assert r.status_code == 204
    assert (await get_runs(client, docs))["total"] == 0
    async with app.state.sessionmaker() as s:
        assert (await s.execute(select(func.count()).select_from(AgentStep))).scalar_one() == 0


async def test_cancelling_a_finished_run_changes_nothing(client, docs):
    out = await ask(client, docs, Q, strategy="agent")
    r = await client.post(runs_url(docs, f"/{out['run_id']}/cancel"), headers=docs["headers"])
    assert r.status_code == 200 and r.json()["status"] == "done"


async def test_viewers_can_read_runs_but_not_cancel_them(client, app, docs):
    viewer = await add_member(client, app, docs, "vic@example.com", Role.VIEWER)
    out = await ask(client, docs, "Hello!", strategy="auto")
    assert (await get_runs(client, viewer))["total"] == 0
    r = await client.post(runs_url(viewer, f"/{out['run_id']}/cancel"), headers=viewer["headers"])
    assert r.status_code in (403, 404)


# ---- the event stream -----------------------------------------------------------------------


async def read_events(client, space, run_id):
    async with client.stream(
        "GET", runs_url(space, f"/{run_id}/events"), headers=space["headers"]
    ) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        text = (await r.aread()).decode()
    return sse_events(text)


async def test_a_finished_run_can_be_replayed_from_the_start(client, docs):
    out = await ask(client, docs, Q, strategy="agent")
    events = await read_events(client, docs, out["run_id"])
    names = [n for n, _ in events]
    assert names[-1] == "done" and names.count("done") == 1 and names.count("step") >= 4
    steps = [d for n, d in events if n == "step"]
    assert [s["seq"] for s in steps] == list(range(1, len(steps) + 1))
    assert events[-1][1]["result"]["answer"] == out["answer"] and events[-1][1]["status"] == "done"
    assert ("progress", {"progress": 100, "status": "done"}) in events


async def test_a_failed_run_ends_its_stream_with_failed(client, app, docs):
    from app.agents import runs

    run_id = await runs.create_run(
        app.state.sessionmaker,
        workspace_id=uuid.UUID(docs["ws"]),
        user_id=None,
        kind="research",
        question="x",
        options={},
    )
    await runs.finish_run(app.state.sessionmaker, run_id, status="failed", error="boom")
    events = await read_events(client, docs, str(run_id))
    assert events[-1][0] == "failed" and events[-1][1]["error"] == "boom"


async def test_the_stream_of_a_background_job_ends_with_its_result(client, app, docs):
    use_llm(app, Scripted(research_plan={"title": "T", "questions": ["When are refunds issued?"]}))
    started = await client.post(
        f"/v1/workspaces/{docs['ws']}/research",
        json={"question": "refund timing"},
        headers=docs["headers"],
    )
    assert started.status_code == 202
    run_id = started.json()["run_id"]
    events = await read_events(client, docs, run_id)  # follows the job until it ends
    names = [n for n, _ in events]
    assert names[-1] == "done" and "step" in names and "progress" in names
    assert events[-1][1]["result"]["answer"].startswith("# T")
    await finish(app, run_id)
