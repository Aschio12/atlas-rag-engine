"""Automations (Phase 9.4): schedules, the webhook secret, what may be sent where, and the queue."""

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app.automations import outbound
from app.automations.schedule import next_after, parse_cron, shortest_gap_s


def at(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


@pytest.mark.parametrize(
    ("expression", "after", "expected"),
    [
        ("*/15 * * * *", at(2026, 11, 25, 10, 1), at(2026, 11, 25, 10, 15)),
        ("0 8 * * 1-5", at(2026, 11, 27, 9, 0), at(2026, 11, 30, 8, 0)),  # Friday to Monday
        ("30 6 1 * *", at(2026, 11, 25), at(2026, 12, 1, 6, 30)),
        ("0 0 29 2 *", at(2026, 3, 1), at(2028, 2, 29)),
        ("0 12 13 * 5", at(2026, 11, 1), at(2026, 11, 6, 12, 0)),  # either day field
    ],
)
def test_next_time(expression, after, expected):
    assert next_after(parse_cron(expression), after) == expected


def test_time_zones_and_nonsense():
    nine = next_after(parse_cron("0 9 * * *"), at(2026, 11, 25, 0, 0), "Africa/Addis_Ababa")
    assert nine == at(2026, 11, 25, 6, 0)
    for bad in ("* * * *", "61 * * * *", "*/0 * * * *", "a * * * *", "5-1 * * * *"):
        with pytest.raises(ValueError):
            parse_cron(bad)
    with pytest.raises(ValueError):
        next_after(parse_cron("0 0 31 2 *"), at(2026, 1, 1))
    with pytest.raises(ValueError):
        next_after(parse_cron("0 0 * * *"), at(2026, 1, 1), "Mars/Olympus")
    assert shortest_gap_s(parse_cron("* * * * *"), at(2026, 1, 1)) == 60


def test_slack_text_cannot_ping_a_channel():
    assert "<!channel>" not in outbound.slack_payload("t", "hi <!channel>")["text"]


async def test_webhooks_only_go_to_public_https_addresses(settings):
    async def private(host, port):
        return ["10.0.0.5"]

    async def public(host, port):
        return ["93.184.216.34"]

    for url, resolver in (
        ("https://internal.example/x", private),
        ("https://169.254.169.254/latest", public),
        ("http://hooks.example/x", public),
        ("file:///etc/passwd", public),
    ):
        with pytest.raises(outbound.DeliveryError):
            await outbound.check_webhook_url(url, settings, resolver)

    seen = []
    transport = httpx.MockTransport(
        lambda r: seen.append(r) or httpx.Response(302, headers={"location": "http://10.0.0.1/"})
    )
    with pytest.raises(outbound.DeliveryError) as failed:
        await outbound.post_webhook(
            "https://hooks.example/SECRET", {}, settings=settings, resolver=public,
            transport=transport,
        )  # fmt: skip
    assert len(seen) == 1  # the redirect was not followed
    assert "SECRET" not in str(failed.value)


@pytest.fixture
def auto(app, space):
    async def public(host, port):
        return ["93.184.216.34"]

    app.state.url_resolver = public
    app.state.sent = []

    async def post(url, payload, **kwargs):
        app.state.sent.append((url, payload))
        return 200

    app.state.post_webhook = post
    return {**space, "base": f"/v1/workspaces/{space['ws']}/automations"}


async def agent_id(client, auto) -> str:
    r = await client.post(
        f"/v1/workspaces/{auto['ws']}/agents",
        json={"name": "Digest", "config": {"strategy": "simple"}},
        headers=auto["headers"],
    )
    return r.json()["id"]


async def test_schedules_are_checked_and_planned(client, auto):
    agent = await agent_id(client, auto)
    body = {
        "name": "Morning",
        "trigger": {"type": "schedule", "cron": "* * * * *"},
        "action": {"type": "run_agent", "agent_id": agent, "prompt": "Summarise"},
    }
    eager = await client.post(auto["base"], json=body, headers=auto["headers"])
    assert eager.status_code == 400
    body["trigger"]["cron"] = "0 8 * * *"
    ok = await client.post(auto["base"], json=body, headers=auto["headers"])
    assert ok.status_code == 201, ok.text
    assert ok.json()["next_run_at"] and ok.json()["token"] is None


async def test_a_due_schedule_fires_once_and_the_run_is_kept(client, app, auto):
    agent = await agent_id(client, auto)
    made = (
        await client.post(
            auto["base"],
            json={
                "name": "Morning",
                "trigger": {"type": "schedule", "cron": "0 8 * * *"},
                "action": {"type": "run_agent", "agent_id": agent, "prompt": "Summarise"},
            },
            headers=auto["headers"],
        )
    ).json()
    runner = app.state.automations
    later = datetime.now(UTC) + timedelta(days=3)  # several runs missed
    assert await runner.schedule_due(later) == 1
    assert await runner.schedule_due(later) == 0  # moved on: it cannot fire twice
    assert await runner.start_queued(datetime.now(UTC)) == 1
    await runner.wait()
    runs = (await client.get(f"{auto['base']}/{made['id']}/runs", headers=auto["headers"])).json()
    assert [(r["trigger"], r["status"]) for r in runs] == [("schedule", "done")], runs
    assert "answer" in runs[0]["result"]


async def test_the_webhook_secret_and_the_posted_address_stay_secret(client, app, auto):
    agent = await agent_id(client, auto)
    made = await client.post(
        auto["base"],
        json={
            "name": "On call",
            "trigger": {"type": "webhook"},
            "action": {
                "type": "post_summary",
                "agent_id": agent,
                "prompt": "Summarise",
                "channel": "slack",
                "url": "https://hooks.slack.example/services/SECRET",
            },
        },
        headers=auto["headers"],
    )
    assert made.status_code == 201, made.text
    token = made.json()["token"]
    listed = (await client.get(auto["base"], headers=auto["headers"])).text
    assert token not in listed and "SECRET" not in listed + made.text
    hook = f"/v1/hooks/{made.json()['id']}"
    assert (await client.post(hook)).status_code == 404
    assert (await client.post(hook, headers={"X-Atlas-Token": "wrong"})).status_code == 404
    assert (await client.post(hook, headers={"X-Atlas-Token": token})).status_code == 202
    assert (await client.post(hook, headers={"X-Atlas-Token": token})).status_code == 429
    rotated = await client.post(
        f"{auto['base']}/{made.json()['id']}/rotate-token", headers=auto["headers"]
    )
    assert rotated.json()["token"] != token
    assert (await client.post(hook, headers={"X-Atlas-Token": token})).status_code == 404
    # editing without sending the address keeps it
    kept = await client.put(
        f"{auto['base']}/{made.json()['id']}",
        json={
            "name": "On call",
            "trigger": {"type": "webhook"},
            "action": {
                "type": "post_summary",
                "agent_id": agent,
                "prompt": "Again",
                "channel": "slack",
            },
        },  # fmt: skip
        headers=auto["headers"],
    )
    assert kept.json()["action"]["url_hint"] == "https://hooks.slack.example/…"
    assert kept.json()["token"] is None


async def test_email_goes_only_to_members_and_only_when_set_up(client, auto):
    agent = await agent_id(client, auto)
    body = {
        "name": "Mail",
        "trigger": {"type": "webhook"},
        "action": {
            "type": "post_summary", "agent_id": agent, "prompt": "x", "channel": "email",
            "to": "someone@elsewhere.example",
        },
    }  # fmt: skip
    r = await client.post(auto["base"], json=body, headers=auto["headers"])
    assert r.status_code == 400 and "not set up" in r.json()["detail"]


async def test_new_documents_are_batched_into_one_run(client, app, auto):
    from sqlalchemy import update

    from app.db.models import IngestJob, JobState

    agent = await agent_id(client, auto)
    made = (
        await client.post(
            auto["base"],
            json={
                "name": "Arrivals",
                "trigger": {"type": "new_document", "collection_id": auto["col"]},
                "action": {"type": "run_agent", "agent_id": agent, "prompt": "What is new?"},
            },
            headers=auto["headers"],
        )
    ).json()
    ids = []
    for name in ("one.md", "two.md"):
        r = await client.post(
            auto["url"],
            files={"file": (name, f"# {name}\ntext {name}".encode(), "text/markdown")},
            headers=auto["headers"],
        )
        ids.append(r.json()["id"])
    async with app.state.sessionmaker() as s:
        await s.execute(update(IngestJob).values(state=JobState.DONE))
        await s.commit()
    import uuid

    for document_id in ids:
        await app.state.automations.on_document_ready(uuid.UUID(document_id))
    runs = (await client.get(f"{auto['base']}/{made['id']}/runs", headers=auto["headers"])).json()
    assert len(runs) == 1
    assert [d["title"] for d in runs[0]["detail"]["documents"]] == ["one", "two"]


async def test_only_admins_change_automations(client, auto, signup):
    stranger = await signup("eve@example.com")
    assert (await client.get(auto["base"], headers=stranger)).status_code == 404
    assert (await client.post(auto["base"], json={}, headers=stranger)).status_code in (404, 422)
