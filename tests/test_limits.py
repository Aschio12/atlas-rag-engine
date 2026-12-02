"""Rate limits, quotas and usage (Phase 10.2)."""

from app.core.limits import SlidingWindow


def test_the_window_slides():
    now = [100.0]
    window = SlidingWindow(clock=lambda: now[0])
    assert window.hit("a", 2) is None
    assert window.hit("a", 2) is None
    assert window.hit("a", 2) == 60
    assert window.hit("b", 2) is None  # its own count
    now[0] += 61
    assert window.hit("a", 2) is None
    assert window.hit("a", 0) is None  # 0 means no limit


async def search(client, space, query="refunds"):
    return await client.post(
        f"/v1/workspaces/{space['ws']}/search", json={"query": query}, headers=space["headers"]
    )


async def test_a_busy_workspace_is_told_to_wait(app, client, space):
    app.state.settings.rate_limit_per_minute = 2
    assert (await search(client, space)).status_code == 200
    assert (await search(client, space)).status_code == 200
    refused = await search(client, space)
    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) > 0


async def test_the_daily_question_quota(app, client, space):
    app.state.settings.quota_questions_per_day = 1
    url = f"/v1/workspaces/{space['ws']}/answer"
    body = {"question": "hello there"}
    assert (await client.post(url, json=body, headers=space["headers"])).status_code == 200
    refused = await client.post(url, json=body, headers=space["headers"])
    assert refused.status_code == 429
    assert "questions for today" in refused.json()["detail"]
    assert (await search(client, space)).status_code == 200  # only questions are capped


async def test_the_document_quota_and_the_usage_page(app, client, space):
    app.state.settings.quota_documents = 1
    body = {"title": "one", "text": "first"}
    assert (
        await client.post(f"{space['url']}/text", json=body, headers=space["headers"])
    ).status_code == 201
    refused = await client.post(
        f"{space['url']}/text", json={"title": "two", "text": "second"}, headers=space["headers"]
    )
    assert refused.status_code == 429
    await search(client, space)
    usage = (
        await client.get(f"/v1/workspaces/{space['ws']}/usage", headers=space["headers"])
    ).json()
    assert usage["documents"] == 1 and usage["storage_bytes"] == 5
    assert usage["today"]["search"] == 1 and usage["today"]["upload"] == 2
    assert usage["limits"]["documents"] == 1 and len(usage["daily"]) == 14


async def test_password_guessing_is_slowed(app, client, signup):
    await signup()
    app.state.settings.login_attempts_per_5min = 3
    body = {"email": "ada@example.com", "password": "wrong-password"}
    codes = [(await client.post("/v1/auth/login", json=body)).status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]
