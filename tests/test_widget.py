"""The embeddable widget (Phase 10.6): who may frame it, and how little a visitor can reach."""

import pytest


@pytest.fixture
async def site(client, indexed):
    base = f"/v1/workspaces/{indexed['ws']}"
    headers = indexed["headers"]
    agent = await client.post(
        f"{base}/agents",
        json={"name": "<Helper>", "config": {"collection_ids": [indexed["cid"]]}},
        headers=headers,
    )
    made = await client.post(
        f"{base}/widget-sites",
        json={
            "name": "Shop",
            "agent_id": agent.json()["id"],
            "allowed_origins": ["https://shop.example/"],
        },
        headers=headers,
    )
    assert made.status_code == 201, made.text
    return {**made.json(), "base": base, "headers": headers, "agent": agent.json()["id"]}


async def test_only_the_allowed_sites_may_frame_the_chat(client, site):
    page = await client.get(f"/widget/{site['key']}")
    assert page.status_code == 200
    assert "frame-ancestors https://shop.example" in page.headers["content-security-policy"]
    assert "x-frame-options" not in page.headers
    assert "&lt;Helper&gt;" in page.text and "<Helper>" not in page.text
    assert (await client.get("/widget/pk_wrong")).status_code == 404
    assert "createElement" in (await client.get("/widget.js")).text


async def test_a_visitor_gets_an_answer_and_nothing_more(client, site):
    url = f"/widget/{site['key']}/chat"
    r = await client.post(url, json={"question": "When are refunds issued?"})
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"answer", "citations", "abstained"}
    assert all(set(c) == {"title", "page"} for c in r.json()["citations"])
    cross = await client.post(url, json={"question": "x"}, headers={"sec-fetch-site": "cross-site"})
    assert cross.status_code == 403


async def test_a_public_agent_must_be_limited_to_projects(client, site):
    open_agent = await client.post(
        f"{site['base']}/agents", json={"name": "Everything"}, headers=site["headers"]
    )
    refused = await client.post(
        f"{site['base']}/widget-sites",
        json={
            "name": "Bad",
            "agent_id": open_agent.json()["id"],
            "allowed_origins": ["https://x.example"],
        },
        headers=site["headers"],
    )
    assert refused.status_code == 400
    # widened after registration: the chat stops rather than reading everything
    await client.put(
        f"{site['base']}/agents/{site['agent']}",
        json={"name": "Helper", "config": {}},
        headers=site["headers"],
    )
    r = await client.post(f"/widget/{site['key']}/chat", json={"question": "refunds?"})
    assert r.status_code == 409


async def test_origins_must_be_exact_https_sites(client, site):
    for origin in ("*", "https://*.example.com", "http://example.com", "https://a.com/path"):
        r = await client.post(
            f"{site['base']}/widget-sites",
            json={"name": "x", "agent_id": site["agent"], "allowed_origins": [origin]},
            headers=site["headers"],
        )
        assert r.status_code == 422, origin


async def test_each_visitor_has_their_own_limit(app, client, site):
    app.state.settings.widget_requests_per_minute = 2
    url = f"/widget/{site['key']}/chat"
    codes = [(await client.post(url, json={"question": "refunds?"})).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
