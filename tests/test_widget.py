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
