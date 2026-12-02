"""Multi-tenancy (Phase 10.1): nothing in one workspace is reachable from another.

The sweep walks every workspace route in the API's own description, so a new route is covered
the day it is added.
"""

import re
import uuid

from search_helpers import find, ingest, make_collection

SECRET = "The launch code for project Nightjar is seven four one nine"


def workspace_routes(app):
    for path, operations in app.openapi()["paths"].items():
        if "{workspace_id}" not in path:
            continue
        for method in operations:
            yield method.upper(), path


def filled(path: str, workspace_id: str) -> str:
    path = path.replace("{workspace_id}", workspace_id)
    return re.sub(r"\{[a-z_]+\}", str(uuid.uuid4()), path)


async def test_a_stranger_gets_404_from_every_workspace_route(app, client, space, signup):
    stranger = await signup("eve@example.com")
    leaks, checked = [], 0
    for method, path in workspace_routes(app):
        r = await client.request(method, filled(path, space["ws"]), headers=stranger, json={})
        checked += 1
        if r.status_code != 404:
            leaks.append((method, path, r.status_code))
    assert checked > 60
    assert leaks == []


async def test_every_workspace_route_needs_a_sign_in(app, client, space):
    open_routes = []
    for method, path in workspace_routes(app):
        r = await client.request(method, filled(path, space["ws"]), json={})
        if r.status_code != 401:
            open_routes.append((method, path, r.status_code))
    assert open_routes == []


async def two_workspaces(app, client, signup, space):
    """The victim's workspace holds a secret; the attacker has a workspace of their own."""
    cid, url = await make_collection(client, space, "vault")
    document = await ingest(client, app, space, url, text=f"# Vault\n\n{SECRET}.", name="vault.md")
    headers = await signup("eve@example.com")
    ws = (await client.post("/v1/workspaces", json={"name": "Eve"}, headers=headers)).json()["id"]
    mine = {"headers": headers, "ws": ws}
    own_cid, own_url = await make_collection(client, mine, "notes")
    await ingest(client, app, mine, own_url, text="# Notes\n\nNothing to see.", name="n.md")
    return {"collection": cid, "document": document}, {**mine, "collection": own_cid}


async def test_ids_from_another_workspace_do_not_exist(app, client, signup, space):
    victim, eve = await two_workspaces(app, client, signup, space)
    base = f"/v1/workspaces/{eve['ws']}"
    agent = await client.post(
        f"/v1/workspaces/{space['ws']}/agents",
        json={"name": "Private", "config": {}},
        headers=space["headers"],
    )
    conversation = await client.post(
        f"/v1/workspaces/{space['ws']}/conversations", json={}, headers=space["headers"]
    )
    theirs = victim["collection"]
    for path in (
        f"{base}/collections/{theirs}",
        f"{base}/collections/{theirs}/documents",
        f"{base}/collections/{theirs}/documents/{victim['document']}",
        f"{base}/collections/{eve['collection']}/documents/{victim['document']}",
        f"{base}/collections/{theirs}/documents/{victim['document']}/parsed",
        f"{base}/agents/{agent.json()['id']}",
        f"{base}/conversations/{conversation.json()['id']}",
    ):
        assert (await client.get(path, headers=eve["headers"])).status_code == 404, path
    for route, body in (
        ("search", {"query": "launch code", "collection_ids": [theirs]}),
        ("answer", {"question": "launch code", "collection_ids": [theirs]}),
        ("agents", {"name": "Thief", "config": {"collection_ids": [theirs]}}),
    ):
        r = await client.post(f"{base}/{route}", json=body, headers=eve["headers"])
        assert r.status_code == 404, (route, r.status_code, r.text)


async def test_search_never_returns_another_workspaces_text(app, client, signup, space):
    _, eve = await two_workspaces(app, client, signup, space)
    for mode in ("dense", "sparse", "hybrid"):
        found = await find(client, eve, "launch code for project Nightjar", mode=mode)
        assert "Nightjar" not in str(found["hits"]), mode


async def test_a_filter_cannot_widen_the_search(app, client, signup, space):
    victim, eve = await two_workspaces(app, client, signup, space)
    for field, value in (("workspace_id", space["ws"]), ("collection_id", victim["collection"])):
        r = await client.post(
            f"/v1/workspaces/{eve['ws']}/search",
            json={
                "query": "launch code",
                "filters": [{"field": field, "op": "eq", "value": value}],
            },
            headers=eve["headers"],
        )
        assert "Nightjar" not in r.text, (field, r.status_code)
