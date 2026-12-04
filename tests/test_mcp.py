"""The MCP server (Phase 10.7): keys, the protocol and that a key stays in its workspace."""

import io
import json

import httpx
import pytest

from app.mcp_bridge import bridge


@pytest.fixture
async def key(client, indexed):
    made = await client.post(
        f"/v1/workspaces/{indexed['ws']}/api-keys",
        json={"name": "claude"},
        headers=indexed["headers"],
    )
    assert made.status_code == 201, made.text
    listed = await client.get(
        f"/v1/workspaces/{indexed['ws']}/api-keys", headers=indexed["headers"]
    )
    assert made.json()["key"] not in listed.text
    return {**made.json(), "auth": {"Authorization": f"Bearer {made.json()['key']}"}, **indexed}


async def rpc(client, key, method, params=None, **kw):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return await client.post("/v1/mcp", json=body, headers={**key["auth"], **kw})


async def test_the_handshake_and_the_tools(client, key):
    hello = (await rpc(client, key, "initialize", {"protocolVersion": "2025-06-18"})).json()
    assert hello["result"]["serverInfo"]["name"] == "atlas"
    tools = (await rpc(client, key, "tools/list")).json()["result"]["tools"]
    assert [t["name"] for t in tools] == ["search_documents", "list_collections"]
    note = await client.post(
        "/v1/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers=key["auth"],
    )  # fmt: skip
    assert note.status_code == 202
    assert (await rpc(client, key, "nope")).json()["error"]["code"] == -32601


async def test_searching_returns_passages_with_their_source(client, key):
    r = await rpc(
        client, key, "tools/call",
        {"name": "search_documents", "arguments": {"query": "when are refunds issued"}},
    )  # fmt: skip
    result = r.json()["result"]
    assert result["isError"] is False
    assert "Refunds are issued" in result["content"][0]["text"]
    assert "policy" in result["content"][0]["text"].lower()


async def test_a_key_is_needed_and_can_be_revoked(client, key):
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert (await client.post("/v1/mcp", json=body)).status_code == 401
    assert (await client.post("/v1/mcp", json=body, headers=key["headers"])).status_code == 401
    assert (await rpc(client, key, "ping", origin="https://evil.example")).status_code == 403
    await client.delete(f"/v1/workspaces/{key['ws']}/api-keys/{key['id']}", headers=key["headers"])
    assert (await rpc(client, key, "ping")).status_code == 401


def test_the_stdio_bridge_passes_lines_both_ways():
    def serve(request):
        assert request.headers["authorization"] == "Bearer atlas_sk_x"
        message = json.loads(request.content)
        if "id" not in message:
            return httpx.Response(202)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {}})

    lines = '{"jsonrpc":"2.0","method":"notifications/initialized"}\nnot json\n'
    lines += '{"jsonrpc":"2.0","id":7,"method":"ping"}\n'
    out = io.StringIO()
    client = httpx.Client(transport=httpx.MockTransport(serve))
    bridge("http://atlas", "atlas_sk_x", stdin=io.StringIO(lines), stdout=out, client=client)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [None, 7]
