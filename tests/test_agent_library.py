"""Saved agents and templates (Phases 9.1 and 9.2)."""

from app.core.errors import BadRequest


def agents_url(space) -> str:
    return f"/v1/workspaces/{space['ws']}/agents"


async def make_agent(client, space, **over):
    body = {"name": "Helper", "persona": "Be brief.", "config": {}, **over}
    return await client.post(agents_url(space), json=body, headers=space["headers"])


async def test_create_edit_and_delete_an_agent(client, space):
    created = await make_agent(
        client, space, config={"collection_ids": [space["col"]], "strategy": "simple"}
    )
    assert created.status_code == 201, created.text
    agent = created.json()
    assert (await make_agent(client, space)).status_code == 409  # the name is taken
    url = f"{agents_url(space)}/{agent['id']}"
    changed = await client.put(
        url, json={"name": "Renamed", "config": agent["config"]}, headers=space["headers"]
    )
    assert changed.json()["name"] == "Renamed"
    assert (await client.delete(url, headers=space["headers"])).status_code == 204
    assert (await client.get(url, headers=space["headers"])).status_code == 404


async def test_an_agent_cannot_be_given_what_it_may_not_have(client, space):
    for config in (
        {"model": "some-expensive-model"},
        {"tools": ["rm_rf"]},
        {"collection_ids": ["00000000-0000-4000-8000-000000000000"]},
    ):
        r = await make_agent(client, space, config=config)
        assert r.status_code in (400, 404), (config, r.text)


async def test_options_and_other_tenants(client, space, signup):
    options = await client.get(
        f"/v1/workspaces/{space['ws']}/agent-options", headers=space["headers"]
    )
    assert options.json()["models"] == ["fake-llm"]
    assert "search_collection" in [t["name"] for t in options.json()["tools"]]
    stranger = await signup("eve@example.com")
    assert (await client.get(agents_url(space), headers=stranger)).status_code == 404


async def test_the_model_allow_list_guards_plain_answers_too(client, space):
    r = await client.post(
        f"/v1/workspaces/{space['ws']}/answer",
        json={"question": "hello there", "model": "not-allowed"},
        headers=space["headers"],
    )
    assert r.status_code == 400
    assert "not allowed" in r.json()["detail"]


async def test_chatting_with_an_agent_uses_its_settings(client, space):
    agent = (await make_agent(client, space, config={"strategy": "simple"})).json()
    base = f"/v1/workspaces/{space['ws']}/conversations"
    conversation = (await client.post(base, json={}, headers=space["headers"])).json()
    r = await client.post(
        f"{base}/{conversation['id']}/messages",
        json={"content": "What is the refund window?", "agent_id": agent["id"]},
        headers=space["headers"],
    )
    assert r.status_code == 200, r.text


async def test_an_agent_never_widens_to_everything_when_its_collection_is_gone(client, app, space):
    from app.agents.profiles import get_agent, options_for

    agent = (await make_agent(client, space, config={"collection_ids": [space["col"]]})).json()
    gone = await client.delete(
        f"/v1/workspaces/{space['ws']}/collections/{space['col']}", headers=space["headers"]
    )
    assert gone.status_code == 204
    import uuid

    async with app.state.sessionmaker() as s:
        row = await get_agent(s, uuid.UUID(space["ws"]), uuid.UUID(agent["id"]))
        try:
            await options_for(s, row, has_reranker=False)
        except BadRequest as exc:
            assert "no longer exist" in exc.detail
        else:
            raise AssertionError("the agent would have read every collection")


def test_persona_comes_before_the_workspace_rules():
    from app.generate.policy import WorkspacePolicy
    from app.generate.service import instructions_for

    text = instructions_for("Talk like a pirate.", WorkspacePolicy(instructions="Be formal."))
    assert text.index("pirate") < text.index("Be formal.")
    assert "never changes" in text
    assert instructions_for(None, WorkspacePolicy()) == ""


async def test_cloning_a_template_makes_sample_data_and_an_agent(client, space):
    base = f"/v1/workspaces/{space['ws']}"
    templates = (await client.get(f"{base}/agent-templates", headers=space["headers"])).json()
    assert [t["key"] for t in templates] == [
        "support-bot",
        "research-assistant",
        "docs-qa",
        "contract-reviewer",
        "hotel-concierge",
    ]
    first = await client.post(f"{base}/agent-templates/support-bot/clone", headers=space["headers"])
    assert first.status_code == 201, first.text
    body = first.json()
    assert body["documents"] == 2
    assert body["agent"]["config"]["collection_ids"] == [body["collection_id"]]
    again = await client.post(f"{base}/agent-templates/support-bot/clone", headers=space["headers"])
    assert again.json()["agent"]["name"] == "Support bot 2"
    missing = await client.post(f"{base}/agent-templates/nope/clone", headers=space["headers"])
    assert missing.status_code == 404
