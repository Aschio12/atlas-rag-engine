"""Multi-agent teams: the YAML they are configured in, the API around it, and a run of the
Researcher, Critic and Writer on a shared scratchpad."""

import pytest
from agent_helpers import Scripted, finish, get_run
from answer_helpers import add_doc, add_member, use_llm

from app.agents.teams import TEMPLATE, parse_team
from app.db.models import Role

TOOLS = ["search_collection", "read_document", "sql_query", "calculator", "web_search"]
MINIMAL = """\
name: tiny
roles:
  - {name: Finder, kind: researcher}
  - {name: Scribe, kind: writer}
"""


@pytest.fixture
async def docs(client, app, space):
    await add_doc(client, app, space)
    return space


def teams_url(space, suffix=""):
    return f"/v1/workspaces/{space['ws']}/teams{suffix}"


async def create(client, space, yaml=TEMPLATE, expect=201):
    r = await client.post(teams_url(space), json={"yaml": yaml}, headers=space["headers"])
    assert r.status_code == expect, r.text
    return r.json()


# ---- the YAML -------------------------------------------------------------------------------


def test_the_template_is_a_valid_team():
    team = parse_team(TEMPLATE, TOOLS)
    assert team.name == "report-team" and [r.kind for r in team.roles] == [
        "researcher",
        "critic",
        "writer",
    ]
    assert team.max_rounds == 2 and team.role("researcher").max_steps == 4 and team.role("critic")


def test_a_minimal_team_gets_sensible_defaults():
    team = parse_team(MINIMAL)
    assert team.max_rounds == 2 and team.role("critic") is None
    assert team.role("researcher").tools is None and team.role("researcher").max_steps == 4


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("", "mapping"),
        ("- a\n- b\n", "mapping"),
        ("name: [unclosed", "not valid YAML"),
        ("name: x\n", "roles"),
        ("roles: []\nname: x", "roles"),
        (MINIMAL.replace("kind: writer", "kind: poet"), "kind"),
        (MINIMAL.replace("name: tiny", "name: ''"), "name"),
        (MINIMAL + "  - {name: Scribe, kind: critic}\n", "unique"),
        (
            MINIMAL.replace("{name: Scribe, kind: writer}", "{name: Other, kind: researcher}"),
            "exactly one",
        ),
        (MINIMAL + "  - {name: Two, kind: writer}\n", "exactly one"),
        (MINIMAL + "  - {name: C1, kind: critic}\n  - {name: C2, kind: critic}\n", "at most one"),
        (MINIMAL + "extra: 1\n", "extra"),
        (MINIMAL.replace("kind: researcher}", "kind: researcher, max_steps: 99}"), "max_steps"),
        (MINIMAL.replace("name: tiny", "name: tiny\nmax_rounds: 9"), "max_rounds"),
        ("x: " + "y" * 30_000, "larger than"),
    ],
)
def test_bad_teams_are_rejected_with_a_message_that_says_why(source, message):
    with pytest.raises(ValueError, match=message):
        parse_team(source)


def test_yaml_cannot_smuggle_python_objects():
    with pytest.raises(ValueError, match="not valid YAML"):
        parse_team("name: !!python/object/apply:os.system ['echo hi']\nroles: []")


def test_only_known_tools_can_be_named():
    source = MINIMAL.replace(
        "kind: researcher}", "kind: researcher, tools: [search_collection, telepathy]}"
    )
    with pytest.raises(ValueError, match="unknown tools: telepathy"):
        parse_team(source, TOOLS)
    assert parse_team(source.replace(", telepathy", ""), TOOLS)


# ---- the API --------------------------------------------------------------------------------


async def test_the_template_endpoint_gives_something_to_start_from(client, docs):
    r = await client.get(teams_url(docs, "/template"), headers=docs["headers"])
    assert r.status_code == 200 and r.json()["yaml"] == TEMPLATE


async def test_a_team_is_created_read_listed_updated_and_deleted(client, docs):
    team = await create(client, docs)
    assert team["name"] == "report-team" and team["roles"] == ["Researcher", "Critic", "Writer"]
    assert team["yaml"] == TEMPLATE and team["config"]["max_rounds"] == 2
    got = await client.get(teams_url(docs, f"/{team['id']}"), headers=docs["headers"])
    assert got.json()["id"] == team["id"]
    listed = (await client.get(teams_url(docs), headers=docs["headers"])).json()
    assert [t["name"] for t in listed] == ["report-team"] and "yaml" not in listed[0]
    put = await client.put(
        teams_url(docs, f"/{team['id']}"), json={"yaml": MINIMAL}, headers=docs["headers"]
    )
    assert (
        put.status_code == 200
        and put.json()["name"] == "tiny"
        and put.json()["roles"] == ["Finder", "Scribe"]
    )
    assert (
        await client.delete(teams_url(docs, f"/{team['id']}"), headers=docs["headers"])
    ).status_code == 204
    assert (
        await client.get(teams_url(docs, f"/{team['id']}"), headers=docs["headers"])
    ).status_code == 404
    assert (await client.get(teams_url(docs), headers=docs["headers"])).json() == []


async def test_invalid_yaml_is_a_400_with_the_reason(client, docs):
    bad = await create(client, docs, "name: x\nroles: []", expect=400)
    assert "Invalid team" in bad["detail"] and "roles" in bad["detail"]
    unknown = await create(
        client,
        docs,
        MINIMAL.replace("kind: researcher}", "kind: researcher, tools: [nope]}"),
        expect=400,
    )
    assert "unknown tools: nope" in unknown["detail"]
    r = await client.post(teams_url(docs), json={"yaml": ""}, headers=docs["headers"])
    assert r.status_code == 422


async def test_team_names_are_unique_per_workspace(client, docs):
    first = await create(client, docs)
    dup = await create(client, docs, expect=409)
    assert "already exists" in dup["detail"]
    other = await create(client, docs, MINIMAL)
    r = await client.put(
        teams_url(docs, f"/{other['id']}"), json={"yaml": TEMPLATE}, headers=docs["headers"]
    )
    assert r.status_code == 409 and first["id"] != other["id"]


async def test_teams_belong_to_their_workspace_and_need_member_rights_to_change(client, app, docs):
    team = await create(client, docs)
    viewer = await add_member(client, app, docs, "vic@example.com", Role.VIEWER)
    assert (
        await client.get(teams_url(viewer, f"/{team['id']}"), headers=viewer["headers"])
    ).status_code == 200
    r = await client.post(teams_url(viewer), json={"yaml": MINIMAL}, headers=viewer["headers"])
    assert r.status_code == 403
    assert (
        await client.delete(teams_url(viewer, f"/{team['id']}"), headers=viewer["headers"])
    ).status_code == 403
    other = (
        await client.post("/v1/workspaces", json={"name": "Other"}, headers=docs["headers"])
    ).json()["id"]
    r = await client.get(f"/v1/workspaces/{other}/teams/{team['id']}", headers=docs["headers"])
    assert r.status_code == 404


# ---- running a team -------------------------------------------------------------------------


async def run_team(client, app, space, team_id, task="When are refunds issued?", **body):
    r = await client.post(
        teams_url(space, f"/{team_id}/run"), json={"task": task, **body}, headers=space["headers"]
    )
    assert r.status_code == 202, r.text
    await finish(app, r.json()["run_id"])
    return await get_run(client, space, r.json()["run_id"])


async def test_the_team_researches_reviews_and_writes_a_cited_report(client, app, docs):
    team = await create(client, docs)
    llm = use_llm(app, Scripted(critic={"verdict": "ok", "gaps": [], "notes": "covers it"}))
    run = await run_team(client, app, docs, team["id"])
    assert run["status"] == "done" and run["kind"] == "team" and run["route"] == "team"
    kinds = [s["kind"] for s in run["steps"]]
    assert kinds[0] == "research" and kinds[-1] == "write" and "critic" in kinds
    result = run["result"]
    assert "Refunds are issued within 14 days" in result["answer"] and result["citations"]
    assert result["team"]["name"] == "report-team" and result["team"]["roles"] == [
        "Researcher",
        "Critic",
        "Writer",
    ]
    assert any(n["role"] == "Critic" for n in result["team"]["scratchpad"])
    assert llm.count("critic") == 1 and llm.count("answer") >= 1


async def test_the_critic_can_send_the_researcher_back_for_what_is_missing(client, app, docs):
    team = await create(client, docs)
    seen = []

    def react(prompt):
        seen.append(prompt)
        return (
            {
                "action": "tool",
                "tool": "search_collection",
                "args": {"query": "orders ship Rotterdam"},
            }
            if len(seen) > 1
            else {"action": "finish", "summary": "done"}
        )

    use_llm(
        app,
        Scripted(
            critic=(
                {
                    "verdict": "needs_more",
                    "gaps": ["Where do orders ship from?"],
                    "notes": "no shipping",
                },
                {"verdict": "ok", "gaps": []},
            ),
            react=react,
        ),
    )
    run = await run_team(client, app, docs, team["id"], task="Refunds and shipping?")
    notes = [n["text"] for n in run["result"]["team"]["scratchpad"]]
    assert any("Round 1" in n for n in notes) and any(
        "Round 2" in n and "Where do orders ship from?" in n for n in notes
    )
    critic = [s for s in run["steps"] if s["kind"] == "critic"]
    assert len(critic) == 1 and critic[0]["data"]["gaps"] == ["Where do orders ship from?"]


async def test_rounds_are_capped_by_the_teams_configuration(client, app, docs):
    team = await create(client, docs, TEMPLATE.replace("max_rounds: 2", "max_rounds: 1"))
    llm = use_llm(app, Scripted(critic={"verdict": "needs_more", "gaps": ["more"]}))
    run = await run_team(client, app, docs, team["id"])
    assert run["status"] == "done" and llm.count("critic") == 0  # the last round is not reviewed


async def test_a_team_without_a_critic_goes_straight_to_the_writer(client, app, docs):
    team = await create(client, docs, MINIMAL)
    llm = use_llm(app, Scripted())
    run = await run_team(client, app, docs, team["id"])
    assert run["status"] == "done" and llm.count("critic") == 0
    assert [s["kind"] for s in run["steps"]][-1] == "write"


async def test_the_researcher_only_gets_the_tools_its_role_allows(client, app, docs):
    team = await create(
        client, docs, MINIMAL.replace("kind: researcher}", "kind: researcher, tools: [calculator]}")
    )
    use_llm(
        app,
        Scripted(
            react={"action": "tool", "tool": "search_collection", "args": {"query": "refunds"}}
        ),
    )
    run = await run_team(client, app, docs, team["id"])
    research = [s for s in run["steps"] if s["kind"] == "research"]
    assert research and all("not permitted" in s["summary"] for s in research)
    assert run["result"]["abstained"] is True  # nothing could be searched, so nothing is claimed


async def test_the_researcher_uses_the_calculator_when_it_picks_it(client, app, docs):
    team = await create(client, docs, MINIMAL)
    use_llm(
        app,
        Scripted(
            react=(
                {"action": "tool", "tool": "calculator", "args": {"expression": "14 * 2"}},
                {"action": "finish", "summary": "enough"},
            )
        ),
    )
    run = await run_team(client, app, docs, team["id"])
    notes = [n["text"] for n in run["result"]["team"]["scratchpad"]]
    assert any("calculation: 14 * 2 = 28" in n for n in notes)


async def test_a_researcher_the_model_cannot_steer_falls_back_to_a_plain_search(client, app, docs):
    team = await create(client, docs, MINIMAL)
    use_llm(app, Scripted(react="I do not know what to do."))
    run = await run_team(client, app, docs, team["id"])
    assert any(
        s["kind"] == "research" and "search_collection" in s["summary"] for s in run["steps"]
    )
    assert run["result"]["citations"]


async def test_the_step_limit_bounds_the_researcher(client, app, docs):
    team = await create(
        client, docs, MINIMAL.replace("kind: researcher}", "kind: researcher, max_steps: 2}")
    )
    use_llm(
        app,
        Scripted(
            react={"action": "tool", "tool": "search_collection", "args": {"query": "refunds"}}
        ),
    )
    run = await run_team(client, app, docs, team["id"])
    assert len([s for s in run["steps"] if s["kind"] == "research"]) == 2


async def test_the_model_call_budget_applies_to_a_team(client, app, docs):
    team = await create(client, docs)
    use_llm(
        app,
        Scripted(
            react={"action": "tool", "tool": "search_collection", "args": {"query": "refunds"}}
        ),
    )
    run = await run_team(client, app, docs, team["id"], max_llm_calls=4)
    assert run["status"] == "done"
    assert any("cut short" in w for w in run["result"]["warnings"])


async def test_team_runs_are_checked_for_input_and_scoped_to_the_workspace(client, app, docs):
    team = await create(client, docs)
    r = await client.post(
        teams_url(docs, f"/{team['id']}/run"), json={"task": ""}, headers=docs["headers"]
    )
    assert r.status_code == 422
    r = await client.post(
        teams_url(docs, f"/{team['id']}/run"),
        json={"task": "x", "max_llm_calls": 1},
        headers=docs["headers"],
    )
    assert r.status_code == 422
    import uuid

    r = await client.post(
        teams_url(docs, f"/{uuid.uuid4()}/run"), json={"task": "x"}, headers=docs["headers"]
    )
    assert r.status_code == 404
