"""Community detection, summaries and the background rebuilds."""

import asyncio
import json
import uuid

import pytest
from answer_helpers import SpyLLM
from graph_helpers import build, graph_url

from app.db.models import Collection, KgEntity
from app.graph.communities import Group, detect, plain_summary, summarise
from app.graph.runner import GraphRunner
from app.providers.errors import ProviderError


def ids(n):
    return [uuid.UUID(int=i + 1) for i in range(n)]


def clique(nodes, weight=1.0):
    return [(a, b, weight) for i, a in enumerate(nodes) for b in nodes[i + 1 :]]


def test_densely_connected_entities_form_groups_and_a_bridge_does_not_merge_them():
    a, b = ids(8)[:4], ids(8)[4:]
    groups = detect([*clique(a), *clique(b), (a[0], b[0], 1.0)], min_size=3)
    finest = [set(g.entity_ids) for g in groups if g.level == 0]
    assert finest == [set(a), set(b)] or finest == [set(b), set(a)]


def test_small_groups_and_isolated_pairs_are_dropped():
    nodes = ids(7)
    edges = [*clique(nodes[:4]), (nodes[4], nodes[5], 1.0)]
    groups = detect(edges, min_size=3)
    assert all(len(g.entity_ids) >= 3 for g in groups)
    assert not any(nodes[4] in g.entity_ids for g in groups)
    assert [g.entity_ids for g in detect(edges, min_size=2) if nodes[4] in g.entity_ids]


def test_no_relations_means_no_communities_and_self_loops_are_ignored():
    n = ids(3)
    assert detect([]) == [] and detect([(n[0], n[0], 5.0)]) == []


def test_detection_is_deterministic():
    nodes = ids(12)
    edges = [*clique(nodes[:6]), *clique(nodes[6:]), (nodes[0], nodes[6], 0.5)]
    first = detect(edges)
    assert first == detect(list(reversed(edges)))
    assert all(isinstance(g, Group) for g in first)


def test_a_coarser_level_is_kept_when_clustering_finds_one():
    nodes = ids(16)
    blocks = [nodes[i : i + 4] for i in range(0, 16, 4)]
    edges = [e for b in blocks for e in clique(b)]
    edges += [(blocks[0][0], blocks[1][0], 1.0), (blocks[2][0], blocks[3][0], 1.0)]
    levels = {g.level for g in detect(edges, min_size=3)}
    assert 0 in levels and levels <= {0, 1}


def entity(name, mentions=1, kind="OTHER", description=""):
    return KgEntity(
        id=uuid.uuid4(), name=name, type=kind, mention_count=mentions, description=description
    )


def test_a_plain_summary_lists_the_main_entities_and_relations():
    title, summary = plain_summary(
        [entity("Minor"), entity("Kestrel Cloud", 5), entity("Ada", 3)],
        [("Ada", "works at", "Kestrel Cloud")],
    )
    assert (
        title.startswith("Kestrel Cloud / Ada")
        and "Main entities: Kestrel Cloud, Ada, Minor." in summary
    )
    assert "Ada works at Kestrel Cloud" in summary


async def test_the_model_writes_a_summary_when_it_gives_a_usable_one():
    reply = json.dumps({"title": "The platform", "summary": "Kestrel Cloud is a platform."})
    title, summary, how = await summarise(SpyLLM(reply=reply), [entity("Kestrel Cloud")], [])
    assert (title, summary, how) == ("The platform", "Kestrel Cloud is a platform.", "model")


@pytest.mark.parametrize("bad", ["nope", "{}", '{"title": "", "summary": "x"}', "{broken"])
async def test_an_unusable_model_reply_falls_back_to_the_listing(bad):
    title, summary, how = await summarise(SpyLLM(reply=bad), [entity("Kestrel Cloud")], [])
    assert how == "listing" and "Kestrel Cloud" in summary


async def test_a_model_outage_falls_back_to_the_listing():
    class Down(SpyLLM):
        async def complete(self, messages, **kw):
            raise ProviderError("llm", "down")

    assert (await summarise(Down(), [entity("A")], []))[2] == "listing"
    assert (await summarise(None, [entity("A")], []))[2] == "listing"


# ---- the runner -----------------------------------------------------------------------------


async def test_a_burst_of_changes_causes_one_rebuild(client, app, space):
    g = await build(client, app, space)
    cid = uuid.UUID(g["cid"])
    runner = GraphRunner(
        app.state.sessionmaker, app.state.providers, app.state.settings, debounce_s=0.05
    )
    calls = []
    original = runner.rebuild

    async def counting(collection_id):
        calls.append(collection_id)
        return await original(collection_id)

    runner.rebuild = counting
    for _ in range(5):
        runner.schedule(cid)
    await runner.wait()
    assert calls == [cid]
    await runner.shutdown()


async def test_a_rebuild_clears_the_stale_flag_and_records_when_it_ran(client, app, space):
    g = await build(client, app, space)
    summary = (await client.get(graph_url(g, g["cid"]), headers=g["headers"])).json()
    assert summary["state"]["status"] == "ready" and summary["state"]["stale"] is False
    assert summary["state"]["built_at"] and summary["state"]["communities"] >= 1


async def test_a_failed_rebuild_is_recorded_in_the_collections_state(
    client, app, space, monkeypatch
):
    g = await build(client, app, space)
    runner = GraphRunner(app.state.sessionmaker, app.state.providers, app.state.settings)

    async def boom(*a, **kw):
        raise RuntimeError("clustering bug")

    monkeypatch.setattr("app.graph.runner.rebuild_communities", boom)
    with pytest.raises(RuntimeError):
        await runner.rebuild(uuid.UUID(g["cid"]))
    async with app.state.sessionmaker() as s:
        state = (await s.get(Collection, uuid.UUID(g["cid"]))).graph_state
    assert state["status"] == "failed" and state["error"] == "RuntimeError"


async def test_rebuilding_a_missing_or_graphless_collection_does_nothing(client, app, space):
    runner = GraphRunner(app.state.sessionmaker, app.state.providers, app.state.settings)
    assert await runner.rebuild(uuid.uuid4()) == {}
    plain = (
        await client.post(
            f"/v1/workspaces/{space['ws']}/collections",
            json={"name": "p"},
            headers=space["headers"],
        )
    ).json()["id"]
    assert await runner.rebuild(uuid.UUID(plain)) == {}


async def test_two_rebuilds_of_one_collection_never_overlap(client, app, space, monkeypatch):
    g = await build(client, app, space)
    runner = GraphRunner(app.state.sessionmaker, app.state.providers, app.state.settings)
    running, peak = 0, 0

    async def slow(*a, **kw):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.03)
        running -= 1
        return {"communities": 0}

    monkeypatch.setattr("app.graph.runner.rebuild_communities", slow)
    cid = uuid.UUID(g["cid"])
    await asyncio.gather(runner.rebuild(cid), runner.rebuild(cid), runner.rebuild(cid))
    assert peak == 1
