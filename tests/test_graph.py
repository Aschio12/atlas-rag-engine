"""The knowledge graph end to end: extraction while ingesting, resolution across documents,
cleanup, communities, graph search and its fusion with the other retrieval channels."""

import json
import uuid

import pytest
from answer_helpers import SpyLLM, add_doc, use_llm
from graph_helpers import TEAM, build, graph_collection, graph_url
from search_helpers import find
from sqlalchemy import func, select

from app.db.models import Document, KgCommunity, KgEntity, KgEvidence, KgMention, KgRelation
from app.graph.vectors import graph_collection as graph_vectors


async def count(app, model):
    async with app.state.sessionmaker() as s:
        return (await s.execute(select(func.count()).select_from(model))).scalar_one()


async def get(client, space, path, **params):
    r = await client.get(
        graph_url(space, space["cid"], path), params=params, headers=space["headers"]
    )
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
async def g(client, app, space):
    return await build(client, app, space)


async def test_entities_and_relations_are_extracted_while_ingesting(client, app, g):
    summary = await get(client, g, "")
    assert (
        summary["config"]["enabled"] is True
        and summary["entities"] >= 6
        and summary["relations"] >= 4
    )
    names = {e["name"] for e in await get(client, g, "/entities", limit=100)}
    assert {"Kestrel Cloud", "Grace Hopper", "Compiler Team", "Ada Lovelace", "Rotterdam"} <= names
    assert await count(app, KgMention) > 0 and await count(app, KgEvidence) > 0
    docs = (await client.get(g["url"], headers=g["headers"])).json()["items"]
    graph_meta = next(d for d in docs if d["title"] == "team")["metadata"]["graph"]
    assert (
        graph_meta["extractor"] == "heuristic"
        and graph_meta["entities"] >= 3
        and graph_meta["truncated"] is False
    )


async def test_the_same_entity_in_two_documents_is_one_node(client, app, g):
    kestrel = [
        e
        for e in await get(client, g, "/entities", q="kestrel cloud")
        if e["name"] == "Kestrel Cloud"
    ]
    assert len(kestrel) == 1 and kestrel[0]["mention_count"] >= 2
    async with app.state.sessionmaker() as s:
        docs = (
            (
                await s.execute(
                    select(KgMention.document_id).where(
                        KgMention.entity_id == uuid.UUID(kestrel[0]["id"])
                    )
                )
            )
            .scalars()
            .all()
        )
    assert len(set(docs)) == 2  # mentioned in both documents


async def test_an_entity_shows_its_relations_and_the_passages_that_mention_it(client, g):
    (grace,) = [e for e in await get(client, g, "/entities", q="grace hopper")]
    detail = await get(client, g, f"/entities/{grace['id']}")
    assert any(
        r["source"] == "Grace Hopper" or r["target"] == "Grace Hopper" for r in detail["relations"]
    )
    assert (
        detail["mentions"]
        and "Grace Hopper" in detail["mentions"][0]["excerpt"]
        and detail["mentions"][0]["title"] == "team"
    )
    missing = await client.get(
        graph_url(g, g["cid"], f"/entities/{uuid.uuid4()}"), headers=g["headers"]
    )
    assert missing.status_code == 404


async def test_entities_can_be_filtered_by_name_and_type_and_paged(client, g):
    assert [e["name"] for e in await get(client, g, "/entities", q="rotterdam")] == ["Rotterdam"]
    assert await get(client, g, "/entities", q="zzzz") == []
    assert (
        await get(client, g, "/entities", type="PERSON") == []
    )  # the heuristic does not know types
    first = await get(client, g, "/entities", limit=2)
    second = await get(client, g, "/entities", limit=2, offset=2)
    assert len(first) == 2 and {e["id"] for e in first}.isdisjoint({e["id"] for e in second})
    counts = [e["mention_count"] for e in await get(client, g, "/entities", limit=100)]
    assert counts == sorted(counts, reverse=True)


async def test_deleting_a_document_removes_what_only_it_contributed(client, app, g):
    before = await get(client, g, "")
    r = await client.delete(f"{g['url']}/{g['team']}", headers=g["headers"])
    assert r.status_code == 204
    names = {e["name"] for e in await get(client, g, "/entities", limit=100)}
    assert "Grace Hopper" not in names and "Compiler Team" not in names  # only the team document
    assert "Kestrel Cloud" in names and "Ada Lovelace" in names  # the company document remains
    after = await get(client, g, "")
    assert after["entities"] < before["entities"]
    async with app.state.sessionmaker() as s:
        orphans = (
            await s.execute(
                select(func.count())
                .select_from(KgEntity)
                .where(~select(KgMention).where(KgMention.entity_id == KgEntity.id).exists())
            )
        ).scalar_one()
    assert orphans == 0


async def test_reindexing_a_document_replaces_its_graph_without_duplicates(client, app, g):
    before = await get(client, g, "")
    base = f"/v1/workspaces/{g['ws']}/collections/{g['cid']}"
    r = await client.post(f"{base}/documents/{g['team']}/reindex", headers=g["headers"])
    assert r.status_code in (200, 202), r.text
    while await app.state.worker.run_once():
        pass
    after = await get(client, g, "")
    assert (after["entities"], after["relations"]) == (before["entities"], before["relations"])


async def test_communities_group_connected_entities_with_summaries(client, app, g):
    communities = await get(client, g, "/communities")
    assert communities and all(c["title"] and c["summary"] and c["size"] >= 2 for c in communities)
    assert {c["level"] for c in communities} <= {0, 1}
    assert any("Kestrel" in c["summary"] for c in communities)
    summary = await get(client, g, "")
    assert summary["communities"] == len(communities) and summary["state"]["stale"] is False
    assert summary["state"]["status"] == "ready"


async def test_the_rebuild_endpoint_is_admin_only_and_needs_a_graph(client, app, g, space):
    from answer_helpers import add_member

    from app.db.models import Role

    member = await add_member(client, app, space, "mia@example.com", Role.MEMBER)
    url = graph_url(g, g["cid"], "/rebuild")
    assert (await client.post(url, headers=member["headers"])).status_code == 403
    again = await client.post(url, headers=g["headers"])
    assert again.status_code == 200 and again.json()["communities"] >= 1
    plain = (
        await client.post(
            f"/v1/workspaces/{g['ws']}/collections", json={"name": "plain"}, headers=g["headers"]
        )
    ).json()["id"]
    r = await client.post(graph_url(g, plain, "/rebuild"), headers=g["headers"])
    assert r.status_code == 400 and "no knowledge graph" in r.json()["detail"]


async def graph_search(client, g, query, mode="dual", **kw):
    r = await client.post(
        graph_url(g, g["cid"], "/search"),
        json={"query": query, "mode": mode, **kw},
        headers=g["headers"],
    )
    assert r.status_code == 200, r.text
    return r.json()


async def test_local_search_follows_the_entities_the_question_names(client, g):
    out = await graph_search(client, g, "Who leads the Compiler Team?", "local")
    assert out["chunks"] and out["chunks"][0]["title"] == "team"
    assert "Grace Hopper" in out["chunks"][0]["excerpt"]
    assert any(e["name"] == "Compiler Team" and e["seed"] for e in out["entities"])
    assert any("Compiler Team" in why for why in out["chunks"][0]["reasons"])
    assert out["relations"]


async def test_local_search_reaches_neighbours_through_relations(client, g):
    one = await graph_search(client, g, "Kestrel Compiler", "local", hops=1)
    names = {e["name"] for e in one["entities"]}
    assert "Kestrel Compiler" in names and {"Compiler Team", "Kestrel Runtime"} & names
    assert any(not e["seed"] for e in one["entities"])  # a neighbour, not matched directly


async def test_global_search_starts_from_community_summaries(client, g):
    out = await graph_search(client, g, "Kestrel Cloud products and teams", "global")
    assert out["communities"] and out["communities"][0]["summary"] and out["chunks"]
    assert any("covers the topic" in why for c in out["chunks"] for why in c["reasons"])


async def test_dual_search_merges_specific_and_general_keywords(client, g):
    out = await graph_search(client, g, "How is Grace Hopper connected to Kestrel Runtime?", "dual")
    assert out["chunks"] and out["notes"][0].startswith("keywords (heuristic)")
    assert "Grace Hopper" in out["notes"][0]
    assert {c["title"] for c in out["chunks"]} <= {"team", "company"}
    scores = [c["score"] for c in out["chunks"]]
    assert scores == sorted(scores, reverse=True)


async def test_dual_search_uses_the_models_keywords_when_it_gives_good_ones(client, app, g):
    use_llm(
        app, SpyLLM(reply=json.dumps({"low_level": ["Grace Hopper"], "high_level": ["compiler"]}))
    )
    out = await graph_search(client, g, "tell me about her work", "dual")
    assert out["notes"][0].startswith("keywords (model)") and out["chunks"][0]["title"] == "team"


async def test_a_search_with_no_entity_match_says_so(client, g):
    out = await graph_search(client, g, "zzzyx qqqqw", "local")
    assert out["chunks"] == [] and out["notes"] == ["no entity matched the question"]


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "x", "mode": "psychic"},
        {"query": "x", "hops": 4},
        {"query": "x", "limit": 0},
    ],
)
async def test_graph_search_validates_its_request(client, g, body):
    r = await client.post(graph_url(g, g["cid"], "/search"), json=body, headers=g["headers"])
    assert r.status_code == 422


async def test_a_collection_without_a_graph_has_nothing_to_search(client, g):
    plain = (
        await client.post(
            f"/v1/workspaces/{g['ws']}/collections", json={"name": "plain"}, headers=g["headers"]
        )
    ).json()["id"]
    r = await client.post(graph_url(g, plain, "/search"), json={"query": "x"}, headers=g["headers"])
    assert r.status_code == 400
    summary = (await client.get(graph_url(g, plain), headers=g["headers"])).json()
    assert summary["config"]["enabled"] is False and summary["entities"] == 0


# ---- fusion with the normal retrieval -----------------------------------------------------------


async def test_the_graph_is_a_retrieval_channel_fused_with_dense_and_sparse(client, g):
    q = "Who leads the Compiler Team?"
    plain = await find(client, g, q, mode="hybrid", top_k=5)
    with_graph = await find(
        client, g, q, mode="hybrid", top_k=5, graph={"enabled": True, "mode": "local"}
    )
    assert all("graph" not in h["scores"] for h in plain["hits"])
    top = with_graph["hits"][0]
    assert "Grace Hopper" in top["text"] and {"dense", "sparse", "graph", "rrf"} <= set(
        top["scores"]
    )
    assert any(r.startswith("graph:") and "Compiler Team" in r for r in top["reasons"])
    stages = {s["name"]: s for s in with_graph["trace"]["stages"]}
    assert stages["graph_search"]["details"]["mode"] == "local"
    assert stages["fusion"]["details"]["list_sizes"]["graph"] >= 1


async def test_graph_channel_results_respect_metadata_filters(client, app, g):
    allowed = await find(
        client,
        g,
        "Compiler Team",
        mode="hybrid",
        top_k=10,
        graph={"enabled": True, "mode": "local"},
        filters=[{"field": "document_id", "op": "eq", "value": g["company"]}],
    )
    assert {h["document_id"] for h in allowed["hits"]} == {g["company"]}
    assert all("graph" not in h["scores"] or "Compiler" not in h["text"] for h in allowed["hits"])


async def test_graph_weight_zero_ignores_the_graph_ranking(client, g):
    q = "Who leads the Compiler Team?"
    a = await find(
        client, g, q, mode="hybrid", top_k=5, graph={"enabled": True}, fusion={"graph_weight": 0}
    )
    b = await find(client, g, q, mode="hybrid", top_k=5)
    assert [h["chunk_id"] for h in a["hits"]][:2] == [h["chunk_id"] for h in b["hits"]][:2]


async def test_collections_without_a_graph_are_skipped_silently(client, app, space):
    await add_doc(client, app, space)
    out = await find(client, space, "refunds", mode="hybrid", graph={"enabled": True})
    stage = next(s for s in out["trace"]["stages"] if s["name"] == "graph_search")
    assert stage["details"]["collections"] == {} and out["hits"]


# ---- the llm extractor and cleanup --------------------------------------------------------------


async def test_the_llm_extractor_builds_the_graph_from_the_models_json(client, app, space):
    reply = json.dumps(
        {
            "entities": [
                {"name": "Atlas", "type": "PRODUCT", "description": "A RAG platform"},
                {"name": "Qdrant", "type": "PRODUCT"},
            ],
            "relations": [
                {"source": "Atlas", "target": "Qdrant", "predicate": "stores vectors in"}
            ],
        }
    )
    use_llm(app, SpyLLM(reply=reply))
    cid, url = await graph_collection(client, space, "llm", {"enabled": True, "extractor": "llm"})
    await add_doc(
        client,
        app,
        {**space, "url": url},
        "# Notes\n\nAtlas stores vectors in Qdrant for search.\n",
        "n.md",
    )
    g = {**space, "cid": cid}
    entities = {e["name"]: e for e in await get(client, g, "/entities")}
    assert (
        entities["Atlas"]["type"] == "PRODUCT"
        and entities["Atlas"]["description"] == "A RAG platform"
    )
    detail = await get(client, g, f"/entities/{entities['Atlas']['id']}")
    assert [(r["source"], r["predicate"], r["target"]) for r in detail["relations"]] == [
        ("Atlas", "stores vectors in", "Qdrant")
    ]


async def test_deleting_the_collection_drops_the_graph_and_its_vectors(client, app, g):
    store = app.state.providers.vector_store
    name = graph_vectors(uuid.UUID(g["cid"]))
    assert await store.count(name) > 0
    r = await client.delete(
        f"/v1/workspaces/{g['ws']}/collections/{g['cid']}", headers=g["headers"]
    )
    assert r.status_code == 204
    assert await store.count(name) == 0
    for model in (KgEntity, KgRelation, KgMention, KgEvidence, KgCommunity):
        assert await count(app, model) == 0


async def test_a_graph_failure_never_hides_a_document(client, app, space, monkeypatch):
    async def boom(*a, **kw):
        raise RuntimeError("extractor bug")

    monkeypatch.setattr("app.graph.stage.apply_extractions", boom)
    cid, url = await graph_collection(client, space, "fragile")
    scoped = {**space, "url": url}
    r = await client.post(
        url, files={"file": ("a.md", TEAM.encode(), "text/markdown")}, headers=space["headers"]
    )
    assert r.status_code == 201
    while await app.state.worker.run_once():
        pass
    async with app.state.sessionmaker() as s:
        doc = (await s.execute(select(Document))).scalars().first()
    # the job may be retrying the graph stage, but the document is already searchable
    out = await find(client, {**scoped, "ws": space["ws"]}, "Compiler Team", mode="hybrid")
    assert out["hits"]
    assert doc is not None
