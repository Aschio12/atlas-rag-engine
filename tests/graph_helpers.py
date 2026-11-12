"""Helpers for the knowledge-graph tests: a collection with a graph, built from small documents."""

from answer_helpers import add_doc

TEAM = (
    "# Compiler Team\n\nGrace Hopper leads the Compiler Team at Kestrel Cloud. "
    "The Compiler Team builds the Kestrel Compiler. Kestrel Compiler targets Kestrel Runtime.\n"
)
COMPANY = (
    "# Company\n\nAda Lovelace works at Kestrel Cloud in Rotterdam. "
    "Kestrel Cloud Storage is a product of Kestrel Cloud. Kestrel Cloud sells Kestrel Runtime.\n"
)
GRAPH = {"enabled": True, "extractor": "heuristic", "min_community_size": 2}


async def graph_collection(client, space, name="graphed", graph=None, **body):
    r = await client.post(
        f"/v1/workspaces/{space['ws']}/collections",
        json={"name": name, "graph": graph or GRAPH, **body},
        headers=space["headers"],
    )
    assert r.status_code == 201, r.text
    cid = r.json()["id"]
    return cid, f"/v1/workspaces/{space['ws']}/collections/{cid}/documents"


def graph_url(space, cid, suffix=""):
    return f"/v1/workspaces/{space['ws']}/collections/{cid}/graph{suffix}"


async def build(client, app, space, **kw):
    """A graph collection holding the two documents, with communities built."""
    cid, url = await graph_collection(client, space, **kw)
    scoped = {**space, "url": url}
    team = await add_doc(client, app, scoped, TEAM, "team.md")
    company = await add_doc(client, app, scoped, COMPANY, "company.md")
    await app.state.graph_runner.rebuild(__import__("uuid").UUID(cid))
    return {**scoped, "cid": cid, "team": team, "company": company}
