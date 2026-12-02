"""Multi-tenancy (Phase 10.1): nothing in one workspace is reachable from another.

The sweep walks every workspace route in the API's own description, so a new route is covered
the day it is added.
"""

import re
import uuid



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
