"""Load the sample corpus and golden set into the configured database.

It goes through the real HTTP API, in this process: the same validation, quotas and ingestion a
user would get. It is safe to run again, so `docker compose up` can run it on every start:
what is already there is left alone, and documents that failed are tried again.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import select

from app.core.config import Settings
from app.db.models import Role, User, WorkspaceMember
from app.eval import golden
from app.eval.scratch import SUFFIXES, corpus_files
from app.eval.suite import Suite
from app.main import create_app

DEFAULT_PASSWORD = "demo-pass-123"
WORKSPACE = {"name": "Kestrel demo", "slug": "kestrel-demo"}
COLLECTION = "Kestrel docs"


@dataclass(frozen=True)
class SeedResult:
    workspace: str
    documents: int
    questions: int


def _seeding(settings: Settings) -> Settings:
    """The server's settings, minus the limits that apply to people using it."""
    return settings.model_copy(
        update={
            "registration_open": True,
            "workspace_creation_open": True,
            "rate_limit_per_minute": 0,
            "login_attempts_per_5min": 0,
            "quota_documents": 0,
            "quota_storage_mb": 0,
            "automation_enabled": False,
        }
    )


def _ok(response: Response) -> Response:
    if response.is_error:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(f"{response.request.method} {response.request.url.path}: {detail}")
    return response


async def _account(client: AsyncClient, email: str, password: str) -> None:
    created = await client.post("/v1/auth/register", json={"email": email, "password": password})
    if created.status_code != 409:  # already there
        _ok(created)


async def seed(
    settings: Settings,
    suite: Suite,
    *,
    email: str,
    password: str,
    visitor_email: str | None = None,
    visitor_password: str | None = None,
    say: Callable[[str], None] = print,
    timeout_s: float = 1800.0,
) -> SeedResult:
    app = create_app(_seeding(settings))
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://atlas") as client:
            await _account(client, email, password)
            login = await client.post("/v1/auth/login", json={"email": email, "password": password})
            if login.status_code == 401:
                raise RuntimeError(f"{email} already exists with a different password")
            client.headers["Authorization"] = f"Bearer {_ok(login).json()['access_token']}"

            base = f"/v1/workspaces/{await _workspace(client)}"
            documents = await _documents(
                app, client, f"{base}/collections/{await _collection(client, base)}", suite,
                say, timeout_s,
            )  # fmt: skip
            questions = await _golden_set(client, base, suite)
            if visitor_email and visitor_password:
                await _account(client, visitor_email, visitor_password)
                await _add_viewer(app, base.rsplit("/", 1)[1], visitor_email)
        return SeedResult(WORKSPACE["name"], documents, questions)
    finally:
        await app.state.providers.aclose()
        await app.state.engine.dispose()


async def _workspace(client: AsyncClient) -> str:
    mine = _ok(await client.get("/v1/workspaces", params={"limit": 100})).json()["items"]
    for row in mine:
        if row["slug"] == WORKSPACE["slug"]:
            return row["id"]
    return _ok(await client.post("/v1/workspaces", json=WORKSPACE)).json()["id"]


async def _collection(client: AsyncClient, base: str) -> str:
    rows = _ok(await client.get(f"{base}/collections", params={"limit": 100})).json()["items"]
    for row in rows:
        if row["name"] == COLLECTION:
            return row["id"]
    body = {"name": COLLECTION, "description": "Made-up product documentation, for trying Atlas."}
    return _ok(await client.post(f"{base}/collections", json=body)).json()["id"]


async def _documents(app, client, collection: str, suite: Suite, say, timeout_s: float) -> int:
    url = f"{collection}/documents"

    async def listing() -> list[dict]:
        return _ok(await client.get(url, params={"limit": 100})).json()["items"]

    present = {}
    for row in await listing():
        if row["status"] == "failed":
            _ok(await client.delete(f"{url}/{row['id']}"))
        else:
            present[row["title"]] = row
    files = corpus_files(suite.corpus)
    for path in files:
        if path.stem in present:
            continue
        upload = {"file": (path.name, path.read_bytes(), SUFFIXES[path.suffix.lower()])}
        _ok(await client.post(url, files=upload, data={"title": path.stem}))

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    reported = -1
    while True:
        busy = await app.state.worker.run_once()  # the api's own worker may take some of these
        rows = await listing()
        failed = [r["title"] for r in rows if r["status"] == "failed"]
        if failed:
            raise RuntimeError(
                f"could not index {', '.join(failed)}: is the model provider running? "
                "(open the document in Studio, or the jobs list, for the error)"
            )
        ready = sum(r["status"] == "ready" for r in rows)
        if ready != reported:
            say(f"  indexed {ready}/{len(rows)} documents")
            reported = ready
        if ready == len(rows):
            return ready
        if loop.time() > deadline:
            raise RuntimeError(f"only {ready}/{len(rows)} documents were indexed in time")
        if not busy:
            await asyncio.sleep(1)


async def _golden_set(client: AsyncClient, base: str, suite: Suite) -> int:
    rows = _ok(await client.get(f"{base}/eval/sets")).json()
    for row in rows:
        if row["name"] == suite.name:
            return len(suite.items)
    body = {
        "name": suite.name,
        "description": suite.description.strip()[:2000],
        "jsonl": golden.dump_lines(suite.items),
    }
    _ok(await client.post(f"{base}/eval/sets", json=body))
    return len(suite.items)


async def _add_viewer(app, workspace_id: str, email: str) -> None:
    async with app.state.sessionmaker() as session:
        user_id = (
            await session.execute(select(User.id).where(User.email == email.strip().lower()))
        ).scalar_one()
        workspace = uuid.UUID(workspace_id)
        member = await session.execute(
            select(WorkspaceMember.id).where(
                WorkspaceMember.workspace_id == workspace, WorkspaceMember.user_id == user_id
            )
        )
        if member.first() is None:
            session.add(WorkspaceMember(workspace_id=workspace, user_id=user_id, role=Role.VIEWER))
            await session.commit()
