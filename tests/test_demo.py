"""The demo seeder and the switches a public demo needs (Phase 11)."""

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.db.base import Base
from app.demo.seed import seed
from app.eval.suite import load_suite
from app.main import create_app

SUITE = Path(__file__).resolve().parents[1] / "benchmarks" / "suites" / "kestrel-docs"


def settings(tmp_path: Path, **extra) -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'demo.db'}",
        storage_dir=str(tmp_path / "blobs"),
        llm_provider="fake",
        embed_provider="fake",
        vector_store="memory",
        worker_enabled=False,
        automation_enabled=False,
        **extra,
    )


@pytest.fixture
async def demo_settings(tmp_path):
    config = settings(tmp_path, registration_open=False, workspace_creation_open=False)
    app = create_app(config)
    async with app.state.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await app.state.engine.dispose()
    return config


async def test_seed_loads_everything_once_and_makes_a_read_only_visitor(demo_settings):
    suite = load_suite(SUITE)
    accounts = {
        "email": "owner@example.com",
        "password": "owner-pass-123",
        "visitor_email": "visitor@example.com",
        "visitor_password": "visitor-pass-123",
        "say": lambda _: None,
    }
    first = await seed(demo_settings, suite, **accounts)
    again = await seed(demo_settings, suite, **accounts)
    assert first == again
    assert first.documents == 12 and first.questions == len(suite.items)

    # the server itself stays closed, and the visitor can read but not change anything
    app = create_app(demo_settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        closed = await client.post(
            "/v1/auth/register", json={"email": "new@example.com", "password": "password-123"}
        )
        assert closed.status_code == 403
        login = await client.post(
            "/v1/auth/login",
            json={"email": "visitor@example.com", "password": "visitor-pass-123"},
        )
        client.headers["Authorization"] = f"Bearer {login.json()['access_token']}"
        [workspace] = (await client.get("/v1/workspaces")).json()["items"]
        assert workspace["role"] == "viewer"
        assert (await client.post("/v1/workspaces", json={"name": "mine"})).status_code == 403
        made = await client.post(
            f"/v1/workspaces/{workspace['id']}/collections", json={"name": "mine"}
        )
        assert made.status_code == 403
    await app.state.engine.dispose()


async def test_seed_refuses_another_persons_account(demo_settings):
    suite = load_suite(SUITE)
    await seed(
        demo_settings, suite, email="a@example.com", password="password-123", say=lambda _: None
    )
    with pytest.raises(RuntimeError, match="different password"):
        await seed(demo_settings, suite, email="a@example.com", password="wrong-pass-123")
