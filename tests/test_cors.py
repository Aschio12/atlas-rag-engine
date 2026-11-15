"""Browser access: only the configured origins may call the API, and preflights need no login."""

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.db.base import Base
from app.main import create_app

STUDIO = "http://localhost:3000"


def settings(tmp_path, **over) -> Settings:
    values = {
        "_env_file": None, "app_env": "test", "database_url": "sqlite+aiosqlite:///:memory:",
        "llm_provider": "fake", "embed_provider": "fake", "vector_store": "memory",
        "jwt_secret": "t" * 40, "log_level": "WARNING", "storage_dir": str(tmp_path / "blobs"),
        "worker_enabled": False, "ocr_enabled": False,
    }  # fmt: skip
    return Settings(**{**values, **over})


async def call(tmp_path, method, path, origin, **over):
    app = create_app(settings(tmp_path, **over))
    async with app.state.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://api") as c:
            headers = {"Origin": origin}
            if method == "OPTIONS":
                headers |= {
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "authorization,content-type",
                }
            return await c.request(method, path, headers=headers)
    finally:
        await app.state.engine.dispose()


def test_the_allowed_origins_come_from_the_setting(tmp_path):
    assert settings(tmp_path).allowed_origins == []
    s = settings(tmp_path, cors_origins=" https://a.example.com/ , https://b.example.com,, ")
    assert s.allowed_origins == ["https://a.example.com", "https://b.example.com"]


def test_development_allows_the_studios_default_address_and_nothing_else(tmp_path):
    dev = settings(tmp_path, app_env="dev")
    assert dev.allowed_origins == [STUDIO, "http://127.0.0.1:3000"]
    assert settings(tmp_path, app_env="prod").allowed_origins == []


async def test_a_configured_origin_gets_the_headers_and_the_request_id_is_readable(tmp_path):
    r = await call(tmp_path, "GET", "/health", STUDIO, cors_origins=STUDIO)
    assert r.headers["access-control-allow-origin"] == STUDIO
    assert "x-request-id" in r.headers["access-control-expose-headers"]
    assert "access-control-allow-credentials" not in r.headers  # bearer tokens, no cookies


async def test_a_preflight_is_answered_without_a_token(tmp_path):
    r = await call(tmp_path, "OPTIONS", "/v1/auth/login", STUDIO, cors_origins=STUDIO)
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == STUDIO
    allowed = r.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed and "content-type" in allowed
    assert "POST" in r.headers["access-control-allow-methods"]


async def test_another_origin_gets_nothing(tmp_path):
    r = await call(tmp_path, "GET", "/health", "https://evil.example.com", cors_origins=STUDIO)
    assert r.status_code == 200 and "access-control-allow-origin" not in r.headers
    bad = await call(
        tmp_path, "OPTIONS", "/v1/auth/login", "https://evil.example.com", cors_origins=STUDIO
    )
    assert bad.status_code == 400  # a preflight from an origin that is not allowed


async def test_with_no_origins_configured_nothing_is_added(tmp_path):
    r = await call(tmp_path, "GET", "/health", STUDIO)
    assert r.status_code == 200 and "access-control-allow-origin" not in r.headers
