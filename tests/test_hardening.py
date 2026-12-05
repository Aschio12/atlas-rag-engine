"""Security hardening (Phase 10.3)."""

import httpx
import pytest

from app.core import secrets_box
from app.core.config import Settings
from app.ingest.fetch import FetchError, GuardedTransport


def test_secrets_are_encrypted_and_old_values_still_read(settings):
    sealed = secrets_box.seal("https://hooks.example/SECRET", settings)
    assert "SECRET" not in sealed
    assert secrets_box.unseal(sealed, settings) == "https://hooks.example/SECRET"
    assert secrets_box.unseal("https://plain.example", settings) == "https://plain.example"
    other = settings.model_copy(update={"jwt_secret": type(settings.jwt_secret)("x" * 40)})
    with pytest.raises(secrets_box.SecretUnreadable):
        secrets_box.unseal(sealed, other)


async def test_responses_carry_security_headers_and_big_bodies_are_refused(client, space):
    r = await client.get(f"/v1/workspaces/{space['ws']}", headers=space["headers"])
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["cache-control"] == "no-store"
    big = await client.post("/v1/auth/login", content=b"{}", headers={"content-length": str(10**9)})
    assert big.status_code == 413


def test_cors_refuses_a_wildcard():
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings(_env_file=None, app_env="test", llm_provider="fake", cors_origins="*")


async def test_the_connection_goes_to_the_checked_address():
    answers = [["93.184.216.34"], ["127.0.0.1"]]  # a rebinding DNS server
    seen = []

    async def resolver(host, port):
        return answers.pop(0)

    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    async with httpx.AsyncClient(transport=GuardedTransport(resolver, inner)) as client:
        await client.get("https://docs.example.com/page")
        with pytest.raises(FetchError):
            await client.get("https://docs.example.com/page")
    assert len(seen) == 1
    assert seen[0].url.host == "93.184.216.34"
    assert seen[0].headers["host"] == "docs.example.com"
    assert seen[0].extensions["sni_hostname"] == "docs.example.com"


async def test_ipv4_is_tried_first_and_a_dead_address_is_skipped():
    tried = []

    async def resolver(host, port):
        return ["2606:2800:220::1", "93.184.216.34", "93.184.216.35"]

    def serve(request):
        tried.append(request.url.host)
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectError("unreachable", request=request)
        return httpx.Response(200)

    transport = GuardedTransport(resolver, httpx.MockTransport(serve))
    async with httpx.AsyncClient(transport=transport) as client:
        assert (await client.get("https://docs.example.com/")).status_code == 200
    assert tried == ["93.184.216.34", "93.184.216.35"]
