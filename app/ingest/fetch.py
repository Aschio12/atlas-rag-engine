"""Fetching a user-supplied URL safely (Phase 2.1).

A server that fetches arbitrary URLs is an SSRF vector: without care a user can make it read
cloud metadata endpoints (169.254.169.254), localhost admin ports or private-network services.
Defences, all enforced here:

* only http/https, no credentials in the URL;
* the host is resolved and **every** address must be globally routable (loopback, private,
  link-local, multicast, reserved and shared ranges are refused);
* redirects are followed manually (max 5) and each hop is re-validated;
* the body is streamed with a hard size cap and an overall timeout;
* proxies/netrc from the environment are ignored.

The connection goes to the address that was checked (`GuardedTransport`), so a DNS server that
changes its answer between the check and the connection gains nothing.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

import httpx

MAX_REDIRECTS = 5
USER_AGENT = "AtlasBot/0.1 (+https://github.com/Aschio12/atlas-rag-engine)"

Resolver = Callable[[str, int], Awaitable[list[str]]]


class FetchError(Exception):
    """The URL cannot be fetched. `blocked` means it was refused by policy, not a network fault."""

    def __init__(self, message: str, *, blocked: bool = False, status: int | None = None):
        super().__init__(message)
        self.blocked = blocked
        self.status = status  # the remote server's HTTP status, when it answered with an error


@dataclass(frozen=True)
class Fetched:
    url: str  # final URL after redirects, without fragment
    data: bytes
    content_type: str | None
    filename: str | None


async def system_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise FetchError(f"Could not resolve host '{host}'") from None
    return sorted({info[4][0] for info in infos})


def _is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def validate_url(
    url: str, *, allow_private: bool = False, resolver: Resolver = system_resolver
) -> httpx.URL:
    if len(url) > 2000:
        raise FetchError("The URL is too long", blocked=True)
    try:
        parsed = urlsplit(url.strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise FetchError("The URL is not valid", blocked=True) from None
    if parsed.scheme not in ("http", "https") or not host:
        raise FetchError("Only http:// and https:// URLs are supported", blocked=True)
    if parsed.username or parsed.password:
        raise FetchError("URLs with embedded credentials are not allowed", blocked=True)
    port = port or (443 if parsed.scheme == "https" else 80)

    if not allow_private:
        try:
            addresses = [str(ipaddress.ip_address(host))]  # an IP literal needs no lookup
        except ValueError:
            addresses = await resolver(host, port)
        if not addresses or not all(_is_public(a) for a in addresses):
            raise FetchError(
                "That address is not allowed: it points to a private or internal network",
                blocked=True,
            )
    return httpx.URL(url.strip()).copy_with(fragment=None)


_DISPOSITION_NAME = re.compile(r"""filename\*?=(?:UTF-8'')?"?([^";]+)"?""", re.IGNORECASE)


def _filename(url: httpx.URL, disposition: str | None) -> str | None:
    if disposition and (m := _DISPOSITION_NAME.search(disposition)):
        return unquote(m.group(1)).strip() or None
    last = url.path.rstrip("/").rsplit("/", 1)[-1]
    return unquote(last) or None


class GuardedTransport(httpx.AsyncBaseTransport):
    """Connects to the very address that was checked.

    Checking a name and then letting the client look it up again leaves a gap: a hostile DNS
    server can answer with a public address first and a private one second ("DNS rebinding").
    This resolves once per request, refuses anything not public, and connects to that address,
    keeping the name for the Host header and the TLS certificate check.
    """

    def __init__(
        self, resolver: Resolver = system_resolver, inner: httpx.AsyncBaseTransport | None = None
    ):
        self._resolver = resolver
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        try:
            addresses = [str(ipaddress.ip_address(host))]
        except ValueError:
            port = request.url.port or (443 if request.url.scheme == "https" else 80)
            addresses = await self._resolver(host, port)
        if not addresses or not all(_is_public(a) for a in addresses):
            raise FetchError(
                "That address is not allowed: it points to a private or internal network",
                blocked=True,
            )
        request.extensions = {**request.extensions, "sni_hostname": host}
        url = request.url  # the Host header is already set from it
        # IPv4 first (many machines have no IPv6 route), then the next one if it cannot connect
        *others, last = sorted(addresses, key=lambda a: ":" in a)
        for address in others:
            request.url = url.copy_with(host=address)
            try:
                return await self._inner.handle_async_request(request)
            except httpx.ConnectError:
                continue
        request.url = url.copy_with(host=last)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


async def fetch_url(
    url: str,
    *,
    max_bytes: int,
    timeout_s: float = 15.0,
    allow_private: bool = False,
    resolver: Resolver = system_resolver,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Fetched:
    if transport is None and not allow_private:
        transport = GuardedTransport(resolver)
    try:
        return await asyncio.wait_for(
            _fetch(url, max_bytes, timeout_s, allow_private, resolver, transport),
            timeout=timeout_s * 2,
        )
    except TimeoutError:
        raise FetchError("The remote server took too long to respond") from None


async def _fetch(url, max_bytes, timeout_s, allow_private, resolver, transport) -> Fetched:
    current = await validate_url(url, allow_private=allow_private, resolver=resolver)
    async with httpx.AsyncClient(
        timeout=timeout_s,
        follow_redirects=False,
        trust_env=False,
        transport=transport,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/*,application/pdf,*/*;q=0.5"},
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            try:
                async with client.stream("GET", current) as resp:
                    if resp.is_redirect:
                        location = resp.headers.get("location")
                        if not location:
                            raise FetchError("The remote server sent an invalid redirect")
                        target = str(current.join(location))
                        current = await validate_url(
                            target, allow_private=allow_private, resolver=resolver
                        )
                        continue
                    if resp.status_code >= 400:
                        raise FetchError(
                            f"The remote server answered with HTTP {resp.status_code}",
                            status=resp.status_code,
                        )
                    declared = resp.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > max_bytes:
                        raise FetchError(_too_big(max_bytes))
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        buf += chunk
                        if len(buf) > max_bytes:
                            raise FetchError(_too_big(max_bytes))
                    return Fetched(
                        url=str(current),
                        data=bytes(buf),
                        content_type=resp.headers.get("content-type"),
                        filename=_filename(current, resp.headers.get("content-disposition")),
                    )
            except httpx.TimeoutException:
                raise FetchError("The remote server took too long to respond") from None
            except httpx.HTTPError as e:
                raise FetchError(f"Could not fetch the URL ({type(e).__name__})") from None
        raise FetchError(f"Too many redirects (more than {MAX_REDIRECTS})")


def _too_big(limit: int) -> str:
    return f"The remote file is larger than the {limit // (1024 * 1024)} MB limit"
