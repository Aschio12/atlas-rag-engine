"""Security headers and a ceiling on request bodies (Phase 10.3), as pure ASGI middleware."""

from __future__ import annotations

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.errors import PayloadTooLarge

# room for multipart framing and the other form fields around the largest upload
OVERHEAD_BYTES = 1024 * 1024
FRAMEABLE = "/widget/"  # the embeddable chat sets its own frame-ancestors


class HardeningMiddleware:
    def __init__(self, app: ASGIApp, *, max_body_bytes: int, https: bool = False):
        self.app = app
        self.max_body = max_body_bytes + OVERHEAD_BYTES
        self.https = https

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        declared = next((v for k, v in scope["headers"] if k == b"content-length"), b"")
        if declared.isdigit() and int(declared) > self.max_body:
            refusal = JSONResponse(
                {"title": "Payload too large", "status": 413, "detail": "The request is too big"},
                status_code=413,
                media_type="application/problem+json",
            )
            await refusal(scope, receive, send)
            return

        received = 0

        async def capped() -> Message:  # a chunked body declares no length: count it
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_body:
                raise PayloadTooLarge("The request is too big")
            return message

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
                if not path.startswith(FRAMEABLE):
                    headers.setdefault("X-Frame-Options", "DENY")
                if path.startswith("/v1/"):
                    headers.setdefault("Cache-Control", "no-store")
                if self.https:
                    headers.setdefault("Strict-Transport-Security", "max-age=31536000")
            await send(message)

        await self.app(scope, capped, with_headers)
