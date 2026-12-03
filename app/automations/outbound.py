"""Sending an automation's result out: a webhook (Slack or plain JSON) or an email.

A webhook URL is chosen by a user, so the same rules as URL ingestion apply (public addresses
only, no redirects, no proxies from the environment). The URL often carries a secret token: it is
never put in an error message or a log line.
"""

from __future__ import annotations

import asyncio
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any

import httpx

from app.core.config import Settings
from app.ingest.fetch import (
    USER_AGENT,
    FetchError,
    GuardedTransport,
    Resolver,
    system_resolver,
    validate_url,
)

TIMEOUT_S = 15.0
MAX_TEXT = 3500


class DeliveryError(Exception):
    """The result could not be delivered; the message is safe to show and to store."""


async def check_webhook_url(url: str, settings: Settings, resolver: Resolver = system_resolver):
    try:
        target = await validate_url(
            url, allow_private=settings.allow_private_urls, resolver=resolver
        )
    except FetchError as exc:
        raise DeliveryError(str(exc)) from None
    if target.scheme != "https" and not settings.allow_private_urls:
        raise DeliveryError("Webhook addresses must use https")
    return target


def slack_payload(title: str, text: str) -> dict[str, Any]:
    clean = text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1] + "…"
    # Slack reads <!channel> and <url|label> as commands: escaping < > & stops an answer built
    # from documents pinging a whole channel or disguising a link.
    clean = clean.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return {"text": f"*{title}*\n{clean}"}


async def post_webhook(
    url: str,
    payload: dict[str, Any],
    *,
    settings: Settings,
    resolver: Resolver = system_resolver,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    target = await check_webhook_url(url, settings, resolver)
    if transport is None and not settings.allow_private_urls:
        transport = GuardedTransport(resolver)
    try:
        async with httpx.AsyncClient(
            timeout=TIMEOUT_S,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            async with client.stream("POST", target, json=payload) as response:
                status = response.status_code  # the body is never read
    except FetchError as exc:
        raise DeliveryError(str(exc)) from None
    except httpx.HTTPError as exc:
        raise DeliveryError(f"Could not reach the webhook ({type(exc).__name__})") from None
    if status >= 300:
        raise DeliveryError(f"The webhook answered HTTP {status}")
    return status


def _send(settings: Settings, message: EmailMessage) -> None:
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=TIMEOUT_S) as server:
        if settings.smtp_starttls:
            server.starttls(context=ssl.create_default_context())
        if settings.smtp_user:
            server.login(settings.smtp_user, settings.smtp_password.get_secret_value())
        server.send_message(message)


async def send_email(settings: Settings, to: str, subject: str, text: str) -> None:
    if not settings.email_enabled:
        raise DeliveryError("Email is not set up on this server (SMTP_HOST, SMTP_FROM)")
    message = EmailMessage()
    message["From"] = settings.smtp_from
    message["To"] = to
    message["Subject"] = " ".join(subject.split())[:200]  # one line: no header injection
    message.set_content(text)
    try:
        await asyncio.to_thread(_send, settings, message)
    except (OSError, smtplib.SMTPException) as exc:
        raise DeliveryError(f"Could not send the email ({type(exc).__name__})") from None
