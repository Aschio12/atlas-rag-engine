"""Encrypting secrets the database has to hold, such as webhook addresses (Phase 10.3).

The key is derived from SECRET_KEY, or from JWT_SECRET when that is empty. Changing it makes
stored secrets unreadable, and they have to be entered again. Values written before encryption
(no prefix) are still read, so an upgrade needs no data migration.
"""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken

from app.core.config import Settings

PREFIX = "enc:v1:"


class SecretUnreadable(Exception):
    """The value was encrypted with a different key."""


def _fernet(settings: Settings) -> Fernet:
    secret = settings.secret_key.get_secret_value() or settings.jwt_secret.get_secret_value()
    digest = hashlib.sha256(b"atlas-stored-secrets\x00" + secret.encode()).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def seal(value: str, settings: Settings) -> str:
    return PREFIX + _fernet(settings).encrypt(value.encode()).decode()


def unseal(value: str, settings: Settings) -> str:
    if not value.startswith(PREFIX):
        return value
    try:
        return _fernet(settings).decrypt(value[len(PREFIX) :].encode()).decode()
    except InvalidToken:
        raise SecretUnreadable("This secret was stored with a different key") from None
