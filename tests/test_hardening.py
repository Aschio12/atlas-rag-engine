"""Security hardening (Phase 10.3)."""

import pytest

from app.core import secrets_box


def test_secrets_are_encrypted_and_old_values_still_read(settings):
    sealed = secrets_box.seal("https://hooks.example/SECRET", settings)
    assert "SECRET" not in sealed
    assert secrets_box.unseal(sealed, settings) == "https://hooks.example/SECRET"
    assert secrets_box.unseal("https://plain.example", settings) == "https://plain.example"
    other = settings.model_copy(update={"jwt_secret": type(settings.jwt_secret)("x" * 40)})
    with pytest.raises(secrets_box.SecretUnreadable):
        secrets_box.unseal(sealed, other)
