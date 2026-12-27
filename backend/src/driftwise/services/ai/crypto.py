"""Encryption of stored secrets (AI provider keys, a Google service account).

Values are Fernet tokens (AES-128-CBC with HMAC-SHA256). The key is derived with HKDF-SHA256 from
``DRIFTWISE_ENCRYPTION_KEY`` or, when that is not set, from ``DRIFTWISE_SECRET_KEY``, so a copy of
the database alone does not reveal a secret.

Rotation: put the new key in ``DRIFTWISE_ENCRYPTION_KEY``, the old one in
``DRIFTWISE_ENCRYPTION_OLD_KEYS`` and run ``driftwise rotate-secrets``. Reading tries every key;
writing always uses the current one.
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

if TYPE_CHECKING:
    from driftwise.config import Settings

_INFO = b"driftwise stored secrets v1"
_SALT = b"driftwise"


class SecretUnreadableError(Exception):
    """A stored secret cannot be decrypted with any configured key (the key was changed)."""


def _fernet(material: str) -> Fernet:
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=_SALT, info=_INFO).derive(
        material.encode("utf-8")
    )
    return Fernet(base64.urlsafe_b64encode(key))


def _materials(settings: Settings) -> list[str]:
    current = settings.encryption_key or settings.jwt_secret
    old = [k.strip() for k in settings.encryption_old_keys.split(",") if k.strip()]
    if settings.encryption_key:
        # Values written before a dedicated key was set were encrypted with SECRET_KEY.
        old.append(settings.jwt_secret)
    return [current, *(k for k in old if k != current)]


def cipher(settings: Settings) -> MultiFernet:
    """Encrypts with the current key, decrypts with any configured one."""
    return MultiFernet([_fernet(m) for m in _materials(settings)])


def encrypt(settings: Settings, value: str) -> str:
    return cipher(settings).encrypt(value.encode("utf-8")).decode("ascii")


def decrypt(settings: Settings, token: str) -> str:
    try:
        return cipher(settings).decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError) as exc:
        raise SecretUnreadableError(
            "A stored secret cannot be decrypted: the encryption key changed. Enter it again."
        ) from exc


def rotate(settings: Settings, token: str) -> str:
    """The same secret, encrypted with the current key."""
    try:
        return cipher(settings).rotate(token.encode("ascii")).decode("ascii")
    except (InvalidToken, ValueError) as exc:
        raise SecretUnreadableError("A stored secret cannot be decrypted with any key") from exc


def hint(value: str) -> str:
    """The last four characters, so an admin can tell which key is stored."""
    return value[-4:] if len(value) >= 12 else ""
