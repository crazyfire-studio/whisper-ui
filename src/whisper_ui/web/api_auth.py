"""API key authentication for the programmatic /api/v1 endpoints.

API keys are stored as SHA-256 hashes in the ``api_keys`` table. The raw
key is returned once at creation time and never stored. Lookup is by a
short prefix (first 8 chars of the hex key) to avoid a full table scan,
then verified by comparing the hash.

``AuthMiddleware`` calls :func:`authenticate`, which needs only a header. A
FastAPI dependency would run after the request body has been parsed, so anyone
could make the server store an upload before being refused.
"""

from __future__ import annotations

import hashlib
import secrets
from typing import TYPE_CHECKING

from whisper_ui.storage import users_repo

if TYPE_CHECKING:
    import sqlite3

API_KEY_PREFIX = "wui_"
API_KEY_BYTES = 32


class InvalidApiKeyError(Exception):
    """The request carries no usable API key."""


def generate_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_hex(API_KEY_BYTES)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


def key_prefix(raw_key: str) -> str:
    return raw_key[len(API_KEY_PREFIX) : len(API_KEY_PREFIX) + 8]


def authenticate(conn: sqlite3.Connection, authorization: str | None) -> users_repo.User:
    """Return the active user whose key the ``Authorization`` header carries.

    Raises :class:`InvalidApiKeyError` with a message for the client.
    """
    scheme, _, raw_key = (authorization or "").partition(" ")
    raw_key = raw_key.strip()
    if scheme.lower() != "bearer" or not raw_key:
        raise InvalidApiKeyError("Missing API key")
    if not raw_key.startswith(API_KEY_PREFIX):
        raise InvalidApiKeyError("Invalid API key format")

    row = conn.execute(
        "SELECT id, user_id FROM api_keys WHERE prefix = ? AND key_hash = ? AND is_active = 1",
        (key_prefix(raw_key), hash_api_key(raw_key)),
    ).fetchone()
    if row is None:
        raise InvalidApiKeyError("Invalid or revoked API key")

    user = users_repo.get_user_by_id(conn, row["user_id"])
    if user is None or not user.is_active:
        raise InvalidApiKeyError("User account is deactivated")

    conn.execute("UPDATE api_keys SET last_used_at = datetime('now') WHERE id = ?", (row["id"],))
    conn.commit()
    return user
