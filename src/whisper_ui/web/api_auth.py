"""API key authentication for the programmatic /api/v1 endpoints.

API keys are stored as SHA-256 hashes in the ``api_keys`` table. The raw
key is returned once at creation time and never stored. Lookup is by a
short prefix (first 8 chars of the hex key) to avoid a full table scan,
then verified by comparing the hash.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from typing import TYPE_CHECKING

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from whisper_ui.storage import users_repo
from whisper_ui.web.auth import CurrentUser

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_bearer_scheme = HTTPBearer(auto_error=False)

API_KEY_PREFIX = "wui_"
API_KEY_BYTES = 32


def generate_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_hex(API_KEY_BYTES)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


def key_prefix(raw_key: str) -> str:
    return raw_key[len(API_KEY_PREFIX) : len(API_KEY_PREFIX) + 8]


async def get_api_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> CurrentUser:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    raw_key = credentials.credentials
    if not raw_key.startswith(API_KEY_PREFIX):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key format",
        )

    db = request.app.state.db
    prefix = key_prefix(raw_key)
    key_hash = hash_api_key(raw_key)

    row = db.conn.execute(
        "SELECT * FROM api_keys WHERE prefix = ? AND key_hash = ? AND is_active = 1",
        (prefix, key_hash),
    ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key",
        )

    user_row = users_repo.get_user_by_id(db.conn, row["user_id"])
    if user_row is None or not user_row.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is deactivated",
        )

    db.conn.execute(
        "UPDATE api_keys SET last_used_at = datetime('now') WHERE id = ?",
        (row["id"],),
    )
    db.conn.commit()

    return CurrentUser(id=user_row.id, username=user_row.username, is_admin=user_row.is_admin)
