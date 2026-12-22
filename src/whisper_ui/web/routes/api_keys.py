"""The page where users create, view and revoke their API keys."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse

from whisper_ui.web.api_auth import API_KEY_PREFIX, generate_api_key, hash_api_key, key_prefix
from whisper_ui.web.deps import CurrentUserDep, DbDep, templates

logger = logging.getLogger(__name__)

router = APIRouter()


def _fetch_keys(db: DbDep, user_id: int) -> list[dict]:
    rows = db.conn.execute(
        "SELECT id, name, prefix, is_active, created_at, last_used_at "
        "FROM api_keys WHERE user_id = ? ORDER BY created_at DESC",
        (user_id,),
    ).fetchall()
    return [
        {
            "id": row["id"],
            "name": row["name"],
            "prefix": API_KEY_PREFIX + row["prefix"] + "...",
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
            "last_used_at": row["last_used_at"],
        }
        for row in rows
    ]


@router.get("/api-keys", response_class=HTMLResponse)
async def api_keys_page(request: Request, db: DbDep, user: CurrentUserDep):
    keys = _fetch_keys(db, user.id)
    return templates.TemplateResponse(
        request,
        "api_keys.html",
        {"active_page": "api_keys", "keys": keys, "new_key": None},
    )


@router.post("/api-keys", response_class=HTMLResponse)
async def api_keys_create(request: Request, db: DbDep, user: CurrentUserDep, name: str = Form("")):
    key_name = name.strip() or "default"
    if len(key_name) > 100:
        key_name = key_name[:100]

    raw_key = generate_api_key()
    hashed = hash_api_key(raw_key)
    pfx = key_prefix(raw_key)

    # The session was checked before the form arrived. A password reset or a
    # deactivation since then must not leave a new key behind.
    created = db.conn.execute(
        "INSERT INTO api_keys (user_id, key_hash, prefix, name, is_active, created_at) "
        "SELECT id, ?, ?, ?, 1, datetime('now') FROM users WHERE id = ? AND is_active = 1 AND session_version = ?",
        (hashed, pfx, key_name, user.id, request.session["sv"]),
    ).rowcount
    db.conn.commit()
    if not created:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)

    logger.info("api key created via web: user_id=%s name=%r", user.id, key_name)

    keys = _fetch_keys(db, user.id)
    return templates.TemplateResponse(
        request,
        "api_keys.html",
        {"active_page": "api_keys", "keys": keys, "new_key": raw_key},
    )


@router.post("/api-keys/{key_id}/revoke")
async def api_keys_revoke(key_id: int, db: DbDep, user: CurrentUserDep):
    db.conn.execute(
        "UPDATE api_keys SET is_active = 0 WHERE id = ? AND user_id = ?",
        (key_id, user.id),
    )
    db.conn.commit()
    logger.info("api key revoked via web: key_id=%s user_id=%s", key_id, user.id)
    return RedirectResponse(url="/api-keys", status_code=303)
