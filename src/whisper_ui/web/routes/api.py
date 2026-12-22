"""Programmatic REST API for transcription.

Endpoints:
    POST /api/v1/transcribe     Upload a file and start transcription
    GET  /api/v1/jobs/{job_id}  Poll job status / retrieve transcript
    POST /api/v1/keys           Generate a new API key (session auth)
    GET  /api/v1/keys           List API keys (session auth)
    DELETE /api/v1/keys/{key_id} Revoke an API key (session auth)
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from whisper_ui.core.languages import model_for_language
from whisper_ui.core.models import Job, JobStatus
from whisper_ui.pipeline.preprocess import SUPPORTED_EXTENSIONS
from whisper_ui.web.api_auth import (
    API_KEY_PREFIX,
    CurrentUser,
    generate_api_key,
    get_api_user,
    hash_api_key,
    key_prefix,
)
from whisper_ui.web.auth import owner_filter
from whisper_ui.web.deps import CurrentUserDep, DbDep, FileStoreDep, RedisDep, SettingsDep  # noqa: TC001
from whisper_ui.web.validation import clamp_num_speakers, mark_enqueue_failed, validate_upload_options
from whisper_ui.worker.pipeline_dispatcher import enqueue_pipeline
from whisper_ui.worker.progress import RedisProgressReporter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")

ApiUserDep = Annotated[CurrentUser, Depends(get_api_user)]

_READ_CHUNK_SIZE = 1024 * 1024


async def _stream_to_file(upload: UploadFile, dest, max_size: int) -> bool:
    total = 0
    try:
        with dest.open("wb") as f:
            while True:
                chunk = await upload.read(_READ_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_size:
                    return False
                await asyncio.to_thread(f.write, chunk)
    except (Exception, asyncio.CancelledError):
        dest.unlink(missing_ok=True)
        raise
    return True


@router.post("/transcribe")
async def api_transcribe(
    request: Request,
    db: DbDep,
    filestore: FileStoreDep,
    redis: RedisDep,
    settings: SettingsDep,
    user: ApiUserDep,
    file: Annotated[UploadFile, File()],
    language: Annotated[str, Form()] = "zh",
    model_name: Annotated[str | None, Form()] = None,
    num_speakers: Annotated[int, Form()] = 0,
    enable_diarization: Annotated[bool, Form()] = False,
    convert_to_traditional: Annotated[bool, Form()] = False,
    llm_correction_enabled: Annotated[bool, Form()] = False,
):
    # The deployment's default, as preselected in the upload form.
    model_name = model_name or settings.whisper_model
    option_error = validate_upload_options(language, model_name)
    if option_error:
        raise HTTPException(status_code=400, detail=option_error.message)
    model_name = model_for_language(model_name, language)

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = PurePosixPath(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {ext}",
        )

    display_name = PurePosixPath(file.filename).name

    job = Job(
        filename=display_name,
        language=language,
        model_name=model_name,
        num_speakers=clamp_num_speakers(num_speakers) or None,
        enable_diarization=enable_diarization and settings.diarization_available,
        convert_to_traditional=convert_to_traditional,
        llm_correction_enabled=llm_correction_enabled and settings.llm_correction_available,
        owner_id=user.id,
    )

    dest = filestore.prepare_upload_path(job.id, display_name)
    within_limit = await _stream_to_file(file, dest, settings.max_upload_size)
    if not within_limit:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail="File exceeds maximum upload size")

    job.filepath = str(dest)
    job.status = JobStatus.QUEUED
    db.insert_job(job)

    logger.info(
        "api transcribe job created: job_id=%s user_id=%s filename=%r",
        job.id,
        user.id,
        display_name,
    )

    try:
        await asyncio.to_thread(enqueue_pipeline, job, redis=redis, settings=settings, filestore=filestore)
    except Exception:
        mark_enqueue_failed(job, db)
        raise HTTPException(status_code=500, detail="Failed to enqueue transcription job") from None

    return {
        "job_id": job.id,
        "status": job.status.value,
    }


@router.get("/jobs/{job_id}")
async def api_get_job(
    job_id: str,
    db: DbDep,
    filestore: FileStoreDep,
    redis: RedisDep,
    user: ApiUserDep,
):
    job = db.get_job(job_id, owner_id=owner_filter(user))
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    response: dict = {
        "job_id": job.id,
        "status": job.status.value,
        "filename": job.filename,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }

    if job.status in (JobStatus.QUEUED, JobStatus.PROCESSING):
        progress_data = RedisProgressReporter.get_progress_batch(redis, [job.id]).get(job.id, {})
        response["progress"] = float(progress_data.get("progress", 0))
        response["progress_message"] = progress_data.get("message", "")

    if job.status == JobStatus.FAILED:
        response["error"] = job.error

    if job.status == JobStatus.COMPLETED:
        result = await asyncio.to_thread(filestore.load_result, job_id)
        if result is not None:
            response["result"] = result.to_dict()
        if job.quality_warning:
            response["quality_warning"] = job.quality_warning

    return response


# --- API key management (uses session auth, not API key auth) ---


@router.post("/keys")
async def api_create_key(
    request: Request,
    db: DbDep,
    user: CurrentUserDep,
    name: Annotated[str, Form()] = "",
):
    key_name = name.strip() or "default"
    if len(key_name) > 100:
        raise HTTPException(status_code=400, detail="Key name too long")

    raw_key = generate_api_key()
    hashed = hash_api_key(raw_key)
    prefix = key_prefix(raw_key)

    db.conn.execute(
        "INSERT INTO api_keys (user_id, key_hash, prefix, name, is_active, created_at) "
        "VALUES (?, ?, ?, ?, 1, datetime('now'))",
        (user.id, hashed, prefix, key_name),
    )
    db.conn.commit()

    logger.info("api key created: user_id=%s name=%r", user.id, key_name)

    return {
        "key": raw_key,
        "name": key_name,
        "message": "Save this key — it will not be shown again.",
    }


@router.get("/keys")
async def api_list_keys(
    db: DbDep,
    user: CurrentUserDep,
):
    rows = db.conn.execute(
        "SELECT id, name, prefix, is_active, created_at, last_used_at "
        "FROM api_keys WHERE user_id = ? ORDER BY created_at DESC",
        (user.id,),
    ).fetchall()

    return {
        "keys": [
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
    }


@router.delete("/keys/{key_id}")
async def api_revoke_key(
    key_id: int,
    db: DbDep,
    user: CurrentUserDep,
):
    cursor = db.conn.execute(
        "UPDATE api_keys SET is_active = 0 WHERE id = ? AND user_id = ?",
        (key_id, user.id),
    )
    db.conn.commit()

    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="API key not found")

    logger.info("api key revoked: key_id=%s user_id=%s", key_id, user.id)
    return {"status": "revoked"}
