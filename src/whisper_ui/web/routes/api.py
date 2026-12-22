"""Programmatic REST API for transcription.

Endpoints:
    POST /api/v1/transcribe     Upload a file and start transcription
    GET  /api/v1/jobs/{job_id}  Poll job status / retrieve transcript

Both take an API key, which users create on the /api-keys page. Everything under
/api/ skips the session and CSRF checks, so keep session-cookie routes out.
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
from whisper_ui.web.api_auth import CurrentUser, get_api_user
from whisper_ui.web.auth import owner_filter
from whisper_ui.web.deps import DbDep, FileStoreDep, RedisDep, SettingsDep  # noqa: TC001
from whisper_ui.web.routes.upload import save_upload
from whisper_ui.web.validation import clamp_num_speakers, mark_enqueue_failed, validate_upload_options
from whisper_ui.worker.pipeline_dispatcher import enqueue_pipeline
from whisper_ui.worker.progress import RedisProgressReporter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")

ApiUserDep = Annotated[CurrentUser, Depends(get_api_user)]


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

    try:
        dest = await save_upload(filestore, job.id, file, display_name, settings.max_upload_size)
    except OSError:
        logger.exception("api upload could not be saved: user_id=%s filename=%r", user.id, display_name)
        raise HTTPException(status_code=500, detail="Failed to save the uploaded file") from None
    if dest is None:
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
        progress_data = await asyncio.to_thread(RedisProgressReporter.get_progress_batch, redis, [job.id])
        reported = progress_data.get(job.id, {})
        response["progress"] = float(reported.get("progress", 0))
        response["progress_message"] = reported.get("message", "")

    if job.status == JobStatus.FAILED:
        response["error"] = job.error

    if job.status == JobStatus.COMPLETED:
        result = await asyncio.to_thread(filestore.load_result, job_id)
        response["result"] = result.to_dict() if result is not None else None
        if result is None:
            response["error"] = "The transcript file is missing or unreadable"
        if job.quality_warning:
            response["quality_warning"] = job.quality_warning

    return response
