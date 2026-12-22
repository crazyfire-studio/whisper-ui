from __future__ import annotations

import asyncio
import secrets
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from whisper_ui.core.constants import VIEWER_SEARCH_SEGMENT_LIMIT
from whisper_ui.core.models import JobStatus
from whisper_ui.export.factory import get_exporter
from whisper_ui.ui import labels as ui_labels
from whisper_ui.web.auth import owner_filter
from whisper_ui.web.composer import retranscribe_context
from whisper_ui.web.deps import (
    CurrentUserDep,
    DbDep,
    FileStoreDep,
    RedisDep,
    SettingsDep,
    make_content_disposition,
    templates,
)
from whisper_ui.web.flash import set_flash
from whisper_ui.web.progress_stages import progress_track
from whisper_ui.web.timeline import OTHER_SPEAKER_CLASS, speaker_shares, timeline_turns
from whisper_ui.web.validation import validate_hex_id
from whisper_ui.worker.progress import RedisProgressReporter

_MEDIA_MIME_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".wma": "audio/x-ms-wma",
    ".opus": "audio/opus",
    ".ogg": "audio/ogg",
    ".wav": "audio/wav",
}

_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mkv"}

router = APIRouter()

_SPEAKER_COLOR_CLASSES = [
    "speaker-1",
    "speaker-2",
    "speaker-3",
    "speaker-4",
    "speaker-5",
    "speaker-6",
    "speaker-7",
    "speaker-8",
]


def _build_speaker_colors(segments: list) -> dict[str, str]:
    """Assign a color class to each speaker in order of appearance.

    The palette has eight colors with a shape each; from the ninth speaker on
    they share one neutral class rather than repeat a color another speaker has.
    """
    colors: dict[str, str] = {}
    for seg in segments:
        speaker = getattr(seg, "speaker", None)
        if speaker and speaker not in colors:
            idx = len(colors)
            colors[speaker] = _SPEAKER_COLOR_CLASSES[idx] if idx < len(_SPEAKER_COLOR_CLASSES) else OTHER_SPEAKER_CLASS
    return colors


@router.get("/viewer", response_class=HTMLResponse)
async def viewer_redirect():
    return RedirectResponse("/jobs", status_code=302)


async def _progress_context(job, redis, settings) -> dict:
    """What ``_viewer_progress.html`` needs for an unfinished or failed job."""
    progress_data = await asyncio.to_thread(RedisProgressReporter.get_progress_batch, redis, [job.id])
    reported = progress_data.get(job.id, {}).get("progress")
    progress = float(reported) if reported is not None else None
    return {"job": job, "progress": progress or 0.0, "track": progress_track(job, progress, settings)}


@router.get("/viewer/{job_id}/progress", response_class=HTMLResponse)
async def viewer_progress_fragment(
    request: Request, db: DbDep, redis: RedisDep, settings: SettingsDep, user: CurrentUserDep, job_id: str
):
    """Refresh the progress card; once the job is done or gone, reload the page to show the outcome."""
    validate_hex_id(job_id, "job_id")
    job = db.get_job(job_id, owner_id=owner_filter(user))
    if job is None or job.status == JobStatus.COMPLETED:
        return Response(status_code=200, headers={"HX-Refresh": "true"})
    return templates.TemplateResponse(
        request=request, name="_viewer_progress.html", context=await _progress_context(job, redis, settings)
    )


@router.get("/viewer/{job_id}", response_class=HTMLResponse)
async def viewer_page(
    request: Request,
    db: DbDep,
    redis: RedisDep,
    filestore: FileStoreDep,
    settings: SettingsDep,
    user: CurrentUserDep,
    job_id: str,
):
    validate_hex_id(job_id, "job_id")

    job = None
    result = None
    error = None
    speaker_colors: dict[str, str] = {}

    job = db.get_job(job_id, owner_id=owner_filter(user))
    if job is None:
        error = "not_found"
    elif job.status != JobStatus.COMPLETED:
        error = "not_completed"
    else:
        result = await asyncio.to_thread(filestore.load_result, job_id)
        if result is None:
            error = "no_result"
        else:
            speaker_colors = _build_speaker_colors(result.segments)

    # Searching a very long transcript on every keystroke would stall the tab.
    search_on_enter = result is not None and len(result.segments) > VIEWER_SEARCH_SEGMENT_LIMIT
    # The Download Media button is only useful when the URL job's
    # downloaded media file is still on disk. Retention can reclaim it
    # while the transcript stays — checking here keeps the template free
    # of file-system access and avoids the 404 dead-click the button
    # would otherwise produce.
    media_path = filestore.get_any_media_path(job_id, job.filepath if job else None) if job is not None else None
    media_available = media_path is not None
    media_is_video = media_available and media_path.suffix.lower() in _VIDEO_EXTENSIONS
    # A transcript whose audio could not be probed records no duration
    # (preprocess stores 0.0); its last segment still bounds the timeline.
    player_duration = (result.duration or max((s.end for s in result.segments), default=0.0)) if result else 0.0

    return templates.TemplateResponse(
        request=request,
        name="viewer.html",
        context={
            "active_page": "jobs",
            "job": job,
            "result": result,
            "error": error,
            "speaker_colors": speaker_colors,
            "search_on_enter": search_on_enter,
            "media_available": media_available,
            "media_is_video": media_is_video,
            "media_format": media_path.suffix.lstrip(".").upper() if media_available else "",
            "player_duration": player_duration,
            "timeline": timeline_turns(result.segments, speaker_colors, player_duration) if result else [],
            "speaker_shares": speaker_shares(result.segments, speaker_colors) if result else [],
            # An upload re-runs from its own audio, which retention may have
            # removed; a URL job downloads again (jobs.re_transcribe_job).
            "can_retranscribe": job is not None and (bool(job.source_url) or media_available),
            **(await _progress_context(job, redis, settings) if error == "not_completed" else {}),
            **retranscribe_context(settings),
        },
    )


@router.get("/viewer/{job_id}/export/{format_name}")
async def export_download(job_id: str, format_name: str, db: DbDep, filestore: FileStoreDep, user: CurrentUserDep):
    validate_hex_id(job_id, "job_id")
    job = db.get_job(job_id, owner_id=owner_filter(user))
    if job is None or job.status != JobStatus.COMPLETED:
        raise HTTPException(status_code=404)

    result = await asyncio.to_thread(filestore.load_result, job_id)
    if result is None:
        raise HTTPException(status_code=404)

    try:
        exporter = get_exporter(format_name)
    except ValueError:
        # Fixed message: do not echo the caller-supplied format name back.
        raise HTTPException(status_code=400, detail="Unsupported export format") from None
    # Offload the export like the batch path (jobs.py create_batch_zip): a DOCX
    # or a very long transcript is CPU-bound (python-docx builds the whole XML
    # tree) and would otherwise block the single event loop for seconds.
    data = await asyncio.to_thread(exporter.export, result)
    filename = f"{Path(job.filename).stem}{exporter.file_extension}"

    return Response(
        content=data,
        media_type=exporter.mime_type,
        headers={"Content-Disposition": make_content_disposition(filename)},
    )


@router.get("/viewer/{job_id}/media")
async def media_download(job_id: str, db: DbDep, filestore: FileStoreDep, user: CurrentUserDep):
    validate_hex_id(job_id, "job_id")
    job = db.get_job(job_id, owner_id=owner_filter(user))
    if job is None:
        raise HTTPException(status_code=404)

    media_path = filestore.get_any_media_path(job_id, job.filepath)
    if media_path is None or not media_path.is_file():
        raise HTTPException(status_code=404)

    ext = media_path.suffix.lower()
    mime = _MEDIA_MIME_TYPES.get(ext, "application/octet-stream")
    filename = f"{Path(job.filename).stem}{ext}"

    return FileResponse(
        path=media_path,
        media_type=mime,
        headers={"Content-Disposition": make_content_disposition(filename, "inline")},
    )


@router.post("/viewer/{job_id}/share")
async def share_create(request: Request, job_id: str, db: DbDep, user: CurrentUserDep):
    validate_hex_id(job_id, "job_id")
    job = db.get_job(job_id, owner_id=owner_filter(user))
    if job is None or job.status != JobStatus.COMPLETED:
        raise HTTPException(status_code=404)

    if not job.share_token:
        db.set_share_token(job.id, secrets.token_urlsafe(16))

    # HX-Refresh reloads the page, so the toast travels as a session flash:
    # an HX-Trigger event would be lost, and its non-latin-1 text cannot be
    # encoded into a response header anyway.
    set_flash(request, ui_labels.VIEWER_SHARE_LINK_CREATED, "success")
    return Response(status_code=200, headers={"HX-Refresh": "true"})


@router.delete("/viewer/{job_id}/share")
async def share_revoke(job_id: str, db: DbDep, user: CurrentUserDep):
    validate_hex_id(job_id, "job_id")
    job = db.get_job(job_id, owner_id=owner_filter(user))
    if job is None:
        raise HTTPException(status_code=404)

    if job.share_token:
        db.set_share_token(job.id, None)

    return Response(
        status_code=200,
        headers={"HX-Refresh": "true"},
    )
