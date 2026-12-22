from __future__ import annotations

import asyncio
from datetime import UTC, datetime, time, timedelta

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from whisper_ui.core.constants import DISPLAY_TIMEZONE
from whisper_ui.core.models import JobStatus
from whisper_ui.web.auth import owner_filter
from whisper_ui.web.composer import composer_context
from whisper_ui.web.deps import CurrentUserDep, DbDep, RedisDep, SettingsDep, templates
from whisper_ui.web.progress_stages import progress_track
from whisper_ui.worker.progress import RedisProgressReporter

router = APIRouter()

# The home page shows this many days of figures, and flags quality warnings
# from the same window; older warnings stay on the transcripts page.
_SUMMARY_DAYS = 7
_ATTENTION_SHOWN = 3
_RECENT_SHOWN = 5
_RUNNING_SHOWN = 5
_QUEUED_SHOWN = 3
# Processing jobs in these stages run on the download and conversion workers;
# the rest are in transcription, speaker separation or correction.
_IO_STAGES = frozenset({"download", "convert"})


def _lane(track) -> str:
    """Name the lane of a processing job from the stage its track has reached."""
    reached = next((s for s in track if s.state == "current"), None) or next(
        (s for s in track if s.state == "pending"), None
    )
    return "io" if reached is not None and reached.key in _IO_STAGES else "transcribe"


async def _active_context(db, redis, settings, owner_id: int | None) -> dict:
    """Processing jobs split into lanes with their tracks, and the head of the queue."""
    processing = db.list_jobs_filtered(status=JobStatus.PROCESSING.value, limit=_RUNNING_SHOWN, owner_id=owner_id)
    queued = db.list_jobs_filtered(
        status=JobStatus.QUEUED.value, limit=_QUEUED_SHOWN, owner_id=owner_id, oldest_first=True
    )
    progress_data = await asyncio.to_thread(
        RedisProgressReporter.get_progress_batch, redis, [job.id for job in processing]
    )
    lanes: dict[str, list] = {"transcribe": [], "io": []}
    tracks = {}
    for job in processing:
        reported = progress_data.get(job.id, {}).get("progress")
        progress = float(reported) if reported is not None else None
        tracks[job.id] = progress_track(job, progress, settings)
        lanes[_lane(tracks[job.id])].append((job, progress or 0.0))
    return {
        "active_jobs": processing + queued,
        "lanes": lanes,
        "progress_tracks": tracks,
        "queued_jobs": queued,
        # Counted separately: the lanes show at most _RUNNING_SHOWN jobs.
        "processing_count": db.count_jobs(status=JobStatus.PROCESSING.value, owner_id=owner_id),
        "queued_count": db.count_jobs(status=JobStatus.QUEUED.value, owner_id=owner_id),
    }


def _attention_context(db, owner_id: int | None) -> dict:
    """Failed jobs, then quality warnings from the summary window, up to three shown."""
    first_day = datetime.now(UTC).astimezone(DISPLAY_TIMEZONE).date() - timedelta(days=_SUMMARY_DAYS - 1)
    since = datetime.combine(first_day, time.min, tzinfo=DISPLAY_TIMEZONE).astimezone(UTC).isoformat()
    failed_count = db.count_jobs(status=JobStatus.FAILED.value, owner_id=owner_id)
    warned_count = db.count_quality_warnings_since(since, owner_id=owner_id)
    failed = db.list_recently_finished(status=JobStatus.FAILED.value, limit=_ATTENTION_SHOWN, owner_id=owner_id)
    warned = db.list_quality_warnings_since(since, limit=_ATTENTION_SHOWN, owner_id=owner_id)
    return {
        "attention_items": (failed + warned)[:_ATTENTION_SHOWN],
        "attention_failed": failed_count,
        "attention_warned": warned_count,
    }


def _recent_context(db, owner_id: int | None) -> dict:
    completed = db.list_recently_finished(status=JobStatus.COMPLETED.value, limit=_RECENT_SHOWN, owner_id=owner_id)
    return {"recent_completed": completed}


def _summary_context(db, owner_id: int | None) -> dict:
    """The figures of the summary strip, without the attention counts."""
    status_counts = db.get_status_counts(owner_id=owner_id)
    return {
        "total_jobs": sum(status_counts.values()),
        "processing_count": status_counts.get(JobStatus.PROCESSING.value, 0),
        "queued_count": status_counts.get(JobStatus.QUEUED.value, 0),
        "days": db.daily_summary(days=_SUMMARY_DAYS, owner_id=owner_id),
    }


@router.get("/", response_class=HTMLResponse)
async def dashboard_page(
    request: Request, db: DbDep, redis: RedisDep, settings: SettingsDep, user: CurrentUserDep, mode: str = "files"
):
    owner_id = owner_filter(user)
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "active_page": "dashboard",
            **_summary_context(db, owner_id),
            **_recent_context(db, owner_id),
            **composer_context(settings, mode),
            **_attention_context(db, owner_id),
            **await _active_context(db, redis, settings, owner_id),
        },
    )


@router.get("/dashboard/active", response_class=HTMLResponse)
async def dashboard_active_fragment(
    request: Request, db: DbDep, redis: RedisDep, settings: SettingsDep, user: CurrentUserDep
):
    owner_id = owner_filter(user)
    return templates.TemplateResponse(
        request=request,
        name="_dashboard_active.html",
        context={
            **await _active_context(db, redis, settings, owner_id),
            # The summary strip, the attention list and the recent list ride
            # along out of band, so a job that fails or finishes between polls
            # shows up everywhere at once.
            **_summary_context(db, owner_id),
            **_attention_context(db, owner_id),
            **_recent_context(db, owner_id),
            "home_oob": True,
        },
    )
