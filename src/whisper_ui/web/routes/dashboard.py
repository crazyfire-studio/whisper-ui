from __future__ import annotations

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


def _active_context(db, redis, settings, owner_id: int | None) -> dict:
    processing = db.list_jobs_filtered(status=JobStatus.PROCESSING.value, limit=5, owner_id=owner_id)
    queued = db.list_jobs_filtered(status=JobStatus.QUEUED.value, limit=5, owner_id=owner_id)
    active_jobs = (processing + queued)[:5]
    progress_data = RedisProgressReporter.get_progress_batch(redis, [job.id for job in active_jobs])
    tracks = {}
    for job in active_jobs:
        reported = progress_data.get(job.id, {}).get("progress")
        tracks[job.id] = progress_track(job, float(reported) if reported is not None else None, settings)
    return {"active_jobs": active_jobs, "progress_data": progress_data, "progress_tracks": tracks}


def _attention_context(db, owner_id: int | None) -> dict:
    """Failed jobs, then quality warnings from the summary window, up to three shown."""
    first_day = datetime.now(UTC).astimezone(DISPLAY_TIMEZONE).date() - timedelta(days=_SUMMARY_DAYS - 1)
    since = datetime.combine(first_day, time.min, tzinfo=DISPLAY_TIMEZONE).astimezone(UTC).isoformat()
    failed_count = db.count_jobs(status=JobStatus.FAILED.value, owner_id=owner_id)
    warned_count = db.count_quality_warnings_since(since, owner_id=owner_id)
    failed = db.list_jobs_filtered(status=JobStatus.FAILED.value, limit=_ATTENTION_SHOWN, owner_id=owner_id)
    warned = db.list_quality_warnings_since(since, limit=_ATTENTION_SHOWN, owner_id=owner_id)
    return {
        "attention_items": (failed + warned)[:_ATTENTION_SHOWN],
        "attention_failed": failed_count,
        "attention_warned": warned_count,
    }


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
            "recent_completed": db.list_jobs_filtered(
                status=JobStatus.COMPLETED.value, limit=_RECENT_SHOWN, owner_id=owner_id
            ),
            **composer_context(settings, mode),
            **_attention_context(db, owner_id),
            **_active_context(db, redis, settings, owner_id),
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
            **_active_context(db, redis, settings, owner_id),
            # The summary strip rides along out of band so its figures match.
            **_summary_context(db, owner_id),
            **_attention_context(db, owner_id),
            "summary_oob": True,
        },
    )


@router.get("/dashboard/attention", response_class=HTMLResponse)
async def dashboard_attention_fragment(request: Request, db: DbDep, user: CurrentUserDep):
    return templates.TemplateResponse(
        request=request,
        name="_home_attention.html",
        context=_attention_context(db, owner_filter(user)),
    )
