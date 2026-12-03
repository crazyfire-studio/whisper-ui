from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from whisper_ui.core.models import JobStatus
from whisper_ui.web.auth import owner_filter
from whisper_ui.web.deps import CurrentUserDep, DbDep, RedisDep, templates
from whisper_ui.worker.progress import RedisProgressReporter

router = APIRouter()


def _get_active_jobs_with_progress(db, redis, owner_id: int | None) -> tuple[list, dict[str, dict[str, str]]]:
    processing = db.list_jobs_filtered(status=JobStatus.PROCESSING.value, limit=5, owner_id=owner_id)
    queued = db.list_jobs_filtered(status=JobStatus.QUEUED.value, limit=5, owner_id=owner_id)
    active_jobs = (processing + queued)[:5]
    progress_data = RedisProgressReporter.get_progress_batch(redis, [job.id for job in active_jobs])
    return active_jobs, progress_data


@router.get("/", response_class=HTMLResponse)
async def dashboard_page(request: Request, db: DbDep, redis: RedisDep, user: CurrentUserDep):
    owner_id = owner_filter(user)
    status_counts = db.get_status_counts(owner_id=owner_id)
    total = sum(status_counts.values())
    active = status_counts.get(JobStatus.QUEUED.value, 0) + status_counts.get(JobStatus.PROCESSING.value, 0)

    days = db.daily_summary(days=7, owner_id=owner_id)

    active_jobs, progress_data = _get_active_jobs_with_progress(db, redis, owner_id)
    recent_completed = db.list_jobs_filtered(status=JobStatus.COMPLETED.value, limit=5, owner_id=owner_id)

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "active_page": "dashboard",
            "total_jobs": total,
            "active_count": active,
            "completed_today": days[-1].completed,
            "active_jobs": active_jobs,
            "progress_data": progress_data,
            "recent_completed": recent_completed,
            "status_counts": status_counts,
            "completed_by_day": [day.completed for day in days],
        },
    )


@router.get("/dashboard/active", response_class=HTMLResponse)
async def dashboard_active_fragment(request: Request, db: DbDep, redis: RedisDep, user: CurrentUserDep):
    active_jobs, progress_data = _get_active_jobs_with_progress(db, redis, owner_filter(user))
    return templates.TemplateResponse(
        request=request,
        name="_dashboard_active.html",
        context={
            "active_jobs": active_jobs,
            "progress_data": progress_data,
        },
    )
