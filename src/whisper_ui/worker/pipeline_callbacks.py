"""Helpers consumed by the RQ on_success / on_failure callbacks.

``pipeline_dispatcher`` still owns ``finalize_success`` and
``finalize_failure`` themselves (their dotted paths are baked into
``rq.Callback`` invocations on every queued sub-job and changing them
would break in-flight jobs across a deploy). This module hosts the
supporting helpers — staleness check, sibling cancellation, error
formatting, parent-job mark-failed — so the dispatcher file can stay
focused on DAG assembly.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rq.command import send_stop_job_command
from rq.exceptions import AbandonedJobError
from rq.timeouts import BaseTimeoutException

from whisper_ui.core.constants import ERROR_DISPLAY_LENGTH, ERROR_MAX_LENGTH, RQ_FAILURE_TTL_SECONDS
from whisper_ui.core.exceptions import (
    AlignmentError,
    DiarizationError,
    DownloadError,
    PipelineError,
    PreprocessError,
    TranscriptionError,
)
from whisper_ui.core.models import JobStatus
from whisper_ui.ui import labels as ui_labels
from whisper_ui.ui.labels import JOBS_TIMEOUT_ERROR
from whisper_ui.worker.runtime import extract_rq_timeout_seconds

# Map a pipeline exception class to the generic, user-safe message for its
# stage. Anything not listed (including a bare Exception) falls back to the
# generic label so raw exception text never reaches the UI.
_STAGE_FAILURE_MESSAGES = {
    DownloadError: ui_labels.JOBS_STAGE_FAILED_DOWNLOAD,
    PreprocessError: ui_labels.JOBS_STAGE_FAILED_PREPROCESS,
    TranscriptionError: ui_labels.JOBS_STAGE_FAILED_TRANSCRIPTION,
    AlignmentError: ui_labels.JOBS_STAGE_FAILED_ALIGNMENT,
    DiarizationError: ui_labels.JOBS_STAGE_FAILED_DIARIZATION,
}

if TYPE_CHECKING:
    from redis import Redis

    from whisper_ui.core.models import Job
    from whisper_ui.storage.database import JobDatabase

logger = logging.getLogger(__name__)


def extract_meta_generation(rq_job) -> int | None:
    """Pull the generation id a sub-job was enqueued under out of its RQ meta.

    Sub-jobs from fabricated MagicMock RQ jobs in unit tests may not carry
    this field at all — treat that as "no generation tracked" so callbacks
    fall through to their pre-generation behaviour and unit tests that
    don't set up the full retry machinery keep working.
    """
    if rq_job is None or not getattr(rq_job, "meta", None):
        return None
    raw = rq_job.meta.get("generation")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def is_stale_callback(current_generation: int | None, meta_generation: int | None) -> bool:
    """Return True when a callback's meta generation has been superseded.

    Degrades gracefully when either generation is unknown: if the meta has
    no generation or the current counter is missing, the callback is treated
    as still valid. Only a strictly-older meta than the current counter
    triggers the stale short-circuit.

    Generation gating lives in three places that must agree on this rule:
    here (Python, callback path), worker/progress.py
    ``_LUA_TERMINAL_GENERATION_GATE`` (Lua, terminal HSET path),
    and worker/context_store.py ``_GENERATION_GATED_HSET_LUA``
    (Lua, stage-output HSET path). Change one, change the others.
    """
    if meta_generation is None or current_generation is None:
        return False
    return meta_generation < current_generation


def format_failure_message(exc_type, exc_value) -> str:
    """Turn an RQ on_failure exception triple into the *user-facing* error.

    RQ timeouts route through ``JOBS_TIMEOUT_ERROR``. A ``PipelineError`` raised
    with a ``user_message`` shows that message (a fixed, display-safe text such
    as "the Drive file is not shared"). Every other failure maps to a generic
    per-stage message (see ``_STAGE_FAILURE_MESSAGES``), falling back to the
    generic label. Raw ``str(exc_value)`` — which can carry ffmpeg /
    whisper-cli stderr and internal filesystem paths — is deliberately NOT
    returned here so it never reaches the UI; operators get it from the
    server-side log in ``finalize_failure`` instead.

    RQ passes the exception *class* as ``exc_type`` (not an instance), so the
    type check uses ``issubclass``; ``exc_value`` is the instance forwarded to
    ``extract_rq_timeout_seconds`` for message-regex parsing.
    """
    if exc_type is not None and isinstance(exc_type, type) and issubclass(exc_type, BaseTimeoutException):
        seconds = extract_rq_timeout_seconds(exc_value) if exc_value is not None else "?"
        return JOBS_TIMEOUT_ERROR.format(seconds=seconds)
    if exc_type in (AbandonedJobError, SystemExit):
        # The process was killed, or the worker was told to stop (rq_workers.py).
        return ui_labels.JOBS_INTERRUPTED_ERROR
    if isinstance(exc_value, PipelineError) and exc_value.user_message:
        return exc_value.user_message
    if exc_type is not None and isinstance(exc_type, type):
        for exc_cls, message in _STAGE_FAILURE_MESSAGES.items():
            if issubclass(exc_type, exc_cls):
                return message
    return ui_labels.JOBS_STAGE_FAILED_GENERIC


def mark_failed(job: Job, db: JobDatabase, error_msg: str) -> None:
    """Record FAILED in SQLite, as the last step of a finalizer.

    The row is what lets the user retry. Anything the finalizer still did to
    the job's shared Redis keys or files after it could hit the new attempt.
    """
    job.status = JobStatus.FAILED
    job.error = error_msg[:ERROR_MAX_LENGTH]
    job.progress_message = f"Failed: {error_msg[:ERROR_DISPLAY_LENGTH]}"
    db.update_job(job)


def cancel_remaining_subjobs(
    redis: Redis,
    sibling_ids: list[str],
    *,
    exclude: str | None = None,
    leave_started: bool = False,
) -> None:
    """Stop every sub-job in ``sibling_ids`` except the one named ``exclude``.

    ``leave_started`` spares the ones RQ reports as started, for a caller that
    does not have the claim on the attempt: RQ still says so while a failure
    callback runs, and a stop would kill the callback that has the claim before
    it writes FAILED.

    The caller is responsible for scoping ``sibling_ids`` to the current
    generation so stale callbacks cannot reach a fresh retry's sub-jobs.

    Each sibling can be in one of two states:

    1. **Already running.** ``RQJob.cancel()`` alone does *not* stop a
       running job — it only removes pending / deferred ones from the
       queue. ``send_stop_job_command`` is fired first for a STARTED
       sibling, but what it does
       depends on the worker class: the default forking Worker (CPU
       profile) SIGKILLs the horse process immediately, while
       ``SimpleWorker`` (cuda / rocm profiles, no child process) treats
       the resulting ``kill_horse`` as a documented no-op — the running
       stage keeps executing to completion. Verified against rq 3.0.0
       (``Worker.kill_horse`` vs ``BaseWorker.kill_horse``); RQ 3's new
       ``send_stop_execution_command`` ends in the same ``kill_horse``, so
       it would not stop a SimpleWorker stage either.
    2. **Not running.** A queued, deferred or already finished sibling has
       no worker to stop, so it only gets ``cancel()``, which evicts a
       pending one from the queue registry. Downstream dependent jobs
       would otherwise sit in the deferred registry forever.

    Both calls are best-effort: failures only debug-log and the loop
    keeps going so one stuck sibling cannot block the others. A sibling
    that keeps running after this returns (the SimpleWorker case above,
    or a forked worker mid-native-call) wastes its worker slot but
    cannot corrupt state: the callers bump the generation, so every gated
    write from the zombie stage is rejected.
    """
    from rq.job import Job as RQJob
    from rq.job import JobStatus as RQJobStatus
    from rq.registry import CanceledJobRegistry

    for sub_id in sibling_ids:
        if sub_id == exclude:
            continue
        try:
            sub = RQJob.fetch(sub_id, connection=redis)
        except Exception:
            logger.debug("sub-job %s no longer exists, skipping cancel", sub_id)
            continue
        # Only a running sibling has a worker to stop. A finished one still
        # names the worker that ran it, and RQ 3 logs "Not working on job ...,
        # command ignored" at WARNING when that worker gets the command.
        if sub.get_status(refresh=False) == RQJobStatus.STARTED:
            if leave_started:
                continue
            try:
                send_stop_job_command(redis, sub_id)
            except Exception:
                logger.debug("send_stop_job_command for %s failed", sub_id, exc_info=True)
        try:
            sub.cancel()
            # RQ keeps a cancelled job, and its registry entry, forever.
            sub.cleanup(RQ_FAILURE_TTL_SECONDS)
            CanceledJobRegistry(sub.origin, connection=redis).remove(sub)
        except Exception:
            logger.warning("failed to cancel sub-job %s", sub_id, exc_info=True)


__all__ = [
    "cancel_remaining_subjobs",
    "extract_meta_generation",
    "format_failure_message",
    "is_stale_callback",
    "mark_failed",
]
