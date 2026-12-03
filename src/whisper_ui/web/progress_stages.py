"""Map a job's overall progress to the stages shown on its progress track.

The worker reports one overall progress value laid out by the stage bands in
``pipeline/progress_bands.py``. Reading the same bands with the same pipeline
shape tells the page which stage that value falls in, so the page never parses
the localized progress message to guess the stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from whisper_ui.pipeline.progress_bands import build_stage_weights
from whisper_ui.ui import labels
from whisper_ui.worker.runtime import is_llm_active

if TYPE_CHECKING:
    from whisper_ui.core.config import Settings
    from whisper_ui.core.models import Job

StageState = Literal["done", "current", "pending"]

# Display order of the stages a user can tell apart. Pipeline stages that
# finish in seconds fold into the visible stage before them.
_DISPLAY_ORDER = ("download", "convert", "transcribe", "speakers", "proofread")
# A current stage reads at most this much, so it never shows 100% while it
# is still running.
_CURRENT_CAP = 0.99


@dataclass(frozen=True)
class TrackStage:
    """One segment of a job's progress track."""

    key: str
    label: str
    state: StageState
    # How much of this stage is done; only meaningful while it is current.
    fraction: float = 0.0


def _display_stage(pipeline_stage: str, *, has_diarization: bool) -> str:
    if pipeline_stage == "download":
        return "download"
    if pipeline_stage == "preprocess":
        return "convert"
    if pipeline_stage == "llm_correction":
        return "proofread"
    # Diarization runs alongside transcription and alignment, so its band is
    # part of the transcribe stage; "speakers" is the work after both join.
    if pipeline_stage in ("assign_speakers", "postprocess") and has_diarization:
        return "speakers"
    return "transcribe"


def progress_track(job: Job, progress: float | None, settings: Settings) -> list[TrackStage]:
    """Return the job's visible stages in order, each marked done, current or pending.

    ``progress`` is the overall value in ``[0, 1]`` from the progress hash;
    ``None`` (queued, no report yet) leaves every stage pending. The hash
    keeps the furthest value either parallel branch reported, so a branch can
    report the end of the transcribe stage while the other is still running.
    A stage therefore counts as done only once progress has moved past its
    end, which happens when the next stage reports.
    """
    bands = build_stage_weights(
        has_download=bool(job.source_url),
        has_llm=is_llm_active(job, settings),
        has_diarization=job.enable_diarization,
    )
    spans: dict[str, tuple[float, float]] = {}
    for pipeline_stage, (start, end) in bands.items():
        key = _display_stage(pipeline_stage, has_diarization=job.enable_diarization)
        low, high = spans.get(key, (start, end))
        spans[key] = (min(low, start), max(high, end))

    track = []
    for key in (k for k in _DISPLAY_ORDER if k in spans):
        start, end = spans[key]
        label = labels.PROGRESS_STAGE_LABELS[key]
        # Mirrors the done rule: the next stage starts once progress is past
        # the previous stage's end, which is this stage's start.
        if progress is None or progress < start or (progress == start and start > 0):
            track.append(TrackStage(key, label, "pending"))
        elif progress > end or progress >= 1:
            track.append(TrackStage(key, label, "done"))
        else:
            fraction = min((progress - start) / (end - start), _CURRENT_CAP)
            track.append(TrackStage(key, label, "current", fraction))
    return track
