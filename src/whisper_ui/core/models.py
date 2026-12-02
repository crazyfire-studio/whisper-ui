from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from whisper_ui.core.languages import DEFAULT_WHISPER_MODEL


class JobStatus(StrEnum):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass
class TranscriptResult:
    segments: list[Segment] = field(default_factory=list)
    language: str = "zh"
    duration: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "duration": self.duration,
            "segments": [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "speaker": s.speaker,
                }
                for s in self.segments
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptResult:
        segments = [Segment(**s) for s in data.get("segments", [])]
        return cls(
            segments=segments,
            language=data.get("language", "zh"),
            duration=data.get("duration", 0.0),
        )


@dataclass(frozen=True)
class DaySummary:
    """Jobs that reached a final status on one calendar day in DISPLAY_TIMEZONE."""

    day: date
    completed: int = 0
    failed: int = 0
    completed_audio_seconds: float = 0.0


@dataclass
class Job:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    filename: str = ""
    filepath: str = ""
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    progress_message: str = ""
    language: str = "zh"
    model_name: str = DEFAULT_WHISPER_MODEL
    num_speakers: int | None = None
    enable_diarization: bool = True
    convert_to_traditional: bool = True
    llm_correction_enabled: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    error: str | None = None
    # Localized warning set when the transcript passed the pipeline but the
    # quality gate judged it degenerate (e.g. a hallucination loop). The job
    # still completes; UI surfaces render this next to the COMPLETED badge.
    quality_warning: str | None = None
    result_path: str | None = None
    duration: float | None = None
    batch_id: str | None = None
    # Human-readable batch name (e.g. the YouTube playlist title that was
    # expanded into this batch). Denormalized onto every job in the batch —
    # batches have no table of their own; readers take it from any member.
    batch_title: str | None = None
    source_url: str | None = None
    owner_id: int | None = None
    # Points at the root job whose uploaded audio this job was created from
    # when re-transcribing with different parameters. None for jobs created
    # by a direct upload. Used only to group transcript versions in the UI;
    # it carries no foreign-key constraint and never gates deletion.
    source_job_id: str | None = None
    share_token: str | None = None

    def touch(self) -> None:
        self.updated_at = datetime.now(UTC).isoformat()
