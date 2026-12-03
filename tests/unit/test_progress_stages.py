from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from whisper_ui.core.config import Settings
from whisper_ui.core.models import Job
from whisper_ui.pipeline.progress_bands import build_stage_weights
from whisper_ui.web.progress_stages import progress_track

if TYPE_CHECKING:
    from pathlib import Path


def _settings(tmp_path: Path, *, ollama: bool) -> Settings:
    return Settings(
        redis_url="redis://localhost:6379/0",
        database_path=tmp_path / "test.db",
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "outputs",
        device="cpu",
        ollama_base_url="http://ollama:11434" if ollama else "",
    )


def _file_job(**flags) -> Job:
    return Job(filename="meeting.m4a", enable_diarization=True, llm_correction_enabled=True, **flags)


def _keys(track) -> list[str]:
    return [stage.key for stage in track]


def test_track_lists_only_the_stages_a_file_job_runs(tmp_path):
    track = progress_track(_file_job(), 0.0, _settings(tmp_path, ollama=True))

    assert _keys(track) == ["convert", "transcribe", "speakers", "proofread"]


def test_track_starts_with_download_for_a_url_job(tmp_path):
    job = Job(filename="talk", source_url="https://youtu.be/dQw4w9WgXcQ", enable_diarization=False)

    track = progress_track(job, 0.0, _settings(tmp_path, ollama=True))

    assert _keys(track) == ["download", "convert", "transcribe"]


def test_track_drops_proofread_when_the_deployment_has_no_llm(tmp_path):
    track = progress_track(_file_job(), 0.0, _settings(tmp_path, ollama=False))

    assert "proofread" not in _keys(track)


def test_track_without_a_report_leaves_every_stage_pending(tmp_path):
    track = progress_track(_file_job(), None, _settings(tmp_path, ollama=True))

    assert {stage.state for stage in track} == {"pending"}


def test_track_at_full_progress_marks_every_stage_done(tmp_path):
    track = progress_track(_file_job(), 1.0, _settings(tmp_path, ollama=True))

    assert {stage.state for stage in track} == {"done"}


def test_track_places_progress_inside_the_transcribe_stage(tmp_path):
    track = progress_track(_file_job(), 0.3, _settings(tmp_path, ollama=True))

    assert [stage.state for stage in track] == ["done", "current", "pending", "pending"]
    assert 0 < track[1].fraction < 1


def _bands(*, ollama: bool):
    return build_stage_weights(has_download=False, has_llm=ollama, has_diarization=True)


@pytest.mark.parametrize("ollama", [True, False])
@pytest.mark.parametrize("point", ["start", "end"])
def test_diarization_reporting_ahead_keeps_transcribe_running(tmp_path, ollama, point):
    """Diarization runs beside transcription and the hash keeps the larger
    value, so its band, up to its very end, says nothing about transcription."""
    diarize = _bands(ollama=ollama)["diarize"]
    progress = diarize[0] if point == "start" else diarize[1]

    track = progress_track(_file_job(), progress, _settings(tmp_path, ollama=ollama))

    states = {stage.key: stage.state for stage in track}
    assert (states["transcribe"], states["speakers"]) == ("current", "pending")


def test_a_running_stage_never_reads_full(tmp_path):
    diarize_end = _bands(ollama=True)["diarize"][1]

    track = progress_track(_file_job(), diarize_end, _settings(tmp_path, ollama=True))

    assert track[_keys(track).index("transcribe")].fraction < 1


def test_speakers_start_once_the_stage_after_the_join_reports(tmp_path):
    start, end = _bands(ollama=True)["assign_speakers"]

    track = progress_track(_file_job(), (start + end) / 2, _settings(tmp_path, ollama=True))

    states = {stage.key: stage.state for stage in track}
    assert (states["transcribe"], states["speakers"]) == ("done", "current")
