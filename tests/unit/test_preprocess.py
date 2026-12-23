from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from whisper_ui.core.constants import STDERR_MAX_LENGTH
from whisper_ui.core.exceptions import PreprocessError
from whisper_ui.pipeline.preprocess import PreprocessStage


def test_ffmpeg_stderr_with_invalid_utf8_is_reported_as_a_preprocess_error(tmp_path, monkeypatch):
    # A real subprocess: ffmpeg echoes the file's metadata tags to stderr, and a
    # tag in a legacy encoding must not surface as a UnicodeDecodeError.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_ffmpeg = bin_dir / "ffmpeg"
    fake_ffmpeg.write_text("#!/bin/sh\nprintf 'title: \\350\\236\\n' >&2\nexit 1\n")
    fake_ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    src = tmp_path / "test.wav"
    src.write_bytes(b"RIFF")

    with pytest.raises(PreprocessError, match="FFmpeg failed: title"):
        PreprocessStage().execute({"input_path": str(src)})


def test_unsupported_extension(tmp_path):
    fake_file = tmp_path / "test.xyz"
    fake_file.write_text("not audio")
    stage = PreprocessStage()
    with pytest.raises(PreprocessError, match="Unsupported file format"):
        stage.execute({"input_path": str(fake_file)})


@patch("whisper_ui.pipeline.preprocess.subprocess.run")
def test_ffmpeg_timeout_removes_partial_wav(mock_run, tmp_path):
    """audio_path is not in the context yet on this path, so the runtime
    cleanup hook cannot reach the half-written WAV — the stage itself must
    delete it, or a permanently-kept FAILED job leaks it."""
    src = tmp_path / "test.wav"
    src.write_bytes(b"RIFF" + b"\x00" * 100)
    partial = tmp_path / "test.0.16k.wav"

    def run_then_timeout(cmd, **kwargs):
        partial.write_bytes(b"half-written")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

    mock_run.side_effect = run_then_timeout
    stage = PreprocessStage()
    with pytest.raises(PreprocessError, match="timed out"):
        stage.execute({"input_path": str(src)})
    assert not partial.exists()


@patch("whisper_ui.pipeline.preprocess.subprocess.run")
def test_a_failing_earlier_attempt_leaves_the_retrys_wav_alone(mock_run, tmp_path):
    """An attempt can still be running after its job was failed and retried."""
    src = tmp_path / "talk.mp3"
    src.write_bytes(b"mp3")

    def retry_finishes_then_first_attempt_fails(cmd, **kwargs):
        mock_run.side_effect = lambda cmd, **kwargs: MagicMock(returncode=0, stderr=_touch(cmd[-1]))
        retried.update(PreprocessStage(attempt=2).execute({"input_path": str(src)}))
        return MagicMock(returncode=1, stderr="boom")

    def _touch(path):
        Path(path).write_bytes(b"RIFF")
        return ""

    retried: dict = {}
    mock_run.side_effect = retry_finishes_then_first_attempt_fails
    with pytest.raises(PreprocessError, match="FFmpeg failed"):
        PreprocessStage(attempt=1).execute({"input_path": str(src)})

    assert Path(retried["audio_path"]).read_bytes() == b"RIFF"


@patch("whisper_ui.pipeline.preprocess.subprocess.run")
def test_ffmpeg_failure_removes_partial_wav(mock_run, tmp_path):
    src = tmp_path / "test.wav"
    src.write_bytes(b"RIFF" + b"\x00" * 100)
    partial = tmp_path / "test.0.16k.wav"

    def run_then_fail(cmd, **kwargs):
        partial.write_bytes(b"half-written")
        return MagicMock(returncode=1, stderr="ffmpeg version 7\n" + "x" * STDERR_MAX_LENGTH + "\nInvalid data found\n")

    mock_run.side_effect = run_then_fail
    stage = PreprocessStage()
    with pytest.raises(PreprocessError, match=r"Invalid data found$"):  # the reason, not the banner before it
        stage.execute({"input_path": str(src)})
    assert not partial.exists()


@patch("whisper_ui.pipeline.preprocess.subprocess.run")
def test_preprocess_calls_ffmpeg(mock_run, tmp_path):
    mock_run.return_value = MagicMock(returncode=0, stderr="")
    wav_path = tmp_path / "test.wav"
    wav_path.write_bytes(b"RIFF" + b"\x00" * 100)

    with patch("whisper_ui.pipeline.preprocess.get_audio_duration_seconds", return_value=10.0):
        stage = PreprocessStage()
        context = stage.execute({"input_path": str(wav_path)})

    assert "audio_path" in context
    assert context["duration"] == 10.0
    mock_run.assert_called_once()
