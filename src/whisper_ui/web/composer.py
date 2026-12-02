"""Template context for the new-transcription composer and the re-transcribe dialog."""

from __future__ import annotations

from typing import TYPE_CHECKING

from whisper_ui.core.constants import MULTIPART_HEADROOM_BYTES
from whisper_ui.core.languages import LANGUAGE_CHOICES, WHISPER_MODELS
from whisper_ui.pipeline.preprocess import SUPPORTED_EXTENSIONS
from whisper_ui.web.validation import MAX_NUM_SPEAKERS

if TYPE_CHECKING:
    from whisper_ui.core.config import Settings

# A "folder" mode from older links falls back to files, which also take folders.
_SOURCE_TABS = frozenset({"files", "url"})


def composer_context(settings: Settings, mode: str) -> dict:
    """Return what ``_composer.html`` needs, opening on the ``mode`` source tab.

    ``mode`` is a UX hint from links such as ``/?mode=url``, not a security
    boundary; an unknown value opens the files tab. Only derived values are
    passed, never the Settings object, so no sensitive field can reach the HTML.
    """
    return {
        "diarization_available": settings.diarization_available,
        "diarization_default": settings.diarization_default_for_form,
        "llm_correction_available": settings.llm_correction_available,
        "default_language": settings.language,
        "default_model": settings.whisper_model,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "supported_languages": LANGUAGE_CHOICES,
        "whisper_models": WHISPER_MODELS,
        "initial_tab": mode if mode in _SOURCE_TABS else "files",
        "max_upload_size": settings.max_upload_size,
        "max_upload_request_size": settings.max_upload_request_size,
        "multipart_headroom": MULTIPART_HEADROOM_BYTES,
        "max_num_speakers": MAX_NUM_SPEAKERS,
    }


def retranscribe_context(settings: Settings) -> dict:
    """Return what ``_retranscribe_dialog.html`` needs: the choices and what this deployment can run."""
    return {
        "supported_languages": LANGUAGE_CHOICES,
        "whisper_models": WHISPER_MODELS,
        "diarization_available": settings.diarization_available,
        "llm_correction_available": settings.llm_correction_available,
        "max_num_speakers": MAX_NUM_SPEAKERS,
    }
