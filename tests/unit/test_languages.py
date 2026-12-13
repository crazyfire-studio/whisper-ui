"""Tests for the model list and the per-language model rule."""

from __future__ import annotations

import pytest

from whisper_ui.core.languages import (
    AUTO_LANGUAGE,
    BREEZE_LANGUAGES,
    BREEZE_MODEL,
    DEFAULT_WHISPER_MODEL,
    FALLBACK_WHISPER_MODEL,
    LANGUAGE_CHOICES,
    WHISPER_MODELS,
    model_for_language,
)


def test_default_and_fallback_models_are_offered_in_the_forms():
    assert DEFAULT_WHISPER_MODEL in WHISPER_MODELS
    assert FALLBACK_WHISPER_MODEL in WHISPER_MODELS
    assert FALLBACK_WHISPER_MODEL != BREEZE_MODEL


@pytest.mark.parametrize("language", sorted(BREEZE_LANGUAGES))
def test_breeze_keeps_chinese_and_english_jobs(language):
    assert model_for_language(BREEZE_MODEL, language) == BREEZE_MODEL


@pytest.mark.parametrize("language", [code for code in LANGUAGE_CHOICES if code not in BREEZE_LANGUAGES])
def test_breeze_jobs_in_other_languages_run_on_the_fallback(language):
    assert model_for_language(BREEZE_MODEL, language) == FALLBACK_WHISPER_MODEL


def test_auto_detect_runs_on_the_fallback():
    """The language of an auto-detect job is unknown when it is created."""
    assert model_for_language(BREEZE_MODEL, AUTO_LANGUAGE) == FALLBACK_WHISPER_MODEL


@pytest.mark.parametrize("model", [m for m in WHISPER_MODELS if m != BREEZE_MODEL])
@pytest.mark.parametrize("language", ["zh", "ja", AUTO_LANGUAGE])
def test_other_models_are_kept_for_every_language(model, language):
    assert model_for_language(model, language) == model
