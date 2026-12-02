"""The upload form's client-side checks, run in a browser against the server's rules.

Renders the real page through the app, then calls the form's ``uploadForm()``
directly, so the checks run without Alpine and without a network.

Run with ``pytest -m visual`` (needs ``playwright install chromium``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from tests.conftest import authed_test_client
from whisper_ui.core.constants import MAX_BATCH_SIZE
from whisper_ui.ui import labels as ui_labels
from whisper_ui.web.app import create_app

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Page

pytestmark = pytest.mark.visual


@pytest.fixture
def form_page(page: Page, settings, db, filestore, test_user, tmp_path: Path) -> Page:
    app = create_app()
    app.state.settings = settings
    app.state.db = db
    app.state.filestore = filestore
    app.state.redis = MagicMock()
    app.state.bootstrap_done = True
    html = authed_test_client(app, test_user).get("/upload").text
    path = tmp_path / "upload.html"
    path.write_text(html, encoding="utf-8")
    page.goto(path.as_uri())
    return page


def test_too_many_url_lines_block_the_submission_before_upload(form_page: Page) -> None:
    blockers = form_page.evaluate(
        """limit => [limit, limit + 1].map(count => {
          const form = uploadForm();
          form.tab = 'url';
          form.urlText = Array.from({length: count}, (_, i) => 'https://youtu.be/dQw4w9WgXc' + i).join('\\n');
          return form.blocker;
        })""",
        MAX_BATCH_SIZE,
    )

    assert blockers == ["", ui_labels.UPLOAD_URL_EXCEEDS_LIMIT.format(limit=MAX_BATCH_SIZE, count=MAX_BATCH_SIZE + 1)]
