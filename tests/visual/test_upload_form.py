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
from whisper_ui.core.url_validation import PlaylistURLError, validate_youtube_url
from whisper_ui.ui import labels as ui_labels
from whisper_ui.web.app import create_app

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Page

pytestmark = pytest.mark.visual

_YOUTUBE_LINKS = [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLx0sYbCqOb8TBPRdmBHs5Iftvv9TPboYG",
    "https://youtu.be/dQw4w9WgXcQ?list=PLx0sYbCqOb8TBPRdmBHs5Iftvv9TPboYG",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ?list=PLx0sYbCqOb8TBPRdmBHs5Iftvv9TPboYG",
    "https://www.youtube.com/embed/dQw4w9WgXcQ?list=PLx0sYbCqOb8TBPRdmBHs5Iftvv9TPboYG",
    "https://www.youtube.com/watch?list=PLx0sYbCqOb8TBPRdmBHs5Iftvv9TPboYG",
    "https://www.youtube.com/playlist?list=PLx0sYbCqOb8TBPRdmBHs5Iftvv9TPboYG",
]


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


def _server_says_playlist(url: str) -> bool:
    try:
        validate_youtube_url(url)
    except PlaylistURLError:
        return True
    return False


def test_url_labels_match_the_servers_playlist_rule(form_page: Page) -> None:
    kinds = form_page.evaluate("links => links.map(link => uploadForm().urlKind(link))", _YOUTUBE_LINKS)

    assert [kind == "playlist" for kind in kinds] == [_server_says_playlist(link) for link in _YOUTUBE_LINKS]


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
