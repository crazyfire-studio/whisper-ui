"""The viewer's player bar, run in a browser against media that loads before it starts.

Renders the real page through the app, gives its media element a generated WAV
and calls ``viewerPlayer()`` directly, so the check runs without Alpine and
without a network.

Run with ``pytest -m visual`` (needs ``playwright install chromium``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from tests.conftest import authed_test_client
from whisper_ui.core.models import Job, JobStatus, Segment, TranscriptResult
from whisper_ui.web.app import create_app

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Page

pytestmark = pytest.mark.visual

# Three seconds of 8 kHz mono silence, then the player started with the
# server's duration once the media already has its metadata.
_START_AFTER_METADATA = """
async () => {
  const rate = 8000, seconds = 3, samples = rate * seconds;
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF'); view.setUint32(4, 36 + samples * 2, true); text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, samples * 2, true);
  const media = document.getElementById('media-player');
  const loaded = new Promise(resolve => media.addEventListener('loadedmetadata', resolve, {once: true}));
  media.src = URL.createObjectURL(new Blob([view], {type: 'audio/wav'}));
  await loaded;
  const player = viewerPlayer(0);
  player.init();
  return player.duration;
}
"""


@pytest.fixture
def viewer_page(page: Page, settings, db, filestore, test_user, tmp_path: Path) -> Page:
    result = TranscriptResult(segments=[Segment(start=0.0, end=2.0, text="a")], language="zh", duration=0.0)
    job = Job(filename="talk.mp3", status=JobStatus.COMPLETED, language="zh", owner_id=test_user.id)
    job.result_path = str(filestore.save_result(job.id, result))
    db.insert_job(job)
    filestore.prepare_upload_path(job.id, "audio.m4a").write_bytes(b"fake audio")
    app = create_app()
    app.state.settings = settings
    app.state.db = db
    app.state.filestore = filestore
    app.state.redis = MagicMock()
    app.state.bootstrap_done = True
    html = authed_test_client(app, test_user).get(f"/viewer/{job.id}").text
    path = tmp_path / "viewer.html"
    path.write_text(html, encoding="utf-8")
    page.goto(path.as_uri())
    return page


def test_the_player_takes_the_duration_of_media_that_loaded_before_it_started(viewer_page: Page) -> None:
    """Media with preload="metadata" can fire loadedmetadata before Alpine
    starts; the timeline must not stay at the server's zero."""
    assert viewer_page.evaluate(_START_AFTER_METADATA) == pytest.approx(3.0)
