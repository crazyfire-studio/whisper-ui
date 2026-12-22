"""The viewer's player bar, run in a browser against media that loads before it starts.

Renders the real page through the app, gives its media element a generated WAV
and calls ``viewerPlayer()`` directly, so the check runs without Alpine and
without a network.

Run with ``pytest -m visual`` (needs ``playwright install chromium``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from tests.conftest import authed_test_client
from whisper_ui.core.models import Job, JobStatus, Segment, TranscriptResult
from whisper_ui.web.app import create_app

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.visual

_TRANSCRIPT_JS = Path(__file__).resolve().parents[2] / "src/whisper_ui/web/static/transcript.js"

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
    segments = [Segment(start=float(i), end=float(i + 1), text=text) for i, text in enumerate("abcd")]
    # Two lines that start together, as when speakers talk over each other.
    segments += [Segment(start=4.0, end=5.0, text="e"), Segment(start=4.0, end=6.0, text="f")]
    result = TranscriptResult(segments=segments, language="zh", duration=0.0)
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


# Runs the steps on the page's component and returns the text "c" would copy.
_COPIED_AFTER = """
(steps) => {
  window.Alpine = { store: () => ({ follow: true, ...steps.store }) };
  document.getElementById('media-player').play = () => {};
  let copied = null;
  window.whisperCopy = text => { copied = text; };
  const viewer = viewerData(6, {}, true);
  viewer.searchFor = function (query) { this.query = query; this.applySearch(); };
  viewer.initPlayer();
  for (const [method, argument] of steps.calls) viewer[method](argument);
  viewer.copyActive();
  return copied;
}
"""


@pytest.mark.parametrize(
    ("calls", "follow", "copied"),
    [
        ([], True, "a"),
        ([["_onTimeUpdate", 2.5]], True, "c"),
        ([["_onTimeUpdate", 2.5], ["navigateSegments", 1]], True, "d"),
        # Reading elsewhere while the audio plays on.
        ([["navigateSegments", 1], ["_onTimeUpdate", 3.5]], False, "b"),
        ([["seekToLine", 2], ["_onTimeUpdate", 2.1]], False, "c"),
        ([["seekToLine", 4], ["_onTimeUpdate", 4.2]], True, "e"),
        ([["seekToLine", 4], ["_onTimeUpdate", 5.5]], True, "f"),
        ([["searchFor", "c"]], True, "c"),
    ],
)
def test_the_copy_shortcut_takes_the_line_the_reader_is_at(viewer_page: Page, calls, follow, copied) -> None:
    viewer_page.add_script_tag(path=_TRANSCRIPT_JS)
    assert viewer_page.evaluate(_COPIED_AFTER, {"calls": calls, "store": {"follow": follow}}) == copied


@pytest.mark.parametrize(("hidden", "expected"), [(None, 2), (2, 1)])
def test_the_timeline_without_media_moves_the_reader_to_the_line_it_shows(viewer_page: Page, hidden, expected) -> None:
    line = viewer_page.evaluate(
        """
    hidden => {
      if (hidden !== null) document.querySelector(`[data-seg-idx="${hidden}"]`).style.display = 'none';
      document.getElementById('media-player').remove();
      let line = null;
      window.addEventListener('transcript-line', event => { line = event.detail; });
      viewerPlayer(6).seek(2.5);
      return line;
    }
    """,
        hidden,
    )
    assert line == expected
