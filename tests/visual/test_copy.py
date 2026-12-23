"""The copy buttons on a page served over plain HTTP, where ``navigator.clipboard`` does not exist.

Renders the real pages through the app and runs what each button does on a
click, so the check needs neither Alpine nor a network.

Run with ``pytest -m visual`` (needs ``playwright install chromium``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from whisper_ui.core.models import Job, JobStatus, Segment, TranscriptResult

if TYPE_CHECKING:
    from fastapi.testclient import TestClient
    from playwright.sync_api import Page

pytestmark = pytest.mark.visual

_CLICK_COPY = """
selector => {
  let copied = null;
  document.addEventListener('copy', () => { copied = document.activeElement.value; });
  const button = document.querySelector(selector);
  new Function('$el', button.getAttribute('@click'))(button);
  return {secure: window.isSecureContext, copied};
}
"""


def test_a_new_api_key_can_be_copied(page: Page, client: TestClient, show) -> None:
    show(client.post("/api-keys", data={"name": "ci"}).text)

    result = page.evaluate(_CLICK_COPY, "code + button")

    assert result["secure"] is False
    assert result["copied"] == page.locator("code.select-all").inner_text()


def test_a_transcript_line_can_be_copied(page: Page, client: TestClient, show, db, filestore, test_user) -> None:
    job = Job(filename="talk.mp3", status=JobStatus.COMPLETED, language="zh", owner_id=test_user.id)
    segments = [Segment(start=0.0, end=1.0, text='他說 "好"')]
    job.result_path = str(filestore.save_result(job.id, TranscriptResult(segments=segments, language="zh")))
    db.insert_job(job)

    show(client.get(f"/viewer/{job.id}").text)
    result = page.evaluate(_CLICK_COPY, "button[data-copy-text]")

    assert result == {"secure": False, "copied": '他說 "好"'}
