"""What "delete all" on a batch of the job list deletes.

Renders the real page through the app and runs what the button does on a click,
with a stand-in for Alpine's store registry, so the check needs no network.

Run with ``pytest -m visual`` (needs ``playwright install chromium``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from whisper_ui.core.models import Job, JobStatus

if TYPE_CHECKING:
    from fastapi.testclient import TestClient
    from playwright.sync_api import Page

pytestmark = pytest.mark.visual

_BATCH_ID = "b" * 32

_ALPINE = """
const stores = {};
window.Alpine = {$store: stores, store: (name, value) => value === undefined ? stores[name] : (stores[name] = value)};
"""

_CLICK_DELETE_ALL = """
() => {
  const button = document.querySelector('[id^=job-group-] button.text-error');
  new Function('$store', button.getAttribute('@click.stop'))(Alpine.$store);
}
"""


@pytest.fixture
def deletes(page: Page, db, test_user) -> list[str]:
    """The delete requests that the page has sent."""
    for status in (JobStatus.FAILED, JobStatus.FAILED, JobStatus.COMPLETED):
        db.insert_job(Job(filename="a.mp3", status=status, batch_id=_BATCH_ID, owner_id=test_user.id))
    sent: list[str] = []

    def record(route) -> None:
        sent.append(f"{route.request.method} {route.request.url.removeprefix('http://whisper.test')}")
        route.fulfill(status=204)

    page.route("http://whisper.test/jobs/**", record)
    page.add_init_script(_ALPINE)
    return sent


def test_a_second_click_leaves_the_first_delete_undoable(page: Page, client: TestClient, show, deletes) -> None:
    show(client.get("/jobs?status=failed").text)

    page.evaluate(_CLICK_DELETE_ALL)
    page.evaluate(_CLICK_DELETE_ALL)
    page.evaluate("Alpine.store('undoDelete').undo()")
    page.evaluate("fetch('/jobs/marker')")

    assert deletes == ["GET /jobs/marker"]


@pytest.mark.parametrize(
    ("chosen_filter", "sent"), [("", f"DELETE /jobs/batch/{_BATCH_ID}"), ("failed", "POST /jobs/bulk/delete")]
)
def test_a_filter_counts_before_its_list_arrives(
    page: Page, client: TestClient, show, deletes, chosen_filter, sent
) -> None:
    show(client.get("/jobs").text)
    page.evaluate("value => { document.querySelector('#job-status').value = value; }", chosen_filter)

    page.evaluate(_CLICK_DELETE_ALL)
    with page.expect_response("**/jobs/**"):
        page.evaluate("Alpine.store('undoDelete').flush(false)")

    assert deletes == [sent]
