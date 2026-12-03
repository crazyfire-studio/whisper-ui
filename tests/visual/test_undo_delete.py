"""Behavior of the undoable delete (static/undo-delete.js) in a browser.

Uses Playwright's clock, so the undo window passes without waiting, and a
stand-in for Alpine's store registry (see undo_harness.html).

Run with ``pytest -m visual`` (needs ``playwright install chromium``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.visual

_HARNESS = Path(__file__).parent / "undo_harness.html"

# Schedules deleting #job-a; the commit records each call and its keepalive
# flag, fails when window.failCommit is set, and otherwise removes the row as
# the list refresh would, unless window.keepItem says the server kept it.
_SCHEDULE = """
() => {
  window.commits = [];
  Alpine.store('undoDelete').schedule({
    keys: ['a'],
    message: 'deleted a',
    hide: ['#job-a'],
    commit: (keepalive) => {
      window.commits.push(keepalive);
      if (window.failCommit) return Promise.reject(new Error('no'));
      // Stands in for the list refresh: a deleted row leaves the page.
      if (!window.keepItem) document.querySelector('#job-a').remove();
      return Promise.resolve();
    },
  });
}
"""


@pytest.fixture
def harness(page: Page) -> Page:
    page.clock.install()
    page.goto(_HARNESS.resolve().as_uri())
    return page


def test_a_scheduled_delete_hides_the_item_at_once_and_sends_after_the_undo_time(harness: Page) -> None:
    harness.evaluate(_SCHEDULE)
    assert not harness.locator("#job-a").is_visible()
    assert harness.locator("#job-b").is_visible()

    harness.clock.run_for(7_900)
    assert harness.evaluate("window.commits") == []
    harness.clock.run_for(200)
    assert harness.evaluate("window.commits") == [False]
    assert not harness.locator("#job-a").is_visible()


def test_undo_brings_the_item_back_and_sends_nothing(harness: Page) -> None:
    harness.evaluate(_SCHEDULE)
    harness.evaluate("Alpine.store('undoDelete').undo()")
    harness.clock.run_for(10_000)

    assert harness.locator("#job-a").is_visible()
    assert harness.evaluate("window.commits") == []


def test_a_failed_delete_brings_the_item_back(harness: Page) -> None:
    harness.evaluate("window.failCommit = true")
    harness.evaluate(_SCHEDULE)
    harness.clock.run_for(8_100)

    assert harness.evaluate("window.commits") == [False]
    assert harness.locator("#job-a").is_visible()


def test_pausing_stops_the_clock_until_resumed(harness: Page) -> None:
    harness.evaluate(_SCHEDULE)
    harness.clock.run_for(4_000)
    harness.evaluate("Alpine.store('undoDelete').pause('hover')")
    harness.clock.run_for(20_000)
    assert harness.evaluate("window.commits") == []

    harness.evaluate("Alpine.store('undoDelete').resume('hover')")
    harness.clock.run_for(4_100)
    assert harness.evaluate("window.commits") == [False]


def test_leaving_the_page_sends_a_pending_delete_with_keepalive(harness: Page) -> None:
    harness.evaluate(_SCHEDULE)
    harness.evaluate("window.dispatchEvent(new Event('pagehide'))")

    assert harness.evaluate("window.commits") == [True]


def test_a_second_delete_sends_the_first_one_straight_away(harness: Page) -> None:
    harness.evaluate(_SCHEDULE)
    harness.evaluate(_SCHEDULE.replace("window.commits = [];", "").replace("'a'", "'b'").replace("#job-a", "#job-b"))

    assert harness.evaluate("window.commits") == [False]
    assert not harness.locator("#job-a").is_visible()
    assert not harness.locator("#job-b").is_visible()


def test_a_row_the_server_kept_shows_again_after_the_delete(harness: Page) -> None:
    """A bulk delete can succeed in part; the rows it did not delete come back."""
    harness.evaluate("window.keepItem = true")
    harness.evaluate(_SCHEDULE)
    harness.clock.run_for(8_100)

    assert harness.evaluate("window.commits") == [False]
    assert harness.locator("#job-a").is_visible()


_SEND = """
async () => {
  const tick = async () => { for (let i = 0; i < 5; i++) await Promise.resolve(); };
  window.fetch = () => Promise.resolve({ ok: true, redirected: false });
  const wrapper = document.createElement('div');
  wrapper.id = 'job-list-wrapper';
  document.body.appendChild(wrapper);
  const own = {}, stale = {};
  // Stands in for htmx: the refresh event starts the list's request.
  document.body.addEventListener('refreshJobList', () => {
    document.body.dispatchEvent(new CustomEvent('htmx:beforeRequest', { detail: { elt: wrapper, xhr: own } }));
  });
  let done = false;
  sendDelete('/jobs/x', { method: 'DELETE' }, false).then(() => { done = true; });
  await tick();
  const beforeSettle = done;
  document.body.dispatchEvent(new CustomEvent('htmx:afterSettle', { detail: { elt: wrapper, xhr: stale } }));
  await tick();
  const afterStalePoll = done;
  document.body.dispatchEvent(new CustomEvent('htmx:afterSettle', { detail: { elt: wrapper, xhr: own } }));
  await tick();
  return [beforeSettle, afterStalePoll, done];
}
"""


def test_send_delete_waits_for_the_list_refresh_it_asked_for(harness: Page) -> None:
    assert harness.evaluate(_SEND) == [False, False, True]


def test_the_clock_waits_until_both_hover_and_focus_have_left(harness: Page) -> None:
    """The pointer leaving must not restart the clock while the undo button
    still has keyboard focus."""
    harness.evaluate(_SCHEDULE)
    harness.evaluate("Alpine.store('undoDelete').pause('hover')")
    harness.evaluate("Alpine.store('undoDelete').pause('focus')")
    harness.evaluate("Alpine.store('undoDelete').resume('hover')")
    harness.clock.run_for(20_000)
    assert harness.evaluate("window.commits") == []

    harness.evaluate("Alpine.store('undoDelete').resume('focus')")
    harness.clock.run_for(8_100)
    assert harness.evaluate("window.commits") == [False]
