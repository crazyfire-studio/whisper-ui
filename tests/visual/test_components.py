"""Visual regression for the design-alignment components (the UI realignment).

Renders the compiled stylesheet in a headless browser and asserts the visual
cues that must not silently regress:

* the soft-alert left accent bar stays distinct from the alert surface — the
  non-color cue that pairs with the per-variant icon (see ``_alert.html``);
* a select chip shrinks with a narrow column instead of widening the page;
* x-cloak hides an element until Alpine starts;
* a popover spans the action row on phones and hangs off its button from md;
* a timeline turn takes its speaker's color, and a speakerless one stays
  visible against the strip;
* hiding a speaker hides their lines and fades their turns;
* transcript search highlights matches in place, steps through them and
  puts the text back when cleared.

Like ``test_contrast.py`` this reads *rendered* sRGB colors (OKLCH lightness is
not a reliable proxy), so it is the objective oracle for these CSS tokens.

Run with ``pytest -m visual`` (needs ``playwright install chromium``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.visual

_HARNESS = Path(__file__).parent / "harness.html"

_TO_RGB = """
(el, prop) => {
  const ctx = document.createElement('canvas').getContext('2d');
  ctx.fillStyle = getComputedStyle(el)[prop];
  ctx.fillRect(0, 0, 1, 1);
  const d = ctx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2], d[3]];
}
"""


def _rgb(locator, prop: str) -> tuple[int, int, int]:
    r, g, b, _a = locator.evaluate(_TO_RGB, prop)
    return (r, g, b)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_alert_accent_bar_is_distinct_from_surface(page: Page, theme: str) -> None:
    """The 4px left accent bar must not blend into the soft alert surface."""
    page.goto(_HARNESS.resolve().as_uri())
    alert = page.locator(f"#alert-{theme}")
    assert alert.evaluate("el => getComputedStyle(el).borderLeftWidth") == "4px"
    bar = _rgb(alert, "borderLeftColor")
    surface = _rgb(alert, "backgroundColor")
    assert bar != surface, f"{theme}: accent bar {bar} == surface {surface} (bar invisible)"


def test_select_chip_shrinks_to_a_narrow_column(page: Page) -> None:
    """A select sizes to its longest option; the chip must not outgrow its column."""
    page.goto(_HARNESS.resolve().as_uri())
    column = page.locator("#narrow-column").bounding_box()
    chip = page.locator("#long-select-chip").bounding_box()
    assert chip["width"] <= column["width"], f"chip {chip['width']}px wider than column {column['width']}px"


def test_x_cloak_hides_until_alpine_starts(page: Page) -> None:
    page.goto(_HARNESS.resolve().as_uri())
    assert not page.locator("#cloaked").is_visible()


def test_popover_spans_the_action_row_on_phones(page: Page) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(_HARNESS.resolve().as_uri())
    row = page.locator("#action-row").bounding_box()
    popover = page.locator("#open-popover").bounding_box()
    assert abs(popover["x"] - row["x"]) <= 1
    assert abs(popover["width"] - row["width"]) <= 1


def test_popover_hangs_off_its_button_from_md(page: Page) -> None:
    page.set_viewport_size({"width": 1024, "height": 768})
    page.goto(_HARNESS.resolve().as_uri())
    wrap = page.locator("#popover-wrap").bounding_box()
    popover = page.locator("#open-popover").bounding_box()
    assert abs((popover["x"] + popover["width"]) - (wrap["x"] + wrap["width"])) <= 1


def test_timeline_turns_take_their_speakers_color(page: Page) -> None:
    page.goto(_HARNESS.resolve().as_uri())
    assert _rgb(page.locator("#turn-speaker"), "backgroundColor") == _rgb(page.locator("#speaker-1-color"), "color")
    strip = _rgb(page.locator("#strip"), "backgroundColor")
    assert _rgb(page.locator("#turn-plain"), "backgroundColor") != strip


def test_hiding_a_speaker_hides_their_lines_and_fades_their_turns(page: Page) -> None:
    page.goto(_HARNESS.resolve().as_uri())
    assert not page.locator("#hidden-line").is_visible()
    assert page.locator("#shown-line").is_visible()
    assert page.locator("#faded-turn").evaluate("el => getComputedStyle(el).opacity") == "0.2"


_SEARCH = """
(query) => {
  const search = window.transcriptSearch({count: '{n}/{total}', none: 'none', onEnter: 'enter'}, true);
  search.query = query;
  search.applySearch();
  const first = search.countText();
  search.step(1);
  return {
    first,
    after: search.countText(),
    marks: document.querySelectorAll('#search-lines mark').length,
    current: document.querySelector('#search-lines mark.is-current').closest('.segment').dataset.start,
    escaped: document.querySelector('#search-lines .segment-text').innerHTML,
    cleared: (search.clearSearch(), document.querySelectorAll('#search-lines mark').length),
  };
}
"""


def test_transcript_search_highlights_and_steps_through_matches(page: Page) -> None:
    page.goto(_HARNESS.resolve().as_uri())
    result = page.evaluate(_SEARCH, "beta")
    assert result["first"] == "1/2"
    assert result["after"] == "2/2"
    assert result["marks"] == 3
    assert result["current"] == "9"
    assert result["escaped"].endswith("beta</mark> &lt;b&gt;")
    assert result["cleared"] == 0


def test_a_file_picker_is_focusable_and_shows_its_focus_on_the_label(page: Page) -> None:
    page.goto(_HARNESS.resolve().as_uri())
    for _ in range(30):
        page.keyboard.press("Tab")
        if page.evaluate("document.activeElement.id") == "picker-input":
            break
    assert page.evaluate("document.activeElement.id") == "picker-input"
    assert page.locator("#picker").evaluate("el => getComputedStyle(el).outlineStyle") != "none"
