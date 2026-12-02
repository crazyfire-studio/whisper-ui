"""Guard against hx-boost navigation, which the page's CSP cannot support.

Each response carries its own CSP nonce. A boosted link swaps the next page's
content into the current document, whose policy still names the old nonce, so
every inline script the new page brings is blocked and the components it
defines (the upload form, the job list's bulk actions) never start. Seen on
/jobs to / and / to /jobs before navigation went back to full page loads.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_TEMPLATES = Path(__file__).resolve().parents[2] / "src" / "whisper_ui" / "web" / "templates"


@pytest.mark.parametrize("template", sorted(_TEMPLATES.glob("*.html")), ids=lambda p: p.name)
def test_template_does_not_boost_navigation(template: Path) -> None:
    assert "hx-boost" not in template.read_text(encoding="utf-8")
