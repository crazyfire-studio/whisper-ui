"""Guard the design rule that secondary text uses the muted color token.

``opacity-40`` to ``opacity-80`` on base-content rendered secondary text at
2.4-4.3:1, below WCAG 2.2 AA. ``text-muted`` carries a theme color that meets
4.5:1, so templates must not dim text with opacity. Decorative ``opacity-30``
icons and ``opacity-0``/``opacity-100`` reveal toggles stay allowed.

The check is a rule over every template line, not an analysis of what each
match styles: telling text from decoration would need a renderer, and no
template has a legitimate use for these classes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_TEMPLATES = Path(__file__).resolve().parents[2] / "src" / "whisper_ui" / "web" / "templates"
_DIMMING_OPACITY = re.compile(r"\bopacity-(?:40|50|60|70|80)\b")


@pytest.mark.parametrize("template", sorted(_TEMPLATES.glob("*.html")), ids=lambda p: p.name)
def test_template_does_not_dim_text_with_opacity(template: Path) -> None:
    offenders = [
        f"{template.name}:{number}: {line.strip()}"
        for number, line in enumerate(template.read_text(encoding="utf-8").splitlines(), start=1)
        if _DIMMING_OPACITY.search(line)
    ]

    assert not offenders, (
        "opacity-40 to opacity-80 is not used anywhere in the templates, comments included: "
        "use text-muted for secondary text, and opacity-30 or a color token for decoration:\n" + "\n".join(offenders)
    )
