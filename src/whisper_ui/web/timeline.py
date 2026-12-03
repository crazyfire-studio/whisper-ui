"""Speaker turns of a transcript, placed on the viewer's timeline strip."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from whisper_ui.core.models import Segment

# Consecutive segments of one speaker closer than this read as one turn; a
# longer pause shows as a gap in the strip.
TURN_MERGE_GAP_SECONDS = 2.0


@dataclass(frozen=True)
class TimelineTurn:
    """One bar on the strip: where it starts and how wide it is, both in percent of the duration.

    ``color_class`` is the speaker's color class (``speaker-N``), or empty when
    the transcript has no speakers.
    """

    left: float
    width: float
    color_class: str


def timeline_turns(segments: Sequence[Segment], speaker_colors: dict[str, str], duration: float) -> list[TimelineTurn]:
    """Merge ``segments`` into speaker turns and place them on a 0-100 scale of ``duration``.

    Returns an empty list when the duration is unknown, so the caller can skip the strip.
    """
    if duration <= 0:
        return []
    # Turns merge by speaker, not by color: speakers past the palette share
    # one color but are still different people.
    spans: list[list] = []
    for seg in segments:
        last = spans[-1] if spans else None
        if last is not None and last[3] == seg.speaker and seg.start - last[1] < TURN_MERGE_GAP_SECONDS:
            last[1] = max(last[1], seg.end)
        else:
            color = speaker_colors.get(seg.speaker, "") if seg.speaker else ""
            spans.append([seg.start, seg.end, color, seg.speaker])
    scale = 100 / duration
    return [
        TimelineTurn(
            left=round(min(max(start, 0.0), duration) * scale, 3),
            width=round(max(min(end, duration) - max(start, 0.0), 0.0) * scale, 3),
            color_class=color,
        )
        for start, end, color, _speaker in spans
    ]
