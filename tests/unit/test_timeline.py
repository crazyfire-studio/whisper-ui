from __future__ import annotations

from whisper_ui.core.models import Segment
from whisper_ui.web.timeline import (
    OTHER_SPEAKER_CLASS,
    TURN_MERGE_GAP_SECONDS,
    SpeakerShare,
    TimelineTurn,
    speaker_shares,
    timeline_turns,
)

_COLORS = {"SPEAKER_00": "speaker-1", "SPEAKER_01": "speaker-2"}


def test_one_speakers_close_segments_merge_into_one_turn():
    segments = [
        Segment(start=0.0, end=10.0, text="a", speaker="SPEAKER_00"),
        Segment(start=10.5, end=20.0, text="b", speaker="SPEAKER_00"),
    ]

    assert timeline_turns(segments, _COLORS, 100.0) == [TimelineTurn(left=0.0, width=20.0, color_class="speaker-1")]


def test_a_new_speaker_starts_a_new_turn():
    segments = [
        Segment(start=0.0, end=10.0, text="a", speaker="SPEAKER_00"),
        Segment(start=10.0, end=30.0, text="b", speaker="SPEAKER_01"),
    ]

    assert timeline_turns(segments, _COLORS, 100.0) == [
        TimelineTurn(left=0.0, width=10.0, color_class="speaker-1"),
        TimelineTurn(left=10.0, width=20.0, color_class="speaker-2"),
    ]


def test_speakers_sharing_the_neutral_color_keep_separate_turns():
    colors = {"SPEAKER_08": "speaker-other", "SPEAKER_09": "speaker-other"}
    segments = [
        Segment(start=0.0, end=10.0, text="a", speaker="SPEAKER_08"),
        Segment(start=10.5, end=20.0, text="b", speaker="SPEAKER_09"),
    ]

    turns = timeline_turns(segments, colors, 100.0)

    assert [turn.left for turn in turns] == [0.0, 10.5]


def test_a_long_pause_splits_one_speakers_turn():
    segments = [
        Segment(start=0.0, end=10.0, text="a", speaker="SPEAKER_00"),
        Segment(start=10.0 + TURN_MERGE_GAP_SECONDS, end=20.0, text="b", speaker="SPEAKER_00"),
    ]

    assert len(timeline_turns(segments, _COLORS, 100.0)) == 2


def test_segments_without_speakers_have_no_color():
    segments = [Segment(start=0.0, end=50.0, text="a")]

    assert timeline_turns(segments, {}, 100.0) == [TimelineTurn(left=0.0, width=50.0, color_class="")]


def test_a_segment_past_the_duration_is_clipped_to_it():
    segments = [Segment(start=90.0, end=120.0, text="a", speaker="SPEAKER_00")]

    assert timeline_turns(segments, _COLORS, 100.0) == [TimelineTurn(left=90.0, width=10.0, color_class="speaker-1")]


def test_an_unknown_duration_gives_no_turns():
    segments = [Segment(start=0.0, end=1.0, text="a")]

    assert timeline_turns(segments, {}, 0.0) == []


def test_speaker_shares_list_the_most_talkative_speaker_first():
    segments = [
        Segment(start=0.0, end=10.0, text="a", speaker="SPEAKER_00"),
        Segment(start=10.0, end=40.0, text="b", speaker="SPEAKER_01"),
        Segment(start=40.0, end=50.0, text="c"),
    ]

    assert speaker_shares(segments, _COLORS) == [
        SpeakerShare("speaker-2", "SPEAKER_01", 1, 30.0, 0.75),
        SpeakerShare("speaker-1", "SPEAKER_00", 1, 10.0, 0.25),
    ]


def test_speakers_past_the_palette_share_one_last_row():
    colors = {"SPEAKER_00": "speaker-1", "SPEAKER_08": OTHER_SPEAKER_CLASS, "SPEAKER_09": OTHER_SPEAKER_CLASS}
    segments = [
        Segment(start=0.0, end=10.0, text="a", speaker="SPEAKER_08"),
        Segment(start=10.0, end=20.0, text="b", speaker="SPEAKER_09"),
        Segment(start=20.0, end=25.0, text="c", speaker="SPEAKER_00"),
    ]

    rows = speaker_shares(segments, colors)

    assert rows[-1] == SpeakerShare(OTHER_SPEAKER_CLASS, "", 2, 20.0, 0.8)
    assert rows[0].name == "SPEAKER_00"


def test_a_transcript_without_speakers_has_no_shares():
    assert speaker_shares([Segment(start=0.0, end=5.0, text="a")], {}) == []
