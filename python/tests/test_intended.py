"""Unit tests for render_qa.intended."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from render_qa.intended import (
    ALL_KINDS,
    CUT_KINDS,
    DEFAULT_MAX_COVERAGE_RATIO,
    DEFAULT_MAX_FRAMES,
    FLICKER_KINDS,
    HOLD_KINDS,
    OFFSCREEN_KINDS,
    SCHEMA_NAME,
    IntendedError,
    IntendedEvent,
    classify_span,
    covered_mask,
    load_intended,
    parse_cut_frames,
    validate_coverage,
)


def test_constants_and_error_hierarchy() -> None:
    assert SCHEMA_NAME == "intended-events/1"
    assert FLICKER_KINDS == frozenset({"flash", "pop", "glitch"})
    assert CUT_KINDS == frozenset({"cut"})
    assert HOLD_KINDS == frozenset({"hold"})
    assert OFFSCREEN_KINDS == frozenset({"offscreen", "cutaway"})
    assert ALL_KINDS == FLICKER_KINDS | CUT_KINDS | HOLD_KINDS | OFFSCREEN_KINDS
    assert DEFAULT_MAX_FRAMES == {
        "flash": 15,
        "pop": 15,
        "glitch": 15,
        "cut": 3,
        "hold": 180,
        "offscreen": 180,
        "cutaway": 180,
    }
    assert DEFAULT_MAX_COVERAGE_RATIO == 0.25
    assert issubclass(IntendedError, ValueError)


def test_intended_event_properties_and_to_dict() -> None:
    ev = IntendedEvent(frame_range=(10, 14), kind="flash", reason="lightning", id="fx-1")
    assert ev.start == 10
    assert ev.end == 14
    assert ev.length == 5
    assert ev.to_dict() == {
        "frame_range": [10, 14],
        "kind": "flash",
        "reason": "lightning",
        "id": "fx-1",
    }

    ev_no_id = IntendedEvent(frame_range=(0, 0), kind="cut", reason="scene change")
    assert ev_no_id.length == 1
    assert ev_no_id.to_dict() == {
        "frame_range": [0, 0],
        "kind": "cut",
        "reason": "scene change",
    }
    assert load_intended([ev.to_dict(), ev_no_id.to_dict()]) == [ev, ev_no_id]


def test_load_intended_from_list_dict_and_file(tmp_path: Path) -> None:
    raw_list = [
        {"frame_range": [5, 8], "kind": "flash", "reason": "camera strobe", "id": "s1"},
        {"frameRange": [20, 22], "kind": "cut", "reason": "hard cut"},
    ]
    from_list = load_intended(raw_list)
    assert from_list == [
        IntendedEvent(frame_range=(5, 8), kind="flash", reason="camera strobe", id="s1"),
        IntendedEvent(frame_range=(20, 22), kind="cut", reason="hard cut", id=None),
    ]

    wrapped = {"schema": SCHEMA_NAME, "events": raw_list}
    assert load_intended(wrapped) == from_list

    wrapped_no_schema = {"events": raw_list}
    assert load_intended(wrapped_no_schema) == from_list

    json_path = tmp_path / "intended.json"
    json_path.write_text(json.dumps(wrapped), encoding="utf-8")
    assert load_intended(json_path) == from_list
    assert load_intended(str(json_path)) == from_list


def test_load_intended_file_errors(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(OSError):
        load_intended(missing)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(IntendedError):
        load_intended(bad_json)


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": "intended-events/999", "events": []},
        {"schema": SCHEMA_NAME},
        {"schema": SCHEMA_NAME, "events": "not-a-list"},
        "not-a-file-or-payload" if False else 123,
        [{"frame_range": [0, 1], "kind": "flash", "reason": ""}],
        [{"frame_range": [0, 1], "kind": "flash", "reason": "   \t\n"}],
        [{"frame_range": [0, 1], "kind": "flash"}],
        [{"frame_range": [0, 1], "kind": "flash", "reason": 42}],
        [{"frame_range": [0, 1], "kind": "unknown_kind", "reason": "valid"}],
        [{"frame_range": [0, 1], "reason": "valid"}],
        [{"frame_range": [True, 2], "kind": "flash", "reason": "bool start"}],
        [{"frame_range": [0, False], "kind": "flash", "reason": "bool end"}],
        [{"frame_range": [0.0, 2], "kind": "flash", "reason": "float start"}],
        [{"frame_range": [5, 4], "kind": "flash", "reason": "reversed range"}],
        [{"frame_range": [-1, 2], "kind": "flash", "reason": "negative start"}],
        [{"frame_range": [1], "kind": "flash", "reason": "too short"}],
        [{"frame_range": [1, 2, 3], "kind": "flash", "reason": "too long"}],
        [{"kind": "flash", "reason": "missing range"}],
        [
            {
                "frame_range": [1, 2],
                "frameRange": [1, 2],
                "kind": "flash",
                "reason": "duplicate range keys",
            }
        ],
        [{"frame_range": [0, 1], "kind": "flash", "reason": "bad id", "id": 99}],
        ["not-an-object"],
    ],
)
def test_load_intended_rejects_malformed_inputs(payload: object) -> None:
    with pytest.raises(IntendedError):
        load_intended(payload)  # type: ignore[arg-type]


def test_load_intended_max_frames_limits() -> None:
    # Exact boundaries pass.
    ok = load_intended(
        [
            {"frame_range": [0, 14], "kind": "flash", "reason": "15 frames"},
            {"frame_range": [20, 22], "kind": "cut", "reason": "3 frames"},
            {"frame_range": [100, 279], "kind": "hold", "reason": "180 frames"},
            {"frame_range": [300, 479], "kind": "offscreen", "reason": "180 frames"},
            {"frame_range": [500, 679], "kind": "cutaway", "reason": "180 frames"},
        ]
    )
    assert [ev.length for ev in ok] == [15, 3, 180, 180, 180]

    # One frame over default limit fails.
    with pytest.raises(IntendedError):
        load_intended([{"frame_range": [0, 15], "kind": "flash", "reason": "16 frames"}])
    with pytest.raises(IntendedError):
        load_intended([{"frame_range": [0, 3], "kind": "cut", "reason": "4 frames"}])
    with pytest.raises(IntendedError):
        load_intended([{"frame_range": [0, 180], "kind": "hold", "reason": "181 frames"}])

    # Custom override works.
    custom = load_intended(
        [{"frame_range": [0, 19], "kind": "flash", "reason": "custom 20"}],
        max_frames={"flash": 20},
    )
    assert custom[0].length == 20

    with pytest.raises(IntendedError):
        load_intended(
            [{"frame_range": [0, 2], "kind": "flash", "reason": "too long for custom"}],
            max_frames={"flash": 2},
        )
    with pytest.raises(IntendedError):
        load_intended([], max_frames={"flash": 0})
    with pytest.raises(IntendedError):
        load_intended([], max_frames={"flash": True})  # type: ignore[dict-item]


def test_parse_cut_frames_valid_and_invalid() -> None:
    events = parse_cut_frames("120,240")
    assert events == [
        IntendedEvent(frame_range=(120, 120), kind="cut", reason="declared source cut"),
        IntendedEvent(frame_range=(240, 240), kind="cut", reason="declared source cut"),
    ]

    spaced = parse_cut_frames(" 0 , 42 ")
    assert [ev.frame_range for ev in spaced] == [(0, 0), (42, 42)]

    for bad in ("", "   ", "-1", "10,-5", "abc", "12.5", "120,", ",120", "120,,240", "+5"):
        with pytest.raises(IntendedError):
            parse_cut_frames(bad)


def test_validate_coverage_limits_overlap_and_clamping() -> None:
    evs = [
        IntendedEvent(frame_range=(0, 9), kind="flash", reason="f1"),
        IntendedEvent(frame_range=(5, 14), kind="pop", reason="overlaps f1"),
        IntendedEvent(frame_range=(95, 110), kind="glitch", reason="clamped past end"),
        IntendedEvent(frame_range=(120, 125), kind="flash", reason="completely past end"),
    ]
    # Unique covered frames in [0, 99]: [0..14] (15) + [95..99] (5) = 20 / 100 = 0.20
    assert validate_coverage(evs, 100) == pytest.approx(0.20)
    assert validate_coverage(evs, 0) == 0.0
    assert validate_coverage(evs, -10) == 0.0

    # Exact 25% boundary passes.
    exact = [
        IntendedEvent(frame_range=(0, 14), kind="flash", reason="15"),
        IntendedEvent(frame_range=(20, 29), kind="pop", reason="10"),
    ]
    assert validate_coverage(exact, 100) == pytest.approx(0.25)

    # Exceeding 25% fails.
    over = exact + [IntendedEvent(frame_range=(50, 50), kind="glitch", reason="+1")]
    with pytest.raises(IntendedError):
        validate_coverage(over, 100)

    # Kind filtering ignores unrelated kinds.
    mixed = [
        IntendedEvent(frame_range=(0, 79), kind="hold", reason="long hold"),
        IntendedEvent(frame_range=(90, 94), kind="flash", reason="short flash"),
    ]
    assert validate_coverage(mixed, 100, kinds=FLICKER_KINDS) == pytest.approx(0.05)
    with pytest.raises(IntendedError):
        validate_coverage(mixed, 100, kinds=HOLD_KINDS)
    assert validate_coverage(mixed, 100, kinds=HOLD_KINDS, max_ratio=0.80) == pytest.approx(0.80)


def test_validate_coverage_with_offset() -> None:
    # Window is [100, 199] (total_frames=100, offset=100).
    # Events strictly outside [100, 199] do not consume quota.
    evs = [
        IntendedEvent(frame_range=(0, 80), kind="hold", reason="before window"),
        IntendedEvent(frame_range=(90, 104), kind="flash", reason="straddles start: 100..104 (5)"),
        IntendedEvent(frame_range=(150, 159), kind="pop", reason="inside window: 150..159 (10)"),
        IntendedEvent(frame_range=(195, 210), kind="glitch", reason="straddles end: 195..199 (5)"),
        IntendedEvent(frame_range=(250, 350), kind="hold", reason="after window"),
    ]
    assert validate_coverage(evs, 100, offset=100) == pytest.approx(0.20)

    # Exceeding 25% inside the offset window raises IntendedError.
    over_window = evs + [
        IntendedEvent(frame_range=(120, 125), kind="flash", reason="pushes window to 26%"),
    ]
    with pytest.raises(IntendedError):
        validate_coverage(over_window, 100, offset=100)


def test_classify_span_containment_and_priority() -> None:
    cut_ev = IntendedEvent(frame_range=(10, 12), kind="cut", reason="scene cut")
    flash_ev = IntendedEvent(frame_range=(10, 14), kind="flash", reason="strobe")
    hold_ev = IntendedEvent(frame_range=(30, 50), kind="hold", reason="title card")

    # Full containment in intended kind.
    assert classify_span(11, 13, [flash_ev]) == ("intended", flash_ev)
    assert classify_span(10, 14, [flash_ev]) == ("intended", flash_ev)

    # Priority: intended_kinds wins over cut_kinds even when cut comes first.
    assert classify_span(10, 12, [cut_ev, flash_ev]) == ("intended", flash_ev)

    # Full containment in cut kind.
    assert classify_span(10, 12, [cut_ev]) == ("source_cut", cut_ev)

    # Partial overlap / spill outside declared range is a defect.
    assert classify_span(9, 12, [flash_ev]) == ("defect", None)
    assert classify_span(12, 15, [flash_ev]) == ("defect", None)
    assert classify_span(9, 15, [flash_ev]) == ("defect", None)

    # Non-matching kind is a defect under default kinds, matches with custom kinds.
    assert classify_span(35, 40, [hold_ev]) == ("defect", None)
    assert classify_span(35, 40, [hold_ev], intended_kinds=HOLD_KINDS) == ("intended", hold_ev)


def test_covered_mask_offset_and_kind_filtering() -> None:
    evs = [
        IntendedEvent(frame_range=(2, 4), kind="flash", reason="f1"),
        IntendedEvent(frame_range=(6, 7), kind="cut", reason="c1"),
        IntendedEvent(frame_range=(10, 12), kind="pop", reason="p1"),
    ]
    assert covered_mask(0, evs, kinds=FLICKER_KINDS) == []
    assert covered_mask(-3, evs, kinds=FLICKER_KINDS) == []

    mask0 = covered_mask(12, evs, kinds=FLICKER_KINDS, offset=0)
    assert mask0 == [
        False,  # 0
        False,  # 1
        True,   # 2
        True,   # 3
        True,   # 4
        False,  # 5
        False,  # 6 (cut, filtered out)
        False,  # 7 (cut, filtered out)
        False,  # 8
        False,  # 9
        True,   # 10
        True,   # 11
    ]

    mask_off = covered_mask(6, evs, kinds=FLICKER_KINDS | CUT_KINDS, offset=3)
    # Frames 3, 4, 5, 6, 7, 8
    assert mask_off == [True, True, False, True, True, False]
