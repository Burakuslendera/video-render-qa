"""word-timings/1 loader and the speech-interval helpers (shared by S01 and later tools)."""
import json

import numpy as np
import pytest

from render_qa import word_timings as wt


def doc(*words):
    return {"schema": "word-timings/1", "words": [{"start_s": s, "end_s": e, "word": w} for s, e, w in words]}


def test_load_sorts_by_start_and_accepts_dict_list_and_file(tmp_path):
    d = doc((2.0, 2.5, "b"), (0.5, 1.0, "a"))
    ws = wt.load_word_timings(d)
    assert [w.word for w in ws] == ["a", "b"]
    assert wt.load_word_timings(d["words"]) == ws
    p = tmp_path / "w.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    assert wt.load_word_timings(p) == ws and wt.load_word_timings(str(p)) == ws
    assert wt.load_word_timings({"words": []}) == []  # schema tag is optional, an empty list is valid


@pytest.mark.parametrize("bad", [
    {"schema": "word-timings/2", "words": []},
    {"schema": "word-timings/1"},
    {"words": "x"},
    None,
    3,
    [1],
    [{"start_s": 0, "end_s": 1}],
    [{"start_s": 0, "end_s": 1, "word": 5}],
    [{"start_s": "0", "end_s": 1, "word": "a"}],
    [{"start_s": True, "end_s": 1, "word": "a"}],
    [{"start_s": 0, "end_s": float("nan"), "word": "a"}],
    [{"start_s": 0, "end_s": float("inf"), "word": "a"}],
    [{"start_s": -0.1, "end_s": 1, "word": "a"}],
    [{"start_s": 2, "end_s": 1, "word": "a"}],
    [{"start_s": 0, "end_s": 10 ** 400, "word": "a"}],
    [{"start_s": -(10 ** 400), "end_s": 1, "word": "a"}],
])
def test_malformed_input_raises_a_clear_error(bad):
    with pytest.raises(wt.WordTimingsError):
        wt.load_word_timings(bad)
    assert issubclass(wt.WordTimingsError, ValueError)


def test_invalid_json_file_error_does_not_name_the_path(tmp_path):
    p = tmp_path / "secret_dir" / "w.json"
    p.parent.mkdir()
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(wt.WordTimingsError) as ei:
        wt.load_word_timings(p)
    assert "secret_dir" not in str(ei.value)
    p.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(wt.WordTimingsError):
        wt.load_word_timings(p)


def test_speech_intervals_pad_clip_and_merge():
    ws = wt.load_word_timings(doc((0.1, 0.5, "a"), (0.4, 0.9, "b"), (2.0, 2.2, "c"), (2.5, 2.6, "d")))
    assert wt.speech_intervals(ws, 0.0) == [(0.1, 0.9), (2.0, 2.2), (2.5, 2.6)]
    iv = wt.speech_intervals(ws, 0.15)
    assert iv[0] == (0.0, pytest.approx(1.05))  # start clipped at 0
    assert len(iv) == 2 and iv[1][0] == pytest.approx(1.85)  # gap of 0.3 s closes with 0.15 s pad on each side
    assert wt.speech_intervals([], 0.2) == []
    with pytest.raises(wt.WordTimingsError):
        wt.speech_intervals(ws, -1.0)
    with pytest.raises(wt.WordTimingsError):
        wt.speech_intervals(ws, float("nan"))


def test_overlap_is_strict_and_speech_mask_covers_frame_spans():
    iv = [(1.0, 2.0)]
    m = wt.overlap_mask([0.0, 0.5, 1.5, 2.0, 2.5], [1.0, 1.2, 1.6, 3.0, 3.0], iv)
    assert m.tolist() == [False, True, True, False, False]  # touching at a single instant is not an overlap
    sm = wt.speech_mask(6, 2.0, iv)  # frames of 0.5 s: [0,.5) [.5,1) [1,1.5) [1.5,2) [2,2.5) [2.5,3)
    assert sm.tolist() == [False, False, True, True, False, False]
    assert wt.speech_mask(3, 30.0, []).tolist() == [False] * 3
    assert wt.speech_mask(0, 30.0, iv).shape == (0,)
    with pytest.raises(wt.WordTimingsError):
        wt.speech_mask(3, 0.0, iv)
    assert isinstance(wt.overlap_mask([], [], iv), np.ndarray)


def test_unsupported_schema_value_is_truncated_in_the_error():
    with pytest.raises(wt.WordTimingsError) as ei:
        wt.load_word_timings({"schema": "x" * 500, "words": []})
    assert len(str(ei.value)) < 150 and "x" * 41 not in str(ei.value)
