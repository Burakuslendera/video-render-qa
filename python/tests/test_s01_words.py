"""S01 with --words: a static window is flagged only when it is also silent (word timings)."""
import json

import pytest

import synth_media as sm
from conftest import needs_ffmpeg
from render_qa import gates as G
from render_qa import intended as I
from render_qa import screen_gates as sg
from render_qa import word_timings as wt

FPS = 30
# gate dicts produced by the code before --words existed (screen_gates at origin/main), sort_keys JSON
GOLDEN = json.loads(r'''{"flat": {"detail": {"flat_frames": 60, "longest_flat_run_frames": 60, "longest_flat_run_start_s": 2.0, "median_step_mean": 1.0, "min_window_mean": 1.0, "steps": 119, "threshold_source": "S", "window_frames": 30, "window_start_s": 0.0}, "id": "S01", "lesson": "RQ-01", "name": "blank or static frames", "status": "WARN", "threshold": "window mean >= 0.05 and flat run < 30 frames", "value": 1.0}, "good": {"detail": {"flat_frames": 0, "longest_flat_run_frames": 0, "longest_flat_run_start_s": null, "median_step_mean": 1.0, "min_window_mean": 1.0, "steps": 119, "threshold_source": "S", "window_frames": 30, "window_start_s": 0.0}, "id": "S01", "lesson": "RQ-01", "name": "blank or static frames", "status": "PASS", "threshold": "window mean >= 0.05 and flat run < 30 frames", "value": 1.0}, "hold": {"detail": {"flat_frames": 0, "intended_holds": [{"frame_range": [155, 199], "kind": "hold", "reason": "end hold"}], "longest_flat_run_frames": 0, "longest_flat_run_start_s": null, "median_step_mean": 1.0, "min_window_mean": 0.0, "steps": 199, "threshold_source": "S", "window_frames": 30, "window_start_s": 0.667}, "id": "S01", "lesson": "RQ-01", "name": "blank or static frames", "status": "WARN", "threshold": "window mean >= 0.05 and flat run < 30 frames", "value": 0.0}, "plain": {"detail": {"flat_frames": 0, "longest_flat_run_frames": 0, "longest_flat_run_start_s": null, "median_step_mean": 0.5, "min_window_mean": 0.0, "steps": 120, "threshold_source": "S", "window_frames": 30, "window_start_s": 2.0}, "id": "S01", "lesson": "RQ-01", "name": "blank or static frames", "status": "WARN", "threshold": "window mean >= 0.05 and flat run < 30 frames", "value": 0.0}, "sprinkled": {"detail": {"flat_frames": 0, "intended_holds": [{"frame_range": [24, 25], "kind": "hold", "reason": "beat"}, {"frame_range": [49, 50], "kind": "hold", "reason": "beat"}, {"frame_range": [74, 75], "kind": "hold", "reason": "beat"}, {"frame_range": [99, 100], "kind": "hold", "reason": "beat"}], "longest_flat_run_frames": 0, "longest_flat_run_start_s": null, "median_step_mean": 0.0, "min_window_mean": 0.0, "steps": 119, "threshold_source": "S", "window_frames": 30, "window_start_s": null}, "id": "S01", "lesson": "RQ-01", "name": "blank or static frames", "status": "WARN", "threshold": "window mean >= 0.05 and flat run < 30 frames", "value": 0.0}}''')


def words(*spans):
    return wt.load_word_timings([{"start_s": s, "end_s": e, "word": "w"} for s, e in spans])


def cases():
    hold = [I.IntendedEvent(frame_range=(155, 199), kind="hold", reason="end hold")]
    holds = [I.IntendedEvent(frame_range=(a, a + 1), kind="hold", reason="beat") for a in (24, 49, 74, 99)]
    return {
        "plain": sg.gate_s01([1.0] * 60 + [0.0] * 60, [50.0] * 121, FPS),
        "flat": sg.gate_s01([1.0] * 119, [50.0] * 60 + [0.0] * 60, FPS),
        "good": sg.gate_s01([1.0] * 119, [50.0] * 120, FPS),
        "hold": sg.gate_s01([1.0] * 20 + [0.0] * 35 + [1.0] * 100 + [0.0] * 44, [50.0] * 200, FPS, intended=hold),
        "sprinkled": sg.gate_s01([5.0] * 10 + [0.0] * 109, [50.0] * 120, FPS, intended=holds),
    }


def test_without_words_the_gate_dict_is_unchanged():
    got = cases()
    assert json.loads(json.dumps(got, sort_keys=True)) == GOLDEN
    assert json.dumps(got, sort_keys=True) == json.dumps(GOLDEN, sort_keys=True)
    for g in got.values():
        assert "words_input" not in g["detail"] and "static_under_speech" not in g["detail"]


# static steps 60..119 (2.0 s .. 4.0 s of a 4.03 s clip): static windows start between 2.0 s and 3.0 s
DIFF = [1.0] * 60 + [0.0] * 60
SPREAD = [50.0] * 121


def test_static_and_silent_warns_and_strict_fails():
    w = words((0.2, 1.0))
    g = sg.gate_s01(DIFF, SPREAD, FPS, words=w, words_name="narration.json")
    assert g["status"] == "WARN"
    assert g["detail"]["static_windows_silent"] > 0 and g["detail"]["static_under_speech"] == []
    assert g["detail"]["words_input"] == "narration.json" and g["detail"]["words_count"] == 1
    assert sg.gate_s01(DIFF, SPREAD, FPS, sg.Thresholds(strict_style=True), words=w)["status"] == "FAIL"
    # an empty word list means no speech anywhere: same verdict as without --words
    assert sg.gate_s01(DIFF, SPREAD, FPS, words=[])["status"] == "WARN"


def test_static_under_speech_passes_with_information():
    g = sg.gate_s01(DIFF, SPREAD, FPS, words=words((1.9, 4.2)), words_name="n.json")
    assert g["status"] == "PASS"
    d = g["detail"]
    assert d["static_windows_silent"] == 0 and d["static_windows_under_speech"] > 0
    assert d["static_under_speech"] == [{"start_s": 1.967, "end_s": 4.0}]  # first static window starts at step 59
    assert g["value"] == 0.0 and d["min_window_mean"] == 0.0  # the measurement itself is unchanged
    assert sg.gate_s01(DIFF, SPREAD, FPS, sg.Thresholds(strict_style=True), words=words((1.9, 4.2)))["status"] == "PASS"


def test_partial_overlap_and_a_late_silent_window():
    # speech covers the first part of the static stretch only: the last windows are silent
    g = sg.gate_s01(DIFF, SPREAD, FPS, words=words((1.0, 2.2)))
    assert g["status"] == "WARN"
    assert g["detail"]["static_windows_under_speech"] > 0 and g["detail"]["static_windows_silent"] > 0
    # a word that only touches the first static window from before does not cover it (pad 0), and a word that
    # reaches into the first window only does not cover the later ones
    th = sg.Thresholds(speech_pad_s=0.0)
    one = [1.0] * 60 + [0.0] * 30 + [1.0] * 30  # three static windows, steps [59,89], [60,90] and [61,91]
    assert sg.gate_s01(one, SPREAD, FPS, th, words=words((0.0, 59 / FPS)))["detail"][
        "static_windows_under_speech"] == 0
    g = sg.gate_s01(one, SPREAD, FPS, th, words=words((0.0, 59 / FPS + 0.01)))
    assert g["status"] == "WARN" and g["detail"]["static_windows_under_speech"] == 1
    # a 10 ms word inside every static window is enough
    assert sg.gate_s01(one, SPREAD, FPS, th, words=words((2.5, 2.51)))["status"] == "PASS"
    assert sg.gate_s01(one, SPREAD, FPS, th, words=words((2.5, 2.51)), words_name="x")["detail"][
        "static_windows_silent"] == 0
    assert sg.gate_s01(one, SPREAD, FPS, th)["status"] == "WARN"


def test_padding_widens_the_speech():
    one = [1.0] * 60 + [0.0] * 30 + [1.0] * 30
    w = words((0.5, 1.0))  # the static windows start at 1.967 s: 0.97 s after the word
    assert sg.gate_s01(one, SPREAD, FPS, sg.Thresholds(speech_pad_s=0.15), words=w)["status"] == "WARN"
    assert sg.gate_s01(one, SPREAD, FPS, sg.Thresholds(speech_pad_s=1.2), words=w)["status"] == "PASS"
    with pytest.raises(wt.WordTimingsError):
        sg.gate_s01(one, SPREAD, FPS, sg.Thresholds(speech_pad_s=-1.0), words=w)


def test_overlapping_words_are_merged():
    g = sg.gate_s01(DIFF, SPREAD, FPS, words=words((1.9, 3.2), (2.8, 4.2), (2.9, 3.0)))
    assert g["status"] == "PASS" and g["detail"]["speech_intervals"] == 1 and g["detail"]["words_count"] == 3


def test_blank_flat_run_is_read_together_with_speech():
    diff, spread = [1.0] * 119, [50.0] * 60 + [0.0] * 60
    assert sg.gate_s01(diff, spread, FPS)["status"] == "WARN"
    assert sg.gate_s01(diff, spread, FPS, words=words((0.0, 1.0)))["status"] == "WARN"
    g = sg.gate_s01(diff, spread, FPS, words=words((1.9, 4.2)))
    assert g["status"] == "PASS" and g["detail"]["static_under_speech"] == [{"start_s": 2.0, "end_s": 4.0}]


def test_words_combine_with_intended_holds():
    # undeclared 35-step freeze at 20..54 plus a declared hold at 155..199
    diff = [1.0] * 20 + [0.0] * 35 + [1.0] * 100 + [0.0] * 44
    spread = [50.0] * 200
    hold = [I.IntendedEvent(frame_range=(155, 199), kind="hold", reason="end hold")]
    # the hold stays masked even though nobody speaks there
    g = sg.gate_s01(diff, spread, FPS, intended=hold, words=words((0.5, 2.0)))
    assert g["status"] == "PASS" and g["detail"]["static_windows_silent"] == 0
    assert g["detail"]["static_under_speech"] and g["detail"]["intended_holds"][0]["frame_range"] == [155, 199]
    # speech somewhere else: the undeclared freeze is silent again
    assert sg.gate_s01(diff, spread, FPS, intended=hold, words=words((4.0, 5.0)))["status"] == "WARN"
    # without the hold the silent tail is a violation even under speech of the first freeze
    assert sg.gate_s01(diff, spread, FPS, words=words((0.5, 2.0)))["status"] == "WARN"


def test_words_with_sprinkled_holds_use_the_unheld_steps():
    diff = [5.0] * 10 + [0.0] * 109
    spread = [50.0] * 120
    holds = [I.IntendedEvent(frame_range=(a, a + 1), kind="hold", reason="beat") for a in (24, 49, 74, 99)]
    assert sg.gate_s01(diff, spread, FPS, intended=holds, words=words((0.0, 4.2)))["status"] == "PASS"
    assert sg.gate_s01(diff, spread, FPS, intended=holds, words=words((0.0, 0.5)))["status"] == "WARN"


@needs_ffmpeg
def test_video_end_to_end_and_cli(tmp_path, capsys):
    good = sm.moving_frames(200)
    v = sm.write_video(tmp_path / "frozen.mp4", sm.frozen_tail(good, 155))  # static from 5.17 s to the end
    speech = tmp_path / "narr" / "words.json"
    speech.parent.mkdir()
    speech.write_text(json.dumps({"schema": "word-timings/1", "words": [
        {"start_s": 4.0, "end_s": 7.0, "word": "x"}]}), encoding="utf-8")
    silent = tmp_path / "silent_words.json"
    silent.write_text(json.dumps([{"start_s": 0.5, "end_s": 1.0, "word": "x"}]), encoding="utf-8")

    assert sg.run(v, only=["S01"])["gates"][0]["status"] == "WARN"
    under = sg.run(v, only=["S01"], words=speech)
    g = under["gates"][0]
    assert g["status"] == "PASS" and g["detail"]["words_input"] == "words.json" and g["detail"]["static_under_speech"]
    assert "words.json" in under["inputs"]
    assert sg.run(v, only=["S01"], words=silent)["gates"][0]["status"] == "WARN"

    out = tmp_path / "o.json"
    assert sg.main(["--video", str(v), "--words", str(speech), "--only", "S01", "-o", str(out)]) == 0
    assert G.validation_errors(G.read(out)) == []
    assert sg.main(["--video", str(v), "--words", str(silent), "--only", "S01", "--strict-style"]) == 1
    # a wide pad turns the silent file into speech under the static stretch
    assert sg.main(["--video", str(v), "--words", str(silent), "--speech-pad-s", "5", "--only", "S01"]) == 0
    capsys.readouterr()
    assert sg.main(["--video", str(v), "--words", str(silent), "--speech-pad-s", "-1", "--only", "S01"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    assert sg.main(["--video", str(v), "--words", str(bad), "--only", "S01"]) == 2
    err = capsys.readouterr().err
    assert "usage error" in err and str(tmp_path) not in err
    assert sg.main(["--video", str(v), "--words", str(tmp_path / "missing.json"), "--only", "S01"]) == 3


def test_a_word_inside_a_hold_does_not_cover_the_frames_around_it():
    # 200 static frames, a 10-frame hold every 30 frames, one 33 ms word in each hold, no padding
    diff = [0.0] * 199
    holds = [I.IntendedEvent(frame_range=(a, a + 9), kind="hold", reason="r") for a in range(20, 200, 30)]
    th = sg.Thresholds(speech_pad_s=0.0)
    assert sg.gate_s01(diff, [50.0] * 200, FPS, th, intended=holds)["status"] == "WARN"
    in_holds = words(*[((a + 2) / FPS, (a + 3) / FPS) for a in range(20, 200, 30)])
    g = sg.gate_s01(diff, [50.0] * 200, FPS, th, intended=holds, words=in_holds)
    assert g["status"] == "WARN" and g["detail"]["static_windows_silent"] > 0
    assert g["detail"]["static_windows_under_speech"] == 0
    # speech over the un-held steps does cover them
    assert sg.gate_s01(diff, [50.0] * 200, FPS, th, intended=holds, words=words((0.0, 7.0)))["status"] == "PASS"


def test_a_violation_under_words_points_at_the_silent_window():
    # frozen 0.67 .. 2.0 s under speech, near-static stretch from about 4 s that nobody speaks over
    diff = [1.0] * 20 + [0.0] * 40 + [1.0] * 60 + [0.0] * 40 + [1.0] * 40
    spread = [50.0] * 201
    plain = sg.gate_s01(diff, spread, FPS)
    g = sg.gate_s01(diff, spread, FPS, words=words((0.5, 2.5)))
    assert g["status"] == "WARN" and plain["status"] == "WARN"
    d = g["detail"]
    assert 3.9 <= d["window_start_s"] <= 4.4 and plain["detail"]["window_start_s"] < 1.0
    assert d["static_silent"] and d["static_silent"][0]["start_s"] >= 3.9
    assert d["static_silent_count"] == len(d["static_silent"]) and d["static_under_speech"]
    # all windows under speech: the measurement stays the plain minimum
    ok = sg.gate_s01(diff, spread, FPS, words=words((0.0, 6.0)))
    assert ok["status"] == "PASS" and ok["detail"]["window_start_s"] == plain["detail"]["window_start_s"]
    assert ok["detail"]["static_silent"] == [] and ok["detail"]["static_silent_count"] == 0


def test_silent_flat_run_is_reported_and_counts_are_split():
    diff, spread = [1.0] * 119, [50.0] * 20 + [0.0] * 40 + [50.0] * 20 + [0.0] * 40
    g = sg.gate_s01(diff, spread, FPS, words=words((0.0, 2.2)))
    d = g["detail"]
    assert g["status"] == "WARN"
    assert d["static_windows_silent"] == 0 and d["flat_runs_silent"] == 1
    assert d["longest_flat_run_frames"] == 40 and d["longest_flat_run_start_s"] == 2.667  # the silent run, not the spoken one
    assert type(d["longest_flat_run_start_s"]) is float
    assert d["static_silent_count"] == 1 and d["static_under_speech_count"] == 1


def test_threshold_text_and_notm_details_with_words():
    w = words((1.0, 2.0))
    assert "static windows under speech are info" in sg.gate_s01(DIFF, SPREAD, FPS, words=w)["threshold"]
    assert "under speech" not in sg.gate_s01(DIFF, SPREAD, FPS)["threshold"]
    short = sg.gate_s01([1.0] * 10, [50.0] * 11, FPS, words=w, words_name="n.json")
    assert short["status"] == "NOTM" and short["detail"]["words_input"] == "n.json" and short["detail"]["words_count"] == 1
    allhold = sg.gate_s01([0.0] * 60, [50.0] * 61, FPS, intended=[I.IntendedEvent(frame_range=(0, 60), kind="hold",
                                                                                 reason="r")], words=w)
    assert allhold["status"] == "NOTM" and allhold["detail"]["words_count"] == 1
    assert "words_input" not in sg.gate_s01([1.0] * 10, [50.0] * 11, FPS)["detail"]


def test_run_validates_words_objects_and_the_pad_before_anything_runs():
    with pytest.raises(wt.WordTimingsError):
        sg.run(None, only=["S01"], words=[{"start_s": 2, "end_s": 1, "word": "a"}])
    with pytest.raises(wt.WordTimingsError):
        sg.run(None, only=["S01"], words=[1])
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(wt.WordTimingsError):
            sg.run(None, only=["S01"], th=sg.Thresholds(speech_pad_s=bad))
    r = sg.run(None, only=["S01"], words=[{"start_s": 0.1, "end_s": 0.2, "word": "a"}])
    assert r["gates"][0]["status"] == "NOTM" and r["gates"][0]["detail"]["words_count"] == 1
    r = sg.run(None, only=["S01"], words=words((0.1, 0.2)))
    assert r["gates"][0]["detail"]["words_count"] == 1


def test_cli_rejects_a_bad_pad_without_a_video(capsys):
    for pad in ("-1", "nan"):
        assert sg.main(["--words", "unused.json", "--speech-pad-s", pad, "--only", "S01"]) == 2
    assert "usage error" in capsys.readouterr().err


# ---- follow-up fixes (#198)

def test_flat_run_only_warn_does_not_point_at_a_spoken_static_window():
    # a static stretch under speech (0 .. 1.5 s) and a silent frozen picture from 4.03 s to 6 s
    diff = [0.0] * 40 + [1.0] * 200
    spread = [50.0] * 121 + [0.0] * 60 + [50.0] * 60
    g = sg.gate_s01(diff, spread, FPS, words=words((0.0, 1.5)))
    d = g["detail"]
    assert g["status"] == "WARN" and d["static_windows_silent"] == 0 and d["static_windows_under_speech"] > 0
    assert g["value"] is None and d["window_start_s"] is None and d["min_window_mean"] is None
    assert d["flat_runs_silent"] == 1 and d["longest_flat_run_frames"] >= 30
    assert 4.0 <= d["longest_flat_run_start_s"] <= 4.1
    assert d["static_under_speech"] and d["static_silent"]  # the silent flat run is the listed cause
    # no static window at all: the minimum window is not the violation either, so it is not reported
    g2 = sg.gate_s01([1.0] * 239, spread, FPS, words=words((0.0, 1.5)))
    assert g2["status"] == "WARN" and g2["value"] is None and g2["detail"]["window_start_s"] is None
    assert g2["detail"]["min_window_mean"] is None and 4.0 <= g2["detail"]["longest_flat_run_start_s"] <= 4.1


def test_static_window_only_warn_does_not_report_a_flat_run_under_speech():
    # silent static stretch 0 .. 2 s, and a flat frame run (4 .. 5.5 s) under speech
    diff = [0.0] * 60 + [1.0] * 180
    spread = [50.0] * 121 + [0.0] * 45 + [50.0] * 75
    g = sg.gate_s01(diff, spread, FPS, words=words((3.8, 6.0)))
    d = g["detail"]
    assert g["status"] == "WARN" and d["static_windows_silent"] > 0 and d["flat_runs_silent"] == 0
    assert d["longest_flat_run_frames"] is None and d["longest_flat_run_start_s"] is None
    assert d["window_start_s"] is not None and g["value"] == 0.0
    # a silent flat run is still the one reported
    g3 = sg.gate_s01(diff, spread, FPS, words=words((0.0, 1.0)))
    assert g3["detail"]["longest_flat_run_frames"] >= 30 and 4.0 <= g3["detail"]["longest_flat_run_start_s"] <= 4.1
    # all clear: nothing reported as a flat run either
    ok = sg.gate_s01([1.0] * 119, [50.0] * 120, FPS, words=words((0.0, 1.0)))
    assert ok["status"] == "PASS" and ok["detail"]["longest_flat_run_frames"] is None


@pytest.mark.parametrize("bad", [
    wt.WordTiming(float("nan"), 1.0, "a"), wt.WordTiming(0.0, float("inf"), "a"), wt.WordTiming(-1.0, 1.0, "a"),
    wt.WordTiming(2.0, 1.0, "a"), wt.WordTiming(0.0, 1.0, 5), "x",
])
def test_ready_made_word_objects_are_validated(bad):
    with pytest.raises(wt.WordTimingsError):
        wt.speech_intervals([bad])
    with pytest.raises(wt.WordTimingsError):
        sg.gate_s01([0.0] * 119, [50.0] * 120, FPS, words=[bad])
    with pytest.raises(wt.WordTimingsError):
        sg.run(None, only=["S05"], words=[bad])  # even when S01 is not selected
    with pytest.raises(wt.WordTimingsError):
        sg.run(None, only=["S01"], words=[bad])
    assert wt.speech_intervals([wt.WordTiming(0.5, 1.0, "ok")]) == [(0.5, 1.0)]


def test_empty_words_value_is_a_usage_error(capsys):
    for bad in ("", "  "):
        assert sg.main(["--video", "clip.mp4", "--words", bad, "--only", "S01"]) == 2
        assert "usage error" in capsys.readouterr().err
    with pytest.raises(ValueError):
        sg.run(None, only=["S01"], words="")


def test_hold_fallback_spans_are_split_at_the_held_frames():
    diff = [0.0] * 199
    holds = [I.IntendedEvent(frame_range=(a, a + 9), kind="hold", reason="r") for a in range(20, 200, 30)]
    th = sg.Thresholds(speech_pad_s=0.0)
    for w in (words((0.0, 7.0)), words((0.0, 0.2))):
        d = sg.gate_s01(diff, [50.0] * 200, FPS, th, intended=holds, words=w)["detail"]
        spans = d["static_under_speech"] + d["static_silent"]
        assert spans
        for sp in spans:
            for a in range(20, 200, 30):  # held steps a .. a + 8
                assert not (sp["start_s"] < (a + 9) / FPS - 2e-3 and sp["end_s"] > a / FPS + 2e-3), (sp, a)
    # fully covered by speech: the whole static stretch is listed as under-speech pieces between the holds
    d = sg.gate_s01(diff, [50.0] * 200, FPS, th, intended=holds, words=words((0.0, 7.0)))["detail"]
    assert d["static_under_speech_count"] > 1
