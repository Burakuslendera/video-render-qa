"""stitch-audit ST01-ST06 on synthetic clips (192x108, a few dozen frames)."""
from __future__ import annotations

import json
import subprocess
import wave

import numpy as np
import pytest

from conftest import needs_ffmpeg
from render_qa import stitch_audit as sa
from render_qa.common import ffmpeg_path
from synth_media import moving_frames, write_video

pytestmark = needs_ffmpeg

W, H = 192, 108


def _gate(doc, gid):
    return next(g for g in doc["gates"] if g["id"] == gid)


def _texture(i, w=W, h=H, seed=3):
    """Smooth full-frame texture that scrolls 5 px per frame: every grid cell changes at every step."""
    yy, xx = np.mgrid[0:h, 0:w]
    x = xx + 5 * i
    img = 128 + 50 * np.sin(x / 7.0) * np.cos(yy / 5.0 + 0.0) + 40 * np.sin((x + yy) / 11.0)
    rgb = np.stack([img, 255 - img * 0.8, img * 0.5 + 40], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _moving(n, start=0):
    return [_texture(start + i) for i in range(n)]


def _clip(path, frames, fps=30):
    return write_video(path, frames, fps=fps)


# ------------------------------------------------------------------ ST01

def test_st01_exact_counts_pass_and_mismatch_fails(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(20))
    b = _clip(tmp_path / "b.mp4", _moving(25, 20))
    ok = sa.run(sections=[a, b], expected_frames=[20, 25], only={"ST01"})
    assert _gate(ok, "ST01")["status"] == "PASS"
    bad = sa.run(sections=[a, b], expected_frames=[20, 24], only={"ST01"})
    g = _gate(bad, "ST01")
    assert g["status"] == "FAIL" and g["detail"]["mismatched"] == ["b.mp4"]
    assert g["detail"]["sections"][1]["frames"] == 25


def test_st01_without_expected_frames_is_notm(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(10))
    assert _gate(sa.run(sections=[a], only={"ST01"}), "ST01")["status"] == "NOTM"


def test_expected_frames_length_mismatch_is_a_usage_error(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(10))
    with pytest.raises(ValueError):
        sa.run(sections=[a], expected_frames=[10, 10])


# ------------------------------------------------------------------ ST02

def test_st02_freeze_across_a_join_warns_and_strict_fails(tmp_path):
    still = _texture(0)
    a = _clip(tmp_path / "a.mp4", _moving(15) + [still] * 12)
    b = _clip(tmp_path / "b.mp4", [still] * 12 + _moving(15, 40))
    doc = sa.run(sections=[a, b], only={"ST02"})
    g = _gate(doc, "ST02")
    assert g["status"] == "WARN" and g["value"] == 1
    assert g["detail"]["freezes_at_joins"][0]["joins"] == [0]
    assert _gate(sa.run(sections=[a, b], only={"ST02"}, strict=True), "ST02")["status"] == "FAIL"


def test_st02_moving_join_and_freeze_away_from_join_pass(tmp_path):
    still = _texture(0)
    a = _clip(tmp_path / "a.mp4", _moving(10) + [still] * 18 + _moving(12, 50))   # freeze inside A, far from the join
    b = _clip(tmp_path / "b.mp4", _moving(20, 100))
    g = _gate(sa.run(sections=[a, b], only={"ST02"}), "ST02")
    assert g["status"] == "PASS" and g["detail"]["freezes_elsewhere"] == 1


def test_st02_different_sizes_are_notm_not_scaled(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(10))
    b = _clip(tmp_path / "b.mp4", [_texture(i, 160, 90) for i in range(10)])
    g = _gate(sa.run(sections=[a, b], only={"ST02"}), "ST02")
    assert g["status"] == "NOTM" and "size" in g["detail"]["reason"]


def _recode(src, dst, crf):
    r = subprocess.run([ffmpeg_path(), "-v", "error", "-y", "-i", str(src), "-c:v", "libx264", "-crf", str(crf),
                        "-preset", "veryfast", str(dst)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return dst


@pytest.mark.parametrize("crf", [None, 18, 23])
def test_st02_default_noise_floor_catches_a_freeze_across_the_join(tmp_path, crf):
    """Regression for the -60 dB default of final-mux, which split the freeze at the keyframe step of the join."""
    still = _texture(0)
    a = _clip(tmp_path / "a.mp4", _moving(15) + [still] * 24)
    b = _clip(tmp_path / "b.mp4", [still] * 24 + _moving(15, 40))
    if crf:
        a, b = _recode(a, tmp_path / "a2.mp4", crf), _recode(b, tmp_path / "b2.mp4", crf)
    assert sa.STITCH_FREEZE_NOISE_DB == -45.0
    g = _gate(sa.run(sections=[a, b], only={"ST02"}), "ST02")          # the default, no noise argument
    assert g["status"] == "WARN" and g["value"] == 1 and g["detail"]["freezes_at_joins"][0]["joins"] == [0]
    moving = _gate(sa.run(sections=[_recode(_clip(tmp_path / "m1.mp4", _moving(40)), tmp_path / "m1c.mp4", crf or 8),
                                    _recode(_clip(tmp_path / "m2.mp4", _moving(40, 40)), tmp_path / "m2c.mp4", crf or 8)],
                          only={"ST02"}), "ST02")
    assert moving["status"] == "PASS" and moving["detail"]["freezes_elsewhere"] == 0


def test_st02_join_margin_is_the_same_before_and_after_the_join(tmp_path):
    still = _texture(0)
    hits = {}
    for k in (0, 1, 2, 3, 4):
        # a freeze that ends k frames before the join, and one that starts k frames after it
        a = _clip(tmp_path / f"a{k}.mp4", _moving(10) + [still] * 20 + _moving(k, 50))
        b = _clip(tmp_path / f"b{k}.mp4", _moving(20, 80))
        before = _gate(sa.run(sections=[a, b], only={"ST02"}), "ST02")["value"]
        a2 = _clip(tmp_path / f"a2{k}.mp4", _moving(20, 80))
        b2 = _clip(tmp_path / f"b2{k}.mp4", _moving(k, 50) + [still] * 20 + _moving(10, 120))
        after = _gate(sa.run(sections=[a2, b2], only={"ST02"}), "ST02")["value"]
        hits[k] = (before, after)
    assert all(b == a for b, a in hits.values()), hits
    assert hits[0] == (1, 1) and hits[4] == (0, 0)


def test_st02_section_without_a_video_stream_is_notm(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(10))
    wav = tmp_path / "b.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000)
    doc = sa.run(sections=[a, wav], only={"ST02", "ST03", "ST06"})
    assert {g["id"]: g["status"] for g in doc["gates"]} == {"ST02": "NOTM", "ST03": "NOTM", "ST06": "NOTM"}
    assert "no readable video stream" in _gate(doc, "ST02")["detail"]["reason"]
    assert sa.main(["--sections", f"{a},{wav}", "--only", "ST02"]) == 1      # not 4 (internal error)


# ------------------------------------------------------------------ ST03

def _dup_summary(tmp_path, frames, name="x.mp4", grid=(12, 8)):
    p = _clip(tmp_path / name, frames)
    doc = sa.run(input_path=p, grid=grid, only={"ST03"})
    return _gate(doc, "ST03")


def test_st03_clean_motion_has_no_duplicates(tmp_path):
    g = _dup_summary(tmp_path, _moving(30))
    assert g["status"] == "PASS"
    d = g["detail"]
    assert d["full_frame_duplicates"] == 0 and d["cell_only_duplicates"] == 0 and d["mid_motion_stop_count"] == 0


def test_st03_single_full_frame_duplicate_is_counted_but_not_a_stop(tmp_path):
    fr = _moving(30)
    fr[12] = fr[11]
    g = _dup_summary(tmp_path, fr)
    d = g["detail"]
    assert d["full_frame_duplicates"] == 1 and d["run_length_histogram"] == {"1": 1}
    assert d["mid_motion_stop_count"] == 0 and g["status"] == "PASS"
    assert d["cell_only_duplicates"] == 0          # a full duplicate is not a cell-only one


def test_st03_cell_only_duplicate_on_a_non_square_grid(tmp_path):
    fr = _moving(30)
    rows, cols = sa.edges(H, 8), sa.edges(W, 12)       # 13 px rows, 16 px columns: cells are not square
    y0, y1, x0, x1 = rows[2], rows[3], cols[5], cols[6]
    assert (y1 - y0) != (x1 - x0)
    for t in (14, 15):
        fr[t] = fr[t].copy()
        fr[t][y0:y1, x0:x1] = fr[t - 1][y0:y1, x0:x1]
    g = _dup_summary(tmp_path, fr)
    d = g["detail"]
    assert d["full_frame_duplicates"] == 0
    assert d["cell_only_duplicates"] == 2 and d["cell_duplicate_counts"][2][5] >= 2
    assert d["grid"] == "12x8"


def test_st03_remainder_pixels_go_to_the_last_cell():
    assert sa.edges(108, 8) == [0, 13, 26, 39, 52, 65, 78, 91]   # last cell is 17 rows
    assert sa.edges(192, 12)[-1] == 176


@pytest.mark.parametrize("length,flag", [(3, True), (1, False), (6, False)])
def test_st03_mid_motion_stop_only_for_runs_of_2_to_4(tmp_path, length, flag):
    fr = _moving(40)
    for t in range(15, 15 + length):
        fr[t] = fr[14]
    g = _dup_summary(tmp_path, fr)
    assert (g["status"] == "WARN") is flag
    assert (g["detail"]["mid_motion_stop_count"] == 1) is flag
    assert g["detail"]["run_length_histogram"] == {str(length): 1}


def test_st03_hold_at_the_end_is_not_mid_motion(tmp_path):
    fr = _moving(30)
    fr[-3:] = [fr[-4]] * 3
    g = _dup_summary(tmp_path, fr)
    assert g["detail"]["mid_motion_stop_count"] == 0


def test_st03_strict_fails_on_a_stop(tmp_path):
    fr = _moving(30)
    fr[10] = fr[11] = fr[9]
    p = _clip(tmp_path / "s.mp4", fr)
    assert _gate(sa.run(input_path=p, only={"ST03"}, strict=True), "ST03")["status"] == "FAIL"


def test_st03_sections_are_concatenated_when_no_input_is_given(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(12))
    b = _clip(tmp_path / "b.mp4", _moving(12))          # restarts the scroll: a hard cut, not a duplicate
    g = _gate(sa.run(sections=[a, b], only={"ST03"}), "ST03")
    assert g["detail"]["frames"] == 24 and g["detail"]["full_frame_duplicates"] == 0


@pytest.mark.parametrize("crf", [8, 23])
def test_st03_boundary_frame_repeated_across_a_join_is_a_duplicate(tmp_path, crf):
    A = _moving(20)
    for k in (1, 3):
        B = [A[-1]] * k + _moving(20, 20)
        a, b = _recode(_clip(tmp_path / f"a{k}.mp4", A), tmp_path / f"a{k}c.mp4", crf), \
            _recode(_clip(tmp_path / f"b{k}.mp4", B), tmp_path / f"b{k}c.mp4", crf)
        g = _gate(sa.run(sections=[a, b], only={"ST03"}), "ST03")
        d = g["detail"]
        assert d["full_frame_duplicates"] == k and d["run_length_histogram"] == {str(k): 1}   # the run includes the join
        assert d["joins"][0]["duplicate"] is True and d["joins"][0]["first_frame"] == 20
        assert d["joins"][0]["duplicate_cells"] >= 0.5 * d["joins"][0]["cells"]
        assert (g["status"] == "WARN") is (k == 3)          # a run of 3 inside motion is a stop, a single duplicate is not
    # the same sections without the repeated frame: the join is reported, not a duplicate
    c = _clip(tmp_path / "c.mp4", _moving(20, 20))
    clean = _gate(sa.run(sections=[_clip(tmp_path / "a0.mp4", A), c], only={"ST03"}), "ST03")["detail"]
    assert clean["full_frame_duplicates"] == 0 and clean["joins"][0]["duplicate"] is False
    assert clean["joins"][0]["mean_difference"] > 1.0


def test_st03_joins_are_taken_from_the_sections_when_an_input_is_given(tmp_path):
    A = _moving(20)
    a, b = _clip(tmp_path / "a.mp4", A), _clip(tmp_path / "b.mp4", [A[-1]] + _moving(20, 20))
    whole = _clip(tmp_path / "w.mp4", A + [A[-1]] + _moving(20, 20))
    d = _gate(sa.run(sections=[a, b], input_path=whole, only={"ST03"}), "ST03")["detail"]
    assert d["joins"] and d["full_frame_duplicates"] == 1


def test_st03_slow_fade_is_not_a_mid_motion_stop(tmp_path):
    base = _texture(0).astype(float)
    fade = [np.clip(base + 30.0 * i / 89, 0, 255).round().astype(np.uint8) for i in range(90)]
    g = _dup_summary(tmp_path, fade, "fade.mp4")
    assert g["detail"]["run_length_histogram"].get("2", 0) >= 1      # rounding steps do produce short duplicate runs
    assert g["detail"]["mid_motion_stop_count"] == 0 and g["status"] == "PASS"
    # a stop between two real-motion transitions is still flagged
    moving = _moving(40)
    moving[15] = moving[16] = moving[14]
    assert _dup_summary(tmp_path, moving, "stop.mp4")["status"] == "WARN"


def test_st03_and_st06_alone_exit_zero_when_measured(tmp_path):
    clean = _clip(tmp_path / "clean.mp4", _moving(30))
    assert sa.main(["--input", str(clean), "--only", "ST03"]) == 0
    a, b = _clip(tmp_path / "a.mp4", _moving(10)), _clip(tmp_path / "b.mp4", _moving(10, 10))
    assert sa.main(["--sections", f"{a},{b}", "--only", "ST06"]) == 0


# ------------------------------------------------------------------ ST04

def _outlier_gate(tmp_path, frames, name="o.mp4"):
    return _gate(sa.run(input_path=_clip(tmp_path / name, frames), only={"ST04"}), "ST04")


def _bright(f):
    return np.clip(f.astype(int) + 70, 0, 255).astype(np.uint8)


def _still_clip(n=24):
    """A slow, nearly static scene (a hold with tiny motion) so an outlier is unambiguous."""
    return [moving_frames(n, seed=2, w=W, h=H)[0] for _ in range(n)]


@pytest.mark.parametrize("k", [1, 3])
def test_st04_outlier_run_is_flagged(tmp_path, k):
    fr = _still_clip()
    bad = _bright(fr[0])
    for t in range(10, 10 + k):
        fr[t] = bad
    g = _outlier_gate(tmp_path, fr)
    assert g["status"] == "WARN" and g["value"] == 1
    assert g["detail"]["outlier_runs"][0]["first_frame"] == 10 and g["detail"]["outlier_runs"][0]["length"] == k


def test_st04_clean_clip_and_a_hard_cut_are_not_outliers(tmp_path):
    clean = _outlier_gate(tmp_path, _still_clip(), "c.mp4")
    assert clean["status"] == "PASS"
    cut = _still_clip(12) + [_texture(i, seed=9) for i in range(12)]            # hard cut, no stray frames
    assert _outlier_gate(tmp_path, cut, "cut.mp4")["status"] == "PASS"


def test_st04_scene_cut_between_moving_shots_is_not_an_outlier(tmp_path):
    cut = moving_frames(14, seed=1, w=W, h=H) + moving_frames(14, seed=8, w=W, h=H)
    assert _outlier_gate(tmp_path, cut, "scene.mp4")["status"] == "PASS"


def test_st04_a_run_that_is_not_self_similar_is_not_flagged(tmp_path):
    fr = _still_clip()
    fr[10], fr[11] = _bright(fr[0]), np.clip(fr[0].astype(int) - 70, 0, 255).astype(np.uint8)
    assert _outlier_gate(tmp_path, fr, "ns.mp4")["detail"]["outlier_runs"] == []


def _intended(tmp_path, events):
    p = tmp_path / "intended.json"
    p.write_text(json.dumps({"schema": "intended-events/1", "events": events}), encoding="utf-8")
    return p


def test_st04_declared_flash_is_excluded_and_a_hold_does_not_excuse_it(tmp_path):
    fr = _moving(30)
    fr[15] = np.full_like(fr[15], 255)
    clip = _clip(tmp_path / "fl.mp4", fr)
    assert _gate(sa.run(input_path=clip, only={"ST04"}), "ST04")["value"] == 1
    flash = sa.load_intended(_intended(tmp_path, [{"frame_range": [15, 15], "kind": "flash", "reason": "impact"}]))
    g = _gate(sa.run(input_path=clip, only={"ST04"}, intended=flash), "ST04")
    assert g["status"] == "PASS" and g["value"] == 0 and g["detail"]["declared_runs"][0]["event_kind"] == "flash"
    hold = sa.load_intended(_intended(tmp_path, [{"frame_range": [15, 15], "kind": "hold", "reason": "x"}]))
    assert _gate(sa.run(input_path=clip, only={"ST04"}, intended=hold), "ST04")["status"] == "WARN"
    elsewhere = sa.load_intended(_intended(tmp_path, [{"frame_range": [3, 3], "kind": "flash", "reason": "x"}]))
    assert _gate(sa.run(input_path=clip, only={"ST04"}, intended=elsewhere), "ST04")["status"] == "WARN"


def test_cli_intended_file_and_a_bad_one(tmp_path):
    fr = _moving(30)
    fr[15] = np.full_like(fr[15], 255)
    clip = _clip(tmp_path / "fl.mp4", fr)
    ok = _intended(tmp_path, [{"frame_range": [15, 15], "kind": "pop", "reason": "impact"}])
    assert sa.main(["--input", str(clip), "--only", "ST04", "--strict", "--intended", str(ok)]) == 0
    assert sa.main(["--input", str(clip), "--only", "ST04", "--strict"]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    assert sa.main(["--input", str(clip), "--only", "ST04", "--intended", str(bad)]) == 2


# ------------------------------------------------------------------ ST05

def _convert(src, dst, fps):
    r = subprocess.run([ffmpeg_path(), "-v", "error", "-y", "-i", str(src), "-vf", f"fps={fps}", "-c:v", "libx264",
                        "-crf", "8", "-preset", "veryfast", str(dst)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return dst


def test_st05_24_to_30_conversion_is_flagged_and_native_30_is_not(tmp_path):
    native24 = _clip(tmp_path / "n24.mp4", _moving(48), fps=24)
    conv = _convert(native24, tmp_path / "c30.mp4", 30)
    native30 = _clip(tmp_path / "n30.mp4", _moving(60), fps=30)
    g = _gate(sa.run(sources=[conv], fps=30.0, only={"ST05"}), "ST05")
    row = g["detail"]["sources"][0]
    assert g["status"] == "WARN" and row["pattern"]["regular"] is True
    assert row["issues"] == [f"regular duplicate pattern (native rate about {row['estimated_native_fps']:g} fps)"]
    assert "conversion" not in " ".join(row["issues"])
    assert abs(row["duplicate_ratio"] - 0.2) < 0.05 and abs(row["estimated_native_fps"] - 24) < 2
    ok = _gate(sa.run(sources=[native30], fps=30.0, only={"ST05"}), "ST05")
    assert ok["status"] == "PASS" and ok["detail"]["sources"][0]["duplicate_frames"] == 0


def test_st05_frame_rate_differing_from_the_composition_is_flagged(tmp_path):
    s = _clip(tmp_path / "s.mp4", _moving(24), fps=24)
    g = _gate(sa.run(sources=[s], fps=30.0, only={"ST05"}), "ST05")
    assert g["status"] == "WARN"
    assert any("composition" in i for i in g["detail"]["sources"][0]["issues"])
    assert _gate(sa.run(sources=[s], fps=30.0, only={"ST05"}, strict=True), "ST05")["status"] == "FAIL"


def test_st05_one_unreadable_source_makes_the_gate_notm_even_when_another_is_flagged(tmp_path):
    s = _clip(tmp_path / "s.mp4", _moving(24), fps=24)          # flagged: 24 fps against a 30 fps composition
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    g = _gate(sa.run(sources=[s, bad], fps=30.0, only={"ST05"}), "ST05")
    assert g["status"] == "NOTM" and g["value"] == 1
    assert any("error" in r for r in g["detail"]["sources"])
    assert sa.main(["--source", str(s), "--source", str(bad), "--fps", "30", "--only", "ST05"]) == 1


def test_st05_animation_on_twos_is_reported_without_a_conversion_claim(tmp_path):
    twos = _clip(tmp_path / "twos.mp4", [_texture(i // 2) for i in range(60)])
    g = _gate(sa.run(sources=[twos], fps=30.0, only={"ST05"}), "ST05")
    issue = g["detail"]["sources"][0]["issues"][0]
    assert issue.startswith("regular duplicate pattern (native rate about 1") and "conversion" not in issue


def test_regular_pattern_helper():
    assert sa.regular_pattern([4, 9, 14, 19, 24])["regular"]
    assert not sa.regular_pattern([1, 2, 3, 4, 5])["regular"]        # a hold, not a conversion
    assert not sa.regular_pattern([3, 17, 20, 41, 90])["regular"]    # random spacing


# ------------------------------------------------------------------ ST06

def test_st06_reports_the_lightness_jump_at_the_seam(tmp_path):
    dark = [np.full((H, W, 3), 40, np.uint8)] * 8
    light = [np.full((H, W, 3), 200, np.uint8)] * 8
    a, b, c = (_clip(tmp_path / f"{n}.mp4", f) for n, f in (("a", dark), ("b", light), ("c", light)))
    g = _gate(sa.run(sections=[a, b, c], only={"ST06"}), "ST06")
    assert g["status"] == "PASS" and g["detail"]["informational"] is True
    j = g["detail"]["joins"]
    assert j[0]["delta_L"] > 40 and abs(j[1]["delta_L"]) < 1
    assert g["value"] == pytest.approx(j[0]["delta_L"], abs=1e-3)


# ------------------------------------------------------------------ CLI

def test_cli_writes_a_valid_gate_result_and_exits_1_on_a_contract_fail(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(10))
    b = _clip(tmp_path / "b.mp4", _moving(10, 10))
    out = tmp_path / "r.json"
    rc = sa.main(["--sections", f"{a},{b}", "--expected-frames", "10,11", "--only", "ST01", "-o", str(out)])
    assert rc == 1
    from render_qa import gates
    doc = gates.read(out)
    assert doc["tool"] == sa.TOOL and doc["gates"][0]["id"] == "ST01"


def test_cli_usage_errors():
    assert sa.main([]) == 2
    assert sa.main(["--sections", "a.mp4", "--expected-frames", "1,2"]) == 2
    assert sa.main(["--input", "a.mp4", "--grid", "12"]) == 2


# ------------------------------------------------------------------ joins on a static background, holds, unknown joins

def _disc(i, x0=20, step=3):
    f = np.zeros((H, W, 3), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    f[(xx - (x0 + step * i)) ** 2 + (yy - 40) ** 2 < 100] = 255
    return f


def _square(i):
    f = np.zeros((H, W, 3), np.uint8)
    f[60:80, 120 + 2 * i:140 + 2 * i] = (200, 40, 40)
    return f


def _join_summary(tmp_path, A, B, crf, tag):
    a, b = _clip(tmp_path / f"{tag}a.mp4", A), _clip(tmp_path / f"{tag}b.mp4", B)
    if crf != 8:
        a, b = _recode(a, tmp_path / f"{tag}a2.mp4", crf), _recode(b, tmp_path / f"{tag}b2.mp4", crf)
    return _gate(sa.run(sections=[a, b], only={"ST03"}), "ST03")


@pytest.mark.parametrize("crf", [8, 23])
def test_st03_clean_joins_over_a_static_background_are_not_duplicates(tmp_path, crf):
    mf = moving_frames(40, w=W, h=H)                     # small moving disc on a static background
    g = _join_summary(tmp_path, mf[:20], mf[20:], crf, "disc")
    assert g["detail"]["joins"][0]["duplicate"] is False and g["detail"]["full_frame_duplicates"] == 0
    # two different low-detail shots; one ordinary duplicate at the start of shot B must not become a 2-run
    g = _join_summary(tmp_path, [_disc(i) for i in range(20)], [_square(0)] + [_square(i) for i in range(20)], crf, "shots")
    d = g["detail"]
    assert d["joins"][0]["duplicate"] is False
    assert d["run_length_histogram"] == {"1": 1} and d["mid_motion_stop_count"] == 0 and g["status"] == "PASS"


@pytest.mark.parametrize("crf", [8, 23])
def test_st03_repeated_frame_over_a_static_background_is_still_a_duplicate(tmp_path, crf):
    A = [_disc(i) for i in range(20)]
    for k, stop in ((1, False), (2, True)):
        g = _join_summary(tmp_path, A, [A[-1]] * k + [_disc(i, 20 + 3 * 20) for i in range(20)], crf, f"rep{k}")
        d = g["detail"]
        assert d["joins"][0]["duplicate"] is True and d["run_length_histogram"] == {str(k): 1}
        assert (g["status"] == "WARN") is stop


def test_st03_join_between_two_static_scenes_is_not_judged(tmp_path):
    still_a, still_b = np.full((H, W, 3), 30, np.uint8), np.full((H, W, 3), 200, np.uint8)
    g = _join_summary(tmp_path, [still_a] * 10, [still_b] * 10, 8, "static")
    j = g["detail"]["joins"][0]
    assert j["duplicate"] is False and j["active_cells"] == 0 and "static scene" in j["note"]
    assert g["detail"]["mid_motion_stop_count"] == 0


def test_st02_declared_hold_across_a_join_is_excluded(tmp_path):
    still = _texture(0)
    a = _clip(tmp_path / "a.mp4", _moving(15) + [still] * 24)
    b = _clip(tmp_path / "b.mp4", [still] * 24 + _moving(15, 40))
    assert _gate(sa.run(sections=[a, b], only={"ST02"}), "ST02")["status"] == "WARN"
    hold = sa.load_intended([{"frame_range": [10, 70], "kind": "hold", "reason": "title card"}])
    g = _gate(sa.run(sections=[a, b], only={"ST02"}, intended=hold), "ST02")
    assert g["status"] == "PASS" and g["detail"]["declared_holds"][0]["event_kind"] == "hold"
    short = sa.load_intended([{"frame_range": [20, 30], "kind": "hold", "reason": "does not cover the freeze"}])
    assert _gate(sa.run(sections=[a, b], only={"ST02"}, intended=short), "ST02")["status"] == "WARN"
    flash = sa.load_intended([{"frame_range": [38, 40], "kind": "flash", "reason": "wrong kind"}])
    assert _gate(sa.run(sections=[a, b], only={"ST02"}, intended=flash), "ST02")["status"] == "WARN"


def test_st03_st04_say_so_when_the_joins_cannot_be_located(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", _moving(20)), _clip(tmp_path / "b.mp4", _moving(20, 20))
    whole = _clip(tmp_path / "w.mp4", _moving(41))
    doc = sa.run(sections=[a, b], input_path=whole, only={"ST03", "ST04"})
    reason = "joins unknown: input has 41 frames, sections sum to 40"
    for gid in ("ST03", "ST04"):
        assert _gate(doc, gid)["detail"]["joins_unknown"] == reason
    # ST03 judges joins, so unknown joins keep it from a clean PASS; ST04 does not use them (review round 3, item 4):
    # the reason is noted and its status is what the outlier scan found
    assert _gate(doc, "ST03")["status"] == "WARN"
    st04 = _gate(doc, "ST04")
    assert st04["status"] == "PASS" and "do not depend on the joins" in st04["detail"]["joins_unknown_note"]
    assert _gate(doc, "ST03")["detail"]["joins"] == []
    ok = sa.run(sections=[a, b], input_path=_clip(tmp_path / "w2.mp4", _moving(40)), only={"ST03", "ST04"})
    assert all("joins_unknown" not in g["detail"] and g["status"] == "PASS" for g in ok["gates"])


# ------------------------------------------------------------------ join matrix (issue #189, review rounds 1-3)
# A representative subset of the measured join matrix (crf 8-28 x 9 scenes x clean / repeated boundary frame k=1-3,
# at 320x180 and 192x108): each case is two sections encoded straight at the given crf, so the second one starts on a
# keyframe, and the ground truth is known by construction.

def _encode(path, frames, crf):
    h, w = frames[0].shape[:2]
    cmd = [ffmpeg_path(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30",
           "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf",
           str(crf), "-preset", "veryfast", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True, capture_output=True)
    return path


def _cursor(i):
    f = np.full((H, W, 3), 60, np.uint8)
    f[40:46, 10 + 2 * i:16 + 2 * i] = 250
    return f


def _scene(name):
    """(A, B, is the clean join a repeat by construction?)"""
    if name == "texture":
        return _moving(20), _moving(20, 20), False
    if name == "disc_bg":                          # small moving disc on a static textured background
        mf = moving_frames(40, w=W, h=H)
        return mf[:20], mf[20:], False
    if name == "cursor":                           # 6x6 cursor on a flat background (1-2 active grid cells)
        return [_cursor(i) for i in range(20)], [_cursor(i) for i in range(20, 40)], False
    if name == "two_shots":
        return [_disc(i) for i in range(20)], [_square(i) for i in range(20)], False
    still = _texture(0)
    if name == "hold6":                            # 3 + 3 still frames across the join
        return _moving(17, 1) + [still] * 3, [still] * 3 + _moving(17, 40), True
    if name == "freeze23":                         # 12 + 11 still frames across the join
        return _moving(8, 1) + [still] * 12, [still] * 11 + _moving(9, 40), True
    if name == "static_cut":                       # a cut between two different still shots
        return [still] * 12, [_texture(3, seed=5)[:, ::-1].copy()] * 12, False
    if name == "static_patch":                     # the same still shot with a local content change
        b = still.copy()
        b[30:60, 60:100] = 255 - b[30:60, 60:100]
        return [still] * 12, [b] * 12, False
    raise KeyError(name)


def _join_case(tmp_path, scene, cond, crf):
    A, B, clean_repeat = _scene(scene)
    if cond.startswith("k"):
        B = [A[-1]] * int(cond[1:]) + B
    elif cond == "d1":                             # clean join, then one ordinary duplicate at the start of B
        B = [B[0]] + B
    a = _encode(tmp_path / f"{scene}_{cond}_{crf}_a.mp4", A, crf)
    b = _encode(tmp_path / f"{scene}_{cond}_{crf}_b.mp4", B, crf)
    g = _gate(sa.run(sections=[a, b], only={"ST03"}), "ST03")
    truth = cond not in ("k0", "d1") or clean_repeat
    return g, truth, len(A)


@pytest.mark.parametrize("crf", [23])           # the crf of the review probes; crf 8 joins are covered above
@pytest.mark.parametrize("scene", ["texture", "disc_bg", "cursor", "two_shots"])
@pytest.mark.parametrize("cond", ["k0", "k1", "k2", "d1"])
def test_join_matrix_moving_scenes(tmp_path, scene, cond, crf):
    g, truth, n_a = _join_case(tmp_path, scene, cond, crf)
    j = g["detail"]["joins"][0]
    assert j["first_frame"] == n_a and j["duplicate"] is truth, j
    if j["test"] == "relative":
        assert (j["ratio"] <= sa.JOIN_REPEAT_RATIO) is truth
    if cond == "k0":
        assert g["detail"]["full_frame_duplicates"] == 0
    if cond == "d1":                               # the ordinary duplicate stays a single one, never a 2-run stop
        assert g["detail"]["mid_motion_stop_count"] == 0 and g["status"] == "PASS"


@pytest.mark.parametrize("crf", [8, 23, 28])
def test_join_matrix_repeat_runs_include_the_join(tmp_path, crf):
    for k in (1, 2, 3):
        g, truth, _ = _join_case(tmp_path, "texture", f"k{k}", crf)
        d = g["detail"]
        assert d["joins"][0]["duplicate"] is True and d["run_length_histogram"] == {str(k): 1}
        assert (g["status"] == "WARN") is (k >= 2) and d["mid_motion_stop_count"] == (1 if k >= 2 else 0)


@pytest.mark.parametrize("crf", [8, 23, 28])
def test_join_matrix_hold_and_freeze_across_the_join_are_one_run(tmp_path, crf):
    """Review round 3 item 1: a hold across a join split into two short runs read as two mid-motion stops."""
    g, truth, _ = _join_case(tmp_path, "hold6", "k0", crf)
    d = g["detail"]
    assert d["joins"][0]["duplicate"] is True and d["joins"][0]["test"] == "static"
    assert d["mid_motion_stop_count"] == 0 and g["status"] == "PASS"
    # 5 duplicate transitions; at crf 23-28 the encoder may still refine the first still frame after the motion (about
    # 0.3 levels, above the frame-level duplicate level), so the one run that holds the join is 3-5 there (3 measured)
    if crf == 8:
        assert d["run_length_histogram"] == {"5": 1}
    else:
        assert len(d["run_length_histogram"]) == 1 and 3 <= int(next(iter(d["run_length_histogram"]))) <= 5
    g, truth, _ = _join_case(tmp_path, "freeze23", "k0", crf)
    d = g["detail"]
    assert d["joins"][0]["duplicate"] is True and d["run_length_histogram"].get("22") == 1
    assert d["mid_motion_stop_count"] == 0


@pytest.mark.parametrize("crf", [8, 28])
@pytest.mark.parametrize("scene", ["static_cut", "static_patch"])
def test_join_matrix_static_cut_is_not_a_repeat_and_a_repeat_is(tmp_path, scene, crf):
    g, truth, _ = _join_case(tmp_path, scene, "k0", crf)
    j = g["detail"]["joins"][0]
    assert j["test"] == "static" and j["duplicate"] is False and j["min_block_ssim"] < sa.JOIN_STATIC_MIN_SSIM
    assert "static scene" in j["note"]
    g, truth, _ = _join_case(tmp_path, scene, "k2", crf)
    j = g["detail"]["joins"][0]
    assert j["test"] == "static" and j["duplicate"] is True and j["min_block_ssim"] >= sa.JOIN_STATIC_MIN_SSIM


def test_join_matrix_small_disc_repeat_at_crf_23(tmp_path):
    """Review round 3 item 2: only 1/9 active cells repeated for a small moving object, the clean join scored 1/11."""
    rep, _, _ = _join_case(tmp_path, "disc_bg", "k1", 23)
    clean, _, _ = _join_case(tmp_path, "disc_bg", "k0", 23)
    r, c = rep["detail"]["joins"][0], clean["detail"]["joins"][0]
    assert r["duplicate"] is True and c["duplicate"] is False
    assert r["ratio"] < 0.5 * c["ratio"]            # well apart, not a coin toss


def test_join_matrix_cursor_clean_join_with_an_adjacent_duplicate_is_no_stop(tmp_path):
    """Review round 3 item 3: a 6x6 cursor gave 1-2 active cells, so one repeating cell made a clean join a
    duplicate and an ordinary duplicate next to it a false stop."""
    for crf in (8, 23):
        g, _, _ = _join_case(tmp_path, "cursor", "d1", crf)
        j = g["detail"]["joins"][0]
        assert j["duplicate"] is False and j["test"] == "relative" and j["moving_blocks"] <= 8
        assert g["detail"]["mid_motion_stop_count"] == 0 and g["status"] == "PASS"


def test_join_helpers():
    a = _texture(0)
    assert sa._block_ssim_min(a, a) == pytest.approx(1.0)
    assert sa._block_ssim_min(a, 255 - a) < 0
    zero = np.zeros((H // 8, W // 8))
    assert not sa._moving(zero, W, H)
    one = zero.copy()
    one[3, 3] = sa.JOIN_MOVING_HI_LEVELS + 1
    assert sa._moving(one, W, H)
    lo = np.full_like(zero, sa.JOIN_MOVING_LO_LEVELS + 1)
    assert sa._moving(lo, W, H)
    assert sa._block_diffs(a, a).shape == (H // 8, W // 8) and not sa._block_diffs(a, a).any()


def test_join_on_the_last_frame_is_judged(tmp_path):
    A = _moving(20)
    a, b = _clip(tmp_path / "a.mp4", A), _clip(tmp_path / "b.mp4", [A[-1]])      # B is one repeated frame
    j = _gate(sa.run(sections=[a, b], only={"ST03"}), "ST03")["detail"]["joins"][0]
    assert j["first_frame"] == 20 and j["duplicate"] is True and j["test"] == "relative"
