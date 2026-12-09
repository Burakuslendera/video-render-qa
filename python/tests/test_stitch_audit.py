"""stitch-audit ST01-ST06 on synthetic clips (192x108, a few dozen frames)."""
from __future__ import annotations

import subprocess

import numpy as np
import pytest

from conftest import needs_ffmpeg
from render_qa import stitch_audit as sa
from render_qa.common import ffmpeg_path
from synth_media import moving_frames, write_video

pytestmark = needs_ffmpeg

W, H = 192, 108
NOISE = -45.0     # the -60 dB default is below the noise floor of a lossy test encode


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
    doc = sa.run(sections=[a, b], only={"ST02"}, freeze_noise_db=NOISE)
    g = _gate(doc, "ST02")
    assert g["status"] == "WARN" and g["value"] == 1
    assert g["detail"]["freezes_at_joins"][0]["joins"] == [0]
    assert _gate(sa.run(sections=[a, b], only={"ST02"}, strict=True, freeze_noise_db=NOISE), "ST02")["status"] == "FAIL"


def test_st02_moving_join_and_freeze_away_from_join_pass(tmp_path):
    still = _texture(0)
    a = _clip(tmp_path / "a.mp4", _moving(10) + [still] * 18 + _moving(12, 50))   # freeze inside A, far from the join
    b = _clip(tmp_path / "b.mp4", _moving(20, 100))
    g = _gate(sa.run(sections=[a, b], only={"ST02"}, freeze_noise_db=NOISE), "ST02")
    assert g["status"] == "PASS" and g["detail"]["freezes_elsewhere"] == 1


def test_st02_different_sizes_are_notm_not_scaled(tmp_path):
    a = _clip(tmp_path / "a.mp4", _moving(10))
    b = _clip(tmp_path / "b.mp4", [_texture(i, 160, 90) for i in range(10)])
    g = _gate(sa.run(sections=[a, b], only={"ST02"}, freeze_noise_db=NOISE), "ST02")
    assert g["status"] == "NOTM" and "size" in g["detail"]["reason"]


# ------------------------------------------------------------------ ST03

def _dup_summary(tmp_path, frames, name="x.mp4", grid=(12, 8)):
    p = _clip(tmp_path / name, frames)
    doc = sa.run(input_path=p, grid=grid, only={"ST03"})
    return _gate(doc, "ST03")


def test_st03_clean_motion_has_no_duplicates(tmp_path):
    g = _dup_summary(tmp_path, _moving(30))
    assert g["status"] == "INFO"
    d = g["detail"]
    assert d["full_frame_duplicates"] == 0 and d["cell_only_duplicates"] == 0 and d["mid_motion_stop_count"] == 0


def test_st03_single_full_frame_duplicate_is_counted_but_not_a_stop(tmp_path):
    fr = _moving(30)
    fr[12] = fr[11]
    g = _dup_summary(tmp_path, fr)
    d = g["detail"]
    assert d["full_frame_duplicates"] == 1 and d["run_length_histogram"] == {"1": 1}
    assert d["mid_motion_stop_count"] == 0 and g["status"] == "INFO"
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
    b = _clip(tmp_path / "b.mp4", _moving(12) )          # restarts the scroll: a hard cut, not a duplicate
    g = _gate(sa.run(sections=[a, b], only={"ST03"}), "ST03")
    assert g["detail"]["frames"] == 24 and g["detail"]["full_frame_duplicates"] == 0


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
    assert abs(row["duplicate_ratio"] - 0.2) < 0.05 and abs(row["estimated_native_fps"] - 24) < 2
    ok = _gate(sa.run(sources=[native30], fps=30.0, only={"ST05"}), "ST05")
    assert ok["status"] == "PASS" and ok["detail"]["sources"][0]["duplicate_frames"] == 0


def test_st05_frame_rate_differing_from_the_composition_is_flagged(tmp_path):
    s = _clip(tmp_path / "s.mp4", _moving(24), fps=24)
    g = _gate(sa.run(sources=[s], fps=30.0, only={"ST05"}), "ST05")
    assert g["status"] == "WARN"
    assert any("composition" in i for i in g["detail"]["sources"][0]["issues"])
    assert _gate(sa.run(sources=[s], fps=30.0, only={"ST05"}, strict=True), "ST05")["status"] == "FAIL"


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
    assert g["status"] == "INFO"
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
