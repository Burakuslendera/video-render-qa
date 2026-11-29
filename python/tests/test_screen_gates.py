"""Screen gates S01, S02, S03, S05, S07: each one passes on a good synthetic input and FAILs on its mutation."""
import json
import math

import numpy as np
import pytest

import synth_media as sm
from conftest import needs_ffmpeg
from render_qa import gates as G
from render_qa import screen_gates as sg


def gate(doc, gid):
    return next(g for g in doc["gates"] if g["id"] == gid)


def status(doc, gid):
    return gate(doc, gid)["status"]


# ------------------------------------------------------------------ projection

def test_projection_center_and_direction():
    cam = {"pos": [0, -10, 0], "target": [0, 0, 0], "fov": 40, "rect": [0, 0, 1000, 500]}
    x, y, z = sg.project(cam, [0, 0, 0], (1000, 500))
    assert (x, y, z) == pytest.approx((500, 250, 10))
    xr, _, _ = sg.project(cam, [1, 0, 0], (1000, 500))
    _, yu, _ = sg.project(cam, [0, 0, 1], (1000, 500))
    assert xr > 500 and yu < 250  # world +x to the right, world +z up (smaller pixel y)
    assert math.isnan(sg.project(cam, [0, -20, 0], (1000, 500))[0])  # behind the camera


def test_ball_radius_matches_projected_offset():
    cam = {"pos": [0, -8, 3], "target": [0, 0, 1], "fov": 35, "rect": [0, 0, 1280, 720]}
    p = np.array([0.2, 0.0, 1.0])
    x0, _, z = sg.project(cam, p, (1280, 720))
    x1, _, _ = sg.project(cam, p + np.array([0.0335, 0, 0]), (1280, 720))
    assert sg.ball_radius_px(cam, z, 0.0335, (1280, 720)) == pytest.approx(x1 - x0, rel=0.02)


# ------------------------------------------------------------------ S01

@needs_ffmpeg
def test_s01_good_pass_and_mutations_fail(tmp_path):
    good = sm.moving_frames(90)
    ok = sg.run(sm.write_video(tmp_path / "good.mp4", good), only=["S01"])
    assert status(ok, "S01") == "PASS"
    assert gate(ok, "S01")["value"] > 0.05
    frozen = sg.run(sm.write_video(tmp_path / "frozen.mp4", sm.frozen_tail(good, 40)), only=["S01"])
    assert status(frozen, "S01") == "FAIL"  # 50 frozen frames = a static window over 1 s
    blank = sg.run(sm.write_video(tmp_path / "blank.mp4", sm.blank_tail(good, 40)), only=["S01"])
    assert status(blank, "S01") == "FAIL"
    assert gate(blank, "S01")["detail"]["longest_flat_run_frames"] >= 30


@needs_ffmpeg
def test_s01_short_hold_passes_and_short_clip_is_notm(tmp_path):
    good = sm.moving_frames(90)
    held = good[:30] + [good[30]] * 15 + good[45:]  # a 0.5 s hold is shorter than the 1 s window
    assert status(sg.run(sm.write_video(tmp_path / "held.mp4", held), only=["S01"]), "S01") == "PASS"
    short = sg.run(sm.write_video(tmp_path / "short.mp4", sm.moving_frames(20)), only=["S01"])
    assert status(short, "S01") == "NOTM"


def test_s01_pure_function_boundaries():
    fps = 30
    assert sg.gate_s01([1.0] * 100, [50] * 101, fps)["status"] == "PASS"
    assert sg.gate_s01([0.0] * 100, [50] * 101, fps)["status"] == "FAIL"
    assert sg.gate_s01([1.0] * 100, [0] * 101, fps)["status"] == "FAIL"
    assert sg.gate_s01([1.0] * 100, [0] * 10 + [50] * 91, fps)["status"] == "PASS"


# ------------------------------------------------------------------ S02 / S03

def test_s02_good_and_mutations():
    d = sm.good_dump()
    assert sg.gate_s02(d)["status"] == "PASS"
    assert sg.gate_s02(sm.ball_leaves_frame(d, 45))["status"] == "FAIL"
    assert sg.gate_s02(sm.players_leave_frame(d, 45))["status"] == "FAIL"


def test_s02_threshold_edges():
    assert sg.gate_s02(sm.ball_leaves_frame(sm.good_dump(n=100), 90))["status"] == "FAIL"  # ratio 0.90
    assert sg.gate_s02(sm.ball_leaves_frame(sm.good_dump(n=200), 190))["status"] == "PASS"  # ratio 0.95, gap 0.33 s
    d = sm.good_dump(n=1000)
    for f in d["frames"][500:516]:  # ratio 0.984 but a 0.53 s hole
        f["ball"] = [40.0, 0, 1]
    g = sg.gate_s02(d)
    assert g["status"] == "FAIL" and g["detail"]["ball"]["ratio"] > 0.95


def test_s02_not_applicable_frames_are_excluded_and_empty_is_notm():
    d = sm.good_dump()
    for f in d["frames"][:20]:
        f["ball"] = None  # before the serve no ball exists
    assert sg.gate_s02(d)["status"] == "PASS"
    for f in d["frames"]:
        f["ball"] = None
    assert sg.gate_s02(d)["status"] == "NOTM"
    assert sg.gate_s03(d)["status"] == "NOTM"


def test_s03_good_and_mutation():
    d = sm.good_dump()
    g = sg.gate_s03(d)
    assert g["status"] == "PASS" and g["value"] >= 3.0
    far = sg.gate_s03(sm.ball_too_small(d))
    assert far["status"] == "FAIL" and far["value"] < 3.0
    assert sg.gate_s02(sm.ball_too_small(d))["status"] == "PASS"  # in frame but tiny: only S03 catches it


def test_s03_ortho_camera():
    d = sm.good_dump()
    d["cameras"]["main"] = {"pos": [0, -8, 3], "target": [0, 0, 1], "ortho": {"w": 16, "h": 9}, "rect": [0, 0, 1280, 720]}
    assert sg.gate_s03(d)["value"] == pytest.approx(0.0335 / 4.5 * 360, abs=1e-3)


def test_dump_validation():
    with pytest.raises(sg.DumpError):
        sg.load_dump({"schema": "camera-dump/9"})
    d = sm.good_dump()
    d["frames"][3]["cam"] = {"pos": [0, 0, 0]}
    with pytest.raises(sg.DumpError):
        sg.load_dump(d)


@needs_ffmpeg
def test_dump_frame_count_must_match_video(tmp_path):
    v = sm.write_video(tmp_path / "v.mp4", sm.moving_frames(60))
    (tmp_path / "d.json").write_text(json.dumps(sm.good_dump(n=90)))
    doc = sg.run(v, tmp_path / "d.json", only=["S02", "S03"])
    assert status(doc, "S02") == "NOTM" and status(doc, "S03") == "NOTM"
    (tmp_path / "d.json").write_text(json.dumps(sm.good_dump(n=60)))
    doc = sg.run(v, tmp_path / "d.json", only=["S02", "S03"])
    assert status(doc, "S02") == "PASS" and status(doc, "S03") == "PASS"


def test_missing_or_bad_dump_is_notm(tmp_path):
    doc = sg.run(None, None, only=["S02", "S03"])
    assert [status(doc, i) for i in ("S02", "S03")] == ["NOTM", "NOTM"]
    (tmp_path / "bad.json").write_text("{not json")
    assert status(sg.run(None, tmp_path / "bad.json", only=["S02"]), "S02") == "NOTM"


# ------------------------------------------------------------------ S05

def test_s05_good_and_mutations():
    exp = sm.good_dump()["tone_mapping"]
    assert sg.gate_s05(exp, sm.tone_log())["status"] == "PASS"
    assert sg.gate_s05(exp, sm.tone_log("ACESFilmicToneMapping"))["status"] == "FAIL"
    assert sg.gate_s05(exp, sm.tone_log(exposure=1.2))["status"] == "FAIL"
    mixed = sm.tone_log() + sm.tone_log(exposure=0.8, lines=1)
    assert sg.gate_s05(exp, mixed)["status"] == "FAIL"  # consistency: one odd canvas is enough


def test_s05_unmeasurable_cases_are_notm():
    exp = {"name": "NeutralToneMapping", "exposure": 1.0}
    assert sg.gate_s05(exp, "GL_ADAPTER x\n")["status"] == "NOTM"
    assert sg.gate_s05(exp, None)["status"] == "NOTM"
    assert sg.gate_s05(None, sm.tone_log())["status"] == "NOTM"


def test_s05_tolerates_escaped_quotes_of_browser_logs():
    line = 'TONE_MAPPING {\\"name\\": \\"NeutralToneMapping\\", \\"exposure\\": 1.0}"'
    assert sg.parse_tone_log(line) == [{"name": "NeutralToneMapping", "exposure": 1.0}]


# ------------------------------------------------------------------ S07

@needs_ffmpeg
def test_s07_continuous_cut_passes_and_mutations_fail(tmp_path):
    for kind, want in (("none", "PASS"), ("shift", "FAIL"), ("color", "FAIL"), ("scene", "FAIL")):
        v = sm.write_video(tmp_path / f"{kind}.mp4", sm.cut_sequence(60, 30, kind))
        doc = sg.run(v, cuts=[30], only=["S07"])
        assert status(doc, "S07") == want, (kind, gate(doc, "S07")["detail"])


@needs_ffmpeg
def test_s07_no_cuts_is_skip_and_auto_cuts_are_info(tmp_path):
    v = sm.write_video(tmp_path / "c.mp4", sm.cut_sequence(60, 30, "scene"))
    assert status(sg.run(v, only=["S07"]), "S07") == "SKIP"
    g = gate(sg.run(v, auto_cuts=True, only=["S07"]), "S07")
    assert g["status"] == "INFO" and g["detail"]["cuts"][0]["cut_frame"] == 30


# ------------------------------------------------------------------ driver

@needs_ffmpeg
def test_run_output_is_valid_gate_result_and_cli_exit_codes(tmp_path):
    v = sm.write_video(tmp_path / "v.mp4", sm.moving_frames(60))
    (tmp_path / "d.json").write_text(json.dumps(sm.good_dump(n=60)))
    (tmp_path / "r.log").write_text(sm.tone_log())
    out = tmp_path / "o.json"
    assert sg.main(["--video", str(v), "--dump", str(tmp_path / "d.json"), "--log", str(tmp_path / "r.log"),
                    "--cuts", "30", "-o", str(out)]) == 0
    doc = G.read(out)
    assert [g["id"] for g in doc["gates"]] == ["S01", "S02", "S03", "S05", "S07"]
    assert G.validation_errors(doc) == []
    (tmp_path / "bad.log").write_text(sm.tone_log(exposure=2.0))
    assert sg.main(["--video", str(v), "--dump", str(tmp_path / "d.json"), "--log", str(tmp_path / "bad.log"),
                    "-o", str(out), "--only", "S05"]) == 1
    assert sg.main(["--only", "S04"]) == 2  # reserved id
    assert sg.main(["--video", str(tmp_path / "missing.mp4"), "--only", "S01"]) == 3
