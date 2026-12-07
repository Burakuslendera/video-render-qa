"""Screen gates S01, S02, S03, S05, S07: each one passes on a good synthetic input and WARNs/FAILs on its mutation."""
import json
import math

import numpy as np
import pytest

import synth_media as sm
from conftest import needs_ffmpeg
from render_qa import gates as G
from render_qa import intended as I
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
    assert status(frozen, "S01") == "WARN"  # 50 frozen frames = a static window over 1 s (style default WARN)
    blank = sg.run(sm.write_video(tmp_path / "blank.mp4", sm.blank_tail(good, 40)), only=["S01"])
    assert status(blank, "S01") == "WARN"
    assert gate(blank, "S01")["detail"]["longest_flat_run_frames"] >= 30
    strict = sg.Thresholds(strict_style=True)
    assert status(sg.run(tmp_path / "frozen.mp4", only=["S01"], th=strict), "S01") == "FAIL"
    assert status(sg.run(tmp_path / "blank.mp4", only=["S01"], th=strict), "S01") == "FAIL"


@needs_ffmpeg
def test_s01_short_hold_passes_and_short_clip_is_notm(tmp_path):
    good = sm.moving_frames(90)
    held = good[:30] + [good[30]] * 15 + good[45:]  # a 0.5 s hold is shorter than the 1 s window
    assert status(sg.run(sm.write_video(tmp_path / "held.mp4", held), only=["S01"]), "S01") == "PASS"
    short = sg.run(sm.write_video(tmp_path / "short.mp4", sm.moving_frames(20)), only=["S01"])
    assert status(short, "S01") == "NOTM"


def test_s01_pure_function_boundaries():
    fps = 30
    strict = sg.Thresholds(strict_style=True)
    assert sg.gate_s01([1.0] * 100, [50] * 101, fps)["status"] == "PASS"
    assert sg.gate_s01([0.0] * 100, [50] * 101, fps)["status"] == "WARN"
    assert sg.gate_s01([0.0] * 100, [50] * 101, fps, strict)["status"] == "FAIL"
    assert sg.gate_s01([1.0] * 100, [0] * 101, fps)["status"] == "WARN"
    assert sg.gate_s01([1.0] * 100, [0] * 101, fps, strict)["status"] == "FAIL"
    assert sg.gate_s01([1.0] * 100, [0] * 10 + [50] * 91, fps)["status"] == "PASS"


# ------------------------------------------------------------------ S02 / S03

def test_s02_good_and_mutations():
    d = sm.good_dump()
    strict = sg.Thresholds(strict_style=True)
    assert sg.gate_s02(d)["status"] == "PASS"
    assert sg.gate_s02(sm.ball_leaves_frame(d, 45))["status"] == "WARN"
    assert sg.gate_s02(sm.ball_leaves_frame(d, 45), strict)["status"] == "FAIL"
    assert sg.gate_s02(sm.players_leave_frame(d, 45))["status"] == "WARN"
    assert sg.gate_s02(sm.players_leave_frame(d, 45), strict)["status"] == "FAIL"


def test_s02_threshold_edges():
    strict = sg.Thresholds(strict_style=True)
    assert sg.gate_s02(sm.ball_leaves_frame(sm.good_dump(n=100), 90))["status"] == "WARN"  # ratio 0.90
    assert sg.gate_s02(sm.ball_leaves_frame(sm.good_dump(n=100), 90), strict)["status"] == "FAIL"
    assert sg.gate_s02(sm.ball_leaves_frame(sm.good_dump(n=200), 190))["status"] == "PASS"  # ratio 0.95, gap 0.33 s
    d = sm.good_dump(n=1000)
    for f in d["frames"][500:516]:  # ratio 0.984 but a 0.53 s hole
        f["ball"] = [40.0, 0, 1]
    g = sg.gate_s02(d)
    assert g["status"] == "WARN" and g["detail"]["ball"]["ratio"] > 0.95
    assert sg.gate_s02(d, strict)["status"] == "FAIL"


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
    assert far["status"] == "WARN" and far["value"] < 3.0
    assert sg.gate_s03(sm.ball_too_small(d), sg.Thresholds(strict_style=True))["status"] == "FAIL"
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
    v = sm.write_video(tmp_path / "v.mp4", sm.moving_frames(60, w=1280, h=720))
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
    strict = sg.Thresholds(strict_style=True)
    for kind, want_default, want_strict in (
        ("none", "PASS", "PASS"),
        ("shift", "WARN", "FAIL"),
        ("color", "WARN", "FAIL"),
        ("scene", "WARN", "FAIL"),
    ):
        v = sm.write_video(tmp_path / f"{kind}.mp4", sm.cut_sequence(60, 30, kind))
        doc = sg.run(v, cuts=[30], only=["S07"])
        assert status(doc, "S07") == want_default, (kind, gate(doc, "S07")["detail"])
        doc_strict = sg.run(v, cuts=[30], only=["S07"], th=strict)
        assert status(doc_strict, "S07") == want_strict, (kind, gate(doc_strict, "S07")["detail"])


@needs_ffmpeg
def test_s07_undeclared_is_notm_empty_is_skip_and_auto_cuts_are_info(tmp_path):
    v = sm.write_video(tmp_path / "c.mp4", sm.cut_sequence(60, 30, "scene"))
    assert status(sg.run(v, only=["S07"]), "S07") == "NOTM"  # nothing says whether a seam exists
    assert status(sg.run(v, cuts=[], only=["S07"]), "S07") == "SKIP"  # explicitly: no seams
    g = gate(sg.run(v, auto_cuts=True, only=["S07"]), "S07")
    assert g["status"] == "INFO" and g["detail"]["cuts"][0]["cut_frame"] == 30


# ------------------------------------------------------------------ driver

@needs_ffmpeg
def test_run_output_is_valid_gate_result_and_cli_exit_codes(tmp_path):
    v = sm.write_video(tmp_path / "v.mp4", sm.moving_frames(60, w=1280, h=720))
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


# ------------------------------------------------------------------ audit fixes (B1, M1-M5, minors)

def _bad_video(tmp_path):
    p = tmp_path / "corrupt.mp4"
    p.write_bytes(np.random.default_rng(0).integers(0, 255, 4096, dtype=np.uint8).tobytes())
    return p


@needs_ffmpeg
def test_b1_unreadable_video_is_notm_for_every_video_gate(tmp_path):
    (tmp_path / "d.json").write_text(json.dumps(sm.good_dump(n=60)))
    doc = sg.run(_bad_video(tmp_path), tmp_path / "d.json", only=["S01", "S02", "S03", "S07"], cuts=[10])
    assert [status(doc, i) for i in ("S01", "S02", "S03", "S07")] == ["NOTM"] * 4
    assert "unreadable" in gate(doc, "S02")["detail"]["reason"]
    assert sg.main(["--video", str(_bad_video(tmp_path)), "--dump", str(tmp_path / "d.json"),
                    "--only", "S02,S03", "-o", str(tmp_path / "o.json")]) == 1


@needs_ffmpeg
def test_b1_dump_size_and_fps_must_match_the_video(tmp_path):
    v = sm.write_video(tmp_path / "v.mp4", sm.moving_frames(60), fps=30)  # 320x180 @ 30
    (tmp_path / "wrong_size.json").write_text(json.dumps(sm.good_dump(n=60)))  # claims 1280x720
    doc = sg.run(v, tmp_path / "wrong_size.json", only=["S02", "S03"])
    assert status(doc, "S02") == "NOTM" and status(doc, "S03") == "NOTM"
    assert "1280x720" in gate(doc, "S03")["detail"]["reason"]
    (tmp_path / "wrong_fps.json").write_text(json.dumps(sm.good_dump(n=60, fps=60, w=320, h=180)))
    doc = sg.run(v, tmp_path / "wrong_fps.json", only=["S02", "S03"])
    assert status(doc, "S02") == "NOTM" and "fps" in gate(doc, "S02")["detail"]["reason"]


def test_b1_dump_only_run_reports_that_the_video_was_not_checked():
    doc = sg.run(None, sm.good_dump(), only=["S02", "S03"])
    assert gate(doc, "S03")["detail"]["video_checked"] is False


def test_m1_no_video_no_seam_gate():
    assert sg.main(["--only", "S07"]) == 1  # not measured


@needs_ffmpeg
def test_m1_dump_without_cuts_key_is_notm(tmp_path):
    v = sm.write_video(tmp_path / "v.mp4", sm.moving_frames(40, w=1280, h=720))
    d = sm.good_dump(n=40)
    del d["cuts"]
    assert status(sg.run(v, d, only=["S07"]), "S07") == "NOTM"
    d["cuts"] = []
    assert status(sg.run(v, d, only=["S07"]), "S07") == "SKIP"


@needs_ffmpeg
def test_m2_one_frame_video_is_notm_not_a_crash(tmp_path):
    v = sm.write_video(tmp_path / "one.mp4", sm.moving_frames(1))
    assert status(sg.run(v, only=["S01"]), "S01") == "NOTM"
    assert sg.main(["--video", str(v), "--only", "S01"]) == 1


@pytest.mark.parametrize("mutate", [
    lambda d: d["cameras"]["main"].update(fov=0),
    lambda d: d["cameras"]["main"].update(rect=[0, 0, 1280, 0]),
    lambda d: d.update(frames={"a": 1}),
    lambda d: d["frames"].__setitem__(2, "not a dict"),
    lambda d: d["frames"][2].update(ball="abc"),
    lambda d: d["frames"][2].update(ball=[1, 2]),
    lambda d: d["frames"][2].update(players=[[1, 2]]),
    lambda d: d.update(width=float("inf")),
    lambda d: d["frames"][2].update(n=7),
])
def test_m2_malformed_dump_is_notm_never_a_traceback(mutate):
    d = sm.good_dump(n=30)
    mutate(d)
    doc = sg.run(None, d, only=["S02", "S03"])
    assert [status(doc, i) for i in ("S02", "S03")] == ["NOTM", "NOTM"]


def test_m2_non_object_dump_file(tmp_path):
    (tmp_path / "d.json").write_text("[1, 2]")
    assert status(sg.run(None, tmp_path / "d.json", only=["S02"]), "S02") == "NOTM"


@needs_ffmpeg
def test_m2_corrupt_video_in_s07_is_notm_and_missing_file_is_io_error(tmp_path):
    assert status(sg.run(_bad_video(tmp_path), cuts=[10], only=["S07"]), "S07") == "NOTM"
    assert sg.main(["--video", str(tmp_path / "nope.mp4"), "--cuts", "10", "--only", "S07"]) == 3


def test_m3_unreadable_tone_line_fails_instead_of_being_skipped():
    exp = {"name": "NeutralToneMapping", "exposure": 1.0}
    good = sm.tone_log()
    for bad in ('TONE_MAPPING {"name": "ACESFilmicToneMapping", "exposure": 1.0}, source: x',
                'TONE_MAPPING:{"name": "ACESFilmicToneMapping", "exposure": 1.0}',
                'TONE_MAPPING {broken',
                'TONE_MAPPING'):
        assert sg.gate_s05(exp, good + bad + "\n")["status"] == "FAIL", bad
    assert sg.gate_s05(exp, 'TONE_MAPPING: {"name": "NeutralToneMapping", "exposure": 1.0}')["status"] == "PASS"


@needs_ffmpeg
def test_m4_plain_background_is_not_blank_but_a_flat_frame_is(tmp_path):
    big = sm.moving_frames(60, w=1280, h=720)
    g = gate(sg.run(sm.write_video(tmp_path / "big.mp4", big), only=["S01"]), "S01")
    assert g["status"] == "PASS" and g["detail"]["flat_frames"] == 0
    blank = sg.run(sm.write_video(tmp_path / "blank.mp4", sm.blank_tail(big, 20)), only=["S01"])
    assert status(blank, "S01") == "WARN" and gate(blank, "S01")["detail"]["flat_frames"] == 40


def test_m5_s07_features_match_the_float64_reference():
    from render_qa.common import srgb_to_lab
    from conftest import scene
    a = scene(width=640, height=360, seed=2)
    ref = srgb_to_lab(sg._pool(a, 2).astype(np.float64))[..., 0]
    assert np.abs(sg._lstar(a, 2) - ref).max() < 0.01
    f = sg.frame_features(a)
    assert f["lab"].shape == (90, 160, 3) and f["mask"].any()
    assert sg.step_metrics(f, f)["de"] == 0.0


def test_minor_top_down_camera_needs_an_up_vector():
    d = sm.good_dump(n=5)
    d["cameras"]["main"].update(pos=[0, 0, 20], target=[0, 0, 0])
    assert sg.run(None, d, only=["S02"])["gates"][0]["status"] == "NOTM"
    d["cameras"]["main"]["up"] = [0, 1, 0]
    d["frames"] = [dict(f, ball=[0.5, 0.5, 0.0], players=[[1, 1, 0]]) for f in d["frames"]]
    assert sg.gate_s02(sg.load_dump(d))["status"] == "PASS"


def test_minor_cli_tone_mapping_flag(tmp_path):
    (tmp_path / "r.log").write_text(sm.tone_log())
    out = tmp_path / "o.json"
    base = ["--log", str(tmp_path / "r.log"), "--only", "S05", "-o", str(out)]
    assert sg.main(base + ["--tone-mapping", "NeutralToneMapping:1.0"]) == 0
    assert sg.main(base + ["--tone-mapping", "NeutralToneMapping:2"]) == 1
    assert sg.main(base + ["--tone-mapping", "garbage"]) == 2


def test_golden_vector_in_camera_dump_md():
    """The vector printed in docs/CAMERA_DUMP.md: a producer can check its own projection against it."""
    cam = {"pos": [0, -10, 0], "target": [0, 0, 0], "up": [0, 0, 1], "fov": 40, "rect": [0, 0, 1000, 500]}
    for p, want in (([0, 0, 0], (500.0, 250.0, 10.0)), ([1, 0, 0], (568.687, 250.0, 10.0)),
                    ([0, 0, 1], (500.0, 181.313, 10.0)), ([2, 5, -1], (591.583, 295.791, 15.0))):
        assert sg.project(cam, p, (1000, 500)) == pytest.approx(want, abs=1e-3)
    assert sg.ball_radius_px(cam, 10.0, 0.0335, (1000, 500)) == pytest.approx(2.301, abs=1e-3)
    ortho = {"pos": [0, -10, 0], "target": [0, 0, 0], "up": [0, 0, 1], "ortho": {"w": 20, "h": 10}, "rect": [0, 0, 1000, 500]}
    assert sg.project(ortho, [1, 0, 1], (1000, 500))[:2] == pytest.approx((550.0, 200.0))
    assert sg.ball_radius_px(ortho, 10.0, 0.0335, (1000, 500)) == pytest.approx(1.675, abs=1e-3)


# ------------------------------------------------------------------ intended events (S01, S02, CLI)

def test_s01_intended_hold_passes_and_undeclared_fails():
    fps = 30
    # 200 frames (6.67 s): 155 moving frames + 45 frozen frames (1.5 s hold at end, 22.5% <= 25%)
    diff = [1.0] * 155 + [0.0] * 44
    spread = [50.0] * 200
    assert sg.gate_s01(diff, spread, fps)["status"] == "WARN"

    hold = [I.IntendedEvent(frame_range=(155, 199), kind="hold", reason="end title card hold")]
    g = sg.gate_s01(diff, spread, fps, intended=hold)
    assert g["status"] == "PASS"
    assert len(g["detail"]["intended_holds"]) == 1
    assert g["detail"]["intended_holds"][0]["frame_range"] == [155, 199]


def test_s01_second_undeclared_freeze_outside_hold_still_fails():
    fps = 30
    # 200 frames: undeclared 35-frame freeze at 20..54 + declared 45-frame hold at 155..199
    diff = [1.0] * 20 + [0.0] * 35 + [1.0] * 100 + [0.0] * 44
    spread = [50.0] * 200
    hold = [I.IntendedEvent(frame_range=(155, 199), kind="hold", reason="end title card hold")]
    g = sg.gate_s01(diff, spread, fps, intended=hold)
    assert g["status"] == "WARN"
    assert len(g["detail"]["intended_holds"]) == 1


def test_s01_sprinkled_short_holds_cannot_mask_frozen_clip():
    fps = 30
    # 120 frames: brief motion at start (10 steps) followed by a frozen tail, with 2-frame holds every 25 frames
    # so no raw 30-frame window is hold-free, yet the unheld rolling window is still static and must WARN/FAIL.
    diff = [5.0] * 10 + [0.0] * 109
    spread = [50.0] * 120
    holds = [
        I.IntendedEvent(frame_range=(24, 25), kind="hold", reason="beat 1"),
        I.IntendedEvent(frame_range=(49, 50), kind="hold", reason="beat 2"),
        I.IntendedEvent(frame_range=(74, 75), kind="hold", reason="beat 3"),
        I.IntendedEvent(frame_range=(99, 100), kind="hold", reason="beat 4"),
    ]
    g = sg.gate_s01(diff, spread, fps, intended=holds)
    assert g["status"] == "WARN"
    assert g["detail"]["min_window_mean"] == 0.0


def test_s01_intended_hold_masks_blank_tail_but_not_undeclared_blank():
    fps = 30
    diff = [1.0] * 199
    spread = [50.0] * 155 + [0.0] * 45
    assert sg.gate_s01(diff, spread, fps)["status"] == "WARN"

    hold = [I.IntendedEvent(frame_range=(155, 199), kind="hold", reason="fade to black end slate")]
    assert sg.gate_s01(diff, spread, fps, intended=hold)["status"] == "PASS"

    spread_extra_blank = [50.0] * 20 + [0.0] * 35 + [50.0] * 100 + [0.0] * 45
    assert sg.gate_s01(diff, spread_extra_blank, fps, intended=hold)["status"] == "WARN"


@needs_ffmpeg
def test_s01_intended_hold_video_end_to_end(tmp_path):
    # 200 frames @ 30 fps with 1.5 s static tail (frames 155..199)
    good = sm.moving_frames(200)
    v = sm.write_video(tmp_path / "hold_tail.mp4", sm.frozen_tail(good, 155))
    assert status(sg.run(v, only=["S01"]), "S01") == "WARN"

    events_file = tmp_path / "intended.json"
    events_file.write_text(json.dumps({
        "schema": "intended-events/1",
        "events": [{"frame_range": [155, 199], "kind": "hold", "reason": "1.5 s end hold"}],
    }))
    out = tmp_path / "out.json"
    assert sg.main(["--video", str(v), "--intended", str(events_file), "--only", "S01", "-o", str(out)]) == 0
    doc = G.read(out)
    assert G.validation_errors(doc) == []
    assert status(doc, "S01") == "PASS"
    assert len(gate(doc, "S01")["detail"]["intended_holds"]) == 1


@pytest.mark.parametrize("kind", ["offscreen", "cutaway"])
def test_s02_intended_offscreen_and_cutaway_pass_and_undeclared_fails(kind):
    # 150 frames @ 30 fps (5 s): ball leaves frame for 1.0 s (frames 60..89, 20% <= 25%)
    d = sm.good_dump(n=150)
    for f in d["frames"][60:90]:
        f["ball"] = [40.0, 0.0, 1.0]
    assert sg.gate_s02(d)["status"] == "WARN"

    events = [I.IntendedEvent(frame_range=(60, 89), kind=kind, reason="high lob out of frame")]
    g = sg.gate_s02(d, intended=events)
    assert g["status"] == "PASS"
    assert g["detail"]["intended_offscreen_frames"] == 30

    # A second undeclared 0.7 s gap outside the declared range must still WARN (or FAIL with strict_style)
    for f in d["frames"][110:131]:
        f["ball"] = [40.0, 0.0, 1.0]
    assert sg.gate_s02(d, intended=events)["status"] == "WARN"
    assert sg.gate_s02(d, sg.Thresholds(strict_style=True), intended=events)["status"] == "FAIL"


def test_s02_notm_reason_names_full_intended_masking():
    d = sm.good_dump(n=150)
    # Every frame declared offscreen: nothing is left to measure, and the reason says so (not "no ball positions").
    events = [I.IntendedEvent(frame_range=(0, 149), kind="offscreen", reason="whole clip off screen")]
    g = sg.gate_s02(d, intended=events)
    assert g["status"] == "NOTM"
    assert "covered by declared offscreen or cutaway events" in g["detail"]["reason"]
    assert g["detail"]["intended_offscreen_frames"] == 150
    # A dump that really has no ball keeps the original reason, with or without declarations.
    for f in d["frames"]:
        f["ball"] = None
    assert sg.gate_s02(d)["detail"]["reason"] == "dump has no ball positions"
    partial = [I.IntendedEvent(frame_range=(0, 9), kind="offscreen", reason="start off screen")]
    assert sg.gate_s02(d, intended=partial)["detail"]["reason"] == "dump has no ball positions"


def test_cli_intended_usage_and_io_errors(tmp_path):
    d = sm.good_dump(n=150)
    for f in d["frames"][60:90]:
        f["ball"] = [40.0, 0.0, 1.0]
    dump_file = tmp_path / "dump.json"
    dump_file.write_text(json.dumps(d))

    # Invalid JSON -> EXIT_USAGE (2)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json")
    assert sg.main(["--dump", str(dump_file), "--intended", str(bad_json), "--only", "S02"]) == G.EXIT_USAGE

    # Empty reason -> EXIT_USAGE (2)
    empty_reason = tmp_path / "empty_reason.json"
    empty_reason.write_text(json.dumps({
        "schema": "intended-events/1",
        "events": [{"frame_range": [60, 89], "kind": "offscreen", "reason": "   "}],
    }))
    assert sg.main(["--dump", str(dump_file), "--intended", str(empty_reason), "--only", "S02"]) == G.EXIT_USAGE

    # Exceeds 25% coverage (45/150 = 30%) -> EXIT_USAGE (2)
    too_wide = tmp_path / "too_wide.json"
    too_wide.write_text(json.dumps({
        "schema": "intended-events/1",
        "events": [{"frame_range": [50, 94], "kind": "offscreen", "reason": "too long"}],
    }))
    assert sg.main(["--dump", str(dump_file), "--intended", str(too_wide), "--only", "S02"]) == G.EXIT_USAGE

    # Missing intended file -> EXIT_IO (3)
    assert sg.main(["--dump", str(dump_file), "--intended", str(tmp_path / "missing.json"),
                    "--only", "S02"]) == G.EXIT_IO

    # Valid intended file -> EXIT_OK (0)
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps({
        "schema": "intended-events/1",
        "events": [{"frame_range": [60, 89], "kind": "offscreen", "reason": "high lob"}],
    }))
    out = tmp_path / "s02.json"
    assert sg.main(["--dump", str(dump_file), "--intended", str(valid), "--only", "S02", "-o", str(out)]) == G.EXIT_OK
    doc = G.read(out)
    assert status(doc, "S02") == "PASS"
    assert gate(doc, "S02")["detail"]["intended_offscreen_frames"] == 30


# ------------------------------------------------------------------ threshold sources and --strict-style

def test_threshold_source_detail_and_strict_style_flag(tmp_path):
    # Style gates (S01, S02, S03) report threshold_source="S" and WARN by default, FAIL with strict_style=True.
    s01_warn = sg.gate_s01([0.0] * 100, [50] * 101, 30)
    assert s01_warn["status"] == "WARN" and s01_warn["detail"]["threshold_source"] == "S"
    s01_fail = sg.gate_s01([0.0] * 100, [50] * 101, 30, sg.Thresholds(strict_style=True))
    assert s01_fail["status"] == "FAIL" and s01_fail["detail"]["threshold_source"] == "S"

    d_miss = sm.ball_leaves_frame(sm.good_dump(), 45)
    s02_warn = sg.gate_s02(d_miss)
    assert s02_warn["status"] == "WARN" and s02_warn["detail"]["threshold_source"] == "S"
    s02_fail = sg.gate_s02(d_miss, sg.Thresholds(strict_style=True))
    assert s02_fail["status"] == "FAIL" and s02_fail["detail"]["threshold_source"] == "S"

    d_small = sm.ball_too_small(sm.good_dump())
    s03_warn = sg.gate_s03(d_small)
    assert s03_warn["status"] == "WARN" and s03_warn["detail"]["threshold_source"] == "S"
    s03_fail = sg.gate_s03(d_small, sg.Thresholds(strict_style=True))
    assert s03_fail["status"] == "FAIL" and s03_fail["detail"]["threshold_source"] == "S"

    # Measured gate (S05) reports threshold_source="M" and always FAILs regardless of strict_style.
    exp = sm.good_dump()["tone_mapping"]
    s05_fail = sg.gate_s05(exp, sm.tone_log(exposure=2.0))
    assert s05_fail["status"] == "FAIL" and s05_fail["detail"]["threshold_source"] == "M"

    # CLI exit codes: default style violation -> WARN (exit 0); --strict-style -> FAIL (exit 1).
    dump_file = tmp_path / "small.json"
    dump_file.write_text(json.dumps(d_small))
    out_warn = tmp_path / "warn.json"
    out_fail = tmp_path / "fail.json"
    assert sg.main(["--dump", str(dump_file), "--only", "S03", "-o", str(out_warn)]) == G.EXIT_OK
    assert status(G.read(out_warn), "S03") == "WARN"
    assert sg.main(["--dump", str(dump_file), "--only", "S03", "--strict-style", "-o", str(out_fail)]) == G.EXIT_FAIL
    assert status(G.read(out_fail), "S03") == "FAIL"


@needs_ffmpeg
def test_strict_style_cli_s01_and_s07(tmp_path):
    v = sm.write_video(tmp_path / "cut.mp4", sm.cut_sequence(60, 30, "scene"))
    out_default = tmp_path / "s07_default.json"
    out_strict = tmp_path / "s07_strict.json"
    assert sg.main(["--video", str(v), "--cuts", "30", "--only", "S07", "-o", str(out_default)]) == G.EXIT_OK
    doc_default = G.read(out_default)
    assert status(doc_default, "S07") == "WARN"
    assert gate(doc_default, "S07")["detail"]["threshold_source"] == "S"

    assert sg.main(["--video", str(v), "--cuts", "30", "--only", "S07", "--strict-style", "-o", str(out_strict)]) == G.EXIT_FAIL
    doc_strict = G.read(out_strict)
    assert status(doc_strict, "S07") == "FAIL"
    assert gate(doc_strict, "S07")["detail"]["threshold_source"] == "S"
