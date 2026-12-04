"""WK01 - WK03 walk gates on synthetic trajectories only (package F4h). No MuJoCo, no Blender, no files written."""
import copy
import math

import numpy as np
import pytest
import walk_slide_measure as M
import walk_synth as W

from physanim import walk_gates as G

try:
    from render_qa import gates as RQ
except ImportError:                                    # pragma: no cover
    RQ = None


def gates(w, **kw):
    return {g["id"]: g for g in G.check_walk(w["pos"], w["flags"], w["fps"], w["hinges"], w["root_pos"], w["root_yaw"], **kw)["gates"]}


def _rot_about(xy, centre, angle):
    """Rows of ``xy`` rotated by ``angle`` about ``centre`` (a clip whose heading differs at the two loop ends)."""
    c, s = math.cos(angle), math.sin(angle)
    v = xy - centre
    return centre + np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1)


def loop_of(w, i0=0, k=1):
    return G.wk03_stride_loop(w["pos"], w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], i0, i0 + k * w["stride_frames"])


def test_symmetric_walk_passes_everything():
    w = W.walk()
    d = G.check_walk(w["pos"], w["flags"], w["fps"], w["hinges"], w["root_pos"], w["root_yaw"], loop=(0, w["stride_frames"]))
    assert [g["id"] for g in d["gates"]] == ["WK01", "WK02", "WK03"]
    assert [g["status"] for g in d["gates"]] == ["PASS"] * 3
    assert G.overall(d) == "PASS"
    assert d["gates"][0]["value"] == 0.0 and d["gates"][1]["value"] == 0.0
    assert d["gates"][2]["detail"]["tolerances"] == {"pos_m": 0.05, "rot_rad": 0.1, "hinge_rad": 0.1,
                                                         "seam_warn_mm": 2.0, "seam_fail_mm": 10.0}
    if RQ:
        RQ.validate(d)                                  # gate-result/1 shape, ids unique, strict JSON


def test_asymmetric_walk_is_not_a_problem():
    w = W.asymmetric()
    # per-leg parameters really differ: the two step times and the two knee peaks
    assert w["tL"] != pytest.approx(0.5 * w["T"])
    assert w["hinges"][:, 0].max() > 2 * w["hinges"][:, 1].max()
    g = gates(w, loop=(0, w["stride_frames"]))
    assert [g[k]["status"] for k in ("WK01", "WK02", "WK03")] == ["PASS"] * 3
    # a stance of one leg longer than the other changes the touchdown spacing, not the touchdown count
    assert g["WK03"]["value"]["touchdowns"] == [1, 1]
    st = [len(G.stance_runs(w["flags"][:, f])) for f in (0, 1)]
    assert st[0] >= 4 and st[1] >= 4
    # the half cycle of an asymmetric walk is not a loop either
    h = G.wk03_stride_loop(w["pos"], w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, w["stride_frames"] // 2)
    assert h["status"] == "FAIL"


@pytest.mark.parametrize("mode", ["creep", "jump"])
@pytest.mark.parametrize("mm,want", [(0, "PASS"), (1, "PASS"), (2, "PASS"), (3, "WARN"), (5, "WARN"), (10, "WARN"),
                                      (11, "FAIL"), (20, "FAIL")])
def test_wk01_thresholds(mode, mm, want):
    w = W.inject_slide(W.walk(), mm, mode)
    g = G.wk01_stance_slide(w["pos"], w["flags"], w["fps"])
    assert g["status"] == want and g["value"] == pytest.approx(float(mm))


def test_wk01_single_run_is_found_and_located():
    w = W.inject_slide(W.walk(), 12, "creep", feet=(1,), only_run=1)
    g = G.wk01_stance_slide(w["pos"], w["flags"], w["fps"])
    assert g["status"] == "FAIL" and g["detail"]["worst"]["foot"] == 1
    assert g["detail"]["per_foot_max_mm"][0] == 0.0


def test_slide_table_pinned():
    """The measurement of the PR body: the studio per-frame rule (T07) does not see a creep that WK01 does."""
    rows = {(r["mode"], r["mm"]): r for r in M.table()}
    for mm in M.AMOUNTS_MM:
        assert rows[("creep", mm)]["t07"] == "PASS"                # a creep of 20 mm moves < 1 mm per frame
    assert [rows[("creep", mm)]["wk01"] for mm in M.AMOUNTS_MM] == ["PASS", "PASS", "PASS", "WARN", "WARN", "FAIL"]
    assert [rows[("jump", mm)]["t07"] for mm in M.AMOUNTS_MM] == ["PASS", "PASS", "PASS", "PASS", "FAIL", "FAIL"]
    assert [rows[("jump", mm)]["wk01"] for mm in M.AMOUNTS_MM] == ["PASS", "PASS", "PASS", "WARN", "WARN", "FAIL"]


def test_flight_phase_is_rejected():
    w = W.walk(stance=(0.52, 0.52))                     # stance < half a stride: 0.08 s in the air twice per stride
    g = G.wk02_no_flight(w["flags"], w["fps"])
    assert g["status"] == "FAIL" and g["value"] == pytest.approx(0.08, abs=1 / 30)
    assert g["detail"]["flight_runs"] >= 6
    assert gates(w)["WK02"]["status"] == "FAIL"


def test_one_sample_flight_is_still_flight_and_zero_overlap_is_not():
    f = np.ones((10, 2), bool); f[5, :] = False
    g = G.wk02_no_flight(f, 30.0)
    assert g["status"] == "FAIL" and g["value"] == pytest.approx(1 / 30)
    f = np.ones((10, 2), bool); f[:5, 1] = False; f[5:, 0] = False     # hand-over with no gap, no overlap
    assert G.wk02_no_flight(f, 30.0)["status"] == "PASS"


def test_loop_closes_only_over_a_stride_pair():
    w = W.walk(n_strides=4)
    N = w["stride_frames"]
    assert loop_of(w, 0, 1)["status"] == "PASS"
    assert loop_of(w, 7, 1)["status"] == "PASS"                        # any start phase, same state at both ends
    assert loop_of(w, 0, 2)["status"] == "PASS"                        # two stride pairs
    for k in (N // 2, N // 2 + 6, N + N // 2):                         # half cycle, 1.5 cycles
        g = G.wk03_stride_loop(w["pos"], w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, k)
        assert g["status"] == "FAIL", k


def test_half_cycle_with_a_pose_that_closes_is_still_rejected():
    """A mirror-blind pose vector (left + right hip as one number) closes after one step; the touchdown rule must not."""
    w = W.walk(); N = w["stride_frames"]
    sym = np.abs(w["hinges"][:, 2:3]) + np.abs(w["hinges"][:, 3:4])
    sym = sym * 0 + (w["hinges"][:, 2:3] + w["hinges"][:, 3:4])      # hipR + hipL: equal after half a stride
    h = N // 2
    pose_only = np.abs(sym[h] - sym[0]).max()
    assert pose_only < 0.1                                              # the pose alone would accept the half cycle
    g = G.wk03_stride_loop(w["pos"], w["flags"], sym, w["root_pos"], w["root_yaw"], 0, h)
    assert g["status"] == "FAIL"
    assert any("touchdowns" in b or "contact state" in b for b in g["detail"]["broken"])


def test_loop_pose_errors_fail_each_for_its_own_reason():
    w = W.walk(); N = w["stride_frames"]
    for key, edit, word in (("hinges", lambda a: a.__setitem__((N, 0), a[N, 0] + 0.2), "hinge"),
                            ("root_pos", lambda a: a.__setitem__((N, 1), a[N, 1] + 0.08), "lateral"),
                            ("root_pos", lambda a: a.__setitem__((N, 2), a[N, 2] + 0.08), "height"),
                            ("root_yaw", lambda a: a.__setitem__(N, a[N] + 0.2), "yaw")):
        v = copy.deepcopy(w); edit(v[key])
        g = G.wk03_stride_loop(v["pos"], v["flags"], v["hinges"], v["root_pos"], v["root_yaw"], 0, N)
        assert g["status"] == "FAIL" and any(word in b for b in g["detail"]["broken"]), word
    v = copy.deepcopy(w); v["root_pos"][N, 0] += 5.0; v["pos"][N, :, 0] += 5.0   # forward travel (feet with the body) is not an error
    assert G.wk03_stride_loop(v["pos"], v["flags"], v["hinges"], v["root_pos"], v["root_yaw"], 0, N)["status"] == "PASS"
    v = copy.deepcopy(w); v["root_yaw"][0] = math.pi - 0.01; v["root_yaw"][N] = -math.pi + 0.01   # wrap-around
    v["pos"][0, :, :2] = _rot_about(v["pos"][0, :, :2], v["root_pos"][0, :2], v["root_yaw"][0])    # feet follow the heading
    v["pos"][N, :, :2] = _rot_about(v["pos"][N, :, :2], v["root_pos"][N, :2], v["root_yaw"][N])
    assert G.wk03_stride_loop(v["pos"], v["flags"], v["hinges"], v["root_pos"], v["root_yaw"], 0, N, loop_placement="rigid")["status"] == "PASS"


def test_loop_ends_in_different_contact_state_fails():
    w = W.walk(n_strides=1); N = w["stride_frames"]            # one stride of data: only the state rule can object
    f = w["flags"].copy(); f[N, 1] = False
    g = G.wk03_stride_loop(w["pos"], f, w["hinges"], w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)
    assert g["status"] == "FAIL" and not g["detail"]["same_contact_state"]


@pytest.mark.parametrize("name", ["nan_in_stance", "dtype", "one_sample_run", "foot_never_planted", "no_flags", "fps",
                                  "shape", "all_flags_false"])
def test_wk01_unmeasurable_is_notm(name):
    w = W.walk(); pos, fl, fps = w["pos"].copy(), w["flags"].copy(), w["fps"]
    if name == "nan_in_stance":
        s = G.stance_runs(fl[:, 0])[1][0]; pos[s + 2, 0, 0] = np.nan
    elif name == "dtype":
        fl = fl.astype(int)
    elif name == "one_sample_run":
        fl[:, 0] = False; fl[10, 0] = True; fl[11:13, 0] = False; fl[20, 0] = True   # interior flicker
        fl[:, 1] = w["flags"][:, 1]
    elif name == "foot_never_planted":
        fl[:, 1] = False
    elif name == "no_flags":
        fl = None
    elif name == "fps":
        fps = 0
    elif name == "shape":
        pos = pos[:-1]
    elif name == "all_flags_false":
        fl[:] = False
    g = G.wk01_stance_slide(pos, fl, fps)
    assert g["status"] == "NOTM" and g["detail"]["not_measured"]


def test_wk01_fail_beats_notm_and_edge_stub_is_not_a_gap():
    w = W.inject_slide(W.walk(), 20, "creep")
    pos, fl = w["pos"], w["flags"].copy()
    fl[10, 0] = False; fl[12, 0] = False                  # make a flicker inside a run: runs of 1 sample appear
    g = G.wk01_stance_slide(pos, fl, w["fps"])
    assert g["status"] == "FAIL"
    w = W.walk()
    fl = w["flags"]
    assert fl[-1].any()
    last = w["flags"].shape[0] - 1                        # a stub at the last sample alone must not make a gap
    f2 = fl.copy(); f2[last - 3:last, 0] = False; f2[last, 0] = True
    g = G.wk01_stance_slide(w["pos"], f2, w["fps"])
    assert g["detail"]["edge_cut_runs"] >= 1 and g["status"] == "PASS"


def test_wk02_notm_cases():
    for bad in (None, np.ones((5, 2), int), np.ones((5, 1), bool), np.ones((0, 2), bool), np.ones(5, bool)):
        assert G.wk02_no_flight(bad, 30.0)["status"] == "NOTM"
    assert G.wk02_no_flight(np.ones((5, 2), bool), float("nan"))["status"] == "NOTM"
    assert G.wk02_no_flight(np.zeros((5, 2), bool), 30.0)["status"] == "FAIL"      # nothing planted is flight


def test_wk03_notm_cases():
    w = W.walk(); N = w["stride_frames"]; a = (w["flags"], w["hinges"], w["root_pos"], w["root_yaw"])
    assert G.wk03_stride_loop(w["pos"], *a, 5, 5)["status"] == "NOTM"
    assert G.wk03_stride_loop(w["pos"], *a, 0, 10 ** 6)["status"] == "NOTM"
    assert G.wk03_stride_loop(w["pos"], *a, 0.0, N)["status"] == "NOTM"
    h = w["hinges"].copy(); h[N, 0] = np.nan
    assert G.wk03_stride_loop(w["pos"], w["flags"], h, w["root_pos"], w["root_yaw"], 0, N)["status"] == "NOTM"
    assert G.wk03_stride_loop(w["pos"], w["flags"], None, w["root_pos"], w["root_yaw"], 0, N)["status"] == "NOTM"
    assert G.wk03_stride_loop(w["pos"], w["flags"][:, :1], *a[1:], 0, N)["status"] == "NOTM"


def test_check_walk_loop_without_pose_is_notm_not_absent():
    w = W.walk()
    d = G.check_walk(w["pos"], w["flags"], w["fps"], loop=(0, w["stride_frames"]))
    assert [g["id"] for g in d["gates"]] == ["WK01", "WK02", "WK03"] and d["gates"][2]["status"] == "NOTM"
    assert G.overall(d) == "NOTM"


def test_high_rate_walk_and_gate_ids_do_not_collide():
    w = W.walk(fps=600.0, n_strides=2)
    d = G.check_walk(w["pos"], w["flags"], w["fps"], w["hinges"], w["root_pos"], w["root_yaw"], loop=(0, w["stride_frames"]))
    assert [g["status"] for g in d["gates"]] == ["PASS"] * 3


def test_gate_ids_are_documented_once_and_collide_with_nothing():
    import pathlib
    import re
    root = pathlib.Path(__file__).parents[3]
    doc = (root / "docs" / "GATE_RESULT.md").read_text()
    assert doc.count("`WK01`-`WK03`") == 1
    own = {"walk_gates.py", "test_walk_gates.py", "WALK_GATES.md", "GATE_RESULT.md", "walk_synth.py", "walk_slide_measure.py"}
    for p in (root / "modules").rglob("*"):
        if p.suffix in (".py", ".rs", ".md") and p.name not in own and "node_modules" not in p.parts and ".venv" not in p.parts:
            assert not re.search(r"WK[0-9]{2}", p.read_text(encoding="utf-8", errors="ignore")), p


# ---------------------------------------------------------------- round 1 of the audit (Amendment 2)

def test_dropout_in_stance_does_not_hide_a_slip():
    """The auditor's probe: the flag drops for one sample while the foot slips 20 mm (the other foot is planted)."""
    w = W.walk()
    pos = w["pos"].copy(); fl = w["flags"].copy()
    assert fl[38, 0] and fl[38, 1]                       # sample 38 is inside a double support
    pos[38:58, 0, 0] += 0.020
    fl[38, 0] = False
    g = G.wk01_stance_slide(pos, fl, w["fps"])
    assert g["status"] == "FAIL" and g["value"] == pytest.approx(20.0) and g["detail"]["bridged_samples"] >= 1
    assert G.wk02_no_flight(fl, w["fps"])["status"] == "PASS"


@pytest.mark.parametrize("fps", [30.0, 600.0])
def test_dropout_rule_is_in_seconds(fps):
    w = W.walk(fps=fps, n_strides=2)
    s0 = G.stance_runs(w["flags"][:, 0])[1][0]
    maxgap = int(0.1 * fps + 1e-9)
    for gap, want in ((maxgap, "FAIL"), (maxgap + 1, "PASS")):      # a longer hole splits the run: the slip is not measured
        pos = w["pos"].copy(); fl = w["flags"].copy()
        a = s0 + 3
        fl[a:a + gap, 0] = False
        pos[a + gap:G.stance_runs(w["flags"][:, 0])[1][1], 0, 0] += 0.020
        g = G.wk01_stance_slide(pos, fl, fps)
        assert g["status"] == want, (fps, gap, g["status"], g["value"])


def test_first_flicker_in_a_foot_with_valid_runs_is_notm():
    w = W.walk(); fl = w["flags"].copy()
    swing = G.stance_runs(~fl[:, 0])[1]
    fl[(swing[0] + swing[1]) // 2, 0] = True              # a lone True sample in the middle of a swing
    g = G.wk01_stance_slide(w["pos"], fl, w["fps"])
    assert g["status"] == "NOTM" and any("1 sample" in x for x in g["detail"]["not_measured"])


def test_two_sample_edge_run_with_a_slide_is_judged():
    w = W.walk(); pos = w["pos"].copy(); fl = w["flags"].copy()
    fl[:, 0] = False; fl[:2, 0] = True; fl[36:58, 0] = True
    pos[:2, 0, 0] = [0.0, 0.020]
    g = G.wk01_stance_slide(pos, fl, w["fps"])
    assert g["status"] == "FAIL" and g["value"] == pytest.approx(20.0)


def test_non_monotonic_slide_is_measured_as_a_diameter():
    w = W.walk(); pos = w["pos"].copy()
    a, b = G.stance_runs(w["flags"][:, 0])[1]
    m = (a + b) // 2
    pos[a:m, 0, 0] += 0.0; pos[a + 1:m, 0, 0] += 0.010; pos[m:b, 0, 0] -= 0.010     # +10 mm then -10 mm: 20 mm apart
    g = G.wk01_stance_slide(pos, w["flags"], w["fps"])
    assert g["status"] == "FAIL" and g["value"] == pytest.approx(20.0)


@pytest.mark.parametrize("axis", [0, 1])
def test_slide_on_either_horizontal_axis_and_nan_in_any_axis(axis):
    w = W.walk(); a, b = G.stance_runs(w["flags"][:, 1])[1]
    pos = w["pos"].copy(); pos[a + 3:b, 1, axis] += 0.012
    assert G.wk01_stance_slide(pos, w["flags"], w["fps"])["status"] == "FAIL"
    for ax in (0, 1, 2):
        pos = w["pos"].copy(); pos[a + 3, 1, ax] = np.nan
        assert G.wk01_stance_slide(pos, w["flags"], w["fps"])["status"] == "NOTM", ax


def test_wk01_ignores_vertical_lift_by_design():
    w = W.walk(); a, b = G.stance_runs(w["flags"][:, 0])[1]
    pos = w["pos"].copy(); pos[a:b, 0, 2] += 0.05
    assert G.wk01_stance_slide(pos, w["flags"], w["fps"])["status"] == "PASS"


@pytest.mark.parametrize("fps", [30, np.float32(30), np.int64(30), np.float64(30.0)])
def test_numpy_fps_is_accepted(fps):
    w = W.walk()
    assert G.wk01_stance_slide(w["pos"], w["flags"], fps)["status"] == "PASS"
    assert G.wk02_no_flight(w["flags"], fps)["status"] == "PASS"
    for bad in (True, np.bool_(True), "30", None, 0, -1, float("inf")):
        assert G.wk02_no_flight(w["flags"], bad)["status"] == "NOTM"


def test_wk02_needs_exactly_two_columns():
    f = np.zeros((10, 3), bool); f[:, 2] = True            # an always-planted third column must not hide a flight
    assert G.wk02_no_flight(f, 30.0)["status"] == "NOTM"


def test_seam_closure_catches_a_planted_foot_that_jumps_across_the_loop_seam():
    w = W.walk(n_strides=1); N = w["stride_frames"]
    pos = w["pos"].copy(); pos[N, 0, 0] += 0.030           # the closing touchdown lands 30 mm off
    d = G.check_walk(pos, w["flags"], w["fps"], w["hinges"], w["root_pos"], w["root_yaw"], loop=(0, N), stride_frames=N)
    st = {g["id"]: g["status"] for g in d["gates"]}
    assert st["WK01"] == "PASS" and st["WK02"] == "PASS" and st["WK03"] == "FAIL"     # the old gates were blind to it
    assert d["gates"][2]["value"]["seam_mm"] == pytest.approx(30.0)
    for mm, want in ((1.0, "PASS"), (2.0, "PASS"), (5.0, "WARN"), (10.0, "WARN"), (11.0, "FAIL")):
        p2 = w["pos"].copy(); p2[N, 0, 0] += mm / 1000
        g = G.wk03_stride_loop(p2, w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)
        assert g["status"] == want, mm


def test_seam_is_measured_against_the_root_and_both_feet_when_planted():
    w = W.walk(n_strides=1); N = w["stride_frames"]
    root = w["root_pos"].copy(); root[N, 0] += 0.5          # the whole body travels: not an error ...
    pos = w["pos"].copy(); pos[N, :, 0] += 0.5
    g = G.wk03_stride_loop(pos, w["flags"], w["hinges"], root, w["root_yaw"], 0, N, stride_frames=N)
    assert g["status"] == "PASS" and g["value"]["seam_mm"] == pytest.approx(0.0, abs=1e-6)
    pos = w["pos"].copy(); pos[N, 1, 1] += 0.04             # ... the left foot sideways is
    g = G.wk03_stride_loop(pos, w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)
    assert g["status"] == "FAIL"
    pos = w["pos"].copy(); pos[N, 0, 0] = np.nan
    assert G.wk03_stride_loop(pos, w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)["status"] == "NOTM"
    f = w["flags"].copy(); f[0] = f[N] = False             # nothing planted at the ends: no seam to measure
    g = G.wk03_stride_loop(w["pos"], f, w["hinges"], w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)
    assert g["status"] != "PASS" and g["detail"]["not_measured"]


@pytest.mark.parametrize("make", [W.walk, W.asymmetric])
@pytest.mark.parametrize("off", [-4, -3, -2, -1, 1, 2, 3, 4])
def test_window_must_be_the_exact_stride_period(make, off):
    w = make(n_strides=4); N = w["stride_frames"]
    a = (w["pos"], w["flags"], w["hinges"], w["root_pos"], w["root_yaw"])
    assert G.wk03_stride_loop(*a, 0, N, stride_frames=N)["status"] == "PASS"
    assert G.wk03_stride_loop(*a, 0, N + off, stride_frames=N)["status"] == "FAIL"        # declared period
    assert G.wk03_stride_loop(*a, 0, N + off)["status"] == "FAIL"                         # period read from the clip


def test_window_of_a_mirror_blind_single_hinge_pose_is_still_rejected():
    w = W.walk(n_strides=4); N = w["stride_frames"]
    one = (w["hinges"][:, 2:3] + w["hinges"][:, 3:4])
    short = int(0.64 * N)
    for sf in (None, N):
        g = G.wk03_stride_loop(w["pos"], w["flags"], one, w["root_pos"], w["root_yaw"], 0, short, stride_frames=sf)
        assert g["status"] == "FAIL", sf


def test_window_without_any_period_is_notm_and_two_strides_pass():
    w = W.walk(n_strides=1); N = w["stride_frames"]
    a = (w["pos"], w["flags"], w["hinges"], w["root_pos"], w["root_yaw"])
    assert G.wk03_stride_loop(*a, 0, N)["status"] == "NOTM"          # one stride of data: nothing to read a period from
    w = W.walk(n_strides=4)
    a = (w["pos"], w["flags"], w["hinges"], w["root_pos"], w["root_yaw"])
    assert G.wk03_stride_loop(*a, 0, 2 * N, stride_frames=N)["status"] == "PASS"
    for bad in (0, -1, 1.5, True, "36"):
        assert G.wk03_stride_loop(*a, 0, N, stride_frames=bad)["status"] == "NOTM"


def test_wk03_zero_touchdowns_and_signed_errors_and_yaw_frame():
    w = W.walk(n_strides=4); N = w["stride_frames"]
    f = np.ones_like(w["flags"])                                      # both feet planted for ever: 0 / 0 touchdowns
    g = G.wk03_stride_loop(w["pos"], f, w["hinges"], w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)
    assert g["status"] == "FAIL" and g["value"]["touchdowns"] == [0, 0]
    h = w["hinges"].copy(); h[N, 0] -= 0.2                            # a NEGATIVE hinge error counts
    assert G.wk03_stride_loop(w["pos"], w["flags"], h, w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)["status"] == "FAIL"
    yaw = np.full_like(w["root_yaw"], math.pi / 2)                    # heading +y: travel along +y is forward
    root = w["root_pos"].copy(); root[:, 1] = root[:, 0]; root[:, 0] = 0.0
    pos = w["pos"].copy(); pos[:, :, 1] = pos[:, :, 0]; pos[:, :, 0] = 0.0
    assert G.wk03_stride_loop(pos, w["flags"], w["hinges"], root, yaw, 0, N, stride_frames=N)["status"] == "PASS"
    root2 = w["root_pos"].copy()                                      # heading +y but the body drifts along x: lateral
    root2[N:, 0] += 0.2
    assert G.wk03_stride_loop(w["pos"], w["flags"], w["hinges"], root2, yaw, 0, N, stride_frames=N)["status"] == "FAIL"


def test_tolerances_are_pinned_to_motion_archive_reuse():
    import pathlib
    import sys
    src = pathlib.Path(__file__).parents[2] / "motion_archive" / "src"
    sys.path.insert(0, str(src))
    try:
        from motion_archive import reuse
    except Exception as ex:                                            # pragma: no cover
        pytest.skip(f"motion_archive not importable ({type(ex).__name__}): the tolerance pin did NOT run")
    finally:
        sys.path.remove(str(src))
    assert G.LOOP_POS_TOL_M == reuse.DEFAULT_LOOP_POS_TOL_M
    assert G.LOOP_ROT_TOL_RAD == reuse.DEFAULT_LOOP_ROT_TOL_RAD
    assert G.LOOP_HINGE_TOL_RAD == reuse.DEFAULT_LOOP_HINGE_TOL_RAD


def _in_place(n_strides, n=None):
    """A synthetic walk whose pose, root and planted feet are exactly periodic and stationary (feet teleport in
    the air): only the window-length rules can reject a window that is a few frames off."""
    w = W.walk(n_strides=n_strides); N = w["stride_frames"]
    n = len(w["flags"]) if n is None else n
    pos = np.zeros((n, 2, 3)); pos[:, 0] = (0.0, -0.1, 0.0); pos[:, 1] = (0.3, 0.1, 0.0)
    return dict(pos=pos, flags=w["flags"][:n], hinges=np.zeros((n, 1)), root_pos=np.tile([0.0, 0.0, 0.9], (n, 1)),
                root_yaw=np.zeros(n), N=N)


def test_declared_period_alone_rejects_a_window_off_by_three_frames():
    c = _in_place(4, n=60)                                   # the right foot lands once: no period can be read from the clip
    a = (c["pos"], c["flags"], c["hinges"], c["root_pos"], c["root_yaw"])
    assert G.wk03_stride_loop(*a, 0, c["N"] + 3)["status"] == "NOTM"
    assert G.wk03_stride_loop(*a, 0, c["N"], stride_frames=c["N"])["status"] == "PASS"
    assert G.wk03_stride_loop(*a, 0, c["N"] + 3, stride_frames=c["N"])["status"] == "FAIL"


def test_observed_period_alone_rejects_a_window_off_by_three_frames():
    c = _in_place(4)
    a = (c["pos"], c["flags"], c["hinges"], c["root_pos"], c["root_yaw"])
    assert G.wk03_stride_loop(*a, 0, c["N"])["status"] == "PASS"
    assert G.wk03_stride_loop(*a, 0, c["N"] + 3, stride_frames=c["N"] + 3)["status"] == "FAIL"   # declared agrees, the clip does not
    assert G.wk03_stride_loop(*a, 0, c["N"] + 3)["status"] == "FAIL"


# ---------------------------------------------------------------- package A2 (issue #103)

def _yawed_end(w, N, dyaw):
    """The clip's last loop sample rotated rigidly by ``dyaw`` about the root: the world-frame feet move, the
    foot offsets in the root's heading frame do not (a real loop that the world-frame seam used to misjudge)."""
    pos = w["pos"].copy(); yaw = w["root_yaw"].copy()
    c, s = math.cos(dyaw), math.sin(dyaw)
    r = w["root_pos"][N, :2]
    for f in range(2):
        v = pos[N, f, :2] - r
        pos[N, f, :2] = r + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
    yaw[N] = yaw[0] + dyaw
    return pos, yaw


@pytest.mark.parametrize("dyaw", [0.05, 0.09, -0.09])
def test_wk03_yaw_drift_inside_the_tolerance_is_not_a_seam_error_under_rigid_placement(dyaw):
    w = W.walk(n_strides=1); N = w["stride_frames"]
    pos, yaw = _yawed_end(w, N, dyaw)
    # the world-frame offset the old code used would have been large: it is the thing the fix must not read as a jump
    world = max(np.linalg.norm((pos[N, f, :2] - w["pos"][0, f, :2]) - (w["root_pos"][N, :2] - w["root_pos"][0, :2]))
                for f in range(2)) * 1000.0
    assert world > 10.0, world
    g = G.wk03_stride_loop(pos, w["flags"], w["hinges"], w["root_pos"], yaw, 0, N, stride_frames=N, loop_placement="rigid")
    assert g["status"] == "PASS" and g["value"]["seam_mm"] == pytest.approx(0.0, abs=1e-6), g["value"]


def test_wk03_a_real_seam_jump_is_still_found_under_a_yaw_drift():
    w = W.walk(n_strides=1); N = w["stride_frames"]
    pos, yaw = _yawed_end(w, N, 0.09)
    pos[N, 0, 0] += 0.030
    g = G.wk03_stride_loop(pos, w["flags"], w["hinges"], w["root_pos"], yaw, 0, N, stride_frames=N, loop_placement="rigid")
    assert g["status"] == "FAIL" and g["value"]["seam_mm"] == pytest.approx(30.0, abs=1.0)


@pytest.mark.parametrize("axes", [1, 0])
def test_wk01_positions_with_fewer_than_two_horizontal_axes_are_notm(axes):
    w = W.walk()
    g = G.wk01_stance_slide(w["pos"][:, :, :axes], w["flags"], w["fps"])
    assert g["status"] == "NOTM" and g["value"] is None and "positions need shape" in g["detail"]["not_measured"]


@pytest.mark.parametrize("axes", [1, 0])
def test_wk03_positions_with_fewer_than_two_horizontal_axes_are_notm(axes):
    w = W.walk(n_strides=1); N = w["stride_frames"]
    g = G.wk03_stride_loop(w["pos"][:, :, :axes], w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, N, stride_frames=N)
    assert g["status"] == "NOTM" and "positions need shape" in g["detail"]["not_measured"]


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_wk01_motion_inside_a_bridged_dropout_counts_toward_the_diameter(fps):
    """The foot leaves its spot and comes back only while the flag is False for <= DROPOUT_S: the gap positions are
    part of the run (a gate that measured only the flagged samples would see 0 mm and PASS)."""
    w = W.walk(fps=fps, n_strides=2)
    s, e = G.stance_runs(w["flags"][:, 0])[1]
    gap = int(G.DROPOUT_S * fps + 1e-9)
    a = s + 3
    assert a + gap < e
    pos = w["pos"].copy(); fl = w["flags"].copy()
    fl[a:a + gap, 0] = False
    pos[a + gap // 2, 0, 0] += 0.020                       # out and back inside the gap only
    base = G.wk01_stance_slide(w["pos"], w["flags"], fps)
    assert base["status"] == "PASS"
    g = G.wk01_stance_slide(pos, fl, fps)
    assert g["status"] == "FAIL" and g["value"] == pytest.approx(20.0) and g["detail"]["bridged_samples"] == gap


# ---------------------------------------------------------------- round 1 audit of PR #105 (Amendment 3)

@pytest.mark.parametrize("dyaw", [0.02, 0.05, 0.09])
def test_wk03_world_fixed_feet_with_a_root_yaw_drift_pass_under_translation(dyaw):
    """A planted foot that stays put in the world while the root turns is legitimate (translation-only loop)."""
    w = W.walk(n_strides=1); N = w["stride_frames"]
    yaw = w["root_yaw"].copy(); yaw[N] = dyaw
    g = G.wk03_stride_loop(w["pos"], w["flags"], w["hinges"], w["root_pos"], yaw, 0, N, stride_frames=N,
                           loop_placement="translation")
    assert g["status"] == "PASS" and g["value"]["seam_mm"] == pytest.approx(0.0, abs=1e-6)
    assert g["detail"]["seam_world_mm"] == pytest.approx(0.0, abs=1e-6) and g["detail"]["seam_heading_mm"] > 10.0


@pytest.mark.parametrize("dyaw", [0.02, 0.09])
@pytest.mark.parametrize("follow", [False, True])
def test_wk03_a_30_mm_foot_jump_fails_under_a_yaw_drift_in_either_placement(dyaw, follow):
    w = W.walk(n_strides=1); N = w["stride_frames"]
    if follow:
        pos, yaw = _yawed_end(w, N, dyaw)
    else:
        pos, yaw = w["pos"].copy(), w["root_yaw"].copy(); yaw[N] = dyaw
    pos[N, 0, 0] += 0.030
    g = G.wk03_stride_loop(pos, w["flags"], w["hinges"], w["root_pos"], yaw, 0, N, stride_frames=N)
    assert g["status"] == "FAIL" and 25.0 <= g["value"]["seam_mm"] <= 32.5


# ---------------------------------------------------------------- round 2 audit of PR #105 (loop_placement)

def _wk3(pos, yaw, w, N, **kw):
    return G.wk03_stride_loop(pos, w["flags"], w["hinges"], w["root_pos"], yaw, 0, N, stride_frames=N, **kw)


@pytest.mark.parametrize("dyaw", [0.05, 0.09])
def test_wk03_rigidly_rotated_end_pose_depends_on_the_declared_placement(dyaw):
    w = W.walk(n_strides=1); N = w["stride_frames"]
    pos, yaw = _yawed_end(w, N, dyaw)
    t = _wk3(pos, yaw, w, N, loop_placement="translation")
    r = _wk3(pos, yaw, w, N, loop_placement="rigid")
    u = _wk3(pos, yaw, w, N)
    assert t["status"] == "FAIL" and t["value"]["seam_mm"] > 20.0, t["value"]
    assert r["status"] == "PASS" and r["value"]["seam_mm"] == pytest.approx(0.0, abs=1e-6)
    assert u["status"] == "WARN", u["status"]                     # unknown placement is never a silent PASS
    assert u["detail"]["seam_world_mm"] > 20.0 and "placement_unknown" in u["detail"]
    assert "how the loop is repeated" in u["detail"]["placement_unknown"]


def test_wk03_world_fixed_feet_with_a_yaw_drift_are_warn_when_the_placement_is_unknown():
    w = W.walk(n_strides=1); N = w["stride_frames"]
    yaw = w["root_yaw"].copy(); yaw[N] = 0.09
    assert _wk3(w["pos"], yaw, w, N)["status"] == "WARN"
    assert _wk3(w["pos"], yaw, w, N, loop_placement="rigid")["status"] == "FAIL"


@pytest.mark.parametrize("placement", [None, "translation", "rigid"])
def test_wk03_one_foot_sliding_20_mm_is_not_a_pass_in_any_placement(placement):
    w = W.walk(n_strides=1); N = w["stride_frames"]
    pos = w["pos"].copy(); pos[N, 0, 0] += 0.020
    g = _wk3(pos, w["root_yaw"], w, N, loop_placement=placement)
    assert g["status"] in ("WARN", "FAIL") and g["value"]["seam_mm"] == pytest.approx(20.0, abs=0.5)


def test_wk03_feet_closing_in_different_frames_do_not_each_pick_their_own_frame():
    """Foot 0 stays put in the world, foot 1 turns with the root. Judged per foot each looks seamless; as one
    cycle the loop has a seam in whichever single frame it is repeated (the N12 mutant)."""
    w = W.walk(n_strides=1); N = w["stride_frames"]
    pos, yaw = _yawed_end(w, N, 0.09)
    pos[N, 0, :2] = w["pos"][0, 0, :2] + (w["root_pos"][N, :2] - w["root_pos"][0, :2])   # foot 0: world-fixed
    g = _wk3(pos, yaw, w, N)
    assert g["detail"]["seam_world_mm"] > 20.0 and g["detail"]["seam_heading_mm"] > 20.0
    assert g["status"] == "FAIL" and g["value"]["seam_mm"] > 20.0, g["value"]


@pytest.mark.parametrize("bad", ["world", "", 1, True])
def test_wk03_unknown_placement_values_are_notm(bad):
    w = W.walk(n_strides=1); N = w["stride_frames"]
    g = _wk3(w["pos"], w["root_yaw"], w, N, loop_placement=bad)
    assert g["status"] == "NOTM" and "loop_placement" in str(g["detail"])


def test_check_walk_passes_the_placement_through():
    w = W.walk(n_strides=1); N = w["stride_frames"]
    pos, yaw = _yawed_end(w, N, 0.09)
    def st(**kw):
        d = G.check_walk(pos, w["flags"], w["fps"], hinges=w["hinges"], root_pos=w["root_pos"], root_yaw=yaw, loop=(0, N),
                         stride_frames=N, **kw)
        return [g for g in d["gates"] if g["id"] == "WK03"][0]["status"]
    assert st() == "WARN" and st(loop_placement="translation") == "FAIL" and st(loop_placement="rigid") == "PASS"
