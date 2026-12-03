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


def loop_of(w, i0=0, k=1):
    return G.wk03_stride_loop(w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], i0, i0 + k * w["stride_frames"])


def test_symmetric_walk_passes_everything():
    w = W.walk()
    d = G.check_walk(w["pos"], w["flags"], w["fps"], w["hinges"], w["root_pos"], w["root_yaw"], loop=(0, w["stride_frames"]))
    assert [g["id"] for g in d["gates"]] == ["WK01", "WK02", "WK03"]
    assert [g["status"] for g in d["gates"]] == ["PASS"] * 3
    assert G.overall(d) == "PASS"
    assert d["gates"][0]["value"] == 0.0 and d["gates"][1]["value"] == 0.0
    assert d["gates"][2]["detail"]["tolerances"] == {"pos_m": 0.05, "rot_rad": 0.1, "hinge_rad": 0.1}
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
    h = G.wk03_stride_loop(w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, w["stride_frames"] // 2)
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
        g = G.wk03_stride_loop(w["flags"], w["hinges"], w["root_pos"], w["root_yaw"], 0, k)
        assert g["status"] == "FAIL", k


def test_half_cycle_with_a_pose_that_closes_is_still_rejected():
    """A mirror-blind pose vector (left + right hip as one number) closes after one step; the touchdown rule must not."""
    w = W.walk(); N = w["stride_frames"]
    sym = np.abs(w["hinges"][:, 2:3]) + np.abs(w["hinges"][:, 3:4])
    sym = sym * 0 + (w["hinges"][:, 2:3] + w["hinges"][:, 3:4])      # hipR + hipL: equal after half a stride
    h = N // 2
    pose_only = np.abs(sym[h] - sym[0]).max()
    assert pose_only < 0.1                                              # the pose alone would accept the half cycle
    g = G.wk03_stride_loop(w["flags"], sym, w["root_pos"], w["root_yaw"], 0, h)
    assert g["status"] == "FAIL"
    assert any("touchdowns" in b or "contact state" in b for b in g["detail"]["broken"])


def test_loop_pose_errors_fail_each_for_its_own_reason():
    w = W.walk(); N = w["stride_frames"]
    for key, edit, word in (("hinges", lambda a: a.__setitem__((N, 0), a[N, 0] + 0.2), "hinge"),
                            ("root_pos", lambda a: a.__setitem__((N, 1), a[N, 1] + 0.08), "lateral"),
                            ("root_pos", lambda a: a.__setitem__((N, 2), a[N, 2] + 0.08), "height"),
                            ("root_yaw", lambda a: a.__setitem__(N, a[N] + 0.2), "yaw")):
        v = copy.deepcopy(w); edit(v[key])
        g = G.wk03_stride_loop(v["flags"], v["hinges"], v["root_pos"], v["root_yaw"], 0, N)
        assert g["status"] == "FAIL" and any(word in b for b in g["detail"]["broken"]), word
    v = copy.deepcopy(w); v["root_pos"][N, 0] += 5.0                   # forward travel is not an error
    assert G.wk03_stride_loop(v["flags"], v["hinges"], v["root_pos"], v["root_yaw"], 0, N)["status"] == "PASS"
    v = copy.deepcopy(w); v["root_yaw"][0] = math.pi - 0.01; v["root_yaw"][N] = -math.pi + 0.01   # wrap-around
    assert G.wk03_stride_loop(v["flags"], v["hinges"], v["root_pos"], v["root_yaw"], 0, N)["status"] == "PASS"


def test_loop_ends_in_different_contact_state_fails():
    w = W.walk(); N = w["stride_frames"]
    f = w["flags"].copy(); f[N, 1] = False
    g = G.wk03_stride_loop(f, w["hinges"], w["root_pos"], w["root_yaw"], 0, N)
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
    assert G.wk03_stride_loop(*a, 5, 5)["status"] == "NOTM"
    assert G.wk03_stride_loop(*a, 0, 10 ** 6)["status"] == "NOTM"
    assert G.wk03_stride_loop(*a, 0.0, N)["status"] == "NOTM"
    h = w["hinges"].copy(); h[N, 0] = np.nan
    assert G.wk03_stride_loop(w["flags"], h, w["root_pos"], w["root_yaw"], 0, N)["status"] == "NOTM"
    assert G.wk03_stride_loop(w["flags"], None, w["root_pos"], w["root_yaw"], 0, N)["status"] == "NOTM"
    assert G.wk03_stride_loop(w["flags"][:, :1], *a[1:], 0, N)["status"] == "NOTM"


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
