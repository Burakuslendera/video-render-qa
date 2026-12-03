"""Floor contact of the stance feet: sole heights, the stance-target lift, the penetration number and the
generator's use of them (``physanim.flight.contact``, ``generate.perturb(feet=...)``, run.json)."""
import json

import numpy as np
import pytest

from flight_toy import feet, jump, reference
from physanim.flight import FootSpec, SolverConfig
from physanim.flight import contact as C
from physanim.flight import generate as G
from physanim.flight.phases import flights, windows


def test_sole_heights_match_the_foot_geometry(model):
    Q, _ = jump(model)
    low = C.sole_heights(model, Q[:5], feet())
    assert low.shape == (5, 2) and np.allclose(low, 0.0, atol=1e-9)         # the toy is grounded
    Q2 = Q[:5].copy()
    Q2[:, 2] -= 0.007
    assert np.allclose(C.sole_heights(model, Q2, feet()), -0.007, atol=1e-9)


def test_sole_heights_reject_bad_input(model):
    Q, _ = jump(model)
    with pytest.raises(C.ContactError):
        C.sole_heights(model, Q[:, :5], feet())
    with pytest.raises(C.ContactError):
        C.sole_heights(model, Q[:3], (FootSpec("x", "foot_r", ("no_such_geom",)),))


def test_floor_lift_only_flagged_below_floor():
    low = np.array([[-0.01, -0.02], [0.003, -0.004], [-0.005, 0.0], [-0.008, -0.009]])
    flags = np.array([[True, False], [True, True], [False, False], [True, True]])
    dz = C.floor_lift(low, flags)
    assert np.allclose(dz, [[0.01, 0.0], [0.0, 0.004], [0.0, 0.0], [0.008, 0.009]])
    rows = np.array([True, True, True, False])
    assert np.allclose(C.floor_lift(low, flags, rows)[3], 0.0)               # outside the solver's samples
    with pytest.raises(C.ContactError):
        C.floor_lift(low, flags[:2])
    with pytest.raises(C.ContactError):
        C.floor_lift(np.array([[np.nan, 0.0]]), np.array([[True, True]]))


def test_stance_penetration_is_measured_or_none():
    low = np.array([[0.0, -0.004], [-0.011, 0.0], [-0.02, -0.03], [0.001, 0.002]])
    flags = np.array([[True, True], [True, False], [False, False], [True, True]])
    r = C.stance_penetration(low, flags)
    assert r == {"max_m": pytest.approx(0.011), "sample": 1, "foot": 0}       # the unflagged -0.03 is F03's business
    assert C.stance_penetration(low, flags, (3, 3))["max_m"] == 0.0           # above the floor: 0, measured
    assert C.stance_penetration(low, flags, (2, 2)) is None                   # no flagged sample: not measured
    low2 = low.copy()
    low2[1, 0] = np.nan
    assert C.stance_penetration(low2, flags) is None                          # NaN is never 0
    with pytest.raises(C.ContactError):
        C.stance_penetration(low, flags, (0, 9))
    with pytest.raises(C.ContactError):
        C.stance_penetration(low, flags[:3])


def _sunk_base(model, depth=0.008):
    """The toy jump with the root 8 mm too low during every stance: flagged soles are below the floor."""
    Q, flags = jump(model)
    Q = Q.copy()
    Q[np.any(flags, axis=1), 2] -= depth
    return reference(model, Q, flags)


def test_perturb_lifts_flagged_stance_targets_onto_the_floor(model):
    base = _sunk_base(model)
    p = G.Perturbation(takeoff_shift=4, flight_scale=1.0, crouch=1.0, arm_phase=0)
    kw = dict(crouch_dofs=("knee_r",), arm_dofs=("shoulder",))
    rep = {}
    q, fl, qf = G.perturb(model, base, p, feet=feet(), report=rep, **kw)
    q0, fl0, qf0 = G.perturb(model, base, p, **kw)
    assert np.array_equal(q, q0) and np.array_equal(fl, fl0)                  # the input motion is unchanged
    (f1,) = flights(fl)
    (lo, hi), = windows([f1], base.n, 90, 3)
    k = np.arange(lo + 3, hi - 3 + 1)
    for fi in (0, 1):
        stance = fl[k, fi]
        low = C.sole_heights(model, qf[fi][k], feet())[:, fi]
        low0 = C.sole_heights(model, qf0[fi][k], feet())[:, fi]
        assert np.allclose(low[stance], 0.0, atol=1e-9)                       # flagged targets rest on the floor
        assert (low0[stance] < -0.0075).all()                                 # ... where they were sunk before
        assert np.allclose(low[~stance], low0[~stance])                       # unflagged: untouched
    outside = np.ones(base.n, bool)
    outside[k] = False
    assert np.array_equal(qf[:, outside], qf0[:, outside])                     # nothing outside the free samples
    assert rep["floor_lift"]["max_m"] == [pytest.approx(0.008, abs=5e-4)] * 2
    assert all(n > 0 for n in rep["floor_lift"]["samples"])


def test_perturb_without_feet_records_no_lift_and_identity_stays_exact(model):
    base = _sunk_base(model)
    rep = {}
    G.perturb(model, base, G.Perturbation(takeoff_shift=3), crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep)
    assert rep["floor_lift"] is None
    q, fl, qf = G.perturb(model, base, G.Perturbation(), crouch_dofs=("knee_r",), arm_dofs=("shoulder",), feet=feet())
    assert np.array_equal(q, base.q) and np.array_equal(qf[0], base.q) and np.array_equal(fl, base.contact_flags)


def test_run_batch_records_stance_penetration_before_and_after(model, tmp_path):
    base = _sunk_base(model)
    gen = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), max_iter=2, final_iter=2, cxy_rounds=1),
                            crouch_dofs=("knee_r",), arm_dofs=("shoulder",), max_batch=1)
    out = gen.run_batch([G.ParamSet(0, {"takeoff_shift": 4}, 0)], tmp_path)
    rec = json.loads(out[0].run_json.read_text())
    pen = rec["stance_penetration"]
    assert pen["input"]["max_m"] == pytest.approx(0.008, abs=5e-4)           # the solver input keeps the base depth
    assert pen["output"] is not None and pen["output"]["max_m"] >= 0.0
    assert rec["window_pad_s"] == pytest.approx(gen.cfg.pad_s)
    assert rec["pad_rule"] == gen.pad_rule and rec["pad_rule"]["s_end"] is None   # the sunk run never ends: no rule
    assert rec["perturbation"]["floor_lift"]["max_m"][0] == pytest.approx(0.008, abs=5e-4)


# ------------------------------------------------------------------ limit-aware crouch gain

def _knee(model):
    import mujoco
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_r")
    return int(model.jnt_qposadr[j]), float(model.jnt_range[j, 1])


def _qw_near_limit(model, n=400, lo=150, hi=250, knee=2.46):
    qa, _ = _knee(model)
    q = np.tile(np.array(model.qpos0, float), (n, 1))
    q[:, qa] = 0.6
    q[lo:hi, qa] = knee                     # 0.04 rad below the 2.5 limit
    return q, qa


def test_limit_aware_gain_keeps_the_scaled_joint_inside_the_margin(model):
    from physanim.flight import warp as W
    q, qa = _qw_near_limit(model)
    _, hi = _knee(model)
    w = np.ones(len(q))
    st = {}
    g = W.limit_aware_gain(model, q, [qa], w, 1.1, 0.03, 40, stats=st)
    scaled = q[:, qa] * (1.0 + 0.1 * w * g)
    assert (scaled <= hi - 0.03 + 1e-12).all()                       # never inside the margin band
    assert (g <= 1.0).all() and (g >= 0.0).all()
    assert g[:60].min() > 0.999 and g[-60:].min() > 0.999            # far from it (reach: 2 x radius): the full crouch
    assert g[150:250].max() < 0.05                                    # near it: (hi - m - x) / (0.1 x) = 0.0 -> off
    assert st["min_gain"] == pytest.approx(g.min()) and st["samples_reduced"] > 100


def test_limit_aware_gain_is_smooth_and_eroded_over_the_radius(model):
    from physanim.flight import warp as W
    q, qa = _qw_near_limit(model, knee=2.4)                            # 0.1 rad room: raw gain 0.5 inside the block
    w = np.ones(len(q))
    raw = np.clip(((2.5 - 0.03) / 2.4 - 1.0) / 0.1, 0.0, 1.0)
    assert 0.2 < raw < 0.4
    g = W.limit_aware_gain(model, q, [qa], w, 1.1, 0.03, 40)
    assert np.abs(np.diff(g)).max() < 0.05                            # smooth, no step into the block
    assert g[200] == pytest.approx(raw, abs=1e-9)                     # interior of the block: the raw gain
    assert g[150 - 30] < 1.0 and g[150 - 30] >= raw - 1e-12           # the erosion reaches ~radius samples out
    assert g[60] > 0.999 and g[120] < g[100] < 1.0
    # a wider radius reaches further out (mutation guard: the radius is used)
    g2 = W.limit_aware_gain(model, q, [qa], w, 1.1, 0.03, 80)
    assert g2[75] < 0.999 and g[75] > 0.999


def test_limit_aware_gain_is_identity_without_deepening_or_proximity(model):
    from physanim.flight import warp as W
    q, qa = _qw_near_limit(model)
    w = np.ones(len(q))
    assert np.array_equal(W.limit_aware_gain(model, q, [qa], w, 0.9, 0.03, 40), np.ones(len(q)))   # shallower
    assert np.array_equal(W.limit_aware_gain(model, q, [qa], w, 1.0, 0.03, 40), np.ones(len(q)))
    q2 = q.copy()
    q2[:, qa] = 0.6
    assert (W.limit_aware_gain(model, q2, [qa], w, 1.5, 0.03, 40) == 1.0).all()                   # far from the limit
    w0 = np.zeros(len(q))
    assert (W.limit_aware_gain(model, q, [qa], w0, 1.5, 0.03, 40) == 1.0).all()                   # no crouch weight


def test_limit_aware_gain_handles_the_lower_limit_and_rejects_bad_arguments(model):
    import mujoco
    from physanim.flight import warp as W
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_r")
    qa, lo = int(model.jnt_qposadr[j]), float(model.jnt_range[j, 0])
    q = np.tile(np.array(model.qpos0, float), (300, 1))
    q[:, qa] = lo + 0.02                                               # 0.02 above the lower limit: inside the margin
    w = np.ones(300)
    g = W.limit_aware_gain(model, q, [qa], w, 1.2, 0.03, 20)
    assert g[100:200].max() == 0.0                                    # cap < 1: the crouch is off, not reversed
    for bad in ({"radius": 0}, {"margin": -0.01}, {"margin": float("nan")}):
        with pytest.raises(ValueError):
            W.limit_aware_gain(model, q, [qa], w, 1.2, bad.get("margin", 0.03), bad.get("radius", 20))


def test_perturb_crouch_stays_inside_the_limit_margin_and_records_the_gain(model):
    Q, flags = jump(model)
    qa, hi = _knee(model)
    Q = Q.copy()
    Q[:, qa] = 2.44                                                    # base knee 0.06 rad below its limit
    base = reference(model, Q, flags)
    rep = {}
    p = G.Perturbation(crouch=1.3)
    q, fl, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep)
    assert (q[:, qa] <= hi - 0.03 + 1e-9).all() or (q[:, qa] <= Q[:, qa] + 1e-12).all()
    assert rep["crouch"]["limit_gain"]["min_gain"] < 0.5 and rep["crouch"]["limit_gain"]["samples_reduced"] > 0
    q2, _, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",), crouch_margin=0.0,
                         crouch_radius=1)
    assert q2[:, qa].max() > q[:, qa].max()                            # the margin / radius arguments are live


def test_generator_pads_the_window_but_never_shortens_it(model):
    Q, flags = jump(model)
    Q = Q.copy()
    Q[240:341, 2] -= 0.008                       # a closed sunk episode right behind the landing (sample 240)
    base = reference(model, Q, flags)
    kw = dict(crouch_dofs=("knee_r",), arm_dofs=("shoulder",))
    short = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), pad_s=0.1), **kw)
    long_ = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), pad_s=0.3), **kw)
    rule = short.pad_rule
    assert rule["s_end"] == 340 and 0.1 < rule["pad_s"] < 0.3
    assert short.cfg.pad_s == rule["pad_s"] and long_.cfg.pad_s == 0.3
    assert SolverConfig(feet=feet(), pad_s=0.1).pad_s == 0.1                  # the caller's config is not changed


def test_penetration_reports_input_and_output_separately(model):
    from types import SimpleNamespace
    base = _sunk_base(model)
    gen = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet()), crouch_dofs=("knee_r",), arm_dofs=("shoulder",))
    c = SimpleNamespace(q=base.q, flags=base.contact_flags)
    lifted = base.q.copy()
    lifted[:, 2] += 0.008
    pen = gen._penetration(c, SimpleNamespace(q=lifted))
    assert pen["input"]["max_m"] == pytest.approx(0.008, abs=1e-9)
    assert pen["output"]["max_m"] == pytest.approx(0.0, abs=1e-9)
    nof = SimpleNamespace(q=base.q, flags=np.zeros_like(base.contact_flags))      # nothing flagged: not measured
    assert gen._penetration(nof, SimpleNamespace(q=lifted)) == {"input": None, "output": None}


def test_crouch_margin_none_switches_the_gain_off_and_leaves_the_clamp(model):
    Q, flags = jump(model)
    qa, hi = _knee(model)
    Q = Q.copy()
    Q[:, qa] = 2.44
    base = reference(model, Q, flags)
    rep = {}
    p = G.Perturbation(crouch=1.3)
    q, _, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep, crouch_margin=None)
    assert rep["crouch"]["limit_gain"] is None and q[:, qa].max() == pytest.approx(hi)      # the clamp, not the margin


# ------------------------------------------------------------------ round-1 audit: survivors and the gates.json order

def test_sole_heights_equal_the_lowest_capsule_point_for_either_tilt_sign(model):
    """The capsule axis may point up or down in the world: the lowest point is centre - |axis_z| * half - radius.
    Checked against the capsule end points of MuJoCo itself for both signs of the ankle angle (audit mutant A01)."""
    import mujoco
    Q, _ = jump(model)
    ja = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_r")
    qa = int(model.jnt_qposadr[ja])
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sole_r")
    seen = []
    for ang in (-0.6, -0.2, 0.2, 0.6):
        q = Q[:1].copy()
        q[0, qa] = ang
        d = mujoco.MjData(model)
        d.qpos[:] = q[0]
        mujoco.mj_kinematics(model, d)
        axis = d.geom_xmat[gid].reshape(3, 3)[:, 2]
        ends = [d.geom_xpos[gid] + s * axis * model.geom_size[gid, 1] for s in (-1.0, 1.0)]
        want = min(e[2] for e in ends) - model.geom_size[gid, 0]
        seen.append(np.sign(axis[2]))
        got = C.sole_heights(model, q, feet())[0, 0]
        assert got == pytest.approx(want, abs=1e-12)
    assert -1.0 in seen and 1.0 in seen                                   # both orientations of the axis were exercised


def test_stance_penetration_sample_is_an_index_of_the_whole_record_not_of_the_span():
    low = np.zeros((10, 2))
    low[6, 1] = -0.009
    low[2, 0] = -0.02                                                      # deeper, but outside the span
    flags = np.ones((10, 2), bool)
    r = C.stance_penetration(low, flags, (4, 8))
    assert r == {"max_m": pytest.approx(0.009), "sample": 6, "foot": 1}
    assert C.stance_penetration(low, flags)["sample"] == 2


def test_limit_gain_sample_count_covers_only_the_weighted_samples(model):
    from physanim.flight import warp as W
    q, qa = _qw_near_limit(model, n=400, lo=250, hi=290)
    w = np.zeros(len(q))
    w[100:300] = 1.0
    st = {}
    g = W.limit_aware_gain(model, q, [qa], w, 1.1, 0.03, 40, stats=st)
    inside = int(((g < 0.999) & (w > 0)).sum())
    assert (g < 0.999).sum() > inside > 0                                  # the erosion also reduces samples outside w
    assert st["samples_reduced"] == inside                                 # only the weighted ones are counted
    assert st["min_gain"] == pytest.approx(g[w > 0].min())


def _toy_generator(model, base):
    return G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), max_iter=2, final_iter=2, cxy_rounds=1),
                             crouch_dofs=("knee_r",), arm_dofs=("shoulder",), max_batch=1)


def test_unmeasurable_penetration_is_an_error_not_a_none(model):
    """No flagged sample in the judged span cannot be recovered from: a ``ContactError`` of the measurement is an
    ``AssertionError`` of the generator, never a silent ``None`` (audit mutant A08)."""
    from types import SimpleNamespace
    base = _sunk_base(model)
    gen = _toy_generator(model, base)
    gen.span = (0, 10 ** 6)                                                # outside the record: ContactError
    c = SimpleNamespace(q=base.q, flags=base.contact_flags)
    with pytest.raises(AssertionError, match="stance penetration of the input"):
        gen._penetration(c, SimpleNamespace(q=base.q))


def test_failed_penetration_leaves_neither_gates_json_nor_a_measured_candidate(model, tmp_path, monkeypatch):
    base = _sunk_base(model)
    gen = _toy_generator(model, base)

    def boom(*a, **k):
        raise C.ContactError("forced")
    monkeypatch.setattr(G, "stance_penetration", boom)
    out_dir = tmp_path / "run"
    stale = out_dir / "0000" / "gates.json"                                # a verdict of an earlier run in the same dir
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"gates": [{"id": "F01", "status": "PASS"}]}))
    out = gen.run_batch([G.ParamSet(0, {"takeoff_shift": 4}, 0)], out_dir)
    rec = json.loads(out[0].run_json.read_text())
    assert out[0].l1 is None and "AssertionError" in rec["error"] and "stance penetration" in rec["error"]
    assert "gates" not in rec and "stance_penetration" not in rec
    assert not stale.exists() and not (out_dir / "0000" / "gates.json").exists()      # no PASS left on disk


def test_gates_json_and_penetration_are_written_together_on_success(model, tmp_path):
    base = _sunk_base(model)
    out = _toy_generator(model, base).run_batch([G.ParamSet(0, {"takeoff_shift": 4}, 0)], tmp_path)
    rec = json.loads(out[0].run_json.read_text())
    assert "error" not in rec and (tmp_path / "0000" / "gates.json").is_file()
    assert set(rec["gates"]) and rec["stance_penetration"]["input"] is not None
