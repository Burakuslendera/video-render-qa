"""Flight solver on the toy jump, its input guards and the acceptance measurement."""
import json

import numpy as np
import pytest

from flight_toy import A, B, N, feet, jump, reference
from physanim.flight import Candidate, SolveError, SolverConfig, solve_batch
from physanim.flight import measure as ME


def _cfg(**kw):
    return SolverConfig(feet=feet(), **kw)       # the defaults are the configuration that is tested


@pytest.fixture(scope="module")
def solved():
    pytest.importorskip("mujoco")
    import toy_model
    from physanim.model import load_model
    m = load_model(toy_model.xml())
    Q, flags = jump(m)
    res = solve_batch(m, [Candidate(q=Q.copy(), flags=flags, q_feet=Q.copy())] * 2, _cfg())
    return m, Q, flags, res


def test_toy_jump_becomes_ballistic(solved):
    m, Q, flags, res = solved
    r = res[0]
    assert r.status == "ok", r.residuals
    assert r.residuals["com_accel_err_mps2"] <= 0.02
    ref = ME.output_reference(m, reference(m, Q, flags), r.q)
    doc = ME.measure(m, ref, feet(), result=r)
    st = {g["id"]: g["status"] for g in doc["gates"]}
    assert st["F01"] == "PASS" and st["F04"] == "PASS" and st["C33"] == "PASS", json.dumps(doc["gates"], default=str)[:2000]
    # the input itself is not ballistic: F01 fails on it
    doc0 = ME.measure(m, reference(m, Q, flags), feet())
    assert {g["id"]: g["status"] for g in doc0["gates"]}["F01"] == "FAIL"


def test_batch_rows_are_independent_and_equal(solved):
    _, _, _, res = solved
    assert np.allclose(res[0].q, res[1].q)


def test_motion_outside_window_untouched(solved):
    m, Q, _, res = solved
    lo, hi = res[0].windows[0]
    assert np.array_equal(res[0].q[:lo], Q[:lo]) and np.array_equal(res[0].q[hi + 1:], Q[hi + 1:])


def test_guards(model):
    Q, flags = jump(model)
    cfg = _cfg()
    bad = Q.copy()
    bad[200, 9] = np.nan
    with pytest.raises(SolveError):
        solve_batch(model, [Candidate(q=bad, flags=flags, q_feet=Q)], cfg)
    with pytest.raises(SolveError, match="candidate.flags"):
        solve_batch(model, [Candidate(q=Q, flags=flags.astype(int), q_feet=Q)], cfg)
    with pytest.raises(SolveError):
        solve_batch(model, [Candidate(q=Q, flags=flags[:-1], q_feet=Q)], cfg)
    open_f = flags.copy()
    open_f[:10] = False                           # an airborne run (>= min_air) touching sample 0
    with pytest.raises(SolveError):
        solve_batch(model, [Candidate(q=Q, flags=open_f, q_feet=Q)], cfg)
    with pytest.raises(SolveError):
        solve_batch(model, [], cfg)
    for k, v in (("com_tol_mps2", 0.0), ("max_iter", 0), ("groups", ("nope",)), ("ls_alphas", (2.0,)),
                 ("cxy_margin_m", float("nan")), ("L_conv_bwm", -1.0)):
        with pytest.raises(SolveError):
            solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], SolverConfig(feet=feet(), **{k: v}))


def test_no_flight_is_skip(model):
    Q, _ = jump(model, hump=0.0)
    flags = np.ones((N, 2), bool)
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg())[0]
    assert r.status == "skip" and not r.converged
    # nothing was solved: F04 is NOTM, so the document can never pass on SKIP rows (audit M2)
    doc = ME.measure(model, reference(model, Q, flags), feet(), result=r, input_q=Q)
    assert {g["id"]: g["status"] for g in doc["gates"]}["F04"] == "NOTM"
    assert ME.overall(doc) != "PASS" and ME.exit_code(doc) == 1


def test_non_convergence_is_never_pass(model):
    Q, flags = jump(model)
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg(max_iter=1, final_iter=1, cxy_rounds=1))[0]
    assert r.status != "ok"
    ref = ME.output_reference(model, reference(model, Q, flags), r.q)
    doc = ME.measure(model, ref, feet(), result=r)
    assert {g["id"]: g["status"] for g in doc["gates"]}["F04"] == "FAIL"
    assert ME.exit_code(doc) == 1


# ------------------------------------------------------------------ measure

def test_measure_without_result_is_notm_and_exit_1(model):
    Q, flags = jump(model)
    doc = ME.measure(model, reference(model, Q, flags), feet())
    assert {g["id"]: g["status"] for g in doc["gates"]}["F04"] == "NOTM"
    assert ME.overall(doc) in ("FAIL", "NOTM") and ME.exit_code(doc) == 1


def test_measure_unmeasurable_is_notm(model):
    Q, flags = jump(model)
    bad_feet = (feet()[0],)                       # one FootSpec for two flag columns
    doc = ME.measure(model, reference(model, Q, flags), bad_feet)
    st = {g["id"]: g["status"] for g in doc["gates"]}
    assert st["F01"] == st["F02"] == st["F03"] == "NOTM"


def test_overall_rules():
    g = lambda s: {"gates": [{"id": "F01", "status": x} for x in s]}
    assert ME.overall(g(["PASS", "WARN"])) == "WARN" and ME.exit_code(g(["PASS", "WARN"])) == 0
    assert ME.exit_code(g(["SKIP"])) == 1 and ME.overall(g([])) == "NOTM"
    assert ME.exit_code(g(["PASS", "NOTM"])) == 1 and ME.overall(g(["NOTM", "FAIL"])) == "FAIL"


def test_accounting_rejects_pass_without_value():
    doc = {"gates": [ME.gate(i, i, "PASS", 1.0) for i in ME.GATE_IDS]}
    ME._account(doc)
    doc["gates"][0]["value"] = float("nan")
    with pytest.raises(AssertionError):
        ME._account(doc)
    with pytest.raises(AssertionError):
        ME._account({"gates": doc["gates"][1:]})


def test_output_reference_zero_clamped(model):
    Q, flags = jump(model)
    lay_knee = 7 + [model.joint(j).name for j in range(1, model.njnt)].index("knee_r")
    Q2 = Q.copy()
    Q2[50:60, lay_knee] = 0.0                     # held at the lower limit (range 0 .. 2.5)
    out = ME.output_reference(model, reference(model, Q, flags), Q2)
    da = model.jnt_dofadr[model.joint("knee_r").id]
    assert out.clamped[51:59, da].all() and (out.qvel[out.clamped] == 0).all()
    assert out.meta["clamp_velocity_rule"] == "zero_clamped"
    with pytest.raises(ME.MeasureError):
        ME.output_reference(model, reference(model, Q, flags), Q2[:-1])


def test_clip_after_solve_is_rechecked(model):
    """A hinge left beyond its range is cut to it after the solve; that kink is re-checked, never reported as ok."""
    Q, flags = jump(model)
    sh = model.joint("shoulder").id
    old = model.jnt_range[sh].copy()
    model.jnt_range[sh] = (-0.01, 0.01)          # the solve moves the shoulder about +-0.02 rad in flight
    try:
        groups = tuple(g for g in _cfg().groups if g != "limit")    # nothing in the solve keeps it in range
        r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg(groups=groups))[0]
    finally:
        model.jnt_range[sh] = old
    assert r.clip_rad > 0.005
    assert "post_clip_com_mps2" in r.residuals and "post_clip_L_nms" in r.residuals
    # the re-check itself decides (not_converged), before the plausibility check could (implausible)
    cfg = _cfg()
    L_conv = cfg.L_conv_bwm * 9.81 * float(model.body_subtreemass[0]) / 600.0
    assert r.residuals["com_accel_err_mps2"] <= cfg.com_tol_mps2 and r.residuals["L_step_err_nms"] <= L_conv
    assert r.residuals["post_clip_com_mps2"] > cfg.com_tol_mps2 or r.residuals["post_clip_L_nms"] > L_conv
    assert r.status == "not_converged" and not r.converged, r.residuals


# ------------------------------------------------------------------ whole-output continuity (audit B1 / M1)

def _com_force_bw(m, q):
    from physanim.kinks import com_trajectory
    c = com_trajectory(m, q)
    a = (c[2:] - 2 * c[1:-1] + c[:-2]) * 600.0 ** 2
    a[:, 2] += 9.81
    return np.r_[[[np.nan] * 3], a / 9.81, [[np.nan] * 3]]


def test_window_boundary_has_no_step(solved):
    """The free motion is tied to the fixed edge samples: no position step at the window boundary, no stance
    force peak above twice the input's, no pulling support (measured independently of physanim.flight.plaus)."""
    m, Q, flags, res = solved
    r = res[0]
    lo, hi = r.windows[0]
    step = np.abs(np.diff(r.q - Q, axis=0))
    inner = step[lo + 8:hi - 8, 7:].max()
    for k in (lo + 2, lo + 3, hi - 4, hi - 3):          # around the first / last free sample (edge = 3)
        assert step[k, 7:].max() <= inner, (k, step[k, 7:].max(), inner)
    F, F0 = _com_force_bw(m, r.q), _com_force_bw(m, Q)
    st = flags.any(axis=1)
    st[[0, -1]] = False
    assert np.linalg.norm(F[st], axis=1).max() <= 2.0 * np.nanmax(np.linalg.norm(F0, axis=1))
    assert F[st, 2].min() >= -0.05


def test_stance_rows_reach_the_edge_anchor_and_edge_rows_tie_the_force(model):
    """Fast-lane follow-up of B1: the anchors next to the fixed edge samples (stencil free, fixed, fixed) carry
    their Fz / CoP row, and the "edge" rows cost a force step into the fixed samples but nothing for the input."""
    from physanim.flight import rows as RW
    from physanim.flight import solver as S
    from physanim.flight.phases import flights, windows
    Q, flags = jump(model)
    Q[:, 2] += 0.01 * np.sin(2 * np.pi * np.arange(N) / 300.0)   # the input accelerates at the window edges too
    cfg = _cfg()
    st = S._setup(model, cfg)
    fls = [flights(flags, cfg.min_air_samples)]
    wins = [windows(fls[0], N, int(round(cfg.pad_s * 600)), cfg.edge)]
    pb = S._problem(st, [Candidate(q=Q, flags=flags, q_feet=Q)], cfg, fls, wins, [0])
    nW = pb.nW
    mu = np.zeros((1, nW, 3))
    ev = RW.evaluate(st, cfg, pb, [0], Q[None].copy(), mu, mu, cfg.groups)
    fz = next(q for q in ev.ineqs if q.name == "fz")
    assert not pb.free[0, 2] and pb.free[0, 3] and pb.free[0, nW - 4] and not pb.free[0, nW - 3]
    for ks in (2, nW - 3):                       # first / last anchor: its centre is a fixed sample
        assert np.isfinite(fz.x[0, ks - fz.k0, 0]), ks
    assert abs(ev.parts["edge"][0]) < 1e-12      # the input meets itself
    Qs = Q.copy()
    last = pb.lo + nW - 4                        # last free sample
    Qs[last - 5:last + 1, 2] += 1e-4 * np.arange(1, 7)      # a deviation still rising into the fixed samples
    ev2 = RW.evaluate(st, cfg, pb, [0], Qs[None], mu, mu, cfg.groups)
    assert ev2.parts["edge"][0] > 1.0, ev2.parts["edge"]
    Qm = Q.copy()                                # the same kind of deviation away from the edges costs nothing there
    k = np.arange(pb.lo + 20, pb.lo + 41)
    Qm[k, 2] += 1e-3 * np.sin(np.pi * (k - k[0]) / 20.0) ** 2
    ev3 = RW.evaluate(st, cfg, pb, [0], Qm[None], mu, mu, cfg.groups)
    assert abs(ev3.parts["edge"][0]) < 1e-12, ev3.parts["edge"]


def test_flag_edges_carry_the_force_step(model):
    """Take-off and landing: the CoM force steps between the last stance and the first airborne sample (contact
    off / on), not one sample early. With the root-translation jerk cut three stencils wide, the last stance
    sample already flew (about 0.05 BW, a support doing nothing) and the push moved into one sample before it
    (audit M1). The input (sin4 hump) has no velocity or acceleration step at the flag edges."""
    Q, flags = jump(model, shape="sin4")
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg())[0]
    assert r.status == "ok", (r.status, r.plausibility)
    F = np.linalg.norm(_com_force_bw(model, r.q), axis=1)
    for s_, a_, b_ in ((A - 1, A - 2, A), (B + 1, B + 2, B)):      # stance edge sample, its stance and air neighbours
        assert abs(F[s_] - F[a_]) <= 0.25 * abs(F[s_] - F[b_]), (s_, F[a_], F[s_], F[b_])
        assert F[s_] >= 0.5                                         # the edge sample still pushes


def test_implausible_input_is_never_ok(model):
    """An input whose take-off is a velocity step (a one-sample impulse of about 77 BW) cannot be made plausible:
    the solver reports it (status implausible with a reason), F04 fails and the document never exits 0."""
    Q, flags = jump(model, shape="sin")
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg())[0]
    assert r.status == "implausible" and not r.converged
    assert r.plausibility is not None and not r.plausibility["ok"] and r.plausibility["reasons"]
    doc = ME.measure(model, ME.output_reference(model, reference(model, Q, flags), r.q), feet(), result=r, input_q=Q)
    st = {g["id"]: g["status"] for g in doc["gates"]}
    assert st["F04"] == "FAIL" and st["F06"] == "FAIL" and ME.exit_code(doc) == 1


def test_plausible_result_has_f06_pass(solved):
    m, Q, flags, res = solved
    r = res[0]
    assert r.plausibility["ok"], r.plausibility
    doc = ME.measure(m, ME.output_reference(m, reference(m, Q, flags), r.q), feet(), result=r, input_q=Q)
    g = {g["id"]: g for g in doc["gates"]}
    assert g["F06"]["status"] == "PASS" and g["F04"]["status"] == "PASS"
    doc2 = ME.measure(m, ME.output_reference(m, reference(m, Q, flags), r.q), feet(), result=r)
    assert {g["id"]: g["status"] for g in doc2["gates"]}["F06"] == "NOTM"   # no input motion: not measured


# ------------------------------------------------------------------ convergence criteria (audit M4)

def test_L_criterion_is_enforced(model):
    """``ok`` needs the L step within L_conv: an unreachable L_conv leaves the motion not converged."""
    Q, flags = jump(model)
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg(L_conv_bwm=1e-9))[0]
    assert r.status == "not_converged", (r.status, r.residuals["L_step_err_nms"])


def test_com_criterion_is_enforced(model):
    """``ok`` needs the ballistic CoM: without the J2 rows the CoM stays off and the status says so."""
    Q, flags = jump(model)
    groups = tuple(g for g in _cfg().groups if g not in ("com", "cxy"))
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg(groups=groups))[0]
    assert r.residuals["com_accel_err_mps2"] > 0.02
    assert r.status == "not_converged", r.status


def test_band_failure_is_diverged(model, monkeypatch):
    from physanim.flight import band
    Q, flags = jump(model)

    def boom(*a, **k):
        raise band.BandError("forced")
    monkeypatch.setattr(band, "solve", boom)
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg())[0]
    assert r.status == "diverged" and not r.converged and r.q is None


def test_band_failure_in_the_whole_body_step_is_diverged(model, monkeypatch):
    """The planner factorises fine; only the whole-body LM step fails (its own except branch)."""
    from physanim.flight import band
    Q, flags = jump(model)
    real, calls = band.solve, []

    def boom(A, rhs):
        calls.append(1)
        if len(calls) == 1:                      # the planner's solve of the first round
            return real(A, rhs)
        raise band.BandError("forced")
    monkeypatch.setattr(band, "solve", boom)
    r = solve_batch(model, [Candidate(q=Q, flags=flags, q_feet=Q)], _cfg())[0]
    assert r.status == "diverged" and not r.converged and r.q is None


# ------------------------------------------------------------------ gate verdicts (audit M4)

def _resting_reference(model):
    """Every sample flagged, the root falling freely: no airborne sample and no supported stance sample."""
    Q, _ = jump(model, hump=0.0)
    t = np.arange(N) / 600.0
    Q[:, 2] += -0.5 * 9.81 * (t - t.mean()) ** 2
    return reference(model, Q, np.ones((N, 2), bool))


def test_no_airborne_sample_is_skip_and_no_supported_stance_is_notm(model):
    doc = ME.measure(model, _resting_reference(model), feet(), span=(2, N - 3))   # end samples have qacc 0
    g = {x["id"]: x for x in doc["gates"]}
    assert g["F01"]["status"] == "SKIP" and g["F01"]["value"] is None
    assert g["F02"]["status"] == "NOTM"
    assert ME.exit_code(doc) == 1


def test_joint_range_fails_beyond_range(model):
    Q, flags = jump(model)
    kn = 7 + [model.joint(j).name for j in range(1, model.njnt)].index("knee_r")
    Q[200:205, kn] = -0.01                        # below the lower limit 0
    doc = ME.measure(model, reference(model, Q, flags), feet())
    g = {x["id"]: x for x in doc["gates"]}["F05"]
    assert g["status"] == "FAIL" and g["value"] == 5


def test_c33_unknown_row_is_notm(model, monkeypatch):
    from physanim import flight_metrics as FM
    Q, flags = jump(model)
    monkeypatch.setattr(FM, "check_limits", lambda fm, limits=None: [{"name": "x", "value": None, "limit": 1.0, "ok": None}])
    assert ME._c33(model, reference(model, Q, flags))["status"] == "NOTM"


def test_c35_non_finite_pass_is_notm(model, monkeypatch):
    from types import SimpleNamespace
    from physanim import kinks as K
    Q, flags = jump(model)
    monkeypatch.setattr(K, "com_accel_kink_from_reference",
                        lambda ref, m: SimpleNamespace(status="PASS", value=float("nan"), threshold=6.0, failed=[], terms={}))
    assert ME._c35(model, reference(model, Q, flags))["status"] == "NOTM"
