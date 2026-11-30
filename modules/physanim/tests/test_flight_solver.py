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
    assert r.status != "ok" and not r.converged, r.residuals
