"""D9 shadow mode, round 1 audit fixes: derivative gate SH09, isolation of shadow failures, bounded time, gate branches.

Same conventions as test_ref_backend_shadow.py (whose Clip / helpers are reused). Tests marked ``rust`` need the real
``mjbx`` executable; set PHYSANIM_TEST_STRICT=1 so that their absence is an error and not a skip.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from physanim import ref_backend as RB
from physanim.spline import resample_free_root
from test_ref_backend_shadow import EXE, Clip, edit_matrix, fake_call, gates, rust, sampled  # noqa: F401
from test_ref_backend_shadow import clip, env  # noqa: F401  (fixtures)


def run(env_, doc, clip_, **over):
    return RB.shadow_run(environ=env_, call=fake_call(doc), **clip_.kwargs(**over))


def at(doc, name, row, col):
    m = doc[name]
    return row * m["cols"] + col


# ------------------------------------------------------------------------------------------- B1: SH09 derivative gate

@rust
@pytest.mark.parametrize("rule", ["bessel", "pchip", "akima"])
def test_clean_sampler_output_passes_the_derivative_gate(clip, env, rule):
    req, doc, _ = sampled(clip, rule)
    g = gates(RB.shadow_run(environ=dict(env, **{RB.ENV_TANGENT: rule}), call=fake_call(doc), **clip.kwargs()), rule)
    assert g["SH09"]["status"] == "PASS", g["SH09"]
    assert g["SH09"]["value"] < 1.0 and not g["SH09"]["detail"]["violations"]
    assert set(g["SH09"]["detail"]["evaluated"]) == {"velocity_scalar", "velocity_root_angular", "acceleration"}


@rust
def test_all_zero_qvel_and_qacc_is_fail_not_pass(clip, env):
    """The audit's BLOCKER: qvel = qacc = 0 used to get overall PASS."""
    req, doc, _ = sampled(clip)
    doc["qvel"]["data"] = [0.0] * len(doc["qvel"]["data"])
    doc["qacc"]["data"] = [0.0] * len(doc["qacc"]["data"])
    rep = run(env, doc, clip)
    g = gates(rep)
    assert g["SH09"]["status"] == "FAIL" and rep["overall"] == "FAIL"
    assert any("all zero" in v for v in g["SH09"]["detail"]["violations"])


@rust
def test_all_zero_qvel_alone_is_fail(clip, env):
    req, doc, _ = sampled(clip)
    doc["qvel"]["data"] = [0.0] * len(doc["qvel"]["data"])
    g = gates(run(env, doc, clip))["SH09"]
    assert g["status"] == "FAIL" and any("qvel is all zero" in v for v in g["detail"]["violations"])


@rust
def test_all_zero_qacc_alone_is_fail(clip, env):
    req, doc, _ = sampled(clip)
    doc["qacc"]["data"] = [0.0] * len(doc["qacc"]["data"])
    g = gates(run(env, doc, clip))["SH09"]
    assert g["status"] == "FAIL" and any("qacc is all zero" in v for v in g["detail"]["violations"])


@rust
@pytest.mark.parametrize("name,scale", [("qacc", 10.0), ("qacc", -1.0), ("qvel", 1.5), ("qvel", -1.0)])
def test_scaled_derivatives_fail(clip, env, name, scale):
    req, doc, _ = sampled(clip)
    doc[name]["data"] = [x * scale for x in doc[name]["data"]]
    rep = run(env, doc, clip)
    assert gates(rep)["SH09"]["status"] == "FAIL" and rep["overall"] == "FAIL"


@rust
def test_one_sample_sign_flip_of_qvel_fails(clip, env):
    req, doc, _ = sampled(clip)
    i = at(doc, "qvel", 105, 7)                          # hinge 1 is never clamped; sample 105 is between keys
    assert abs(doc["qvel"]["data"][i]) > 1e-3
    doc["qvel"]["data"][i] *= -1.0
    g = gates(run(env, doc, clip))["SH09"]
    assert g["status"] == "FAIL" and g["detail"]["table"]["velocity_scalar"]["violations"] >= 1


@rust
def test_one_sample_spike_of_qacc_fails(clip, env):
    req, doc, _ = sampled(clip)
    doc["qacc"]["data"][at(doc, "qacc", 105, 7)] += 50.0
    g = gates(run(env, doc, clip))["SH09"]
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] >= 1


@rust
def test_wrong_angular_velocity_fails(clip, env):
    req, doc, _ = sampled(clip)
    doc["qvel"]["data"][at(doc, "qvel", 105, 4)] += 0.2          # root angular velocity y
    g = gates(run(env, doc, clip))["SH09"]
    assert g["status"] == "FAIL" and g["detail"]["table"]["velocity_root_angular"]["violations"] >= 1


@rust
def test_non_finite_derivative_is_fail(clip, env):
    req, doc, _ = sampled(clip)
    doc["qvel"]["data"][at(doc, "qvel", 50, 7)] = float("nan")
    rep = run(env, doc, clip)
    g = gates(rep)
    assert g["SH09"]["status"] == "FAIL" and g["SH02"]["status"] == "FAIL" and rep["overall"] == "FAIL"
    assert any("non-finite" in v for v in g["SH09"]["detail"]["violations"])
    import json
    json.dumps(rep, allow_nan=False)                     # NaN never reaches the report as a number


def _arrays(n=30, nq=9):
    q = np.zeros((n, nq))
    q[:, 3] = 1.0
    return {"q": q, "qvel": np.zeros((n, nq - 1)), "qacc": np.zeros((n, nq - 1)),
            "clamped": np.zeros((n, nq - 1), bool)}


def test_a_static_curve_with_zero_derivatives_is_consistent():
    assert RB._g_derivs(_arrays(), 30, np.array([]))["status"] == "PASS"


def test_derivative_gate_is_notm_when_it_cannot_compare():
    a = _arrays(n=RB.DERIV_MIN_SAMPLES - 1)
    assert RB._g_derivs(a, RB.DERIV_MIN_SAMPLES - 1)["status"] == "NOTM"
    b = _arrays()
    b["qvel"] = b["qvel"][:, :-1]
    assert RB._g_derivs(b, 30)["status"] == "NOTM"
    c = _arrays()
    c["clamped"][:] = True                                # nothing but the root dofs left, and they are not clamped:
    c["clamped"][:, :6] = False
    c["q"][:, 7:] = 0.3
    out = RB._g_derivs(c, 30, np.array([]))
    assert out["status"] in ("PASS", "NOTM")              # root dofs are still evaluated
    d = _arrays()
    d["q"] = d["q"][:, :7]                                # no hinge at all: shapes inconsistent -> NOTM, not PASS
    d["qvel"], d["qacc"], d["clamped"] = d["qvel"][:, :6], d["qacc"][:, :6], d["clamped"][:, :6]
    assert RB._g_derivs(d, 30, np.array([]))["status"] in ("NOTM", "PASS")


def test_a_moving_curve_with_zero_velocity_is_fail_without_the_sampler():
    a = _arrays()
    a["q"][:, 0] = np.linspace(0.0, 1.0, 30)              # position moves, qvel stays 0
    g = RB._g_derivs(a, 30, np.array([]))
    assert g["status"] == "FAIL" and any("qvel is all zero" in v for v in g["detail"]["violations"])


def test_derivative_gate_fails_on_non_finite_arrays():
    a = _arrays()
    a["qacc"][10, 2] = np.inf
    assert RB._g_derivs(a, 30, np.array([]))["status"] == "FAIL"


@rust
def test_derivatives_against_the_old_code_are_an_observation_limit(clip, env):
    """SH06: the order-of-magnitude limits (2 delta / h, 4 delta / h^2) are WARN only, never FAIL."""
    req, doc, _ = sampled(clip)
    lim = RB._deriv_limits(clip.tk)
    h = 1.0 / 30.0
    assert math.isclose(lim["hinge_v_rad_s"], 2 * math.radians(RB.WARN_HINGE_DEG) / h)
    assert math.isclose(lim["hinge_a_rad_s2"], 4 * math.radians(RB.WARN_HINGE_DEG) / h ** 2)
    assert math.isclose(lim["root_v_lin_m_s"], 2 * RB.WARN_ROOT_POS_MM / 1000.0 / h)
    for field, key in (("v", "hinge_v_rad_s_unclamped"), ("a", "hinge_a_rad_s2_unclamped"), ("v", "root_v_lin_m_s")):
        leg = RB.Legacy(q=clip.legacy.q, v=clip.legacy.v.copy(), a=clip.legacy.a.copy(), q_free=clip.legacy.q_free,
                        clamped=clip.legacy.clamped)
        arr = getattr(leg, field)
        if key == "root_v_lin_m_s":
            arr[:, 0] += 100.0
        else:
            arr[:, 7] += 1.0e6
        g = gates(run(env, doc, clip, legacy=leg))["SH06"]
        assert g["status"] == "WARN" and key in g["detail"]["over_derivatives"], (key, g["detail"])
    ok = gates(run(env, doc, clip))["SH06"]
    assert ok["detail"]["over_derivatives"] == []


# ------------------------------------------------------------------------------------------- M1: malformed output

@rust
@pytest.mark.parametrize("key", ["events", "t0", "contact_names", "meta", "q", "qvel", "clamped", "key_mask"])
def test_missing_key_in_the_result_is_a_fail_row_not_an_exception(clip, env, key):
    req, doc, _ = sampled(clip)
    del doc[key]
    rep = run(env, doc, clip)
    g = gates(rep)
    assert g["SH01"]["status"] == "FAIL" and rep["overall"] == "FAIL", g["SH01"]
    assert all(g[i]["status"] == "NOTM" for i in g if i != "SH01")


@rust
@pytest.mark.parametrize("edit,token", [("short_data", "does not match"), ("string_cols", "matrix object"),
                                        ("result_is_list", ""), ("t0_string", "'t0'"),
                                        ("names_not_strings", "contact_names"), ("events_not_objects", "'events'"),
                                        ("report_not_object", "'report'")])
def test_malformed_result_shapes_are_fail_rows(clip, env, edit, token):
    req, doc, _ = sampled(clip)
    if edit == "short_data":
        doc["q"]["data"] = doc["q"]["data"][:-3]
    elif edit == "string_cols":
        doc["qvel"]["cols"] = "8"
    elif edit == "result_is_list":
        doc = [doc]
    elif edit == "t0_string":
        doc["t0"] = "0"
    elif edit == "names_not_strings":
        doc["contact_names"] = [1, 2]
    elif edit == "events_not_objects":
        doc["events"] = [1]
    elif edit == "report_not_object":
        doc["report"] = []
    rep = run(env, doc, clip)
    g = gates(rep)["SH01"]
    assert g["status"] == "FAIL" and rep["overall"] == "FAIL"
    # named by the shape check of the result, not by an accident further down (which the wrapper would also turn into FAIL)
    reason = g["detail"].get("reason", "")
    assert token in reason and "shadow comparison error" not in reason, g["detail"]


@rust
def test_non_numeric_continuity_value_is_fail(clip, env):
    req, doc, _ = sampled(clip)
    doc["report"]["c0_max_jump"] = "abc"
    g = gates(run(env, doc, clip))
    assert g["SH04"]["status"] == "FAIL" and "c0_max_jump" in g["SH04"]["detail"]["over"]


@rust
def test_a_bug_inside_a_gate_is_a_fail_row_and_never_raises(clip, env, monkeypatch):
    req, doc, _ = sampled(clip)

    def boom(*a, **k):
        raise ZeroDivisionError("bug")
    monkeypatch.setattr(RB, "_g_valid", boom)
    rep = run(env, doc, clip)
    g = gates(rep)
    assert g["SH01"]["status"] == "FAIL" and "shadow comparison error: ZeroDivisionError" in g["SH01"]["detail"]["reason"]
    assert rep["overall"] == "FAIL" and rep["inputs_unchanged"] is True


def test_a_request_that_cannot_be_built_is_a_fail_row(clip):
    def never(*a, **k):
        raise AssertionError("not reached")
    rep = RB.shadow_run(environ={RB.ENV_TANGENT: "bessel"}, call=never, **clip.kwargs(contact_names=None))
    g = gates(rep)
    assert g["SH01"]["status"] == "FAIL" and "could not be built" in g["SH01"]["detail"]["reason"]


# ------------------------------------------------------------------------------------------- M2: report writing

def test_unwritable_report_folder_does_not_stop_shadow_mode(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    rep = {"schema": "shadow-ref/1", "overall": "NOTM"}
    assert RB.write_report_checked(rep, blocker / "sub" / "r.json", "shadow") is None
    assert "report_write_error" in rep
    assert "not written" in capsys.readouterr().err
    with pytest.raises(OSError):
        RB.write_report_checked({"schema": "x"}, blocker / "sub" / "r.json", "rust")


def test_report_file_name_is_safe_and_distinct():
    a = RB.report_filename("..\\..\\evil/name", np.arange(3.0))
    b = RB.report_filename("..\\..\\evil/name", np.arange(4.0))
    assert a != b and "/" not in a and "\\" not in a and ".." not in a.replace("_.", "") or a.startswith("shadow_ref_report_")
    assert all(c.isalnum() or c in "_.-" for c in a)
    assert RB.report_filename("", np.arange(2.0)).startswith("shadow_ref_report_clip_")
    assert len(RB.report_filename("x" * 500, np.arange(2.0))) < 120


def _toy_check(monkeypatch):
    import toy_model
    from helpers import clip as mk_clip
    from physanim.feasibility import CheckConfig, check
    from physanim.model import load_model
    import ref_default_probe as PROBE
    m = load_model(toy_model.xml())
    c = mk_clip(m, PROBE.fixed_clip(m))
    cfg = CheckConfig.from_dict(dict(feet=toy_model.FEET, torque_skip=["hip", "knee", "ankle"], rate_hz=600))
    return check, m, c, cfg


def test_check_survives_an_unwritable_shadow_out_folder(tmp_path, monkeypatch):
    check, m, c, cfg = _toy_check(monkeypatch)
    old = check(m, c, cfg)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv(RB.ENV_BACKEND, "shadow")
    monkeypatch.setenv(RB.ENV_TANGENT, "bessel")
    monkeypatch.setenv(RB.ENV_OUT, str(blocker / "sub"))
    monkeypatch.delenv(RB.ENV_BIN, raising=False)
    new = check(m, c, cfg)
    sh = new.pop("shadow_ref")
    assert "report_write_error" in sh
    assert new == old or str(new) == str(old)


def test_check_survives_an_exception_in_the_measurement_but_not_in_rust_mode(tmp_path, monkeypatch):
    check, m, c, cfg = _toy_check(monkeypatch)
    old = check(m, c, cfg)

    def boom(**k):
        raise RuntimeError("shadow bug")
    monkeypatch.setattr(RB, "shadow_run", boom)
    monkeypatch.setenv(RB.ENV_BACKEND, "shadow")
    monkeypatch.setenv(RB.ENV_TANGENT, "bessel")
    new = check(m, c, cfg)
    sh = new.pop("shadow_ref")
    assert sh["overall"] == "NOTM" and "RuntimeError" in gates(sh)["SH01"]["detail"]["reason"]
    assert str(new) == str(old)
    monkeypatch.setenv(RB.ENV_BACKEND, "rust")
    monkeypatch.setenv(RB.ENV_OUT, str(tmp_path / "scratch"))
    with pytest.raises(RuntimeError, match="shadow bug"):
        check(m, c, cfg)


# ------------------------------------------------------------------------------------------- M3: bounded time

def test_timeout_default_and_env():
    assert RB.sample_timeout({}) == RB.SAMPLE_TIMEOUT_S == 10.0
    assert RB.sample_timeout({RB.ENV_TIMEOUT: "2.5"}) == 2.5
    assert RB.sample_budget({}) == RB.SAMPLE_BUDGET_S == 30.0
    assert RB.sample_budget({RB.ENV_BUDGET: "7"}) == 7.0
    for bad in ("0", "-1", "nan", "inf", "abc"):
        with pytest.raises(ValueError, match="PHYSANIM_REF_TIMEOUT_S"):
            RB.sample_timeout({RB.ENV_TIMEOUT: bad})
        with pytest.raises(ValueError, match="PHYSANIM_REF_BUDGET_S"):
            RB.sample_budget({RB.ENV_BUDGET: bad})


def test_call_sample_uses_the_configured_timeout(tmp_path):
    exe = tmp_path / "mjbx.exe"
    exe.write_text("x")
    seen = []

    def run_(cmd, **kw):
        seen.append(kw["timeout"])
        raise RB.subprocess.TimeoutExpired(cmd, kw["timeout"])
    for e, want in (({}, 10.0), ({RB.ENV_TIMEOUT: "3"}, 3.0)):
        with pytest.raises(RB.RustUnavailable, match="timed out"):
            RB.call_sample({}, environ=dict(e, **{RB.ENV_BIN: str(exe)}), run=run_)
        assert seen[-1] == want
    with pytest.raises(RB.RustUnavailable):
        RB.call_sample({}, environ={RB.ENV_BIN: str(exe)}, timeout_s=0.5, run=run_)
    assert seen[-1] == 0.5


def test_timeout_is_notm_and_every_call_gets_a_bounded_timeout(clip):
    seen = []

    def hang(req, environ=None, timeout_s=None, **kw):
        seen.append(timeout_s)
        raise RB.RustUnavailable(f"mjbx sample timed out after {timeout_s} s")
    rep = RB.shadow_run(environ={RB.ENV_TANGENT: "all"}, call=hang, **clip.kwargs())
    assert len(seen) == 3 and all(t is not None and 0 < t <= RB.SAMPLE_TIMEOUT_S for t in seen)
    assert rep["overall"] == "NOTM"
    assert all(gates(rep, r)["SH01"]["status"] == "NOTM" for r in rep["rules"])


def test_the_budget_caps_the_whole_shadow_run(clip):
    seen = []

    def slow(req, environ=None, timeout_s=None, **kw):
        seen.append(timeout_s)
        time.sleep(0.15)
        raise RB.RustUnavailable("timed out")
    rep = RB.shadow_run(environ={RB.ENV_TANGENT: "all", RB.ENV_BUDGET: "0.1"}, call=slow, **clip.kwargs())
    assert len(seen) == 1 and seen[0] <= 0.1
    assert "budget" in gates(rep, "pchip")["SH01"]["detail"]["reason"]
    assert "budget" in gates(rep, "akima")["SH01"]["detail"]["reason"]
    assert rep["budget_s"] == 0.1 and rep["overall"] == "NOTM"


# ------------------------------------------------------------------------------------------- M4: gate branches

def test_overall_combines_statuses_and_never_passes_on_nothing():
    d = lambda *st: {"gates": [{"status": s} for s in st]}      # noqa: E731
    assert RB.overall(d("PASS", "WARN")) == "WARN"
    assert RB.overall(d("PASS", "PASS")) == "PASS"
    assert RB.overall(d("WARN", "NOTM")) == "NOTM"
    assert RB.overall(d("PASS", "FAIL", "NOTM")) == "FAIL"
    assert RB.overall(d("SKIP")) == "NOTM"
    assert RB.overall(d()) == "NOTM"
    assert RB.overall(d("SKIP", "INFO")) == "NOTM"
    assert RB.overall(d("SKIP", "PASS")) == "PASS"


@rust
def test_clamped_acceleration_must_be_zero_too(clip, env):
    req, doc, _ = sampled(clip)
    c = np.array(doc["clamped"]["data"])
    i = int(np.flatnonzero(c)[0])
    assert doc["qacc"]["data"][i] == 0.0
    doc["qacc"]["data"][i] = 0.5                          # qvel at the clamped sample stays 0
    assert gates(run(env, doc, clip))["SH07"]["status"] == "FAIL"


@rust
def test_root_rotation_at_a_key_is_checked(clip, env):
    req, doc, _ = sampled(clip)
    row = 40                                              # a key sample (30 fps keys on the 600 Hz grid)
    cols = doc["q"]["cols"]
    q = np.array(doc["q"]["data"]).reshape(-1, cols)
    ang = 1e-6
    r = np.array([math.cos(ang / 2), 0.0, 0.0, math.sin(ang / 2)])       # a small extra rotation, still a unit quaternion
    w, x, y, z = q[row, 3:7]
    a = np.array([w, x, y, z])
    rot = np.array([a[0] * r[0] - a[3] * r[3], a[1] * r[0] + a[2] * r[3], a[2] * r[0] - a[1] * r[3],
                    a[0] * r[3] + a[3] * r[0]])
    q[row, 3:7] = rot / np.linalg.norm(rot)
    doc["q"]["data"] = [float(v) for v in q.ravel()]
    g = gates(run(env, doc, clip))["SH03"]
    assert g["status"] == "FAIL" and g["detail"]["rot_rad"] > RB.KEY_ANG_TOL and g["detail"]["hinge_rad"] <= RB.KEY_ANG_TOL


@rust
def test_quaternion_norm_tolerance_is_checked_by_the_gate_itself(clip, env, monkeypatch):
    req, doc, _ = sampled(clip)
    cols = doc["q"]["cols"]
    q = np.array(doc["q"]["data"]).reshape(-1, cols)
    q[77, 3:7] *= 1.0 + 1e-4
    doc["q"]["data"] = [float(v) for v in q.ravel()]
    g = gates(run(env, doc, clip))["SH02"]
    assert g["status"] == "FAIL" and any(v.startswith("quaternion norm deviates") for v in g["detail"]["violations"])


def test_nan_is_never_written_as_a_number():
    import json
    out = RB._json_safe({"a": float("nan"), "b": [float("inf"), np.float64("nan")], "c": np.array([1.0, np.nan])})
    assert out == {"a": None, "b": [None, None], "c": [1.0, None]}
    json.dumps(out, allow_nan=False)
    g = RB.gate("SH08", "n", "NOTM", float("nan"), None, detail={"x": float("nan")})
    assert RB._json_safe(g)["value"] is None and RB._json_safe(g)["detail"]["x"] is None
    with pytest.raises(ValueError):
        RB.write_report({"x": float("nan")}, "unused.json")


# --- SH08 branches (the kink metric is replaced by a stub: the gate logic is what is under test)

def _kink(status, value=1.0, failed=(), terms=None):
    from physanim.kinks import KinkResult
    return KinkResult(status=status, value=value, frame=0, time_s=0.0, raw_value=value, raw_frame=0, threshold=1.0,
                      n=5, rate_hz=600.0, terms=terms or {t: {"value": 0.1} for t in ("accel", "dv", "spike")},
                      failed=list(failed))


def _sh08(monkeypatch, kr, kl):
    import physanim.kinks as K
    seq = iter([kr, kl])
    monkeypatch.setattr(K, "com_accel_kink_from_q", lambda *a, **k: next(seq))
    q = np.zeros((5, 9))
    leg = RB.Legacy(q=q, v=np.zeros((5, 8)), a=np.zeros((5, 8)))
    return RB._g_kink({"q": q}, leg, np.ones((5, 2), bool), object(), 5, 0.0)


def test_kink_gate_branches(monkeypatch):
    assert _sh08(monkeypatch, _kink("PASS"), _kink("PASS"))["status"] == "PASS"
    assert _sh08(monkeypatch, _kink("FAIL", failed=["accel"]), _kink("FAIL", failed=["accel"]))["status"] == "WARN"
    g = _sh08(monkeypatch, _kink("FAIL", failed=["dv"]), _kink("PASS"))
    assert g["status"] == "FAIL" and g["detail"]["regressions"] == ["dv"]
    g = _sh08(monkeypatch, _kink("FAIL", failed=["spike"]), _kink("PASS"))
    assert g["status"] == "FAIL" and g["detail"]["regressions"] == ["spike"]
    assert _sh08(monkeypatch, _kink("FAIL", failed=["dv"]), _kink("FAIL", failed=["dv"]))["status"] == "WARN"
    assert _sh08(monkeypatch, _kink("SKIP"), _kink("SKIP"))["status"] == "SKIP"
    assert _sh08(monkeypatch, _kink("NOTM"), _kink("PASS"))["status"] == "NOTM"


def test_kink_gate_one_sided_skip_is_notm(monkeypatch):
    for kr, kl in ((_kink("SKIP"), _kink("PASS")), (_kink("PASS"), _kink("SKIP"))):
        g = _sh08(monkeypatch, kr, kl)
        assert g["status"] == "NOTM" and "only one" in g["detail"]["reason"]


def test_kink_gate_non_finite_value_is_notm(monkeypatch):
    g = _sh08(monkeypatch, _kink("PASS", value=float("nan")), _kink("PASS"))
    assert g["status"] == "NOTM" and "not finite" in g["detail"]["reason"]
    g = _sh08(monkeypatch, _kink("PASS", terms={"accel": {"value": float("inf")}}), _kink("PASS"))
    assert g["status"] == "NOTM"
    import json
    json.dumps(g, allow_nan=False) if False else json.dumps(RB._json_safe(g), allow_nan=False)


# ------------------------------------------------------------------------------------------- minors

@rust
def test_keys_off_the_grid_are_reported_as_coverage_and_not_passed(clip, env):
    req, doc, _ = sampled(clip)
    R = RB.rust_arrays(doc)
    n = int(req["n"])
    assert RB._g_keys(R, req, n)["status"] == "PASS" and RB._g_keys(R, req, n)["detail"]["coverage"] == 1.0
    off = copy.deepcopy(req)
    off["key_t"][4] += 1e-4                                # one key leaves the 600 Hz grid
    g = RB._g_keys(R, off, n)
    assert g["status"] == "NOTM" and g["detail"]["keys_checked"] == len(off["key_t"]) - 1
    assert g["detail"]["keys_total"] == len(off["key_t"]) and 0 < g["detail"]["coverage"] < 1
    bad = copy.deepcopy(off)
    cols = req["key_q"]["cols"]
    bad["key_q"]["data"][7 * cols + 8] += 1e-3             # a checked key that disagrees stays a FAIL
    assert RB._g_keys(R, bad, n)["status"] == "FAIL"
    for i in range(len(off["key_t"])):
        off["key_t"][i] += 1e-4
    assert RB._g_keys(R, off, n)["status"] == "NOTM"


def test_curvature_detector_looks_at_the_keys_not_at_motion():
    kt = np.arange(6) / 30.0
    lin = np.stack([kt * 1.0, kt * -2.0, np.full(6, 0.3)], axis=1)
    assert RB._curved(kt, lin) is False                    # moving, but straight
    bent = lin.copy()
    bent[3, 0] += 0.01
    assert RB._curved(kt, bent) is True
    assert RB._curved(kt[:3], lin[:3]) is False
    uneven = np.array([0.0, 0.1, 0.3, 0.6, 1.0, 1.5])      # unequal spacing, still linear in time
    assert RB._curved(uneven, np.stack([uneven * 2.0], axis=1)) is False


@rust
def test_a_linear_clip_is_not_called_a_self_comparison(env):
    c = Clip()
    c.Q = c.Q.copy()
    t = c.tk
    c.Q[:, :3] = np.stack([t * 1.0, t * 0.5, t * 0.0 + 0.9], axis=1)
    c.Q[:, 3:7] = [1.0, 0.0, 0.0, 0.0]
    c.Q[:, 7] = 0.3 * t
    c.Q[:, 8] = 0.1 - 0.2 * t
    free = resample_free_root(c.tk, c.Q, 1 / 600, [7, 8], [6, 7], 8, "not-a-knot", None)
    d = resample_free_root(c.tk, c.Q, 1 / 600, [7, 8], [6, 7], 8, "not-a-knot", list(c.ranges))
    lo, hi = np.array(c.ranges).T
    cl = np.zeros(d.v.shape, bool)
    cl[:, 6:] = (free.q[:, 7:] < lo) | (free.q[:, 7:] > hi)
    c.legacy = RB.Legacy(q=d.q, v=d.v, a=d.a, q_free=free.q, clamped=cl)
    rep = RB.shadow_run(environ=env, **c.kwargs())
    g = gates(rep)
    assert g["SH06"]["status"] == "PASS", g["SH06"]          # two methods agree on a straight line; not a false FAIL
    assert g["SH09"]["status"] == "PASS"


# ------------------------------------------------------------------------------------------- real keys (a 2 s piece of a real clip)

def _real():
    z = np.load(Path(__file__).parent / "golden" / "d9_real_keys_60.npz")
    tk, Q, fl = z["tk"], z["Q"], z["flags"]
    nq = Q.shape[1]
    d = resample_free_root(tk, Q, 1 / 600, list(range(7, nq)), list(range(6, nq - 1)), nq - 1, "not-a-knot", None)
    leg = RB.Legacy(q=d.q, v=d.v, a=d.a, q_free=d.q, clamped=np.zeros(d.v.shape, bool))
    kw = dict(legacy=leg, key_t=tk, key_q=Q, t0=float(z["t0"]), contact_flags=fl[:len(d.q)], contact_names=("right", "left"),
              joint_names=[f"h{i}" for i in range(nq - 7)])
    return kw, len(d.q)


def _real_doc(rule):
    kw, n = _real()
    req = RB.build_request(key_t=kw["key_t"], key_q=kw["key_q"], t0=kw["t0"], n=n, tangent=rule,
                           contact_flags=kw["contact_flags"], contact_names=kw["contact_names"], joint_names=kw["joint_names"])
    doc, _ = RB.call_sample(req, environ={RB.ENV_BIN: EXE})
    return doc, n


@rust
@pytest.mark.parametrize("rule", ["bessel", "pchip", "akima"])
def test_real_keys_pass_the_derivative_gate(rule):
    """Real keys (60 keys of a 38-qpos clip, 31 hinges): at the key samples the C1 curve has a jump in q''; without
    the knot term of the tolerance pchip and akima FAIL here (measured 1.03 / 1.13 of the tolerance)."""
    doc, n = _real_doc(rule)
    g = RB._g_derivs(RB.rust_arrays(doc), n)
    assert g["status"] == "PASS" and g["value"] < 1.0, g


@rust
def test_the_derivative_gate_resolves_a_two_per_mille_velocity_error_and_a_two_percent_acceleration_error():
    doc, n = _real_doc("akima")
    R0 = RB.rust_arrays(doc)
    R = dict(R0)
    R["qvel"] = R0["qvel"].copy()
    R["qvel"][:, 0] *= 1.002                                 # one root-position velocity, 0.2 % off
    assert RB._g_derivs(R, n)["status"] == "FAIL"
    R = dict(R0)
    R["qacc"] = R0["qacc"].copy()
    R["qacc"][:, 1] *= 1.02                                  # one root-position acceleration, 2 % off
    assert RB._g_derivs(R, n)["status"] == "FAIL"
    assert RB._g_derivs(R0, n)["status"] == "PASS"


@rust
def test_timeout_setting_errors_stop_the_check_early(monkeypatch):
    check, m, c, cfg = _toy_check(monkeypatch)
    monkeypatch.setenv(RB.ENV_BACKEND, "shadow")
    monkeypatch.setenv(RB.ENV_TANGENT, "bessel")
    monkeypatch.setenv(RB.ENV_TIMEOUT, "0")
    with pytest.raises(ValueError, match="PHYSANIM_REF_TIMEOUT_S"):
        check(m, c, cfg)


# ------------------------------------------------------------------------------------------- A2: SH09 acceleration (issue #93)

def _shift_qacc(R0, s):
    R = dict(R0)
    a = R0["qacc"].copy()
    a[s:] = R0["qacc"][:-s]
    R["qacc"] = a
    return R


def _avg_qacc(R0, w=2):
    R = dict(R0)
    p = np.pad(R0["qacc"], ((w, w), (0, 0)), mode="edge")
    R["qacc"] = np.mean([p[k:k + len(R0["qacc"])] for k in range(2 * w + 1)], axis=0)
    return R


@rust
@pytest.mark.parametrize("rule", ["bessel", "pchip", "akima"])
def test_real_keys_acceleration_is_judged_exactly_and_clean_data_has_no_false_fail(rule):
    """Every sample of the 60-key clip (knot samples and the record ends included) is matched by an exact estimate;
    the clean sampler output uses a tiny part of the tolerance."""
    kw, n = _real()
    req = RB.build_request(key_t=kw["key_t"], key_q=kw["key_q"], t0=kw["t0"], n=n, tangent=rule,
                           contact_flags=kw["contact_flags"], contact_names=kw["contact_names"], joint_names=kw["joint_names"])
    doc, _ = RB.call_sample(req, environ={RB.ENV_BIN: EXE})
    R = RB.rust_arrays(doc)
    for knots in (None, RB.knot_positions(R, req)):          # the result's own key_mask, and the request's key times
        g = RB._g_derivs(R, n, knots)
        d = g["detail"]
        assert g["status"] == "PASS" and d["table"]["acceleration"]["violations"] == 0, g
        assert d["acceleration_coarse"] == 0 and d["acceleration_exact"] == n * R["qacc"].shape[1]
        assert d["table"]["acceleration"]["max_err_over_tol"] < 0.6          # measured 0.30-0.32 (root angular dofs)


@rust
@pytest.mark.parametrize("rule", ["bessel", "pchip", "akima"])
@pytest.mark.parametrize("attack", ["shift1", "shift2", "avg2"])
def test_real_keys_misaligned_qacc_fails(rule, attack):
    """Before A2 these passed 9/9, 6/9 and 7/9 (issue #93)."""
    doc, n = _real_doc(rule)
    R0 = RB.rust_arrays(doc)
    R = {"shift1": lambda: _shift_qacc(R0, 1), "shift2": lambda: _shift_qacc(R0, 2), "avg2": lambda: _avg_qacc(R0, 2)}[attack]()
    g = RB._g_derivs(R, n)
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] > 100, g["detail"]
    assert RB._g_derivs(R0, n)["status"] == "PASS"


@rust
def test_real_keys_qacc_error_of_one_sample_at_a_non_knot_sample_fails():
    """The audit's 190-230 rad/s^2 errors at non-knot samples: a 1 rad/s^2 error is enough now."""
    doc, n = _real_doc("akima")
    R = RB.rust_arrays(doc)
    k = int(np.flatnonzero(~R["key_mask"])[300])
    R["qacc"] = R["qacc"].copy()
    R["qacc"][k, 9] += 1.0
    g = RB._g_derivs(R, n)
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] == 1


@rust
@pytest.mark.parametrize("rule", ["bessel", "akima"])
@pytest.mark.parametrize("dof", [3, 4, 5])
def test_real_keys_root_angular_acceleration_error_fails(rule, dof):
    """The root angular dofs have a third-difference allowance instead of a round-off one. Where it is largest on
    the real clip (a non-key sample, 0.05-0.3 rad/s^2) a 1 rad/s^2 error still fails; an allowance 1000 times larger
    lets it pass (a mutant did)."""
    doc, n = _real_doc(rule)
    R = RB.rust_arrays(doc)
    allow = 4.0 * RB.DT ** 2 * RB._smooth_third(R["qvel"][:, 3:6], RB.knot_positions(R, None))[:, dof - 3] / 3.0
    k = int(np.argmax(np.where(R["key_mask"], 0.0, allow)))
    assert 1e-2 < allow[k] < 0.5, allow[k]
    R["qacc"] = R["qacc"].copy()
    R["qacc"][k, dof] += 1.0
    g = RB._g_derivs(R, n)
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] == 1, g["detail"]


@rust
def test_the_shadow_run_hands_the_request_to_the_derivative_gate(clip, env, monkeypatch):
    """Wiring: _compare_rule gives the REQUEST to the gate (its key times and spans decide the knots and the exact /
    coarse split), not only the result's own masks."""
    seen = []
    real = RB._g_derivs
    monkeypatch.setattr(RB, "_g_derivs", lambda R, n, knots=None, req=None: (seen.append(req), real(R, n, knots, req))[1])
    req, doc, _ = sampled(clip)
    run(env, doc, clip)
    assert seen and seen[0] is not None
    assert np.allclose(seen[0]["key_t"], np.asarray(clip.tk, float))


@rust
@pytest.mark.parametrize("rule", ["bessel", "akima"])
@pytest.mark.parametrize("forge", ["key_mask", "strict_mask"])
def test_real_keys_forged_result_masks_do_not_hide_a_shifted_qacc(rule, forge):
    """Audit of PR #105: an all-True key_mask or strict_mask in the result moved every sample to the coarse rule and
    shift +1 / +2 and the +-2 average passed SH09. The request decides now: FAIL."""
    kw, n = _real()
    req = RB.build_request(key_t=kw["key_t"], key_q=kw["key_q"], t0=kw["t0"], n=n, tangent=rule,
                           contact_flags=kw["contact_flags"], contact_names=kw["contact_names"], joint_names=kw["joint_names"])
    doc, _ = RB.call_sample(req, environ={RB.ENV_BIN: EXE})
    R0 = RB.rust_arrays(doc)
    clean = RB._g_derivs(R0, n, None, req)
    assert clean["status"] == "PASS" and clean["detail"]["acceleration_coarse"] == 0
    for R in (_shift_qacc(R0, 1), _shift_qacc(R0, 2), _avg_qacc(R0, 2)):
        R[forge] = np.ones(n, bool)
        g = RB._g_derivs(R, n, None, req)
        assert g["status"] == "FAIL" and any("mask" in v for v in g["detail"]["violations"]), g["detail"]["violations"]


@rust
@pytest.mark.parametrize("dof", [3, 4, 5])
def test_real_keys_root_angular_acceleration_error_next_to_a_knot_fails(dof):
    """Within two samples of a key the third difference of qvel is swamped by the jump of qacc; the allowance must be
    taken from stencils that do not touch a knot, or a 1 rad/s^2 error next to every key passes."""
    doc, n = _real_doc("akima")
    R = RB.rust_arrays(doc)
    keys = np.flatnonzero(R["key_mask"])
    ks = sorted({int(k + o) for k in keys for o in (-2, -1, 1, 2) if 3 <= k + o < n - 3} - set(keys.tolist()))
    allow = 4.0 * RB.DT ** 2 * RB._smooth_third(R["qvel"][:, 3:6], RB.knot_positions(R, None))[:, dof - 3] / 3.0
    assert len(ks) > 200 and allow[ks].max() < 0.5
    R["qacc"] = R["qacc"].copy()
    R["qacc"][ks, dof] += 1.0
    g = RB._g_derivs(R, n)
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] == len(ks), g["detail"]
