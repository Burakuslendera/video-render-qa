"""Reference backend switch (package D9 M1-M2): the default path is untouched, the shadow run measures or says NOTM.

Needs the ``mjbx`` executable for the tests marked ``rust``: ``MJBX_BIN`` or ``modules/mjbx/target/release/mjbx``
(cargo build --release -p mjbx-cli). Without it those tests are skipped with a message; the others always run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import ref_default_probe as PROBE
from physanim import ref_backend as RB
from physanim.spline import resample_free_root

# sha256 of PROBE.probe() produced against the unchanged main sources (a3f0...: commit 0a78eb5)
MAIN_DENSE_SHA256 = "7c80ccab29897fb11fe36f5e4db86abad80942c51117aa14f25c7036adfebda4"
MAIN_REPORT_SHA256 = "84a7f0c261262dba96347d0300391b23ace85d1aa6b816bb0ea7733952005923"

# The dense arrays are float output of np.linalg.solve (numpy's bundled OpenBLAS, in spline_second_derivatives), whose last
# bits depend on the CPU kernel picked at run time. Honest limits of this check:
# * The exact byte hash pins ONE CPU/BLAS path: the machine it was produced on (Windows, numpy 2.5.5, scipy 1.18.1).
#   Even with identical locked versions, two Linux hashes (061084e6, 10b84132) appeared on different runners, so another
#   Windows machine could in principle differ too. The array comparison below is the gate that holds everywhere.
# * The tolerance was measured on ONE runner only (ubuntu-latest, numpy 2.4.6 / scipy 1.17.1, CI run 47391464444, hash
#   061084e6, AVX512_ICL): against the Windows arrays q differs by <= 3.3e-16, v by <= 1.4e-14, a by <= 6.1e-13 (<= 2e-14
#   of the array's largest magnitude); ts and key_index are bit-equal; the report hash is equal. The 10b84132 variant was
#   NOT measured; the tolerance has ~500x margin over the measured noise, which is the only protection for it.
# * The reference (golden/ref_default_dense.npz) is bound to the pin: load_dense_reference() hashes it and requires
#   MAIN_DENSE_SHA256, so a regenerated reference cannot slip through with a stale hash.
# How to re-pin deliberately: regenerate on the pinned platform (PROBE.dense() -> np.savez_compressed with ts, q, v, a,
# key_index), set MAIN_DENSE_SHA256 to the probe's new dense_sha256 in the same commit, and explain in the PR why the
# default path legitimately changed. Never update only one of the two.
EXACT_HASH_PLATFORMS = ("win32",)
DENSE_REF = Path(__file__).resolve().parent / "golden" / "ref_default_dense.npz"
DENSE_TOL_OF_SCALE = 1e-11

ROOT = Path(__file__).resolve().parents[2]


def _exe():
    p = os.environ.get("MJBX_BIN")
    if p and Path(p).is_file():
        return p
    for name in ("mjbx.exe", "mjbx"):
        c = ROOT / "mjbx" / "target" / "release" / name
        if c.is_file():
            return str(c)
    return None


EXE = _exe()
# Strict mode: PHYSANIM_TEST_STRICT=1 turns "no mjbx executable" into an error (not 23 silent skips). Use it for every
# real run of this file; without it the tests marked `rust` are skipped with a message.
STRICT = os.environ.get("PHYSANIM_TEST_STRICT", "") not in ("", "0")
if STRICT and EXE is None:
    raise RuntimeError("PHYSANIM_TEST_STRICT is set but there is no mjbx executable (MJBX_BIN or "
                       "cargo build --release -p mjbx-cli): the rust-marked tests would be skipped")
rust = pytest.mark.skipif(EXE is None, reason="no mjbx executable (set MJBX_BIN or cargo build --release -p mjbx-cli)")


@pytest.fixture
def env():
    """An isolated environment dict for the module's functions (never os.environ)."""
    e = {RB.ENV_BACKEND: "shadow", RB.ENV_TANGENT: "bessel"}
    if EXE:
        e[RB.ENV_BIN] = EXE
    return e


# ------------------------------------------------------------------------------------------- a small synthetic clip

NQ = 9


def _quat(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    return np.r_[np.cos(ang / 2), np.sin(ang / 2) * a]


def motion(t):
    q = _quat([0.3, -0.5, 0.8], 1.7 * t + 0.4 * np.sin(3.0 * t))
    return np.r_[0.5 * t, 0.1 * np.sin(2 * t), 0.9 + 0.05 * np.cos(5 * t), q, 0.8 * np.sin(4 * t), -0.3 + 0.2 * t * t]


class Clip:
    """30 fps keys, the old spline as the legacy side, a flight in the middle, ranges that clamp hinge 1."""

    def __init__(self, nkeys=13, ranges=((-0.5, 0.5), (-9.0, 9.0)), pre=0.0):
        self.tk = np.arange(nkeys) / 30.0
        self.Q = np.array([motion(t) for t in self.tk])
        self.ranges = ranges
        self.n = (nkeys - 1) * 20 + 1
        self.flags = np.ones((self.n, 2), bool)
        if self.n > 180:
            self.flags[110:170] = False
        free = resample_free_root(self.tk, self.Q, 1 / 600, [7, 8], [6, 7], 8, "not-a-knot", None)
        d = resample_free_root(self.tk, self.Q, 1 / 600, [7, 8], [6, 7], 8, "not-a-knot", list(self.ranges))
        self.free = free
        lo, hi = np.array(self.ranges).T
        clamped = np.zeros(d.v.shape, bool)
        clamped[:, 6:] = (free.q[:, 7:] < lo) | (free.q[:, 7:] > hi)
        self.legacy = RB.Legacy(q=d.q, v=d.v, a=d.a, q_free=free.q, clamped=clamped)

    def kwargs(self, **over):
        kw = dict(legacy=self.legacy, key_t=self.tk, key_q=self.Q, t0=0.0, contact_flags=self.flags,
                  contact_names=("right", "left"), joint_names=("h1", "h2"), joint_range=[list(r) for r in self.ranges],
                  py_wall_s=0.001)
        kw.update(over)
        return kw


@pytest.fixture(scope="module")
def clip():
    return Clip()


def gates(report, rule="bessel"):
    return {g["id"]: g for g in report["rules"][rule]["gates"]}


def sampled(clip_, rule="bessel", **over):
    """(request dict, Sampled dict) from the real Rust sampler for the clip."""
    jr, _ = RB.finite_joint_range(clip_.ranges)
    kw = dict(key_t=clip_.tk, key_q=clip_.Q, t0=0.0, n=clip_.n, tangent=rule, contact_flags=clip_.flags,
              contact_names=("right", "left"), joint_names=("h1", "h2"), joint_range=jr)
    kw.update(over)
    req = RB.build_request(**kw)
    doc, wall = RB.call_sample(req, environ={RB.ENV_BIN: EXE})
    return req, doc, wall


def fake_call(doc, wall=0.01):
    """A ``call`` replacement returning the document (deep-copied so a test may edit its own copy first)."""
    def call(req, environ=None, **kw):
        return copy.deepcopy(doc), wall
    return call


def edit_matrix(doc, name, row, col, value):
    m = doc[name]
    m["data"][row * m["cols"] + col] = value


# ------------------------------------------------------------------------------------------- environment contract

@pytest.mark.parametrize("val", [None, "", "py"])
def test_default_values_mean_the_old_code(val):
    e = {} if val is None else {RB.ENV_BACKEND: val}
    assert RB.backend_mode(e) == "py"


@pytest.mark.parametrize("val", ["shadow", "rust"])
def test_known_modes(val):
    assert RB.backend_mode({RB.ENV_BACKEND: val}) == val


@pytest.mark.parametrize("val", ["auto", "rs", "PY", "Shadow", " shadow", "py ", "1", "true", "none", "rust,shadow"])
def test_any_other_value_is_a_value_error(val):
    with pytest.raises(ValueError, match="PHYSANIM_REF_BACKEND"):
        RB.backend_mode({RB.ENV_BACKEND: val})


def test_empty_string_is_not_read_as_shadow_or_rust():
    # an environment that sets the variable to "" (a shell that exports an empty value) stays on the old code
    assert RB.backend_mode({RB.ENV_BACKEND: ""}) == "py"
    assert RB.backend_mode({RB.ENV_BACKEND: ""}) not in ("shadow", "rust")


def test_tangent_rule_is_explicit_and_validated():
    with pytest.raises(ValueError, match="PHYSANIM_REF_TANGENT"):
        RB.tangent_rules({RB.ENV_BACKEND: "shadow"})
    with pytest.raises(ValueError, match="PHYSANIM_REF_TANGENT"):
        RB.tangent_rules({RB.ENV_BACKEND: "shadow", RB.ENV_TANGENT: "  "})
    assert RB.tangent_rules({RB.ENV_BACKEND: "shadow", RB.ENV_TANGENT: "pchip"}) == ["pchip"]
    assert RB.tangent_rules({RB.ENV_BACKEND: "shadow", RB.ENV_TANGENT: "all"}) == ["bessel", "pchip", "akima"]
    assert RB.tangent_rules({RB.ENV_BACKEND: "shadow", RB.ENV_TANGENT: "akima, bessel"}) == ["akima", "bessel"]
    for bad in ("natural", "PCHIP", "pchip,pchip", "pchip;akima"):
        with pytest.raises(ValueError):
            RB.tangent_rules({RB.ENV_BACKEND: "shadow", RB.ENV_TANGENT: bad})
    with pytest.raises(ValueError, match="exactly one"):
        RB.tangent_rules({RB.ENV_BACKEND: "rust", RB.ENV_TANGENT: "all"})


def test_rust_mode_needs_a_scratch_folder():
    with pytest.raises(ValueError, match="PHYSANIM_REF_SHADOW_OUT"):
        RB.scratch_out({}, required=True)
    assert RB.scratch_out({}) is None
    assert RB.scratch_out({RB.ENV_OUT: "x"}) == Path("x")


# ------------------------------------------------------------------------------------------- the default path

def _run_probe(env_value, monkeypatch):
    if env_value is None:
        monkeypatch.delenv(RB.ENV_BACKEND, raising=False)
    else:
        monkeypatch.setenv(RB.ENV_BACKEND, env_value)
    return PROBE.probe()


@pytest.mark.parametrize("val", [None, "", "py"])
def test_default_path_matches_main(val, monkeypatch):
    """Report hash exact everywhere; dense: exact hash on win32 only, arrays within tolerance of the pinned reference on all."""
    got = _run_probe(val, monkeypatch)
    # the report is rounded values; it was equal on every platform measured, so it stays an exact check everywhere
    assert got["report_sha256"] == MAIN_REPORT_SHA256
    if sys.platform in EXACT_HASH_PLATFORMS:
        assert got["dense_sha256"] == MAIN_DENSE_SHA256
    # on every platform (also where the byte hash is checked): the arrays against the stored reference
    bad = dense_mismatches(PROBE.dense(), load_dense_reference())
    assert not bad, bad


def load_dense_reference():
    """The stored reference arrays, bound to the pin. A missing, non-finite or not-pinned reference is a failure."""
    assert DENSE_REF.is_file(), f"missing reference {DENSE_REF}: the default-path check cannot run"
    with np.load(DENSE_REF) as z:
        ref = {k: z[k] for k in ("ts", "q", "v", "a", "key_index")}
    h = hashlib.sha256()
    for k in ("ts", "q", "v", "a", "key_index"):          # the probe's order
        h.update(np.ascontiguousarray(ref[k]).tobytes())
    assert h.hexdigest() == MAIN_DENSE_SHA256, "the reference does not hash to MAIN_DENSE_SHA256 (re-pin both together)"
    for k in ("ts", "q", "v", "a"):
        assert np.all(np.isfinite(ref[k])), f"reference {k} has a non-finite value"
    return ref


def dense_mismatches(d, ref, tol=DENSE_TOL_OF_SCALE):
    """Messages for every array of ``d`` (a ``Dense``) that differs from ``ref``: ts and key_index exactly, q, v and a
    by at most ``tol`` times the array's largest magnitude. An empty list means equal."""
    out = []
    for k in ("ts", "q", "v", "a", "key_index"):
        x, r = np.asarray(getattr(d, k)), ref[k]
        if x.shape != r.shape or x.dtype != r.dtype:
            out.append(f"{k}: shape/dtype {x.shape}/{x.dtype} != {r.shape}/{r.dtype}")
        elif not np.all(np.isfinite(x)):
            out.append(f"{k}: not finite")
        elif k in ("ts", "key_index"):
            if not np.array_equal(x, r):
                out.append(f"{k}: not equal")
        else:
            lim = tol * float(np.abs(r).max())
            worst = float(np.abs(x - r).max())
            if not worst <= lim:
                out.append(f"{k}: max abs diff {worst:.3e} > {lim:.3e}")
    return out


def test_dense_reference_accepts_last_bit_noise_and_rejects_a_real_change():
    ref = load_dense_reference()
    d = PROBE.dense()
    assert dense_mismatches(d, ref) == []
    rng = np.random.default_rng(0)
    noisy = copy.deepcopy(d)
    for k in ("q", "v", "a"):       # absolute noise of 1e-12 x the array's max: ~50x the measured 2e-14 of scale
        arr = getattr(noisy, k)
        arr += 1e-12 * float(np.abs(arr).max()) * rng.uniform(-1, 1, arr.shape)
    assert dense_mismatches(noisy, ref) == []
    for k, col in (("q", 8), ("v", 7), ("a", 10)):     # columns that carry signal (hinge tracks)
        assert np.ptp(getattr(d, k)[:, col]) > 0.1, (k, col)
        for rel in (1e-6, 1e-9):    # one value in the middle of the array changed by rel x the array's max
            bad = copy.deepcopy(d)
            arr = getattr(bad, k)
            arr[arr.shape[0] // 2, col] += rel * float(np.abs(arr).max())
            assert dense_mismatches(bad, ref), (k, rel)
    shifted = copy.deepcopy(d)
    shifted.key_index[5] += 1
    assert dense_mismatches(shifted, ref)


def _save_ref(tmp_path, monkeypatch, edit):
    ref = load_dense_reference()
    edit(ref)
    f = tmp_path / "ref.npz"
    np.savez_compressed(f, **ref)
    monkeypatch.setattr(sys.modules[__name__], "DENSE_REF", f)


def test_reference_that_does_not_match_the_pin_fails(tmp_path, monkeypatch):
    _save_ref(tmp_path, monkeypatch, lambda r: r["v"].__setitem__((10, 7), r["v"][10, 7] * (1 + 1e-9)))
    with pytest.raises(AssertionError, match="MAIN_DENSE_SHA256"):
        load_dense_reference()


def test_reference_with_inf_fails(tmp_path, monkeypatch):
    _save_ref(tmp_path, monkeypatch, lambda r: r["a"].__setitem__((10, 7), np.inf))
    with pytest.raises(AssertionError):
        load_dense_reference()


def test_missing_dense_reference_is_a_failure(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DENSE_REF", Path("no-such-dir") / "ref.npz")
    with pytest.raises(AssertionError, match="cannot run"):
        load_dense_reference()


@pytest.mark.parametrize("val", [None, "", "py"])
def test_default_path_imports_no_rust_side_and_starts_no_process(val, monkeypatch):
    """No ref_backend import, no subprocess, no environment variable of the Rust side is read."""
    def boom(*a, **k):
        raise AssertionError("a subprocess was started on the default path")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "check_output", boom)
    saved = sys.modules.pop("physanim.ref_backend", None)
    try:
        import physanim
        if hasattr(physanim, "ref_backend"):
            monkeypatch.delattr(physanim, "ref_backend")
        monkeypatch.setenv(RB.ENV_BIN, "no-such-dir/mjbx")
        got = _run_probe(val, monkeypatch)
        assert got["report_sha256"] == MAIN_REPORT_SHA256
        assert "physanim.ref_backend" not in sys.modules
    finally:
        if saved is not None:
            sys.modules["physanim.ref_backend"] = saved
            import physanim
            physanim.ref_backend = saved


def test_unknown_backend_value_stops_the_check_at_once(monkeypatch):
    monkeypatch.setenv(RB.ENV_BACKEND, "auto")
    with pytest.raises(ValueError, match="PHYSANIM_REF_BACKEND"):
        PROBE.probe()


def test_shadow_without_tangent_stops_the_check(monkeypatch):
    monkeypatch.setenv(RB.ENV_BACKEND, "shadow")
    monkeypatch.delenv(RB.ENV_TANGENT, raising=False)
    with pytest.raises(ValueError, match="PHYSANIM_REF_TANGENT"):
        PROBE.probe()


@rust
def test_shadow_check_adds_a_report_and_changes_nothing_else(monkeypatch):
    base = _run_probe(None, monkeypatch)
    import toy_model
    from helpers import clip as mk_clip
    from physanim.feasibility import CheckConfig, check
    from physanim.model import load_model
    m = load_model(toy_model.xml())
    c = mk_clip(m, PROBE.fixed_clip(m))
    cfg = CheckConfig.from_dict(dict(feet=toy_model.FEET, torque_skip=["hip", "knee", "ankle"], rate_hz=600))
    old = check(m, c, cfg)
    monkeypatch.setenv(RB.ENV_BACKEND, "shadow")
    monkeypatch.setenv(RB.ENV_TANGENT, "bessel,pchip")
    monkeypatch.setenv(RB.ENV_BIN, EXE)
    new = check(m, c, cfg)
    sh = new.pop("shadow_ref")
    assert json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
    assert base["report_sha256"] == MAIN_REPORT_SHA256
    assert sh["schema"] == "shadow-ref/1" and sh["mode"] == "shadow" and sh["inputs_unchanged"] is True
    assert set(sh["rules"]) == {"bessel", "pchip"}
    assert gates(sh)["SH01"]["status"] == "PASS" and gates(sh)["SH03"]["status"] == "PASS"
    json.dumps(sh, allow_nan=False)


def test_shadow_check_without_binary_is_notm_not_a_pass(monkeypatch):
    import toy_model
    from helpers import clip as mk_clip
    from physanim.feasibility import CheckConfig, check
    from physanim.model import load_model
    m = load_model(toy_model.xml())
    c = mk_clip(m, PROBE.fixed_clip(m))
    cfg = CheckConfig.from_dict(dict(feet=toy_model.FEET, torque_skip=["hip", "knee", "ankle"], rate_hz=600))
    monkeypatch.setenv(RB.ENV_BACKEND, "shadow")
    monkeypatch.setenv(RB.ENV_TANGENT, "bessel")
    monkeypatch.delenv(RB.ENV_BIN, raising=False)
    sh = check(m, c, cfg)["shadow_ref"]
    assert sh["overall"] == "NOTM"
    assert all(g["status"] == "NOTM" for g in sh["rules"]["bessel"]["gates"])
    assert "MJBX_BIN" in gates(sh)["SH01"]["detail"]["reason"]


def test_shadow_check_on_a_500_hz_model_is_notm(monkeypatch):
    """The toy model steps at 500 Hz: the sampler is 600 Hz only, so nothing is measured (and nothing is run)."""
    import toy_model
    from helpers import clip as mk_clip
    from physanim.feasibility import CheckConfig, check
    from physanim.model import load_model
    m = load_model(toy_model.xml())
    c = mk_clip(m, PROBE.fixed_clip(m))
    cfg = CheckConfig.from_dict(dict(feet=toy_model.FEET, torque_skip=["hip", "knee", "ankle"]))
    monkeypatch.setenv(RB.ENV_BACKEND, "shadow")
    monkeypatch.setenv(RB.ENV_TANGENT, "bessel")
    monkeypatch.setattr(RB, "call_sample", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called")))
    sh = check(m, c, cfg)["shadow_ref"]
    assert sh["overall"] == "NOTM" and "1/600" in gates(sh)["SH01"]["detail"]["reason"]


# ------------------------------------------------------------------------------------------- calling the sampler

def test_call_sample_without_binary_is_unavailable(tmp_path):
    for e in ({}, {RB.ENV_BIN: ""}, {RB.ENV_BIN: str(tmp_path / "nope.exe")}, {RB.ENV_BIN: str(tmp_path)}):
        with pytest.raises(RB.RustUnavailable):
            RB.call_sample({}, environ=e)


def test_call_sample_maps_exit_codes_and_timeout(tmp_path):
    exe = tmp_path / "mjbx.exe"
    exe.write_text("x")
    env = {RB.ENV_BIN: str(exe)}

    def runner(code, err="", out=None, exc=None):
        def run(cmd, **kw):
            assert cmd[1] == "sample" and kw["capture_output"] and kw["timeout"] > 0
            if exc:
                raise exc
            if out is not None:
                Path(cmd[cmd.index("--out") + 1]).write_text(out, encoding="utf-8")
            return subprocess.CompletedProcess(cmd, code, "", err)
        return run
    with pytest.raises(RB.SampleFailed, match="sampler error: bad"):
        RB.call_sample({}, environ=env, run=runner(1, "mjbx: sampler error: bad"))
    for code in (2, 3, 4):
        with pytest.raises(RB.RustUnavailable):
            RB.call_sample({}, environ=env, run=runner(code, "x"))
    with pytest.raises(RB.RustUnavailable, match="timed out"):
        RB.call_sample({}, environ=env, run=runner(0, exc=subprocess.TimeoutExpired("x", 1)))
    with pytest.raises(RB.RustUnavailable, match="cannot start"):
        RB.call_sample({}, environ=env, run=runner(0, exc=OSError("denied")))
    with pytest.raises(RB.RustUnavailable, match="no readable result"):
        RB.call_sample({}, environ=env, run=runner(0, out="not json"))
    with pytest.raises(RB.RustUnavailable, match="no readable result"):
        RB.call_sample({}, environ=env, run=runner(0))        # exit 0 but no file written
    doc, wall = RB.call_sample({"a": 1}, environ=env, run=runner(0, out='{"ok": 1}'))
    assert doc == {"ok": 1} and wall >= 0.0


@rust
def test_the_real_sampler_refuses_a_bad_quaternion_with_sample_failed(clip):
    Q = clip.Q.copy()
    Q[3, 3:7] *= 1.05
    req = RB.build_request(key_t=clip.tk, key_q=Q, t0=0.0, n=clip.n, tangent="bessel", contact_flags=clip.flags,
                           contact_names=("right", "left"), joint_names=("h1", "h2"))
    with pytest.raises(RB.SampleFailed, match="sampler error"):
        RB.call_sample(req, environ={RB.ENV_BIN: EXE})


# ------------------------------------------------------------------------------------------- shadow run, real Rust

@rust
@pytest.mark.parametrize("rule", ["bessel", "pchip", "akima"])
def test_clean_clip_each_rule_passes_the_hard_gates(clip, env, rule):
    env = dict(env, **{RB.ENV_TANGENT: rule})
    rep = RB.shadow_run(environ=env, **clip.kwargs())
    g = gates(rep, rule)
    for gid in ("SH01", "SH02", "SH03", "SH04"):
        assert g[gid]["status"] == "PASS", g[gid]
    assert g["SH05"]["status"] == "SKIP"
    assert g["SH06"]["status"] in ("PASS", "WARN") and g["SH06"]["value"] > 0.0     # not a self comparison
    assert g["SH07"]["status"] in ("PASS", "WARN")
    assert g["SH08"]["status"] == "NOTM"                    # no model given: not measured, not a pass
    assert g["SH10"]["status"] in ("PASS", "WARN") and g["SH10"]["value"] > 0
    assert rep["inputs_unchanged"] is True
    assert rep["overall"] == "NOTM"                          # SH08 is NOTM without a model: the overall says so
    json.dumps(rep, allow_nan=False)


@rust
def test_rules_are_reported_separately_and_differ(clip, env):
    rep = RB.shadow_run(environ=dict(env, **{RB.ENV_TANGENT: "all"}), **clip.kwargs())
    assert list(rep["rules"]) == ["bessel", "pchip", "akima"]
    vals = {r: gates(rep, r)["SH06"]["value"] for r in rep["rules"]}
    assert len(set(vals.values())) == 3, vals


@rust
def test_qvel_without_recorded_velocities_is_notm(clip, env):
    rep = RB.shadow_run(environ=dict(env, **{RB.ENV_TANGENT: "qvel"}), **clip.kwargs())
    g = gates(rep, "qvel")
    assert g["SH01"]["status"] == "NOTM" and "key velocities" in g["SH01"]["detail"]["reason"]
    assert all(x["status"] == "NOTM" for x in g.values())


def test_missing_binary_is_notm_for_every_gate(clip):
    rep = RB.shadow_run(environ={RB.ENV_BACKEND: "shadow", RB.ENV_TANGENT: "bessel"}, **clip.kwargs())
    assert rep["overall"] == "NOTM"
    assert [g["status"] for g in rep["rules"]["bessel"]["gates"]] == ["NOTM"] * 10


def test_dt_that_is_not_600_hz_is_notm_and_the_sampler_is_not_called(clip):
    def never(*a, **k):
        raise AssertionError("the sampler must not be called")
    rep = RB.shadow_run(environ={RB.ENV_TANGENT: "bessel"}, call=never, **clip.kwargs(dt=1 / 1200))
    assert rep["overall"] == "NOTM"
    assert all(g["status"] == "NOTM" for g in rep["rules"]["bessel"]["gates"])
    assert "1/600" in rep["rules"]["bessel"]["gates"][0]["detail"]["reason"]


@rust
def test_sampler_error_is_fail_never_pass(clip, env):
    Q = clip.Q.copy()
    Q[5, 3:7] *= 1.05                     # norm 1.05: the sampler refuses it
    rep = RB.shadow_run(environ=env, **clip.kwargs(key_q=Q))
    g = gates(rep)
    assert g["SH01"]["status"] == "FAIL" and "sampler error" in g["SH01"]["detail"]["reason"]
    assert rep["overall"] == "FAIL"
    assert all(g[i]["status"] == "NOTM" for i in g if i != "SH01")


def test_unexpected_exception_in_the_call_is_fail(clip):
    def broken(req, environ=None, **kw):
        raise KeyError("boom")
    rep = RB.shadow_run(environ={RB.ENV_TANGENT: "bessel"}, call=broken, **clip.kwargs())
    assert gates(rep)["SH01"]["status"] == "FAIL" and rep["overall"] == "FAIL"


@rust
def test_two_keys_have_no_junctions_so_continuity_is_notm_not_zero(env):
    c2 = Clip(nkeys=2)
    rep = RB.shadow_run(environ=env, **c2.kwargs())
    g = gates(rep)["SH04"]
    assert g["status"] == "NOTM" and g["detail"]["junctions_scalar"] == 0
    assert all(v is None for v in g["detail"]["values"].values())


@rust
def test_nan_in_the_rust_output_fails(clip, env):
    req, doc, _ = sampled(clip)
    edit_matrix(doc, "q", 40, 0, float("nan"))
    rep = RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs())
    g = gates(rep)
    assert g["SH02"]["status"] == "FAIL" and g["SH06"]["status"] == "FAIL"
    assert rep["overall"] == "FAIL"
    json.dumps(rep, allow_nan=False)


@rust
def test_one_flipped_quaternion_fails_the_hemisphere_gate_although_the_angle_is_zero(clip, env):
    req, doc, _ = sampled(clip)
    base = RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs())
    q = doc["q"]
    for c in range(3, 7):
        q["data"][50 * q["cols"] + c] *= -1.0
    rep = RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs())
    g = gates(rep)
    assert g["SH02"]["status"] == "FAIL" and "hemisphere" in " ".join(g["SH02"]["detail"]["violations"])
    # the rotation difference is identical (q and -q are one rotation): only the hemisphere gate sees it
    assert gates(base)["SH06"]["detail"]["table"]["root_quat_deg"] == g["SH06"]["detail"]["table"]["root_quat_deg"]
    assert gates(base)["SH02"]["status"] == "PASS"


@rust
def test_own_validity_checks_hold_without_reference600_validate(clip, env, monkeypatch):
    """SH02 does not rely on Reference600.validate alone: with it switched off a NaN, a flipped hemisphere and a
    non-unit quaternion are still failures."""
    from physanim.reference import Reference600
    monkeypatch.setattr(Reference600, "validate", lambda self: self)
    req, doc, _ = sampled(clip)
    nan_doc = copy.deepcopy(doc)
    edit_matrix(nan_doc, "qvel", 30, 2, float("nan"))
    g = gates(RB.shadow_run(environ=env, call=fake_call(nan_doc), **clip.kwargs()))["SH02"]
    assert g["status"] == "FAIL" and "non-finite" in " ".join(g["detail"]["violations"])
    flip = copy.deepcopy(doc)
    for c in range(3, 7):
        flip["q"]["data"][50 * flip["q"]["cols"] + c] *= -1.0
    g = gates(RB.shadow_run(environ=env, call=fake_call(flip), **clip.kwargs()))["SH02"]
    assert g["status"] == "FAIL" and "hemisphere" in " ".join(g["detail"]["violations"])
    big = copy.deepcopy(doc)
    for k in range(len(big["q"]["data"]) // big["q"]["cols"]):
        for c in range(3, 7):
            big["q"]["data"][k * big["q"]["cols"] + c] *= 1.05
    g = gates(RB.shadow_run(environ=env, call=fake_call(big), **clip.kwargs()))["SH02"]
    assert g["status"] == "FAIL" and "norm" in " ".join(g["detail"]["violations"])
    ok = gates(RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs()))["SH02"]
    assert ok["status"] == "PASS"


@rust
def test_a_key_that_is_off_fails_the_key_node_gate(clip, env):
    req, doc, _ = sampled(clip)
    edit_matrix(doc, "q", 20, 1, doc["q"]["data"][20 * doc["q"]["cols"] + 1] + 1e-6)     # grid sample 20 is key 1
    rep = RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs())
    assert gates(rep)["SH03"]["status"] == "FAIL"


def test_no_key_on_the_grid_is_notm(clip):
    n = 40
    # keys at 0 and 0.0335 s with the grid starting 1 ms after the first key: no key sits on a grid tick
    tk = np.array([0.0, 0.0335, 0.0670])
    Q = np.array([motion(t) for t in tk])
    req = RB.build_request(key_t=tk, key_q=Q, t0=0.001, n=n, tangent="bessel", contact_flags=np.ones((n, 1), bool),
                           contact_names=("foot",), joint_names=("a", "b"))
    doc = {"q": {"rows": 0, "cols": NQ, "data": []}}
    R = {"q": np.zeros((n, NQ))}
    assert RB._g_keys(R, req, n)["status"] == "NOTM"


@rust
def test_strict_span_exact_passes_and_a_shifted_joint_fails(clip, env):
    span_q = clip.Q[:, :][0:1].repeat(1, 0)
    # a span of 5 grid samples holding qpos exactly (channels: hinge 1 only)
    sq = np.tile(np.array([clip.Q[0]]), (5, 1))
    sq[:, 8] = np.linspace(0.1, 0.12, 5)
    span = {"label": "hold", "k0": 60, "q": sq, "channels": [8]}
    jr = [list(r) for r in clip.ranges]
    kw = clip.kwargs(strict_spans=[span])
    rep = RB.shadow_run(environ=env, **kw)
    g = gates(rep)["SH05"]
    assert g["status"] == "PASS" and g["value"] <= 1e-12, g
    req, doc, _ = sampled(clip, strict_spans=[span])
    row = 62
    edit_matrix(doc, "q", row, 8, doc["q"]["data"][row * doc["q"]["cols"] + 8] + np.radians(0.5))
    rep2 = RB.shadow_run(environ=env, call=fake_call(doc), **kw)
    g2 = gates(rep2)["SH05"]
    assert g2["status"] == "FAIL" and g2["value"] == pytest.approx(np.radians(0.5), rel=1e-6)


def test_rigid_spans_that_were_not_sent_are_notm_not_measured(clip):
    out = RB._g_spans({}, {"strict_spans": []}, {}, rigid_spans_present=True)
    assert out["status"] == "NOTM"
    assert RB._g_spans({}, {"strict_spans": []}, {}, rigid_spans_present=False)["status"] == "SKIP"


@rust
def test_comparing_the_old_code_with_itself_is_a_failure_not_a_zero(clip, env):
    req, doc, _ = sampled(clip)
    # the 'Rust' output is the old code's own arrays
    d = clip.legacy
    doc["q"]["data"] = [float(x) for x in d.q.ravel()]
    doc["qvel"]["data"] = [float(x) for x in d.v.ravel()]
    doc["qacc"]["data"] = [float(x) for x in d.a.ravel()]
    rep = RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs())
    g = gates(rep)["SH06"]
    assert g["status"] == "FAIL" and "self-comparison" in g["detail"]["reason"]


@rust
def test_a_result_that_is_not_from_mjbx_sample_fails(clip, env):
    req, doc, _ = sampled(clip)
    for tamper in ({"source": "track.Reference"}, {"spline": "natural_cubic"}, {"spline": "hermite_pchip+kks"}):
        d = copy.deepcopy(doc)
        d["meta"].update(tamper)
        g = gates(RB.shadow_run(environ=env, call=fake_call(d), **clip.kwargs()))
        assert g["SH01"]["status"] == "FAIL", tamper


@rust
def test_curve_difference_above_the_observation_limits_warns(clip, env):
    req, doc, _ = sampled(clip)
    base = RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs())
    assert gates(base)["SH06"]["status"] == "PASS"
    for what, shift in (("root_pos_mm", ("pos", 0.02)), ("hinge_q_deg", ("hinge", np.radians(4.0))),
                        ("root_quat_deg", ("rot", None))):
        leg = copy.deepcopy(clip.legacy)
        if shift[0] == "pos":
            leg.q[:, 0] += shift[1]
        elif shift[0] == "hinge":
            leg.q[:, 8] += shift[1]
        else:
            ang = np.radians(3.0)
            dq = np.array([np.cos(ang / 2), np.sin(ang / 2), 0, 0])
            for k in range(len(leg.q)):
                a, b = leg.q[k, 3:7], dq
                leg.q[k, 3:7] = [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                                 a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                                 a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                                 a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]
        g = gates(RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs(legacy=leg)))["SH06"]
        assert g["status"] == "WARN" and what in g["detail"]["over"], (what, g["detail"])


@rust
def test_clamp_rule_violation_fails(clip, env):
    req, doc, _ = sampled(clip)
    c = doc["clamped"]
    idx = int(np.flatnonzero(np.array(c["data"])[6::c["cols"]] if False else np.array(c["data"]))[0])
    assert doc["clamped"]["data"][idx]
    doc["qvel"]["data"][idx] = 0.25                      # a clamped dof with a velocity
    rep = RB.shadow_run(environ=env, call=fake_call(doc), **clip.kwargs())
    assert gates(rep)["SH07"]["status"] == "FAIL"


@rust
def test_without_a_joint_range_the_clamp_gate_is_notm(clip, env):
    rep = RB.shadow_run(environ=env, **clip.kwargs(joint_range=None))
    assert gates(rep)["SH07"]["status"] == "NOTM"


@rust
def test_one_unbounded_hinge_keeps_the_other_ranges(clip, env):
    jr, unb = RB.finite_joint_range([(-0.5, 0.5), (-np.inf, np.inf)])
    assert unb == [1] and jr[0] == [-0.5, 0.5] and jr[1] == [-RB.UNBOUNDED, RB.UNBOUNDED] and len(jr) == 2
    jr2, unb2 = RB.finite_joint_range([(-np.inf, 0.5), (0.0, np.inf)])
    assert unb2 == [0, 1] and jr2[0] == [-RB.UNBOUNDED, 0.5] and jr2[1] == [0.0, RB.UNBOUNDED]
    with pytest.raises(ValueError):
        RB.finite_joint_range([(float("nan"), 1.0)])
    rep = RB.shadow_run(environ=env, **clip.kwargs(joint_range=jr))
    g = gates(rep)
    assert g["SH07"]["status"] in ("PASS", "WARN") and g["SH07"]["detail"]["rust_clamped_counts"][0] > 0
    assert g["SH07"]["detail"]["rust_clamped_counts"][1] == 0


def test_timing_gate_not_measured_is_notm():
    assert RB._g_time(0.001, None)["status"] == "NOTM"
    assert RB._g_time(None, 0.1)["status"] == "PASS"
    assert RB._g_time(0.001, 0.6)["status"] == "WARN"


@rust
def test_shadow_run_isolation_gate_catches_a_changed_input(clip, env):
    victim = clip.legacy.q.copy()
    leg = RB.Legacy(q=victim, v=clip.legacy.v, a=clip.legacy.a, q_free=clip.legacy.q_free, clamped=clip.legacy.clamped)
    req, doc, _ = sampled(clip)

    def evil(request, environ=None, **kw):
        victim[3, 3:7] *= -1.0                  # a shadow that edits the old code's output in place
        return copy.deepcopy(doc), 0.01
    rep = RB.shadow_run(environ=env, call=evil, **clip.kwargs(legacy=leg))
    assert rep["inputs_unchanged"] is False and rep["overall"] == "FAIL"
    assert rep["isolation_gate"]["status"] == "FAIL"


@rust
def test_shadow_run_does_not_touch_the_inputs(clip, env):
    before = RB.digest(clip.legacy.q, clip.legacy.v, clip.legacy.a, clip.tk, clip.Q, clip.flags)
    rep = RB.shadow_run(environ=dict(env, **{RB.ENV_TANGENT: "all"}), **clip.kwargs())
    assert RB.digest(clip.legacy.q, clip.legacy.v, clip.legacy.a, clip.tk, clip.Q, clip.flags) == before
    assert rep["inputs_unchanged"] is True and rep["inputs_sha256"]["before"] == rep["inputs_sha256"]["after"]
    assert rep["isolation_gate"]["status"] == "PASS"


def test_digest_sees_every_element_and_dtype():
    a = np.arange(12.0).reshape(3, 4)
    b = a.copy()
    assert RB.digest(a) == RB.digest(b)
    b[2, 3] += 1e-300 if False else 1e-9
    assert RB.digest(a) != RB.digest(b)
    assert RB.digest(a) != RB.digest(a.astype(np.float32))
    assert RB.digest(a, None) != RB.digest(a)


def test_quat_angle_is_sign_invariant_and_accurate():
    q = np.array([[0.9238795325112867, 0.3826834323650898, 0.0, 0.0]])
    assert RB.quat_angle(q, q)[0] == 0.0
    assert RB.quat_angle(q, -q)[0] == 0.0
    r = np.array([[1.0, 0.0, 0.0, 0.0]])
    assert RB.quat_angle(q, r)[0] == pytest.approx(np.pi / 4, abs=1e-15)
    tiny = np.array([[np.cos(5e-14), np.sin(5e-14), 0.0, 0.0]])
    assert RB.quat_angle(tiny, r)[0] == pytest.approx(1e-13, rel=1e-6)         # arccos(dot) would read 0


def test_gate_results_are_valid_gate_result_documents(clip):
    rep = RB.shadow_run(environ={RB.ENV_TANGENT: "bessel"}, **clip.kwargs())
    gates_mod = pytest.importorskip("render_qa.gates")
    for doc in rep["rules"].values():
        gates_mod.validate(doc)


def test_report_is_written_strict_and_atomically(tmp_path, clip):
    rep = RB.shadow_run(environ={RB.ENV_TANGENT: "bessel"}, **clip.kwargs())
    p = RB.write_report(rep, tmp_path / "sub" / "shadow_ref_report.json")
    text = p.read_text(encoding="ascii")
    assert json.loads(text)["schema"] == "shadow-ref/1" and "\r" not in text and "NaN" not in text
    assert not list(p.parent.glob("*.tmp"))
    with pytest.raises(ValueError):
        RB.write_report({"x": float("nan")}, tmp_path / "bad.json")


def test_not_measured_report_names_the_reason():
    rep = RB.not_measured_report("shadow", ["bessel", "pchip"], "odd layout", {"clip": "x"})
    assert rep["overall"] == "NOTM" and set(rep["rules"]) == {"bessel", "pchip"}
    assert rep["rules"]["pchip"]["gates"][0]["detail"]["reason"] == "odd layout"


def test_standard_layout():
    assert RB.standard_layout([7, 8, 9], [6, 7, 8])
    assert not RB.standard_layout([7, 9], [6, 7])
    assert not RB.standard_layout([7, 8], [6, 8])


@rust
def test_flight_edge_kink_is_measured_with_a_model(env):
    """SH08 with a MuJoCo model: both sides measured, a flight exists, the terms are reported."""
    import toy_model
    from helpers import grounded, pose_table
    from physanim.model import layout, load_model
    m = load_model(toy_model.xml())
    lay = layout(m)
    nk = 25
    Q = pose_table(m, nk)
    t = np.arange(nk) / 30.0
    Q[:, 0] = 0.4 * t
    Q[:, lay.qposadr["knee_r"]] = 0.3 + 0.2 * np.sin(3 * t)
    Q = grounded(m, Q)
    zc = Q[:, 2].copy()
    Q[8:16, 2] = zc[8] + 1.2 * (t[8:16] - t[8]) * (t[16] - t[8]) * 3 - 0.0           # a hop in the middle
    n = (nk - 1) * 20 + 1
    flags = np.ones((n, 2), bool)
    flags[170:310] = False
    hq = [lay.qposadr[h] for h in lay.hinges]
    hd = [lay.dofadr[h] for h in lay.hinges]
    assert RB.standard_layout(hq, hd)
    rng = [(-9.0, 9.0)] * len(hq)
    d = resample_free_root(t, Q, 1 / 600, hq, hd, m.nv, "not-a-knot", rng)
    leg = RB.Legacy(q=d.q, v=d.v, a=d.a, q_free=d.q, clamped=np.zeros(d.v.shape, bool))
    rep = RB.shadow_run(environ=env, legacy=leg, key_t=t, key_q=Q, t0=0.0, contact_flags=flags,
                        contact_names=("right", "left"), joint_names=lay.hinges, joint_range=[list(r) for r in rng],
                        model=m)
    g = gates(rep)["SH08"]
    assert g["status"] in ("PASS", "WARN", "FAIL"), g
    for side in ("rust", "legacy"):
        assert g["detail"][side]["terms"]["accel"] is not None
    assert rep["overall"] in ("PASS", "WARN", "FAIL")
