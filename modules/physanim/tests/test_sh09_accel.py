"""SH09 acceleration check (package A2, issue #93): exact estimates between knots, one-sided limits at knots.

Synthetic cubic Hermite data (no mjbx needed): ``qacc`` is piecewise linear with jumps at the knots, ``qvel`` is
piecewise quadratic. The real-keys tests on ``tests/golden/d9_real_keys_60.npz`` are in
test_ref_backend_shadow_round1.py (they need the mjbx executable)."""
import numpy as np
import pytest

from physanim import ref_backend as RB

DT = RB.DT
N = 160
KNOTS = np.array([0.0, 23.4, 47.0, 71.8, 100.0, 131.5, 159.0])      # off-grid and on-grid knots, in samples
NQ = 11                                                                # 3 root pos, 4 quat, 4 hinges
SCALAR = [0, 1, 2, 6, 7, 8, 9]                                         # nv indices of the scalar dofs


def hermite(knots, y, m, n=N):
    """Cubic Hermite through (knots[j] * DT, y[j]) with slopes m[j]: value, first and second derivative per sample."""
    t = np.arange(n) * DT
    kt = np.asarray(knots) * DT
    j = np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(kt) - 2)
    h = kt[j + 1] - kt[j]
    u = (t - kt[j]) / h
    y0, y1, m0, m1 = y[j], y[j + 1], m[j], m[j + 1]
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    d00, d10, d01, d11 = 6 * u**2 - 6 * u, 3 * u**2 - 4 * u + 1, -6 * u**2 + 6 * u, 3 * u**2 - 2 * u
    e00, e10, e01, e11 = 12 * u - 6, 6 * u - 4, -12 * u + 6, 6 * u - 2
    q = h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
    v = (d00 * y0 + d10 * h * m0 + d01 * y1 + d11 * h * m1) / h
    a = (e00 * y0 + e10 * h * m0 + e01 * y1 + e11 * h * m1) / h ** 2
    return q, v, a


def arrays(knots=KNOTS, seed=0, n=N):
    rng = np.random.default_rng(seed)
    q = np.zeros((n, NQ)); q[:, 3] = 1.0
    v = np.zeros((n, NQ - 1)); a = np.zeros((n, NQ - 1))
    for d in SCALAR:
        col = d if d < 3 else d + 1
        y = rng.normal(0.0, 0.6, len(knots)); m = rng.normal(0.0, 3.0, len(knots))
        q[:, col], v[:, d], a[:, d] = hermite(knots, y, m, n)
    km = np.zeros(n, bool)
    km[[int(round(k)) for k in knots if abs(k - round(k)) < 1e-9]] = True
    return {"q": q, "qvel": v, "qacc": a, "clamped": np.zeros((n, NQ - 1), bool), "key_mask": km,
            "strict_mask": np.zeros(n, bool)}


def shifted(R, s):
    out = dict(R); a = R["qacc"].copy()
    if s > 0:
        a[s:] = R["qacc"][:-s]
    else:
        a[:s] = R["qacc"][-s:]
    out["qacc"] = a
    return out


def averaged(R, w=2):
    out = dict(R); a = R["qacc"]
    p = np.pad(a, ((w, w), (0, 0)), mode="edge")
    out["qacc"] = np.mean([p[k:k + len(a)] for k in range(2 * w + 1)], axis=0)
    return out


def gate(R, knots=KNOTS):
    return RB._g_derivs(R, len(R["q"]), knots)


def test_clean_hermite_data_passes_with_every_sample_judged_exactly():
    g = gate(arrays())
    assert g["status"] == "PASS", g
    d = g["detail"]
    assert d["acceleration_coarse"] == 0 and d["acceleration_exact"] == d["table"]["acceleration"]["evaluated"] == N * (NQ - 1)
    assert d["table"]["acceleration"]["max_err_over_tol"] < 1e-3          # round-off only: the tolerance is not a fit


@pytest.mark.parametrize("seed", range(6))
def test_no_false_fail_at_on_grid_and_off_grid_knots(seed):
    for knots in (KNOTS, np.append(np.arange(0.0, 159.0, 5.0), 159.0), np.append(np.arange(0.0, 159.0, 4.3), 159.0),
                  np.array([0.0, 3.0, 6.0, 9.0, 50.0, 53.5, 57.0, 159.0])):
        g = gate(arrays(knots, seed), knots)
        assert g["status"] == "PASS", (knots, g["detail"]["violations"])
        assert g["detail"]["acceleration_coarse"] == 0


def test_knots_closer_than_three_samples_fall_back_to_the_coarse_rule_and_say_so():
    """Where no exact estimate exists (knots within two samples on both sides) the first version's rule is kept; the
    count is reported. (That rule may itself reject a curve with knots 1 sample apart: not a regression.)"""
    knots = np.array([0.0, 20.0, 40.0, 41.0, 42.0, 100.0, 159.0])
    g = gate(arrays(knots, 0), knots)
    assert g["detail"]["acceleration_coarse"] > 0 and g["detail"]["acceleration_exact"] > 1000


@pytest.mark.parametrize("s", [1, 2, -1, -2])
def test_a_shift_of_qacc_by_one_or_two_samples_fails(s):
    g = gate(shifted(arrays(), s))
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] > 100, g["detail"]


@pytest.mark.parametrize("w", [1, 2, 3])
def test_a_moving_average_of_qacc_fails(w):
    g = gate(averaged(arrays(), w))
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] > 0


def test_without_any_knot_list_sh09_is_notm_not_pass():
    """Before the audit of PR #105 these attacks passed on the coarse rule when no knot list was known."""
    R = arrays()
    R.pop("key_mask")
    for bad in (R, shifted(R, 1), shifted(R, 2), averaged(R, 2)):
        g = RB._g_derivs(bad, N, None)
        assert g["status"] == "NOTM" and "no knot list" in g["detail"]["reason"]


def test_one_sample_error_far_from_any_knot_fails_at_a_tiny_size():
    R = arrays()
    R["qacc"][85, 7] += 1e-4                              # 1e-4 rad/s^2 on a ~10 rad/s^2 signal
    g = gate(R)
    assert g["status"] == "FAIL" and g["detail"]["table"]["acceleration"]["violations"] == 1


def test_at_a_knot_either_one_sided_limit_is_accepted_and_nothing_else():
    R = arrays()
    k = 100                                               # a knot on the grid
    est, valid = RB._accel_candidates(R["qvel"], KNOTS, N)
    left, right = est[1][k, 7], est[2][k, 7]
    assert valid[1][k] and valid[2][k] and not valid[0][k] and abs(left - right) > 1.0
    for val, want in ((left, "PASS"), (right, "PASS"), (0.5 * (left + right), "FAIL"), (left + 0.01, "FAIL")):
        S = dict(R); S["qacc"] = R["qacc"].copy(); S["qacc"][k, 7] = val
        assert gate(S)["status"] == want, (val, want)


def test_a_knot_missing_from_the_list_is_not_a_false_fail():
    """The data is still piecewise quadratic on both sides of the unlisted knot, and at least one exact estimate per
    sample does not touch it: the sample matches that one. (The list can only widen what is accepted at a listed knot.)"""
    R = arrays()
    wrong = np.array([k for k in KNOTS if k not in (47.0, 71.8)])
    assert gate(R, wrong)["status"] == "PASS"


def test_knots_come_from_the_request_and_the_result():
    R = arrays()
    req = {"t0": 0.5, "key_t": [0.5 + k * DT for k in KNOTS],
           "strict_spans": [{"k0": 30, "q": {"rows": 11}}]}
    R["strict_mask"][30:41] = True
    pos = RB.knot_positions(R, req)
    assert np.allclose(np.sort(np.unique(np.round(pos, 6)))[:5], [0.0, 23.4, 30.0, 40.0, 47.0], atol=1e-6)
    assert RB.knot_positions({"q": R["q"]}, None) is None
    only_mask = RB.knot_positions(R, None)
    assert set(np.round(only_mask, 6)) >= {0.0, 100.0, 159.0, 30.0, 40.0}


def test_strict_span_rows_keep_the_coarse_rule():
    R = arrays()
    R["strict_mask"][60:80] = True
    g = gate(R)
    assert g["status"] == "PASS" and g["detail"]["acceleration_coarse"] > 0


# ------------------------------------------------------------------ the clamp exclusion window (issue #93, "also")

def _clamped(first, last, dof=7):
    R = arrays()
    R["clamped"][first:last + 1, dof] = True              # the mask only: values are untouched, so only the window matters
    return R


@pytest.mark.parametrize("dist,want", [(1, "PASS"), (2, "PASS"), (3, "FAIL"), (10, "FAIL"), (40, "FAIL")])
def test_clamp_exclusion_window_is_exactly_two_samples(dist, want):
    """An error ``dist`` samples after a clamped run is judged (FAIL) from distance 3 on; within 2 it is not evaluated.
    A window of +-40 (or +-1) would change one of these rows."""
    R = _clamped(20, 25)
    i = 25 + dist
    R["qacc"][i, 7] += 5.0
    assert gate(R)["status"] == want


def test_the_clamp_window_is_per_dof():
    R = _clamped(20, 25, dof=7)
    R["qacc"][27, 8] += 5.0                                # another dof next to the clamped one is still judged
    assert gate(R)["status"] == "FAIL"


# ------------------------------------------------------------------ audit round 1 of PR #105: forged masks

def request(knots=KNOTS, spans=None, flags_changes=0, n=N):
    flags = np.ones((n, 2), bool)
    for c in range(flags_changes):
        flags[20 + 30 * c:] ^= True
    out = {"t0": 0.0, "n": n, "key_t": [float(k) * DT for k in knots],
           "contact_flags": {"rows": n, "cols": 2, "data": [bool(x) for x in flags.ravel()]}}
    if spans:
        out["strict_spans"] = [{"k0": k0, "q": {"rows": rows}} for k0, rows in spans]
    return out


def with_masks(R, key_mask=None, strict_mask=None):
    out = dict(R)
    if key_mask is not None:
        out["key_mask"] = key_mask
    if strict_mask is not None:
        out["strict_mask"] = strict_mask
    return out


def test_with_the_request_the_clean_result_passes_exactly():
    g = RB._g_derivs(arrays(), N, None, request())
    assert g["status"] == "PASS" and g["detail"]["acceleration_coarse"] == 0


@pytest.mark.parametrize("attack", ["shift1", "shift2", "avg2"])
@pytest.mark.parametrize("forge", ["key_mask_all_true", "strict_mask_all_true", "both"])
def test_forged_result_masks_cannot_turn_the_attacks_into_a_pass(attack, forge):
    R = arrays()
    R = {"shift1": shifted(R, 1), "shift2": shifted(R, 2), "avg2": averaged(R, 2)}[attack]
    full = np.ones(N, bool)
    R = with_masks(R, full if forge in ("key_mask_all_true", "both") else None,
                   full if forge in ("strict_mask_all_true", "both") else None)
    g = RB._g_derivs(R, N, None, request())
    assert g["status"] == "FAIL" and any("mask" in v for v in g["detail"]["violations"]), g["detail"]["violations"]


def test_masks_that_match_the_request_are_accepted_phase_knots_included():
    R = arrays()
    km = R["key_mask"].copy(); km[33] = True            # a phase knot: the request has flag changes
    R = with_masks(R, km)
    assert RB._g_derivs(R, N, None, request(flags_changes=2))["status"] == "PASS"
    assert RB._g_derivs(R, N, None, request(flags_changes=0))["status"] == "FAIL"
    km2 = R["key_mask"].copy(); km2[47] = False         # a request key the result does not claim
    assert RB._g_derivs(with_masks(arrays(), km2), N, None, request(flags_changes=2))["status"] == "FAIL"


def test_a_strict_span_of_the_request_keeps_its_rows_coarse_without_a_warning():
    R = arrays(); sm = R["strict_mask"].copy(); sm[60:80] = True
    g = RB._g_derivs(with_masks(R, None, sm), N, None, request(spans=[(60, 20)]))
    assert g["status"] == "PASS" and g["detail"]["acceleration_coarse"] > 0
    assert g["detail"]["acceleration_coarse_outside_strict_spans"] == 0
    assert RB._g_derivs(R, N, None, request(spans=[(60, 20)]))["status"] == "FAIL"     # result forgot the span


def test_samples_with_no_exact_estimate_outside_the_spans_are_never_a_pass():
    knots = np.array([0.0, 20.0, 40.0, 41.0, 42.0, 100.0, 159.0])
    R = arrays(knots)
    g = RB._g_derivs(R, N, None, request(knots))
    assert g["detail"]["acceleration_coarse_outside_strict_spans"] > 0 and g["status"] in ("WARN", "FAIL")


def test_coarse_samples_outside_the_spans_make_a_clean_curve_a_warn():
    """Extra (phase) knots three in a row leave samples without an exact estimate; the curve itself is smooth there,
    so the coarse rule accepts it, but the status must show the lost coverage."""
    R = arrays()
    km = R["key_mask"].copy(); km[[40, 41, 42]] = True
    R = with_masks(R, km)
    g = RB._g_derivs(R, N, None, request(flags_changes=3))
    assert g["status"] == "WARN" and g["detail"]["acceleration_coarse_outside_strict_spans"] > 0 and "warning" in g["detail"]
