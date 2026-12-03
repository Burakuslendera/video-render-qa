"""C6a-W: the flagged-sole penetration gate F07 (WARN only) and the pad rule computed from the base clip
(issue #89, items 1, 2, 3 and 5)."""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from flight_toy import feet, jump, reference
from physanim.flight import SolverConfig
from physanim.flight import generate as G
from physanim.flight import measure as ME
from physanim.flight.phases import flights

NAN, INF = float("nan"), float("inf")


# ------------------------------------------------------------------ item 1: the gate on a record

def test_f07_warns_only_above_the_f03_tolerance():
    assert ME.STANCE_WARN_M == 0.005 == -ME.SOLE_LIMIT_M                    # F03's own tolerance
    g = ME.f07({"max_m": 0.0051, "sample": 7, "foot": 1})
    assert g["id"] == "F07" and g["status"] == "WARN" and g["value"] == 0.0051
    assert g["detail"] == {"sample": 7, "foot": 1}
    assert ME.f07({"max_m": 0.005, "sample": 0, "foot": 0})["status"] == "PASS"       # exactly -5 mm passes, as in F03
    assert ME.f07({"max_m": 0.0049})["status"] == "PASS"
    z = ME.f07({"max_m": 0.0})
    assert z["status"] == "PASS" and z["value"] == 0.0


def test_f07_is_never_fail_whatever_the_depth():
    for depth in (0.006, 0.05, 1.0, 1e6):
        assert ME.f07({"max_m": depth})["status"] == "WARN"


@pytest.mark.parametrize("pen", [None, {}, {"sample": 3}, "x", 0.006, [0.006], {"max_m": None}, {"max_m": NAN},
                                 {"max_m": INF}, {"max_m": -INF}, {"max_m": "0.006"}, {"max_m": True},
                                 {"max_m": -0.001}])
def test_f07_missing_or_unusable_value_is_notm_never_pass(pen):
    g = ME.f07(pen)
    assert g["status"] == "NOTM" and g["value"] is None and g["detail"]["reason"]


def test_f07_id_shape_and_no_collision():
    assert re.fullmatch(r"[A-Z]{1,3}[0-9]{2,3}", "F07")
    assert ME.GATE_IDS.count("F07") == 1 and len(set(ME.GATE_IDS)) == len(ME.GATE_IDS)
    assert ME.GATE_IDS == ("F01", "F02", "F03", "F04", "F05", "F06", "F07", "C33", "C35")
    assert ME.f07({"max_m": 0.0})["id"] in ME.GATE_IDS


def _doc(f07_status):
    return {"gates": [ME.gate(i, i, f07_status if i == "F07" else "PASS", 1.0) for i in ME.GATE_IDS]}


def test_f07_warn_makes_overall_warn_notm_makes_it_notm():
    assert ME.overall(_doc("PASS")) == "PASS"
    assert ME.overall(_doc("WARN")) == "WARN" and ME.exit_code(_doc("WARN")) == 0     # WARN is not a clean PASS
    assert ME.overall(_doc("NOTM")) == "NOTM" and ME.exit_code(_doc("NOTM")) == 1
    assert ME.overall(_doc("SKIP")) == "PASS"                                         # SKIP does not count (unchanged)
    d = _doc("WARN")
    d["gates"][0]["status"] = "FAIL"
    assert ME.overall(d) == "FAIL"                                                    # FAIL still wins


def test_accounting_requires_f07_and_a_value_for_its_pass():
    d = _doc("PASS")
    ME._account(d)
    with pytest.raises(AssertionError):
        ME._account({"gates": [g for g in d["gates"] if g["id"] != "F07"]})
    nan = _doc("PASS")
    nan["gates"][ME.GATE_IDS.index("F07")]["value"] = None
    with pytest.raises(AssertionError):
        ME._account(nan)                                                              # PASS without a measured value


def test_document_with_f07_validates_as_gate_result():
    gr = pytest.importorskip("render_qa.gates")
    doc = {"schema": "gate-result/1", "tool": "t", "tool_version": "1", "inputs": {}, "gates": _doc("WARN")["gates"]}
    for g in doc["gates"]:
        g["detail"] = g.get("detail") or {}
    gr.validate(doc)
    assert gr.overall(doc) == "WARN"


# ------------------------------------------------------------------ item 1: the gate in measure()

def _sunk(model, depth, rows):
    Q, flags = jump(model)
    Q = Q.copy()
    Q[rows, 2] -= depth
    return reference(model, Q, flags), flags


def _st(doc):
    return {g["id"]: g for g in doc["gates"]}


def test_measure_reports_f07_warn_for_a_deep_flagged_sole(model):
    ref, flags = _sunk(model, 0.008, slice(260, 300))
    doc = ME.measure(model, ref, feet())
    g = _st(doc)["F07"]
    assert g["status"] == "WARN" and g["value"] == pytest.approx(0.008, abs=1e-9)
    assert 260 <= g["detail"]["sample"] < 300                                 # a record index, not a span index
    assert ME.overall(doc) != "PASS"
    assert _st(doc)["F03"]["status"] in ("PASS", "SKIP")                      # F01-F06 are not touched by the new gate


def test_measure_f07_pass_under_tolerance_and_value_is_the_depth(model):
    ref, _ = _sunk(model, 0.004, slice(260, 300))
    g = _st(ME.measure(model, ref, feet()))["F07"]
    assert g["status"] == "PASS" and g["value"] == pytest.approx(0.004, abs=1e-9)


def test_measure_f07_judges_only_the_span(model):
    ref, _ = _sunk(model, 0.008, slice(30, 60))                               # sunk, but outside the judged span
    inside = ME.measure(model, ref, feet(), span=(100, 400))
    assert _st(inside)["F07"]["status"] == "PASS" and _st(inside)["F07"]["value"] == pytest.approx(0.0, abs=1e-9)
    edge = ME.measure(model, ref, feet(), span=(60, 400))                     # sample 59 is the last sunk one: out
    assert _st(edge)["F07"]["value"] == pytest.approx(0.0, abs=1e-9)
    edge2 = ME.measure(model, ref, feet(), span=(59, 400))                    # ... and in when the span starts at 59
    assert _st(edge2)["F07"]["status"] == "WARN" and _st(edge2)["F07"]["detail"]["sample"] == 59
    whole = ME.measure(model, ref, feet())
    assert _st(whole)["F07"]["status"] == "WARN"


def test_measure_f07_notm_without_flagged_sample_and_when_arrays_fail(model):
    Q, flags = jump(model)
    ref = reference(model, Q, flags)
    air = ME.measure(model, ref, feet(), span=(200, 220))                     # inside the flight: nothing flagged
    g = _st(air)["F07"]
    assert g["status"] == "NOTM" and g["value"] is None
    assert ME.overall(air) != "PASS" and ME.exit_code(air) == 1
    bad = ME.measure(model, ref, (feet()[0],))                                # arrays cannot be built
    assert _st(bad)["F07"]["status"] == "NOTM"


def test_measure_f07_equals_the_run_json_number(model, tmp_path):
    base, _ = _sunk(model, 0.008, slice(240, 420))
    gen = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), max_iter=2, final_iter=2, cxy_rounds=1),
                            crouch_dofs=("knee_r",), arm_dofs=("shoulder",), max_batch=1)
    out = gen.run_batch([G.ParamSet(0, {"takeoff_shift": 4}, 0)], tmp_path)
    rec = json.loads(out[0].run_json.read_text())
    pen = rec["stance_penetration"]["output"]
    doc = json.loads((out[0].run_json.parent / "gates.json").read_text())
    g = _st(doc)["F07"]
    assert g["value"] == pytest.approx(pen["max_m"], abs=1e-12)
    assert g["detail"]["sample"] == pen["sample"] and g["detail"]["foot"] == pen["foot"]
    assert rec["gates"]["F07"] == ("WARN" if pen["max_m"] > 0.005 else "PASS")


# ------------------------------------------------------------------ item 5: span separates inside from outside

def _pen_gen(model, span):
    base, _ = _sunk(model, 0.0, slice(0, 0))
    return G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet()), crouch_dofs=("knee_r",),
                             arm_dofs=("shoulder",), span=span)


def test_generator_penetration_separates_sinking_inside_and_outside_the_span(model):
    Q, flags = jump(model)
    gen = _pen_gen(model, (250, 350))
    c = SimpleNamespace(q=Q, flags=flags)
    out_only = Q.copy()
    out_only[20:80, 2] -= 0.008                                               # stance samples outside the span
    in_only = Q.copy()
    in_only[260:280, 2] -= 0.008                                              # stance samples inside the span
    p_out = gen._penetration(c, SimpleNamespace(q=out_only))
    p_in = gen._penetration(c, SimpleNamespace(q=in_only))
    assert p_out["output"]["max_m"] == pytest.approx(0.0, abs=1e-9)           # outside the span: not judged
    assert p_in["output"]["max_m"] == pytest.approx(0.008, abs=1e-9)
    assert 260 <= p_in["output"]["sample"] < 280
    assert p_out["input"]["max_m"] == p_in["input"]["max_m"] == pytest.approx(0.0, abs=1e-9)


def test_generator_penetration_span_edges_are_inclusive(model):
    Q, flags = jump(model)
    gen = _pen_gen(model, (250, 350))
    c = SimpleNamespace(q=Q, flags=flags)
    for k, expect in ((249, 0.0), (250, 0.008), (350, 0.008), (351, 0.0)):
        q = Q.copy()
        q[k, 2] -= 0.008
        assert gen._penetration(c, SimpleNamespace(q=q))["output"]["max_m"] == pytest.approx(expect, abs=1e-9), k


# ------------------------------------------------------------------ item 2: the pad rule

# keys46 geometry (the base clip of the C6a work): 3221 samples at 600 Hz, 4 flights of 60 samples, the left
# sole below -1 mm on samples 1045..1114 after the last landing, a later unrelated sunk episode on 1366..1429.
N46 = 3221
FLIGHTS46 = ((430, 489), (610, 669), (790, 849), (970, 1029))


def keys46(early=True, late=True, depth_early=-0.0155, depth_late=-0.0034):
    flags = np.ones((N46, 2), bool)
    for a, b in FLIGHTS46:
        flags[a:b + 1] = False
    low = np.zeros((N46, 2))
    low[700:721, 0] = -0.01                                    # sunk, but before the last flight: never S_end
    if early:
        low[1045:1115, 1] = depth_early
    if late:
        low[1366:1430, 0] = depth_late
    return low, flags


def test_keys46_pad_rule_is_023():
    r = G.pad_rule(*keys46())
    assert r["s_end"] == 1114 and r["pad_samples"] == 133 and r["pad_s"] == 0.23
    assert r["satisfiable"] is True and r["reason"] is None and r["refused_corners"] == []
    assert r["margin"] == 20
    json.dumps(r)                                              # plain JSON types


def test_keys46_unamended_s_end_needs_075_not_044():
    """Amendment 1 of the pre-registered plan: the unamended definition (last sunk sample after the last flight)
    gives S_end = 1429 and needs 0.75 s of pad (the plan and PR #76 said 0.44 s, which was wrong)."""
    low, flags = keys46()
    last = np.nonzero(low.min(axis=1) < G.PAD_RULE_SUNK_M)[0]
    assert last[last > 1029][-1] == 1429
    r = G.pad_rule(*keys46(early=False))                       # the 1366..1429 episode alone: S_end = 1429
    assert r["s_end"] == 1429 and r["pad_samples"] == 448 and r["pad_s"] == 0.75
    assert r["pad_s"] != 0.44


def test_pad_rule_grid_rounding_is_up_and_margin_is_live():
    low, flags = keys46()
    got = {m: G.pad_rule(low, flags, margin=m) for m in (14, 18, 19, 20, 21, 25, 26, 30)}
    assert [got[m]["pad_samples"] for m in (14, 18, 19, 20, 21, 25, 26, 30)] == [127, 131, 132, 133, 134, 138, 139, 143]
    assert [got[m]["pad_s"] for m in (14, 18, 19, 20, 21, 25, 26, 30)] == [0.22, 0.22, 0.22, 0.23, 0.23, 0.23, 0.24, 0.24]
    assert G.pad_rule(low, flags)["margin"] == G.PAD_RULE_MARGIN == 20


def test_pad_rule_the_first_run_after_the_last_flight_is_s_end():
    low, flags = keys46()
    low[1116:1120, 1] = -0.003                                 # a gap of one sample (1115) ends the run
    assert G.pad_rule(low, flags)["s_end"] == 1114
    low2, flags2 = keys46()
    low2[1115, 1] = -0.003                                     # no gap: the run continues
    assert G.pad_rule(low2, flags2)["s_end"] == 1115


def test_pad_rule_sunk_threshold_is_strict_minus_one_mm():
    low, flags = keys46(late=False)
    low[1045:1115, 1] = -0.001                                 # exactly -1 mm is not sunk
    r = G.pad_rule(low, flags)
    assert r["s_end"] is None and r["pad_s"] == 0.0
    low[1045:1115, 1] = -0.0011
    assert G.pad_rule(low, flags)["s_end"] == 1114


def test_pad_rule_uses_any_foot_and_every_corner():
    low, flags = keys46(late=False)
    low[:, 0], low[:, 1] = low[:, 1].copy(), low[:, 0].copy()  # the other foot
    assert G.pad_rule(low, flags)["pad_s"] == 0.23
    # one corner alone gives less: the rule is the maximum over the four corners
    low, flags = keys46()
    only = G.pad_rule(low, flags, scales=(1.15,))["pad_samples"]
    both = G.pad_rule(low, flags)["pad_samples"]
    assert only < both == 133
    shorter = G.pad_rule(low, flags, shift=0, scales=(1.0,))["pad_samples"]
    assert shorter < both


def test_pad_rule_does_not_apply_without_a_closed_sunk_run():
    low, flags = keys46(early=False, late=False)
    r = G.pad_rule(low, flags)
    assert r["s_end"] is None and r["pad_s"] == 0.0 and r["pad_samples"] is None and "no sunk" in r["reason"]
    open_low, open_flags = keys46(early=False, late=False)
    open_low[3000:, 0] = -0.01                                 # sunk to the last sample: no end to stay behind
    r = G.pad_rule(open_low, open_flags)
    assert r["s_end"] is None and r["pad_s"] == 0.0 and "last sample" in r["reason"]
    near = keys46(early=False, late=False)[0]
    near[3150:3200, 0] = -0.01                                 # a pad that satisfies it does not fit in the record
    r = G.pad_rule(near, keys46()[1])
    assert r["satisfiable"] is False and r["pad_s"] == 0.0 and r["s_end"] == 3199


def test_pad_rule_rejects_mismatched_arrays():
    with pytest.raises(ValueError):
        G.pad_rule(np.zeros((10, 2)), np.ones((10, 3), bool))


def test_pad_rule_skips_refused_corners_and_lists_them():
    low, flags = keys46()
    r = G.pad_rule(low, flags, shift=500)                      # shifts that leave the record are refused by shift_flags
    assert len(r["refused_corners"]) == 4 and r["satisfiable"] is False and r["pad_s"] == 0.0


def test_flight_shifts_are_the_ones_perturb_applies(model):
    Q, flags = jump(model)
    base = reference(model, Q, flags)
    fl0 = flights(flags, 6)
    p = G.Perturbation(takeoff_shift=7, flight_scale=1.15)
    shifts = G._flight_shifts(fl0, p.takeoff_shift, p.flight_scale)
    _, fl, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",))
    (f1,) = flights(fl)
    (s_off, s_land), = shifts
    assert (f1.a, f1.b) == (fl0[0].a + s_off, fl0[0].b + s_land)


# ------------------------------------------------------------------ item 2: the generator uses the rule

def _closed_sunk_base(model, last=340):
    Q, flags = jump(model)
    Q = Q.copy()
    Q[240:last + 1, 2] -= 0.008
    return reference(model, Q, flags)


def test_generator_pad_is_the_max_of_config_and_rule_and_is_recorded(model, tmp_path, monkeypatch):
    base = _closed_sunk_base(model)
    kw = dict(crouch_dofs=("knee_r",), arm_dofs=("shoulder",), max_batch=1)
    short = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), pad_s=0.1, max_iter=1, final_iter=1,
                                                                 cxy_rounds=1), **kw)
    long_ = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), pad_s=0.3), **kw)
    rule = short.pad_rule
    assert rule["s_end"] == 340 and 0.1 < rule["pad_s"] < 0.3 and rule == long_.pad_rule
    assert short.cfg.pad_s == rule["pad_s"] and long_.cfg.pad_s == 0.3

    seen = []
    real = G.perturb
    monkeypatch.setattr(G, "perturb", lambda *a, **k: (seen.append(k["pad"]), real(*a, **k))[1])
    out = short.run_batch([G.ParamSet(0, {"takeoff_shift": 4}, 0)], tmp_path)
    assert seen == [int(round(rule["pad_s"] * 600))]                          # the windows are built with the rule pad
    rec = json.loads(out[0].run_json.read_text())
    assert rec["pad_rule"] == rule and rec["window_pad_s"] == rule["pad_s"]
    assert rec["pad_rule"]["s_end"] == 340 and rec["pad_rule"]["pad_samples"] > 0


def test_generator_rule_matches_the_base_clip_not_a_constant(model):
    near = _closed_sunk_base(model, last=280)
    far = _closed_sunk_base(model, last=340)
    mk = lambda b: G.FlightGenerator(model, b, feet(), SolverConfig(feet=feet(), pad_s=0.05),
                                     crouch_dofs=("knee_r",), arm_dofs=("shoulder",))
    a, b = mk(near), mk(far)
    assert a.pad_rule["s_end"] == 280 and b.pad_rule["s_end"] == 340
    assert a.pad_rule["pad_s"] < b.pad_rule["pad_s"]
    clean = mk(reference(model, *jump(model)))
    assert clean.pad_rule["pad_s"] == 0.0 and clean.cfg.pad_s == 0.05         # nothing sunk: the config stands
    assert not hasattr(G, "CANDIDATE_PAD_S")                                  # no hand-set constant is left


# ------------------------------------------------------------------ package A2 (issue #100 items 3 and 4)

def test_generator_f07_in_gates_json_is_judged_over_the_span_like_run_json(model, tmp_path):
    """Item 3: with a span that cuts through a sunk episode (deep before it, shallow inside), the F07 row written by
    the generator must equal the run.json number. A generator that called ``measure(..., span=None)`` would judge the
    deep outside part and disagree."""
    Q, flags = jump(model)
    Q = Q.copy()
    Q[240:300, 2] -= 0.012                                                    # sunk deeper, outside the span
    Q[300:401, 2] -= 0.007                                                    # sunk inside the span
    base = reference(model, Q, flags)
    gen = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), max_iter=2, final_iter=2, cxy_rounds=1),
                            crouch_dofs=("knee_r",), arm_dofs=("shoulder",), max_batch=1, span=(300, 400))
    out = gen.run_batch([G.ParamSet(0, {"takeoff_shift": 4}, 0)], tmp_path)
    d = out[0].run_json.parent
    rec = json.loads(out[0].run_json.read_text())
    assert "error" not in rec, rec.get("error")
    pen = rec["stance_penetration"]["output"]
    g = _st(json.loads((d / "gates.json").read_text()))["F07"]
    assert g["value"] == pytest.approx(pen["max_m"], abs=1e-12)
    assert 300 <= g["detail"]["sample"] <= 400 and g["detail"]["sample"] == pen["sample"]
    # not vacuous: over the whole record the same output is deeper, so a span-less call gives another number
    from physanim.reference import Reference600
    whole = _st(ME.measure(model, Reference600.load(d / "ref600.npz"), feet()))["F07"]
    assert whole["value"] > g["value"] + 1e-3, (whole["value"], g["value"])


def two_flight_clip(first=(200, 259), last=(1500, 1559), sunk=(1560, 1600), n=2400, depth=-0.01):
    flags = np.ones((n, 2), bool)
    for a, b in (first, last):
        flags[a:b + 1] = False
    low = np.zeros((n, 2))
    low[sunk[0]:sunk[1] + 1, 0] = depth
    return low, flags


def test_pad_rule_uses_the_last_window_end_when_the_windows_do_not_merge():
    """Item 4: two flights far apart. The rule must read the end of the LAST window (``[-1]``); the end of the first
    window (``[0]``) lies before ``S_end`` and would call the pad unsatisfiable or far too small."""
    low, flags = two_flight_clip()
    r = G.pad_rule(low, flags)
    assert r["s_end"] == 1600 and r["satisfiable"] is True and r["pad_s"] > 0.0
    from physanim.flight.phases import windows as win
    fl = flights(flags, 6)
    assert len(win(fl, len(low), r["pad_samples"], 3)) == 2                  # the windows really are separate
    # the answer is that of the last flight alone: the first flight cannot change it
    low1, flags1 = two_flight_clip(first=(1000, 1059))                        # (still two flights) ...
    solo_flags = np.ones_like(flags)
    solo_flags[1500:1560] = False
    solo = G.pad_rule(low, solo_flags)
    assert solo["pad_samples"] == r["pad_samples"] and solo["pad_s"] == r["pad_s"]
    assert G.pad_rule(low1, flags1)["pad_samples"] == r["pad_samples"]       # windows 1000..1059 and 1500.. do not merge either
