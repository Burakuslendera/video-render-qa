"""Batch generation: perturbations, the Generator-shaped API, the sweep filter and the diversity selection."""
import json
from pathlib import Path

import numpy as np
import pytest

from flight_toy import feet, jump, reference
from physanim.flight import generate as G
from physanim.flight import sweep as SW
from physanim.flight import warp as W
from physanim.flight.measure import GATE_IDS, gate
from physanim.flight.phases import flights, windows


# ------------------------------------------------------------------ perturbations

def test_perturb_shift_scale_and_feet(model):
    Q, flags = jump(model)
    base = reference(model, Q, flags)
    p = G.Perturbation(takeoff_shift=5, flight_scale=0.8, crouch=1.1, arm_phase=10)
    q, fl, qf = G.perturb(model, base, p, crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",))
    (f0,), (f1,) = flights(flags), flights(fl)
    assert f1.n_air == round(f0.n_air * 0.8)
    assert f1.a == f0.a + 5 - (f1.n_air - f0.n_air) // 2
    wins = windows([f1], base.n, 90, 3)
    tau = W.build_time_warp(base.n, [f0], [f1], wins, edge=3, inset=2)
    q_warped = W.resample_q(model, base.q, tau)
    # a sample that became stance tracks the time-warped motion and exact flight-end knot
    k = f1.b + 1
    assert not flags[k].any() and fl[k].all()
    assert np.allclose(qf[0, f1.b], base.q[f0.b], atol=1e-12)
    assert np.allclose(qf[0, k], q_warped[k], atol=1e-12)
    assert np.allclose(qf[0, k], base.q[f0.b + 1], atol=5e-3)
    # crouch scales the knee by the C2 envelope product (60-sample ramps in an 86-sample pad: the weight never
    # reaches 1 this close to the flight, 0.43 mean over the stance of a window, see FLIGHT_SOLVER.md); the old
    # x1.1 at full weight was the raised-cosine ramp of 30 samples, which the solver could not follow.
    kn = 7 + [model.joint(j).name for j in range(1, model.njnt)].index("knee_r")
    w = W.stance_envelope(base.n, fl, 60) * W.window_envelope(base.n, wins, 60, edge=3, inset=2)
    km = f1.a - 40                                # inside the window, away from both ends
    assert 0.3 < w[km] < 0.7                      # pinned: the documented effective strength
    assert q[km, kn] == pytest.approx(Q[km, kn] * (1.0 + 0.1 * w[km]))
    assert q[km, kn] == pytest.approx(q_warped[km, kn] * (1.0 + 0.1 * w[km]))
    assert q[f1.a - 1, kn] == pytest.approx(q_warped[f1.a - 1, kn], rel=0.02)
    # outside the solve window the motion is the base motion
    lo = f1.a - 1 - 90
    assert np.array_equal(q[:lo + 3], Q[:lo + 3])


def test_perturbation_guards():
    for bad in ({"flight_scale": "nan"}, {"crouch": "3.0"}, {"takeoff_shift": 500}, {"unknown_axis": 1}):
        with pytest.raises(ValueError):
            G.Perturbation.of(bad)


def test_fast_lane_params_are_deterministic():
    a, b = G.fast_lane_params(20, 0), G.fast_lane_params(20, 0)
    assert [p.values for p in a] == [p.values for p in b] and len({p.index for p in a}) == 20
    for p in a:
        assert -20 <= p.values["takeoff_shift"] <= 20 and 0.85 <= float(p.values["flight_scale"]) <= 1.15


# ------------------------------------------------------------------ grid / selection

def test_grid_subsample_deterministic():
    axes = [G.Axis("a", [0, 1, 2, 3]), G.Axis("b", ["0.5", "1.0", "1.5", "2.0"]), G.Axis("c", [0, 1, 2, 3, 4])]
    g1, g2 = SW.grid(axes, 16, 7), SW.grid(axes, 16, 7)
    assert [p.values for p in g1] == [p.values for p in g2] and len(g1) == 16
    assert len({json.dumps(p.values, sort_keys=True) for p in g1}) == 16
    assert len(SW.grid(axes[:1], 64, 0)) == 4


def test_gonzalez_farthest_point_and_ties():
    Z = {0: np.array([0.0]), 1: np.array([1.0]), 2: np.array([10.0]), 3: np.array([-10.0]), 4: np.array([10.0])}
    order = SW.gonzalez(Z, [0, 1, 2, 3, 4], key=lambda i: i, n=3)
    assert order == [0, 2, 3]                     # 2 and 4 tie at distance 10: the smaller index


class _Stub:
    """Generator double: descriptors from the params, gates written by the test (``verdicts``)."""
    name, version, needs_gpu, max_batch, budget_s = "stub", "0", False, 3, 10
    niche = [("x", 2), ("y", 2)]

    def __init__(self, verdicts, drop=None, no_gates=(), desc=None, axes=None):
        self.verdicts, self.drop, self.no_gates, self.desc, self._axes = verdicts, drop, set(no_gates), desc, axes

    def axes(self, slot):
        return self._axes or [G.Axis("x", [0, 1, 2, 3]), G.Axis("y", [0, 1])]

    def run_batch(self, params, out_dir):
        out = []
        for p in params:
            if p.index == self.drop:
                continue
            d = Path(out_dir) / f"{p.index:04d}"
            d.mkdir(parents=True, exist_ok=True)
            st = self.verdicts.get(p.index, "PASS")
            doc = {"gates": [gate(i, i, st if i == "F02" else "PASS", 1.0) for i in GATE_IDS]}
            if p.index not in self.no_gates:
                (d / "gates.json").write_text(json.dumps(doc))
            (d / "l1.json").write_text(json.dumps(p.values))
            out.append(G.Generated(p.index, d / "l1.json", {}, None, [], "0.1"))
        return out

    def descriptors(self, l1):
        v = json.loads(Path(l1).read_text())
        if self.desc is not None:
            return self.desc(v)
        return {"x": float(v["x"]), "y": float(v["y"]), "const": 1.0}

    def quality(self, l1, gates):
        return None


def test_sweep_filters_selects_and_records(tmp_path):
    res = SW.run_sweep(_Stub({1: "FAIL", 2: "NOTM", 5: "WARN"}), None, tmp_path, k=8, n_show=4)
    rec = res["recipe"]
    assert rec["schema"] == "sweep/1" and rec["k"] == 8 and len(rec["rows"]) == 8
    assert 1 not in res["survivors"] and 2 not in res["survivors"] and 5 in res["survivors"]
    assert set(res["shown"]) <= set(res["survivors"]) and len(res["shown"]) == 4
    assert rec["dropped_dims"] == ["const"]
    cells = {tuple(r["niche_cell"]) for r in rec["rows"] if r["rank"] is not None}
    assert len(cells) == len(res["shown"])        # one representative per niche cell
    assert all(isinstance(v, str) for r in rec["rows"] for v in r["descriptors"].values())


def test_sweep_accounting_error(tmp_path):
    with pytest.raises(AssertionError):
        SW.run_sweep(_Stub({}, drop=3), None, tmp_path, k=8)


def test_run_batch_failures_are_reported_not_dropped(model, tmp_path):
    from physanim.flight import SolverConfig
    Q, flags = jump(model)
    base = reference(model, Q, flags)
    gen = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), max_iter=1, final_iter=1, cxy_rounds=1),
                            crouch_dofs=("knee_r",), arm_dofs=("shoulder",), max_batch=2)
    ps = [G.ParamSet(0, {"takeoff_shift": 400}, 0), G.ParamSet(1, {"flight_scale": "0.01"}, 0)]
    out = gen.run_batch(ps, tmp_path)
    assert [g.index for g in out] == [0, 1] and all(g.l1 is None for g in out)
    with pytest.raises(ValueError):
        gen.run_batch(ps + [G.ParamSet(2, {}, 0)], tmp_path)          # above max_batch


def test_run_batch_records_what_was_applied_and_refuses_what_cannot_be_warped(model, tmp_path, monkeypatch):
    """run.json carries the applied perturbation (warp kind and join errors, clamp counts, crouch weight); a
    candidate whose C2 warp does not exist is an error with a reason, never a weaker warp that gets solved.
    The toy base has no sunk sole, so the pad rule adds nothing and the pad is the config's: the refusal is
    exercised with the 0.2 s pad (the test is about the refusal path, not about the pad value)."""
    import json
    from physanim.flight import SolverConfig
    Q, flags = jump(model)
    base = reference(model, Q, flags)
    gen = G.FlightGenerator(model, base, feet(), SolverConfig(feet=feet(), pad_s=0.2, max_iter=1, final_iter=1, cxy_rounds=1),
                            crouch_dofs=("knee_r",), arm_dofs=("shoulder",), max_batch=2)
    ps = [G.ParamSet(0, {"takeoff_shift": 12, "flight_scale": "0.9", "crouch": "1.1", "arm_phase": 10}, 0),
          G.ParamSet(1, {"takeoff_shift": 40, "flight_scale": "0.5", "crouch": "1.1", "arm_phase": -40}, 0)]
    out = gen.run_batch(ps, tmp_path)
    ok = json.loads(out[0].run_json.read_text())
    pert = ok["perturbation"]
    assert pert["warp"]["kind"] == "c2_bspline" and pert["warp"]["min_dtau"] > 0.0 and pert["warp"]["d1_join_err"] < 4e-4
    assert pert["crouch"]["blend"] == 60 and pert["crouch"]["mean_stance_weight"] > 0.0
    assert pert["arm"]["max_delay_samples"] == 10.0
    assert 0.0 < pert["warp"]["min_arm_dtau"] < 1.0 and "min_arm_dtau" in pert["warp"]
    assert set(pert["clamp"]) == {"resample", "crouch", "arm"}
    bad = json.loads(out[1].run_json.read_text())
    assert out[1].l1 is None and "PhaseError" in bad["error"]


def test_sweep_without_gate_document_is_notm(tmp_path):
    """An L1 without its gates.json is not measured: NOTM, never a survivor (audit M4)."""
    res = SW.run_sweep(_Stub({}, no_gates=(3,)), None, tmp_path, k=8, n_show=4)
    row = {r["i"]: r for r in res["recipe"]["rows"]}[3]
    assert row["verdict"] == "NOTM" and 3 not in res["survivors"]


def test_sweep_shows_every_survivor_when_fewer_than_requested(tmp_path):
    """AKIS 4.5: with no more survivors than n_show every survivor is shown, even in one niche cell, and the
    shortfall is reported (audit M3)."""
    axes = [G.Axis("x", [0, 1, 2]), G.Axis("y", [0])]
    stub = _Stub({}, axes=axes, desc=lambda v: {"x": 0.0, "y": 0.0, "z": float(v["x"])})   # one niche cell
    res = SW.run_sweep(stub, None, tmp_path, k=3, n_show=5)
    assert sorted(res["shown"]) == sorted(res["survivors"]) == [0, 1, 2]
    sel = res["selection"]
    assert sel == {"n_requested": 5, "n_survivors": 3, "n_shown": 3, "shortfall": 2}
    assert res["recipe"]["selection"] == sel


def test_sweep_fills_from_other_survivors_when_cells_are_few(tmp_path):
    """More survivors than n_show but fewer niche cells: still n_show shown, no shortfall."""
    stub = _Stub({}, desc=lambda v: {"x": 0.0, "y": float(v["y"]), "z": float(v["x"])})       # two cells
    res = SW.run_sweep(stub, None, tmp_path, k=8, n_show=4)
    assert len(res["shown"]) == 4 and res["selection"]["shortfall"] == 0
    assert len(set(res["shown"])) == 4 and set(res["shown"]) <= set(res["survivors"])


def test_sweep_recipe_records_explicit_params_and_unknown_provenance(tmp_path, monkeypatch):
    ps = [G.ParamSet(0, {"x": 2, "y": 1}, 7), G.ParamSet(1, {"x": 3, "y": 0}, 7)]
    rec = SW.run_sweep(_Stub({}), None, tmp_path, n_show=2, params=ps)["recipe"]
    assert rec["params_source"] == "explicit" and rec["axes"] is None and rec["seed"] is None
    assert rec["params"] == [{"i": 0, "values": {"x": 2, "y": 1}, "seed": 7}, {"i": 1, "values": {"x": 3, "y": 0}, "seed": 7}]
    rec_grid = SW.run_sweep(_Stub({}), None, tmp_path / "g", k=8, n_show=2)["recipe"]
    assert rec_grid["params_source"] == "grid" and rec_grid["params"] is None and rec_grid["axes"]
    # git cannot tell: the state is "unknown", never a guessed clean checkout
    assert SW._engine_rev(tmp_path / "nofile.py") == {"commit": None, "dirty": "unknown"}
    import subprocess

    def fail(*a, **k):
        raise OSError("no git")
    monkeypatch.setattr(subprocess, "run", fail)
    assert SW._engine_rev(Path(SW.__file__)) == {"commit": None, "dirty": "unknown"}


def test_generator_rejects_a_flightless_base(model):
    """No flight in the base: every variant would be a solver skip, so the generator refuses it (audit M2)."""
    from physanim.flight import SolverConfig
    Q, _ = jump(model, hump=0.0)
    flags = np.ones((len(Q), 2), bool)
    with pytest.raises(ValueError, match="no flight"):
        G.FlightGenerator(model, reference(model, Q, flags), feet(), SolverConfig(feet=feet()),
                          crouch_dofs=("knee_r",), arm_dofs=("shoulder",))


@pytest.mark.parametrize("bad", ["maybe", "KALDI", "fail", " FAIL", "pass", "", None, 5])
def test_sweep_unreadable_status_is_never_a_survivor(tmp_path, bad):
    """gates.json is external input: a status outside the six words is NOTM (a FAIL elsewhere still wins), not PASS."""
    res = SW.run_sweep(_Stub({1: bad}), None, tmp_path, k=8, n_show=4)
    row = {r["i"]: r for r in res["recipe"]["rows"]}[1]
    assert row["verdict"] == "NOTM" and 1 not in res["survivors"] and 1 not in res["shown"]


@pytest.mark.parametrize("text", ['{"gates": "PASS"}', '{"gates": [1]}', '{"gates": [{"id": "F01", "status": "PASS"}',
                                  '{"gates": [{"id": "F01", "status": "FAIL", "status": "PASS"}]}',
                                  '{"gates": [{"id": "F01", "status": "PASS", "value": NaN}]}', "[]", "null",
                                  "[" * 5000 + "]" * 5000])
def test_sweep_malformed_gate_file_is_notm(tmp_path, text):
    assert SW._judge(None) == "NOTM"
    p = tmp_path / "gates.json"
    p.write_text(text)
    assert SW._read_gate_doc(p) is None


def test_sweep_judge_fail_beats_unreadable_and_keeps_known_verdicts():
    doc = lambda *st: {"gates": [{"id": f"F0{i}", "status": s} for i, s in enumerate(st)]}
    assert SW._judge(doc("maybe", "FAIL")) == "FAIL"
    assert SW._judge(doc("PASS", "WARN")) == "WARN" and SW._judge(doc("PASS", "PASS")) == "PASS"
    assert SW._judge(doc("PASS", "NOTM")) == "NOTM" and SW._judge(doc()) == "NOTM"
