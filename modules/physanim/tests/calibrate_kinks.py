"""Calibration of the C35 thresholds on clean synthetic hops (run from modules/physanim: ``python tests/calibrate_kinks.py``).

20 take-off phases (the physical take-off moves one 600 Hz sample at a time across one 30 fps key interval) x a
different landing phase each, put through the 30 fps spline with nearest-key stance flags (the clip pipeline), plus a
1.5 mm / 2 mm key slip in the middle of the flight. Prints the per-term statistics and the threshold formula
``max(p95 + 1, 1.2 max)``. The 6 real clean references (``REAL_CLEAN``, measured through the studio tracker's reference with the final code,
2026-11-29) are added to the accel statistics.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import kinks_synth as S  # noqa: E402
from physanim import kinks as K  # noqa: E402

DURATION = 0.8
PHASES = range(20)
# Real clean references (optimised or ballistically authored), peak accel / dv / spike of the final definition.
REAL_CLEAN = {                       # name: (accel m/s^2, dv m/s, spike m/s)
    "c1_ballistic_r1": (3.055, 0.0250, 0.0023), "serve": (4.943, 0.0617, 0.0173), "split_step": (0.115, 0.0010, 0.00001),
    "run_forward_3p3": (1.847, 0.0150, 0.0060), "shuffle_left_opt_k26f": (0.676, 0.0055, 0.00015),
    "shuffle_right_opt_k26f": (0.564, 0.0046, 0.00022)}
SLIP_CURVE = (1.0, 1.5, 2.0)         # mm


def threshold_formula(values):
    """max(p95 + 1, 1.2 * max) of the clean set (m/s^2): the rule behind FAIL_ABOVE."""
    st = stats(values)
    return max(st["p95"] + 1.0, 1.2 * st["max"])


def phase_times(p):
    return 0.2 + p / S.RATE + 1e-9, 0.6 + ((7 * p) % 20) / S.RATE + 1e-9


def run(p, slip=None, guard=K.EDGE_GUARD):
    t_to, t_land = phase_times(p)
    com = S.through_spline(DURATION, key_shift=slip, t_to=t_to, t_land=t_land)
    flags = S.key_flags(len(com), t_to=t_to, t_land=t_land)
    return K.com_accel_kink(com, flags, edge_guard=guard)


def stats(x):
    x = np.asarray(x, float)
    return dict(p50=np.percentile(x, 50), p90=np.percentile(x, 90), p95=np.percentile(x, 95), max=x.max())


if __name__ == "__main__":
    guard = int(sys.argv[1]) if len(sys.argv) > 1 else K.EDGE_GUARD
    rows = [run(p, guard=guard) for p in PHASES]
    for term, key in (("accel (m/s^2)", "accel"), ("dv (m/s)", "dv"), ("spike (m/s)", "spike")):
        v = [r.terms[key]["value"] for r in rows]
        st = stats(v)
        print(f"{term:14s}" + "  ".join(f"{k} {x:.4f}" for k, x in st.items())
              + f"   formula max(p95+1, 1.2max) = {max(st['p95'] + 1, 1.2 * st['max']):.3f}")
    clean = [r.terms["accel"]["value"] for r in rows] + [v[0] for v in REAL_CLEAN.values()]
    st = stats(clean)
    print(f"clean set (20 phases + {len(REAL_CLEAN)} real): n {len(clean)}  " + "  ".join(f"{k} {x:.3f}" for k, x in st.items())
          + f"  -> max(p95 + 1, 1.2 max) = {threshold_formula(clean):.3f}  (FAIL_ABOVE {K.FAIL_ABOVE})")
    print("real dv max %.4f  spike max %.5f" % (max(v[1] for v in REAL_CLEAN.values()), max(v[2] for v in REAL_CLEAN.values())))
    print("per phase accel:", " ".join(f"{r.terms['accel']['value']:.2f}" for r in rows))
    for mm in SLIP_CURVE:
        vals = [run(p, slip=(12, mm / 1000), guard=guard).value for p in PHASES]
        print(f"{mm} mm slip: min {min(vals):.2f}  median {np.median(vals):.2f}  max {max(vals):.2f}")
