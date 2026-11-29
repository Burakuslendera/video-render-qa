"""Regenerates golden/kinks_golden.json (run from modules/physanim: ``python tests/make_kinks_golden.py``).

The file is the contract for any port of ``physanim.kinks`` (Rust ``mjbx check X08``): inputs are the CoM track and
the stance flags; outputs are ``a`` (second difference), ``r`` (distance of the running median from ballistic),
``dv`` (velocity change over the median window, m/s) and ``spike`` (single-sample velocity jump, m/s), every sample,
NaN where undefined (null in the file), the three gated terms, the status, the frames and the per-flight rows. NaN is stored as null. A port
must match every number to 1e-9 (absolute) and the integers exactly.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import kinks_synth as S  # noqa: E402
from physanim import kinks as K  # noqa: E402

DURATION = 0.8                 # s
PARAMS = {"rate_hz": 600.0, "gravity": 9.81, "median_win": 5, "min_flight": 12, "edge_guard": 13,
          "threshold": 6.0, "dv_threshold": 0.3, "spike_threshold": 0.5}


def _phase(p):
    return 0.2 + p / S.RATE + 1e-9, 0.6 + ((7 * p) % 20) / S.RATE + 1e-9


def _hop(p, **kw):
    t_to, t_land = _phase(p)
    com = S.through_spline(DURATION, t_to=t_to, t_land=t_land, **kw)
    return com, S.key_flags(len(com), t_to=t_to, t_land=t_land)


def cases():
    n = len(S.grid(DURATION))
    exact = S.flags_for(n)
    base = S.through_spline(DURATION)
    k = np.arange(n)
    step = base.copy()                                                        # clamp-like velocity step 0.12 m/s at 330
    step[:, 0] += 0.12 * np.maximum(0, k - 330) / S.RATE
    big = S.truth(S.grid(DURATION)).copy()                                    # 3 m/s velocity step at sample 240
    big[:, 0] += 3.0 * np.maximum(0, k - 240) / S.RATE
    tele = S.truth(S.grid(DURATION)).copy()                                   # 100 mm one-sample teleport at 240
    tele[240, 0] += 0.1
    short = exact.copy()                                                      # a second, 20-sample flight: not judgeable
    short[20:40, :] = False
    return {"clean_phase0": _hop(0), "clean_phase7": _hop(7), "clean_phase19": _hop(19),
            "slip_2mm_key12": _hop(0, key_shift=(12, 0.002)),
            "clamp_like_velocity_step": (step, exact), "velocity_step_3mps": (big, exact), "teleport_100mm": (tele, exact),
            "second_flight_unjudgeable": (base, short)}


def nan_to_none(x):
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in np.asarray(x)] if np.ndim(x) == 2         else [None if not np.isfinite(v) else float(v) for v in np.asarray(x)]


def build():
    out = {"format": "physanim-kinks-golden", "rev": 2, "tolerance": 1e-9, "params": dict(PARAMS), "cases": {}}
    for name, (com, flags) in cases().items():
        res = K.com_accel_kink(com, flags, **PARAMS)
        rate, g, w = PARAMS["rate_hz"], PARAMS["gravity"], PARAMS["median_win"]
        a = K.com_accel(com, rate)
        bal = np.array([0.0, 0.0, -g])
        r = np.sqrt(((K.running_median(a, w) - bal) ** 2).sum(axis=1))
        dv = np.sqrt((K.window_sum(a - bal, w) ** 2).sum(axis=1)) / rate
        v = K.velocity(com, rate)
        sp = np.sqrt(((v - K.running_median(v, w)) ** 2).sum(axis=1))
        out["cases"][name] = {
            "com": [[float(x) for x in row] for row in com], "stance_flags": flags.astype(int).tolist(),
            "a": nan_to_none(a), "r": nan_to_none(r), "dv": nan_to_none(dv), "spike": nan_to_none(sp),
            "expect": {"status": res.status, "value": res.value, "frame": res.frame, "raw_value": res.raw_value,
                       "raw_frame": res.raw_frame, "unmeasured_flights": res.unmeasured_flights,
                       "failed": res.failed, "terms": res.terms, "flights": [f.to_dict() for f in res.flights]}}
    return out


if __name__ == "__main__":
    p = HERE / "golden" / "kinks_golden.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(build(), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(p, p.stat().st_size, "bytes")
