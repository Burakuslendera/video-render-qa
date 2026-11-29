"""Regenerates golden/kinks_golden.json (run from modules/physanim: ``python tests/make_kinks_golden.py``).

The file is the contract for any port of ``physanim.kinks`` (Rust ``mjbx check X08``): inputs are the CoM track and
the stance flags; outputs are ``a`` (second difference) and ``r`` (distance of the running median from ballistic,
every sample, NaN where undefined), the metric, its frame and the per-flight rows. NaN is stored as null. A port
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

DURATION = 0.8                 # s; hop from 0.2 to 0.6 s


def cases():
    n = len(S.grid(DURATION))
    flags = S.flags_for(n)
    clean = S.through_spline(DURATION)
    slip = S.through_spline(DURATION, key_shift=(12, 0.0015))               # 1.5 mm, key 12 = 0.4 s (mid flight)
    spike = clean.copy()                                                      # velocity step 0.12 m/s at sample 330
    k = np.arange(n)
    spike[:, 0] += 0.12 * np.maximum(0, k - 330) / S.RATE
    short = flags.copy()                                                      # a second, too short flight: 6 samples
    short[20:26, :] = False
    return {"clean_through_spline": (clean, flags), "slip_1p5mm_key12": (slip, flags),
            "clamp_like_velocity_step": (spike, flags), "second_flight_too_short": (clean, short)}


def nan_to_none(x):
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in np.asarray(x)] if np.ndim(x) == 2 \
        else [None if not np.isfinite(v) else float(v) for v in np.asarray(x)]


def build():
    out = {"format": "physanim-kinks-golden", "rev": 1, "tolerance": 1e-9,
           "params": {"rate_hz": 600.0, "gravity": 9.81, "median_win": 5, "min_flight": 12, "threshold": 5.0}, "cases": {}}
    for name, (com, flags) in cases().items():
        kw = dict(out["params"])
        kw["rate_hz"] = float(kw["rate_hz"])
        mf = 6 if name == "second_flight_too_short" else kw["min_flight"]
        kw["min_flight"] = mf
        res = K.com_accel_kink(com, flags, **kw)
        a = K.com_accel(com, kw["rate_hz"])
        m = K.running_median(a, kw["median_win"])
        d = m - np.array([0.0, 0.0, -kw["gravity"]])
        r = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
        out["cases"][name] = {
            "min_flight": mf, "com": [[float(v) for v in row] for row in com], "stance_flags": flags.astype(int).tolist(),
            "a": nan_to_none(a), "r": nan_to_none(r),
            "expect": {"status": res.status, "value": res.value, "frame": res.frame, "raw_value": res.raw_value,
                       "raw_frame": res.raw_frame, "unmeasured_flights": res.unmeasured_flights,
                       "flights": [f.to_dict() for f in res.flights]}}
    return out


if __name__ == "__main__":
    p = HERE / "golden" / "kinks_golden.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(build(), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(p, p.stat().st_size, "bytes")
