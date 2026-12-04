"""Slide measurement for the pre-registered WK01 threshold (package F4h).

Compares the existing studio slide definition (audit C16 / measure_player T07: contact-point travel per 1/30 s
frame while the foot is planted at both frame ends, p95 <= 2 mm and max <= 5 mm) with WK01 on synthetic walks
with a known injected slide. The T07 definition is re-implemented here on kinematic data (the studio gate
itself needs a physics track record, not a clip). Run: python tests/walk_slide_measure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))

import walk_synth as W  # noqa: E402
from physanim.walk_gates import wk01_stance_slide  # noqa: E402

AMOUNTS_MM = (0, 1, 2, 5, 10, 20)
T07_P95_MM, T07_MAX_MM = 2.0, 5.0


def t07_status(w):
    """The C16 / T07 rule on a kinematic walk at its own frame rate (30 fps): per-frame horizontal travel of a
    planted foot's contact point, frames whose two ends are both planted; PASS iff p95 <= 2 and max <= 5 mm."""
    pos, fl = w["pos"], w["flags"]
    trav = []
    for f in range(2):
        both = fl[1:, f] & fl[:-1, f]
        trav.append(np.linalg.norm(np.diff(pos[:, f, :2], axis=0), axis=1)[both])
    a = np.concatenate(trav) * 1000.0
    p95, mx = round(float(np.percentile(a, 95)), 9), round(float(a.max()), 9)   # same 1e-9 mm rounding as WK01
    return ("PASS" if p95 <= T07_P95_MM and mx <= T07_MAX_MM else "FAIL"), p95, mx


def table(fps=30.0):
    base = W.walk(fps=fps)
    rows = []
    for mode in ("creep", "jump"):
        for mm in AMOUNTS_MM:
            w = W.inject_slide(base, mm, mode)
            st, p95, mx = t07_status(w)
            g = wk01_stance_slide(w["pos"], w["flags"], w["fps"])
            rows.append(dict(mode=mode, mm=mm, t07=st, t07_p95=p95, t07_max=mx, wk01=g["status"], wk01_value=g["value"]))
    return rows


def main():
    print("| mode | injected mm | T07 per-frame (p95 / max mm) | T07 status | WK01 value mm | WK01 status |")
    print("|---|---|---|---|---|---|")
    for r in table():
        print(f"| {r['mode']} | {r['mm']} | {r['t07_p95']:.2f} / {r['t07_max']:.2f} | {r['t07']} | {r['wk01_value']:.3f} | {r['wk01']} |")


if __name__ == "__main__":
    main()
