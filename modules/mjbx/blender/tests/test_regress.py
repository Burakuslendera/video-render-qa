"""The d1-d5 research experiments, re-run against Blender and compared with the recorded results.

They measure Blender itself (not the bridge), so a Blender update that changes the behaviour the bridge relies on
turns these red. Numeric leaves are compared with a tolerance; d4 holds timings, so only its structure and its
ordering (bulk write faster than per-key insert) are compared. Every comparison records compared/total leaves.
"""
import json
import math
from pathlib import Path

import pytest

from conftest import BRIDGE, record

REG = BRIDGE / "regress"
ATOL = 2e-3          # the recorded files are rounded to 3-4 decimals


def _leaves(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _leaves(x, f"{path}/{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _leaves(x, f"{path}[{i}]")
    else:
        yield path, v


def compare(got, want, atol=ATOL):
    g, w = dict(_leaves(got)), dict(_leaves(want))
    bad = []
    if set(g) != set(w):
        bad.append(("keys", sorted(set(g) ^ set(w))[:10]))
    n = 0
    for k in sorted(set(g) & set(w)):
        a, b = g[k], w[k]
        n += 1
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            if not (math.isclose(a, b, abs_tol=atol) or (math.isnan(a) and math.isnan(b))):
                bad.append((k, a, b))
        elif a != b:
            bad.append((k, a, b))
    return {"compared": n, "total": len(w), "mismatches": bad}


@pytest.mark.parametrize("name", ["d1_quat_flip", "d2_fcurve_handles", "d3_time_euler", "d5_armature"])
def test_regression_matches_the_recorded_run(bl, tmp_path, name):
    out = tmp_path / f"{name}.json"
    bl("-P", str(REG / f"{name}.py"), "--", str(out))
    got = json.loads(out.read_text(encoding="utf-8"))
    want = json.loads((REG / "expected" / f"{name}.json").read_text(encoding="utf-8"))
    r = compare(got, want)
    record(f"regress_{name}", {"compared": r["compared"], "total": r["total"], "mismatches": r["mismatches"][:5],
                               "blender": bl.version})
    assert r["total"] > 0 and r["compared"] == r["total"], r
    assert r["mismatches"] == [], r["mismatches"][:5]


def test_d4_bulk_write_stays_faster_than_per_key_insert(bl, tmp_path):
    out = tmp_path / "d4.json"
    bl("-P", str(REG / "d4_perf.py"), "--", str(out))
    got = json.loads(out.read_text(encoding="utf-8"))
    want = json.loads((REG / "expected" / "d4_perf.json").read_text(encoding="utf-8"))
    assert set(got) == set(want)
    for n, row in got.items():
        assert set(row) == set(want[n]), n
        bulk = row["add+foreach_set+update"]
        others = {k: v for k, v in row.items() if k != "add+foreach_set+update"}
        assert others and all(bulk < v for v in others.values()), (n, row)
    record("regress_d4_perf", {"sizes": sorted(got), "blender": bl.version, "rows": got})
