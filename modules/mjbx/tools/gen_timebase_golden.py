"""Generate shared A2 timebase and Blender FPS golden JSON files for mjbx-core.

Run from the repository root:
    python modules/mjbx/tools/gen_timebase_golden.py

Produces two deterministic ASCII JSON files under
`modules/mjbx/crates/mjbx-core/tests/golden/`:
  - `timebase_golden.json`: explicit `Fps.frame_to_tick_pos` vectors across all 10
    standard rates plus the SHA-256 digest of the full 1,110,010-case sweep.
  - `blender_fps_252_golden.json`: expected `Fps.from_blender` results for the 252
    Blender-stored pairs in `blender_fps_252_source.json` (a Blender 5.3.0 readback
    capture), plus rejection error cases.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "modules" / "motion_archive" / "src"))
sys.path.insert(0, str(ROOT / "python" / "src"))

from motion_archive.errors import UsageError  # noqa: E402
from motion_archive.timebase import Fps  # noqa: E402

GOLDEN_DIR = ROOT / "modules" / "mjbx" / "crates" / "mjbx-core" / "tests" / "golden"
TIMEBASE_OUT = GOLDEN_DIR / "timebase_golden.json"
BLENDER_FPS_OUT = GOLDEN_DIR / "blender_fps_252_golden.json"

MASK64 = 0xFFFFFFFFFFFFFFFF
SWEEP_SEED = 20261202
POS_MIN = 0
POS_MAX = 100_000
NEG_MIN = -1000
NEG_MAX = -1
RAND_COUNT = 10_000
RAND_MAX = 1 << 40

RATES: list[tuple[int, int]] = [
    (24, 1),
    (25, 1),
    (30, 1),
    (50, 1),
    (60, 1),
    (120, 1),
    (24000, 1001),
    (30000, 1001),
    (60000, 1001),
    (120000, 1001),
]

BLENDER_SOURCE = GOLDEN_DIR / "blender_fps_252_source.json"

BLENDER_ERROR_CASES: list[tuple[int, float]] = [
    (0, 1.0),
    (30, 0.0),
    (30, -1.0),
    (30, 1.0 + 2.0**-23),
    (30, 1.0e7),
    (4000000000, 0.001),
    (30, 9.999999747378752e-06),  # the value Blender stores after clamping 0.0, -1.0 or 1e-9 (issue 49)
]


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return state, z


def generate_rand_ks(seed: int, count: int, max_val: int) -> list[int]:
    state = seed & MASK64
    mod = max_val + 1
    out: list[int] = []
    for _ in range(count):
        state, z = splitmix64_next(state)
        out.append(z % mod)
    return out


def build_timebase_doc() -> dict[str, object]:
    rand_ks = generate_rand_ks(SWEEP_SEED, RAND_COUNT, RAND_MAX)
    explicit_ks: list[int] = (
        list(range(-20, 21))
        + [-1000, -999, -501, -500, -101, -100, -51, -50, -49]
        + [49, 50, 51, 99, 100, 101, 500, 1000, 99999, 100000]
        + rand_ks[:20]
        + [RAND_MAX]
    )
    assert len(explicit_ks) == 81

    vectors: list[list[int]] = []
    for num, den in RATES:
        fps = Fps(num, den)
        for k in explicit_ks:
            floor, rem, div = fps.frame_to_tick_pos(k)
            vectors.append([num, den, k, floor, rem, div])
    assert len(vectors) == len(RATES) * 81

    pack_row = struct.Struct("<IIqqII").pack
    hasher = hashlib.sha256()
    total_cases = 0
    for num, den in RATES:
        fps = Fps(num, den)
        for k in range(POS_MIN, POS_MAX + 1):
            floor, rem, div = fps.frame_to_tick_pos(k)
            hasher.update(pack_row(num, den, k, floor, rem, div))
            total_cases += 1
        for k in rand_ks:
            floor, rem, div = fps.frame_to_tick_pos(k)
            hasher.update(pack_row(num, den, k, floor, rem, div))
            total_cases += 1
        for k in range(NEG_MIN, NEG_MAX + 1):
            floor, rem, div = fps.frame_to_tick_pos(k)
            hasher.update(pack_row(num, den, k, floor, rem, div))
            total_cases += 1

    expected_total = len(RATES) * ((POS_MAX - POS_MIN + 1) + RAND_COUNT + (NEG_MAX - NEG_MIN + 1))
    assert total_cases == expected_total == 1_110_010

    return {
        "format": "mjbx-timebase-golden",
        "rev": 1,
        "rates": [[num, den] for num, den in RATES],
        "vectors": vectors,
        "sweep": {
            "seed": SWEEP_SEED,
            "pos_min": POS_MIN,
            "pos_max": POS_MAX,
            "neg_min": NEG_MIN,
            "neg_max": NEG_MAX,
            "rand_count": RAND_COUNT,
            "rand_max": RAND_MAX,
            "total_cases": total_cases,
            "sha256": hasher.hexdigest(),
        },
    }


def build_blender_fps_doc() -> dict[str, object]:
    """Expected values for the 252 Blender-stored (fps, fps_base) pairs of the contract (m3, A2.12).

    The pair list is the committed source file (a Blender 5.3.0 readback capture); expected values come
    from the Python mirror. Rust and Python tests then compare against this file with zero difference.
    """
    source = json.loads(BLENDER_SOURCE.read_text(encoding="ascii"))
    assert len(source["pairs"]) == 252
    pairs: list[dict[str, object]] = []
    for p in source["pairs"]:
        fps_val, base_stored = int(p["fps"]), float(p["stored"])
        f, approx = Fps.from_blender(fps_val, base_stored)
        pairs.append(
            {
                "fps": fps_val,
                "fps_base": base_stored,
                "num": f.num,
                "den": f.den,
                "approx": approx,
            }
        )
    assert len(pairs) == 252

    error_cases: list[dict[str, object]] = []
    for fps_val, base_val in BLENDER_ERROR_CASES:
        try:
            Fps.from_blender(fps_val, base_val)
        except UsageError:
            error_cases.append({"fps": fps_val, "fps_base": base_val})
        else:
            raise AssertionError(f"Expected error for fps={fps_val}, fps_base={base_val!r}")

    return {
        "format": "mjbx-blender-fps-252-golden",
        "rev": 1,
        "pairs": pairs,
        "error_cases": error_cases,
    }


def write_json(path: Path, doc: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=None, separators=(",", ":"), ensure_ascii=True) + "\n"
    path.write_text(text, encoding="ascii", newline="\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"wrote {path.name}: {path.stat().st_size} bytes, sha256={digest}")


def main() -> None:
    timebase_doc = build_timebase_doc()
    blender_doc = build_blender_fps_doc()
    write_json(TIMEBASE_OUT, timebase_doc)
    write_json(BLENDER_FPS_OUT, blender_doc)
    print(f"sweep sha256: {timebase_doc['sweep']['sha256']}")


if __name__ == "__main__":
    main()
