"""Command line: ``physanim validate | dump-rig | verify | check``.

Exit codes: 0 = PASS (or INFO), 1 = FAIL, 2 = bad input.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def json_safe(x):
    """JSON-compatible copy: NumPy scalars and arrays become Python values, NaN and inf become null."""
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if hasattr(x, "tolist"):
        return json_safe(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _emit(rep: dict, out: str | None) -> None:
    text = json.dumps(json_safe(rep), indent=1, allow_nan=False)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def _validate(a) -> int:
    from .clip import arrays_of, load_clip, validate
    problems = validate(arrays_of(load_clip(a.clip)))
    _emit({"tool": "physanim.validate", "clip": Path(a.clip).stem, "problems": problems,
           "result": "FAIL" if problems else "PASS"}, a.output)
    return 1 if problems else 0


def _dump_rig(a) -> int:
    from .model import dump_rig, load_model
    rig = dump_rig(load_model(a.model), source=Path(a.model).name)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rig, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"bodies {len(rig['bodies'])} joints {len(rig['joints'])} geoms {len(rig['geoms'])} "
          f"sites {len(rig['sites'])} -> {a.out}")
    return 0


def _verify(a) -> int:
    from .verify import verify_files
    rep = verify_files(a.model, a.clip, site=a.site, keys_path=a.keys, tol_mm=a.tol_mm)
    _emit(rep, a.output)
    return 0 if rep["result"] == "PASS" else 1


def _check(a) -> int:
    from .feasibility import check_files
    rep = check_files(a.model, a.clip, a.config)
    _emit(rep, a.output)
    return 1 if rep["result"] == "FAIL" else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="physanim", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("validate", help="check a clip .npz against the format")
    s.add_argument("clip")
    s.add_argument("-o", "--output")
    s.set_defaults(func=_validate)
    s = sub.add_parser("dump-rig", help="write the rig description of an MJCF model for the Blender scripts")
    s.add_argument("model")
    s.add_argument("out")
    s.set_defaults(func=_dump_rig)
    s = sub.add_parser("verify", help="round-trip check of a clip against MuJoCo forward kinematics")
    s.add_argument("model")
    s.add_argument("clip")
    s.add_argument("--site", help="contact site name (default: the clip's metadata 'site'; none: joints only)")
    s.add_argument("--keys", help="key table JSON the clip was made from ({'qpos': [[...]]})")
    s.add_argument("--tol-mm", type=float, default=1.0)  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; verify site tolerance in mm, mirrors verify.DEFAULT_TOL_MM)
    s.add_argument("-o", "--output")
    s.set_defaults(func=_verify)
    s = sub.add_parser("check", help="feasibility metrics (free-floating inverse dynamics)")
    s.add_argument("model")
    s.add_argument("clip")
    s.add_argument("--config", help="JSON check configuration (feet, skips, limits); see docs/FEASIBILITY.md")
    s.add_argument("-o", "--output")
    s.set_defaults(func=_check)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except (OSError, ValueError, KeyError) as e:
        print(f"physanim {a.cmd}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
