"""Load an `mjbx-sample` result through the Python `Reference600` contract.

    python -I modules/mjbx/tools/sample_contract_check.py <sampled.json> [--save <out.ref600.npz>]

<sampled.json> is what `cargo run -p mjbx-sample --example sample_json` writes. The script builds a
`physanim.reference.Reference600` from it, calls `validate()`, saves it, loads it back (bit-for-bit array
comparison), and checks that the touchdown / take-off events equal `events_from_contact` on the same flags.
It prints one JSON line with what it checked. It is a test tool, not a gate: exit 0 when every check holds,
1 on a contract violation or mismatch (message on stderr), 2 on usage or file errors.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "physanim" / "src"))

import numpy as np  # noqa: E402

from physanim.reference import (Reference600, ReferenceError, events_from_contact)  # noqa: E402


def matrix(m, dtype=np.float64):
    a = np.asarray(m["data"], dtype=dtype)
    if a.size != m["rows"] * m["cols"]:
        raise ReferenceError(f"matrix has {a.size} values for {m['rows']} x {m['cols']}")
    return np.ascontiguousarray(a.reshape(m["rows"], m["cols"]))


def build(doc: dict) -> Reference600:
    return Reference600(
        t0=float(doc["t0"]), q=matrix(doc["q"]), qvel=matrix(doc["qvel"]), qacc=matrix(doc["qacc"]),
        contact_flags=matrix(doc["contact_flags"], np.bool_), contact_names=tuple(doc["contact_names"]),
        events=[dict(e) for e in doc["events"]], meta=doc["meta"],
        clamped=matrix(doc["clamped"], np.bool_),
        key_mask=np.ascontiguousarray(np.asarray(doc["key_mask"], np.bool_)),
        strict_mask=np.ascontiguousarray(np.asarray(doc["strict_mask"], np.bool_)))


def check(doc: dict, save: Path | None) -> dict:
    ref = build(doc).validate()
    with tempfile.TemporaryDirectory() as tmp:
        path = ref.save(save if save is not None else Path(tmp) / "sampled.ref600.npz")
        back = Reference600.load(path)
        for name in ("q", "qvel", "qacc", "contact_flags", "clamped", "key_mask", "strict_mask"):
            a, b = getattr(ref, name), getattr(back, name)
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ReferenceError(f"{name} changed in the save / load round trip")
        if back.events != ref.events or back.meta != ref.meta or back.t0 != ref.t0:
            raise ReferenceError("events / meta / t0 changed in the save / load round trip")
    phase = [e for e in ref.events if e["kind"].split(":")[0] in ("takeoff", "touchdown")]
    want = events_from_contact(ref.contact_flags, ref.contact_names, ref.t0)
    if phase != want:
        raise ReferenceError(f"phase events differ from events_from_contact: {phase[:3]} vs {want[:3]}")
    return {"valid": True, "n": ref.n, "nq": int(ref.q.shape[1]), "events": len(ref.events),
            "phase_events": len(phase), "key_mask": int(ref.key_mask.sum()), "strict_mask": int(ref.strict_mask.sum()),
            "clamped": int(ref.clamped.sum()), "spline": ref.meta["spline"], "saved": str(path) if save else None}


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 3) or (len(argv) == 3 and argv[1] != "--save"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        doc = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"cannot read {argv[0]}: {exc}", file=sys.stderr)
        return 2
    try:
        out = check(doc, Path(argv[2]) if len(argv) == 3 else None)
    except (ReferenceError, KeyError, TypeError, ValueError) as exc:
        print(f"contract violation: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
