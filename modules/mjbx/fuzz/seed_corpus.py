#!/usr/bin/env python3
"""Seed corpus of the D8 fuzz targets, made only from files and writers of this repository.

    python -I seed_corpus.py --out <corpus-dir> [--seed-gen-dir <dir made by `cargo run --example seed_gen`>]

* `.npy` members of every fixture `.npz` -> `fuzz_npy`; the whole fixtures -> `fuzz_npz_clip` (framed with the sidecar
  of the same name when there is one);
* every MJCF document found in a Rust source or test of `modules/mjbx` (`<mujoco ...>` string literals) -> `fuzz_mjcf_xml`;
* fixture JSON files -> `fuzz_scene_digest` and `fuzz_blender_schemas`, digest documents from the golden files;
* files written by `examples/seed_gen.rs` (clip, plan, rig, read-back, sample request) are copied in.

Standard library only. A seed is a plain file named by the sha1 of its content, so the run is repeatable.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # modules/mjbx
FIXTURES = ROOT / "crates" / "mjbx-io" / "tests" / "fixtures"
TARGETS = ("fuzz_npy", "fuzz_npz_clip", "fuzz_mjcf_xml", "fuzz_scene_digest", "fuzz_sample_request", "fuzz_blender_schemas",
           "fuzz_core_primitives")
MJCF_RE = re.compile(r'r(#*)"(\s*<mujoco.*?</mujoco>\s*)"\1', re.S)


def put(out: Path, target: str, data: bytes, counts: dict[str, int]) -> None:
    d = out / target
    d.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha1(data).hexdigest()
    if not (d / name).exists():
        (d / name).write_bytes(data)
        counts[target] = counts.get(target, 0) + 1


def framed(head: bytes, body: bytes) -> bytes:
    return len(head).to_bytes(2, "big") + head + body


def digests_in(obj: object, found: list) -> None:
    if isinstance(obj, dict):
        if obj.get("format") == "physanim-model-digest":
            found.append(obj)
        for v in obj.values():
            digests_in(v, found)
    elif isinstance(obj, list):
        for v in obj:
            digests_in(v, found)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-gen-dir", default="")
    a = ap.parse_args()
    out = Path(a.out)
    counts: dict[str, int] = {}
    for npz in sorted(FIXTURES.glob("*.npz")):
        raw = npz.read_bytes()
        side = next((p for p in (npz.with_suffix(".json"),) if p.exists()), None)
        put(out, "fuzz_npz_clip", framed(side.read_bytes() if side else b"", raw), counts)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for info in z.infolist():
                if info.filename.endswith(".npy"):
                    put(out, "fuzz_npy", z.read(info), counts)
    for js in sorted(FIXTURES.glob("*.json")):
        put(out, "fuzz_scene_digest", js.read_bytes(), counts)
        put(out, "fuzz_blender_schemas", js.read_bytes(), counts)
    for src in sorted(ROOT.glob("crates/**/*.rs")):
        for m in MJCF_RE.finditer(src.read_text(encoding="utf-8", errors="replace")):
            put(out, "fuzz_mjcf_xml", m.group(2).strip().encode("utf-8"), counts)
    found: list = []
    for g in sorted((ROOT / "crates").glob("**/golden/*.json")):
        try:
            digests_in(json.loads(g.read_text(encoding="utf-8")), found)
        except ValueError:
            continue
    for d in found[:40]:
        put(out, "fuzz_scene_digest", json.dumps(d, separators=(",", ":")).encode("ascii"), counts)
    if a.seed_gen_dir:
        for t in TARGETS:
            for f in sorted((Path(a.seed_gen_dir) / t).glob("*")):
                put(out, t, f.read_bytes(), counts)
    # a few bytes for the numeric target (the generic structure is found by the fuzzer, not by a fixture)
    put(out, "fuzz_core_primitives", bytes(range(256)) * 2, counts)
    for t in TARGETS:
        print(f"{t}: {len(list((out / t).glob('*'))) if (out / t).exists() else 0} seeds")
    empty = [t for t in TARGETS if not (out / t).exists() or not any((out / t).iterdir())]
    if empty:
        print("EMPTY seed sets: " + ", ".join(empty), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
