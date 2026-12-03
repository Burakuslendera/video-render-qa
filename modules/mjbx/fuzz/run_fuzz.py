#!/usr/bin/env python3
"""Run every D8 fuzz target for a fixed time and write raw evidence (``d8-evidence/1``, check ``fuzz``). No verdicts.

    python -I run_fuzz.py --out <dir> --seconds 600 [--targets fuzz_npy,...] [--corpus <seed dir>] [--toolchain nightly]

For each target the seed corpus (``seed_corpus.py``) is copied to a fresh working corpus, then
``cargo fuzz run <target> -- -max_total_time=<s> -rss_limit_mb=2048 -timeout=10 -print_final_stats=1`` runs under
libFuzzer with AddressSanitizer, ``debug-assertions`` and overflow checks on (the cargo-fuzz default; ``-O`` is never
passed). ``d8_gate_report.py`` reads ``evidence.json`` and the logs; this script only records the facts:
the log, the exit code, the wall time and the artifact files (crash-, oom-, timeout-, slow-unit-).

Standard library only. Runs at low priority (``nice``) because the machine is shared.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import d8_prov  # noqa: E402
TARGETS = ("fuzz_npy", "fuzz_npz_clip", "fuzz_mjcf_xml", "fuzz_scene_digest", "fuzz_sample_request", "fuzz_blender_schemas",
           "fuzz_core_primitives")


def _cap(argv: list[str], timeout: float = 120.0) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)


def selfcheck_argv(tc: list[str], corpus: Path, seconds: int, art: Path) -> list[str]:
    return ["cargo", *tc, "fuzz", "run", "fuzz_selfcheck", str(corpus), "--", f"-max_total_time={seconds}", "-rss_limit_mb=2048",
            "-timeout=10", f"-artifact_prefix={art}/"]


def target_argv(tc: list[str], name: str, corpus: Path, seconds: int, art: Path, dict_file: str = "", max_len: int = 0) -> list[str]:
    argv = ["cargo", *tc, "fuzz", "run", name, str(corpus), "--", f"-max_total_time={seconds}", "-rss_limit_mb=2048",
            "-timeout=10", "-print_final_stats=1", f"-artifact_prefix={art}/"]
    if dict_file:
        argv.append(f"-dict={dict_file}")
    if max_len:
        argv.append(f"-max_len={max_len}")
    return argv


def run_selfcheck(work: Path, out: Path, tc: list[str], seconds: int) -> dict:
    """Run the planted-bug target: libFuzzer must find the crash and write a crash artifact."""
    art = work / "artifacts" / "fuzz_selfcheck"
    art.mkdir(parents=True, exist_ok=True)
    corpus = work / "corpus" / "fuzz_selfcheck"
    corpus.mkdir(parents=True, exist_ok=True)
    log = out / "fuzz_selfcheck.log"
    argv = selfcheck_argv(tc, corpus, seconds, art)
    t0 = time.monotonic()
    with open(log, "wb") as fh:
        p = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=str(HERE), preexec_fn=lambda: os.nice(10))
    return {"argv": argv, "log": log.name, "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(), "exit": p.returncode,
            "seconds": round(time.monotonic() - t0, 1), "artifacts": sorted(f.name for f in art.iterdir())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--corpus", required=True, help="seed corpus directory (one sub-directory per target)")
    ap.add_argument("--toolchain", default="nightly")
    ap.add_argument("--selfcheck-seconds", type=int, default=300,
                    help="time limit of the planted-bug run; the bug was found after about 113 s, so 300 s is pre-registered headroom")
    ap.add_argument("--dict", default="", help="libFuzzer dictionary file passed to every target")
    ap.add_argument("--max-len", type=int, default=0, help="libFuzzer -max_len (0: libFuzzer default 4096 or the longest seed)")
    ap.add_argument("--work", default="", help="working corpus and artifacts directory (default <out>/work)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work) if a.work else out / "work"
    tc = [f"+{a.toolchain}"] if a.toolchain else []
    code, ver = _cap(["cargo", *tc, "fuzz", "--version"])
    _, rustc = _cap(["rustc", *tc, "-vV"])
    doc: dict = {"schema": "d8-evidence/1", "check": "fuzz", "host": {"system": platform.system(), "machine": platform.machine()},
                 "preflight": {"ok": code == 0 and "nightly" in rustc, "reason": "" if code == 0 and "nightly" in rustc else
                               f"cargo-fuzz or nightly rustc missing ({ver[:80]})"},
                 "versions": {"cargo_fuzz": ver, "rustc": rustc.splitlines()[0] if rustc else ""},
                 "provenance": d8_prov.collect(HERE.parent),
                 "extra": {"seconds_requested": a.seconds, "platform_note": "libFuzzer + AddressSanitizer, x86_64 Linux"},
                 "targets": []}
    if doc["preflight"]["ok"]:
        doc["selfcheck"] = run_selfcheck(work, out, tc, a.selfcheck_seconds)
        print(f"[run_fuzz] selfcheck: {doc['selfcheck']}", flush=True)
        for t in [x for x in a.targets.split(",") if x]:
            corpus = work / "corpus" / t
            art = work / "artifacts" / t
            for d in (corpus, art):
                d.mkdir(parents=True, exist_ok=True)
            seeds = list((Path(a.corpus) / t).glob("*"))
            for s in seeds:
                shutil.copy2(s, corpus / s.name)
            log = out / f"{t}.log"
            argv = target_argv(tc, t, corpus, a.seconds, art, a.dict, a.max_len)
            t0 = time.monotonic()
            with open(log, "wb") as fh:
                p = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=str(HERE),
                                   preexec_fn=lambda: os.nice(10))
            wall = time.monotonic() - t0
            arts = sorted(f.name for f in art.iterdir())
            doc["targets"].append({"name": t, "argv": argv, "exit": p.returncode, "log": log.name, "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(), "wall_seconds": round(wall, 1),
                                   "seed_files": len(seeds), "artifacts": arts, "corpus_files": len(list(corpus.glob("*")))})
            print(f"[run_fuzz] {t}: exit {p.returncode}, {wall:.0f} s, artifacts {arts}", flush=True)
            (out / "evidence.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="ascii")
    (out / "evidence.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main())
