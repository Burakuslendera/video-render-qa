#!/usr/bin/env python3
"""d8_san.py: run one sanitizer-family check of package D8 and write raw evidence. It decides nothing.

The verdicts (PASS, FAIL, NOTM) are made by ``d8_gate_report.py`` from the evidence written here, so that every
decision lives in one tested place. This runner only records facts: which command ran, its exit code, its log.

    python -I d8_san.py asan-win   --out <dir>     AddressSanitizer on Windows MSVC (nightly)
    python -I d8_san.py asan-linux --out <dir>     AddressSanitizer + LeakSanitizer on Linux (nightly)
    python -I d8_san.py valgrind   --out <dir>     Valgrind memcheck on Linux (stable, no instrumentation)
    python -I d8_san.py miri       --out <dir>     Miri on a pure-Rust crate (default: mjbx-core)

Every mode first runs a SELFCHECK (a crate with a deliberate bug of each class the tool claims to catch) and only
then the workspace. If the preflight fails, or a selfcheck step is not reported by the tool, the workspace step is
recorded as skipped: a tool that has not been shown to see the bug class says nothing about a clean workspace.

The Rust toolchain environment (``RUSTUP_HOME``, ``CARGO_HOME``, ``CARGO_TARGET_DIR_BASE``, ``MIRI_SYSROOT``) is
the caller's: source the shared devTools ``env`` script first. Nothing is written to the user profile.

Standard library only. Output: ``<out>/evidence.json`` (``d8-evidence/1``) and one ``<step>.log`` per step.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d8_prov  # noqa: E402

SCHEMA = "d8-evidence/1"
HERE = Path(__file__).resolve().parent
MJBX = HERE.parent  # modules/mjbx
WIN_TARGET = "x86_64-pc-windows-msvc"
LINUX_TARGET = "x86_64-unknown-linux-gnu"

# bug class -> selfcheck test name (crate tools/asan_selfcheck)
ASAN_CLASSES = {"heap_overflow": "heap_overflow", "stack_overflow": "stack_overflow", "use_after_free": "use_after_free"}
LSAN_CLASSES = {**ASAN_CLASSES, "memory_leak": "memory_leak"}
VALGRIND_CLASSES = {"heap_overflow": "heap_overflow", "use_after_free": "use_after_free", "memory_leak": "memory_leak"}
MIRI_CLASSES = {"ub_out_of_bounds": "ub_out_of_bounds", "ub_use_after_free": "ub_use_after_free", "ub_aliasing": "ub_aliasing"}

VALGRIND_FLAGS = ["--error-exitcode=99", "--leak-check=full", "--show-leak-kinds=definite,indirect",
                  "--errors-for-leak-kinds=definite,indirect", "--track-origins=yes", "--num-callers=30"]


class Evidence:
    """Collects the steps of one run and writes ``evidence.json``."""

    def __init__(self, check: str, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.doc: dict = {"schema": SCHEMA, "check": check, "host": {"system": platform.system(),
                          "machine": platform.machine(), "release": platform.release()},
                          "preflight": {"ok": False, "reason": "preflight not run"}, "versions": {}, "steps": [],
                          "extra": {}, "provenance": d8_prov.collect(MJBX)}

    def step(self, name: str, argv: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None,
             timeout: float = 3600.0) -> dict:
        log = self.out / f"{name}.log"
        full_env = dict(os.environ)
        full_env.update(env or {})
        t0 = time.monotonic()
        timed_out = False
        flags = 0x4000 if os.name == "nt" else 0  # BELOW_NORMAL_PRIORITY_CLASS: the machine is shared
        try:
            with open(log, "wb") as fh:
                p = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=full_env, cwd=str(cwd or MJBX),
                                     creationflags=flags, preexec_fn=(lambda: os.nice(10)) if os.name != "nt" else None)
                try:
                    code = p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    p.kill()
                    p.wait()
                    code = -9
        except OSError as exc:
            log.write_text(f"cannot start {argv[0]}: {exc}\n", encoding="utf-8")
            code = 127
        rec = {"name": name, "argv": argv, "env": dict(env or {}), "exit": code, "log": log.name,
               "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(), "seconds": round(time.monotonic() - t0, 2),
               "timed_out": timed_out}
        self.doc["steps"].append(rec)
        print(f"[d8_san] {name}: exit {code} in {rec['seconds']} s", flush=True)
        return rec

    def skipped(self, name: str, reason: str) -> None:
        self.doc["steps"].append({"name": name, "skipped": reason})
        print(f"[d8_san] {name}: skipped ({reason})", flush=True)

    def preflight(self, ok: bool, reason: str = "") -> bool:
        self.doc["preflight"] = {"ok": ok, "reason": reason}
        print(f"[d8_san] preflight: {'ok' if ok else 'NOT OK: ' + reason}", flush=True)
        return ok

    def write(self) -> None:
        text = json.dumps(self.doc, indent=2, ensure_ascii=True)
        tmp = self.out / "evidence.json.tmp"
        tmp.write_text(text + "\n", encoding="ascii")
        tmp.replace(self.out / "evidence.json")


def _capture(argv: list[str], timeout: float = 60.0, env: dict[str, str] | None = None) -> tuple[int, str]:
    full_env = dict(os.environ)
    full_env.update(env or {})
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=full_env)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, f"{type(exc).__name__}: {exc}"


def _toolchain_args(tc: str) -> list[str]:
    return [f"+{tc}"] if tc else []


def _versions(ev: Evidence, tc: str, extra: dict[str, list[str]] | None = None) -> None:
    v = ev.doc["versions"]
    code, txt = _capture(["rustc", *_toolchain_args(tc), "-vV"])
    v["rustc"] = txt.splitlines()[0] if code == 0 and txt else f"unavailable ({txt[:80]})"
    v["rustc_is_nightly"] = code == 0 and "nightly" in txt
    code, txt = _capture(["cargo", *_toolchain_args(tc), "--version"])
    v["cargo"] = txt if code == 0 else f"unavailable ({txt[:80]})"
    for name, argv in (extra or {}).items():
        code, txt = _capture(argv)
        v[name] = txt.splitlines()[0] if code == 0 and txt else f"unavailable ({txt[:80]})"


def _target_dir(label: str, arg: str) -> Path:
    if arg:
        return Path(arg)
    base = os.environ.get("CARGO_TARGET_DIR_BASE")
    if not base:
        raise SystemExit("pass --target-dir or set CARGO_TARGET_DIR_BASE (source the devTools env script)")
    return Path(base) / label


def _selfcheck_steps(ev: Evidence, cargo: list[str], manifest: Path, classes: dict[str, str], env: dict[str, str],
                     extra_args: list[str], clean_name: str = "clean_passes", *, ignored_flag: str = "--ignored") -> bool:
    """Run the clean test and one deliberate-bug test per class. True when every step ran (not whether it reported)."""
    base = [*cargo, "test", "--manifest-path", str(manifest), *extra_args, "--"]
    ev.step("selfcheck.clean", [*base, clean_name], env=env)
    for cls, test in classes.items():
        ev.step(f"selfcheck.{cls}", [*base, ignored_flag, test, "--test-threads=1"], env=env)
    return True


def _selfcheck_ok(ev: Evidence, classes: dict[str, str], markers: dict[str, str]) -> bool:
    """A light check used only to decide whether the workspace step is worth running; the verdict is the report's."""
    by = {s["name"]: s for s in ev.doc["steps"] if "exit" in s}
    clean = by.get("selfcheck.clean")
    if not clean or clean["exit"] != 0:
        return False
    for cls in classes:
        s = by.get(f"selfcheck.{cls}")
        if not s or s["exit"] == 0:
            return False
        text = (ev.out / s["log"]).read_text(encoding="utf-8", errors="replace")
        if markers[cls] not in text:
            return False
    return True


# ------------------------------------------------------------------------------------------ AddressSanitizer

def run_asan_win(a: argparse.Namespace) -> int:
    ev = Evidence("asan-win", Path(a.out))
    tc = a.toolchain
    _versions(ev, tc)
    asan_run = HERE / "asan-run.ps1"
    if os.name != "nt":
        ev.preflight(False, "not Windows")
    elif not shutil.which("pwsh"):
        ev.preflight(False, "pwsh (PowerShell 7) not found: the cargo runner is a pwsh script")
    elif not ev.doc["versions"]["rustc_is_nightly"]:
        ev.preflight(False, "the Rust toolchain is not nightly (-Zsanitizer needs nightly)")
    elif " " in str(HERE):
        ev.preflight(False, "tools path contains whitespace; cargo splits the runner string on spaces")
    else:
        code, txt = _capture(["pwsh", "-NoProfile", "-File", str(asan_run), "--check"])
        ev.doc["extra"]["asan_runtime_check"] = {"exit": code, "text": txt[:300]}
        ev.preflight(code == 0, "" if code == 0 else f"ASan runtime not usable (asan-run.ps1 --check exit {code}): {txt[:200]}")
    if not ev.doc["preflight"]["ok"]:
        _skip_all(ev, ["selfcheck.clean", *[f"selfcheck.{c}" for c in ASAN_CLASSES], "workspace"], "preflight failed")
        ev.write()
        return 0
    runner = f"pwsh -NoProfile -File {asan_run}"
    env = {"RUSTFLAGS": "-Zsanitizer=address", "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUNNER": runner,
           "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=0"}  # LSan does not exist on Windows
    tdir = _target_dir("mjbx-asan", a.target_dir)
    cargo = ["cargo", *_toolchain_args(tc)]
    guard = HERE / "profile-guard.ps1"
    before = ev.out / "profile-before.txt"
    ev.step("profile.save", ["pwsh", "-NoProfile", "-File", str(guard), "-Save", str(before)])
    _selfcheck_steps(ev, cargo, HERE / "asan_selfcheck" / "Cargo.toml", ASAN_CLASSES,
                     {**env, "CARGO_TARGET_DIR": f"{tdir}-selfcheck"}, ["--target", WIN_TARGET])
    markers = {"heap_overflow": "AddressSanitizer: heap-buffer-overflow", "stack_overflow": "AddressSanitizer: stack-buffer-overflow",
               "use_after_free": "AddressSanitizer: heap-use-after-free"}
    if a.selfcheck_only:
        ev.skipped("workspace", "--selfcheck-only")
    elif _selfcheck_ok(ev, ASAN_CLASSES, markers):
        ev.step("workspace", [*cargo, "test", "--manifest-path", str(MJBX / "Cargo.toml"), "--workspace", "--target", WIN_TARGET],
                env={**env, "CARGO_TARGET_DIR": str(tdir)}, timeout=a.timeout)
    else:
        ev.skipped("workspace", "selfcheck did not report every bug class")
    ev.step("profile.check", ["pwsh", "-NoProfile", "-File", str(guard), "-Check", str(before)])
    ev.write()
    return 0


def run_asan_linux(a: argparse.Namespace) -> int:
    ev = Evidence("asan-linux", Path(a.out))
    tc = a.toolchain
    _versions(ev, tc)
    if os.name == "nt" or platform.system() != "Linux":
        ev.preflight(False, "not Linux")
    elif not ev.doc["versions"]["rustc_is_nightly"]:
        ev.preflight(False, "the Rust toolchain is not nightly (-Zsanitizer needs nightly)")
    else:
        ev.preflight(True)
    if not ev.doc["preflight"]["ok"]:
        _skip_all(ev, ["selfcheck.clean", *[f"selfcheck.{c}" for c in LSAN_CLASSES], "workspace"], "preflight failed")
        ev.write()
        return 0
    env = {"RUSTFLAGS": "-Zsanitizer=address", "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=0",
           "LSAN_OPTIONS": "exitcode=23"}
    tdir = _target_dir("mjbx-asan", a.target_dir)
    cargo = ["cargo", *_toolchain_args(tc)]
    _selfcheck_steps(ev, cargo, HERE / "asan_selfcheck" / "Cargo.toml", LSAN_CLASSES,
                     {**env, "CARGO_TARGET_DIR": f"{tdir}-selfcheck"}, ["--target", LINUX_TARGET])
    markers = {"heap_overflow": "AddressSanitizer: heap-buffer-overflow", "stack_overflow": "AddressSanitizer: stack-buffer-overflow",
               "use_after_free": "AddressSanitizer: heap-use-after-free", "memory_leak": "LeakSanitizer: detected memory leaks"}
    if a.selfcheck_only:
        ev.skipped("workspace", "--selfcheck-only")
    elif _selfcheck_ok(ev, LSAN_CLASSES, markers):
        ev.step("workspace", [*cargo, "test", "--manifest-path", str(MJBX / "Cargo.toml"), "--workspace", "--target", LINUX_TARGET],
                env={**env, "CARGO_TARGET_DIR": str(tdir)}, timeout=a.timeout)
    else:
        ev.skipped("workspace", "selfcheck did not report every bug class")
    ev.write()
    return 0


# ------------------------------------------------------------------------------------------ Valgrind

def _test_exe(ev: Evidence, cargo: list[str], manifest: Path, env: dict[str, str]) -> Path | None:
    """Build the libtest executable of a crate and return its path (cargo's JSON message names it)."""
    code, txt = _capture([*cargo, "test", "--manifest-path", str(manifest), "--no-run", "--message-format=json"],
                         timeout=1800, env=env)
    exe = None
    for line in txt.splitlines():
        if line.startswith("{") and '"executable"' in line:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("executable") and m.get("profile", {}).get("test"):
                exe = Path(m["executable"])
    ev.doc["extra"]["selfcheck_exe_build_exit"] = code
    return exe


def run_valgrind(a: argparse.Namespace) -> int:
    ev = Evidence("valgrind", Path(a.out))
    tc = a.toolchain
    _versions(ev, tc, {"valgrind": ["valgrind", "--version"]})
    vg = shutil.which("valgrind")
    if os.name == "nt" or platform.system() != "Linux":
        ev.preflight(False, "not Linux")
    elif not vg:
        ev.preflight(False, "valgrind not installed")
    else:
        code, txt = _capture([vg, "--error-exitcode=99", "/bin/true"], timeout=120)
        ev.doc["extra"]["valgrind_probe"] = {"exit": code, "text": txt[-300:]}
        ev.doc["extra"]["valgrind_trace_children"] = False  # child processes of a test (the CLI tests) run outside memcheck
        ev.preflight(code == 0, "" if code == 0 else f"valgrind cannot run /bin/true (exit {code}; SIGILL needs qemu -cpu host): {txt[-160:]}")
    if not ev.doc["preflight"]["ok"]:
        _skip_all(ev, ["selfcheck.clean", *[f"selfcheck.{c}" for c in VALGRIND_CLASSES], "workspace"], "preflight failed")
        ev.write()
        return 0
    tdir = _target_dir("mjbx-valgrind", a.target_dir)
    cargo = ["cargo", *_toolchain_args(tc)]
    env = {"CARGO_TARGET_DIR": f"{tdir}-selfcheck", "RUSTFLAGS": ""}
    exe = _test_exe(ev, cargo, HERE / "asan_selfcheck" / "Cargo.toml", env)
    if exe is None or not exe.exists():
        ev.preflight(False, "could not build the selfcheck test executable")
        _skip_all(ev, ["selfcheck.clean", *[f"selfcheck.{c}" for c in VALGRIND_CLASSES], "workspace"], "preflight failed")
        ev.write()
        return 0
    ev.step("selfcheck.clean", [vg, *VALGRIND_FLAGS, str(exe), "clean_passes", "--test-threads=1"], timeout=600)
    for cls, test in VALGRIND_CLASSES.items():
        ev.step(f"selfcheck.{cls}", [vg, *VALGRIND_FLAGS, str(exe), "--ignored", test, "--test-threads=1"], timeout=600)
    markers = {"heap_overflow": "Invalid read of size", "use_after_free": "Invalid read of size",
               "memory_leak": "definitely lost:"}
    if a.selfcheck_only:
        ev.skipped("workspace", "--selfcheck-only")
    elif _selfcheck_ok(ev, VALGRIND_CLASSES, markers):
        runner = " ".join(["valgrind", *VALGRIND_FLAGS])
        key = "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER"
        ev.step("workspace", [*cargo, "test", "--manifest-path", str(MJBX / "Cargo.toml"), "--workspace", "--target", LINUX_TARGET],
                env={key: runner, "CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": "", "RUST_TEST_THREADS": "2"}, timeout=a.timeout)
    else:
        ev.skipped("workspace", "selfcheck did not report every bug class")
    ev.write()
    return 0


# ------------------------------------------------------------------------------------------ Miri

def _pure_rust(crate: str) -> dict:
    """Transitive dependencies of ``crate`` that are not plain Rust: a ``links`` key or a ``-sys`` name."""
    code, txt = _capture(["cargo", "metadata", "--format-version", "1", "--manifest-path", str(MJBX / "Cargo.toml"),
                          "--locked"], timeout=300)
    if code != 0:
        return {"known": False, "reason": txt[-200:]}
    meta = json.loads(txt)
    pkgs = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = next((p["id"] for p in meta["packages"] if p["name"] == crate), None)
    if root is None:
        return {"known": False, "reason": f"crate {crate} not in the workspace"}
    seen, todo = set(), [root]
    while todo:
        cur = todo.pop()
        if cur in seen:
            continue
        seen.add(cur)
        # normal and build dependencies only: dev-dependencies of dependencies are not in the graph
        todo += [d["pkg"] for d in nodes[cur]["deps"] if any(k["kind"] in (None, "build") for k in d["dep_kinds"])]
    native = sorted(pkgs[i]["name"] for i in seen if pkgs[i].get("links") or pkgs[i]["name"].endswith("-sys"))
    unsafe_ffi = sorted(pkgs[i]["name"] for i in seen if pkgs[i]["name"] in ("libc", "windows-sys", "winapi"))
    return {"known": True, "packages": len(seen), "native": native, "os_bindings": unsafe_ffi,
            "names": sorted(pkgs[i]["name"] for i in seen)}


def run_miri(a: argparse.Namespace) -> int:
    ev = Evidence("miri", Path(a.out))
    tc = a.toolchain
    _versions(ev, tc)
    code, txt = _capture(["cargo", *_toolchain_args(tc), "miri", "--version"])
    ev.doc["versions"]["miri"] = txt.splitlines()[0] if code == 0 and txt else f"unavailable ({txt[:80]})"
    if not ev.doc["versions"]["rustc_is_nightly"]:
        ev.preflight(False, "the Rust toolchain is not nightly")
    elif code != 0:
        ev.preflight(False, f"cargo miri is not installed: {txt[:160]}")
    else:
        ev.preflight(True)
    ev.doc["extra"]["crate"] = a.crate
    ev.doc["extra"]["pure_rust"] = _pure_rust(a.crate)
    if not ev.doc["preflight"]["ok"]:
        _skip_all(ev, ["selfcheck.clean", *[f"selfcheck.{c}" for c in MIRI_CLASSES], "workspace"], "preflight failed")
        ev.write()
        return 0
    tdir = _target_dir("mjbx-miri", a.target_dir)
    flags = "-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check"
    env = {"MIRIFLAGS": flags, "CARGO_TARGET_DIR": str(tdir)}
    ev.doc["extra"]["miriflags"] = flags
    cargo = ["cargo", *_toolchain_args(tc), "miri"]
    sm = HERE / "miri_selfcheck" / "Cargo.toml"
    guard = HERE / "profile-guard.ps1"
    before = ev.out / "profile-before.txt"
    if os.name == "nt":  # Miri keeps a cache in the user profile unless MIRI_SYSROOT points elsewhere
        ev.step("profile.save", ["pwsh", "-NoProfile", "-File", str(guard), "-Save", str(before)])
    ev.step("selfcheck.clean", [*cargo, "test", "--manifest-path", str(sm), "--", "clean_passes"], env={**env, "CARGO_TARGET_DIR": f"{tdir}-selfcheck"}, timeout=1800)
    for cls, test in MIRI_CLASSES.items():
        ev.step(f"selfcheck.{cls}", [*cargo, "test", "--manifest-path", str(sm), "--", "--ignored", test],
                env={**env, "CARGO_TARGET_DIR": f"{tdir}-selfcheck"}, timeout=1800)
    markers = {c: "Undefined Behavior" for c in MIRI_CLASSES}
    if a.selfcheck_only:
        ev.skipped("workspace", "--selfcheck-only")
    elif _selfcheck_ok(ev, MIRI_CLASSES, markers):
        ev.step("workspace", [*cargo, "test", "--manifest-path", str(MJBX / "Cargo.toml"), "-p", a.crate], env=env, timeout=a.timeout)
    else:
        ev.skipped("workspace", "selfcheck did not report every bug class")
    if os.name == "nt":
        ev.step("profile.check", ["pwsh", "-NoProfile", "-File", str(guard), "-Check", str(before)])
    ev.write()
    return 0


def _skip_all(ev: Evidence, names: list[str], reason: str) -> None:
    for n in names:
        ev.skipped(n, reason)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for name, fn, tc in (("asan-win", run_asan_win, ""), ("asan-linux", run_asan_linux, "nightly"),
                         ("valgrind", run_valgrind, "stable"), ("miri", run_miri, "")):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, help="evidence directory")
        p.add_argument("--toolchain", default=tc, help="rustup toolchain (+name); empty uses the default")
        p.add_argument("--target-dir", default="", help="CARGO_TARGET_DIR (default $CARGO_TARGET_DIR_BASE/<label>)")
        p.add_argument("--timeout", type=float, default=7200.0, help="seconds for the workspace step")
        p.add_argument("--selfcheck-only", action="store_true", help="skip the workspace step (used by the mutant runs)")
        if name == "miri":
            p.add_argument("--crate", default="mjbx-core", help="pure-Rust crate to run under Miri")
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
