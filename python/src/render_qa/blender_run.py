"""blender-run: the one way to start Blender headless.

Every call passes `-b --factory-startup -noaudio --python-exit-code 1`, so a script that raises makes
Blender exit non-zero instead of silently exiting 0, and the user's add-ons and preferences stay out of the
run. The Blender version is recorded in the JSON envelope, a timeout ends the whole process tree, and the
GPU lock can be held for the duration of the run (--gpu-lock).

Blender executable lookup (first hit wins): --blender, $RENDER_QA_BLENDER, `[blender] exe` in
render-qa.toml, $PHYSANIM_BLENDER (kept for the physanim tests), then `blender` on PATH. No path is built in.

Usage: blender-run [--blender EXE] [--blend FILE] [--timeout S] [--gpu-lock] [-o OUT.json] -- BLENDER_ARGS...

The output of Blender goes to stderr (unless --quiet); the JSON envelope goes to stdout or -o.

Exit codes: 0 Blender succeeded; 1 Blender failed (the real code is in the JSON); 2 usage error;
3 Blender not found or not startable; 4 timeout (process tree killed); 75 GPU lock not acquired in time.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from . import config
from .common import RESULT_FAIL, RESULT_PASS, envelope, utf8_stdout, write_json

ENV_VAR = "RENDER_QA_BLENDER"
LEGACY_ENV_VAR = "PHYSANIM_BLENDER"
FIXED_FLAGS = ["-b", "--factory-startup", "-noaudio", "--python-exit-code", "1"]
RC_OK, RC_FAIL, RC_USAGE, RC_NOT_FOUND, RC_TIMEOUT, RC_LOCK_TIMEOUT = 0, 1, 2, 3, 4, 75
DEFAULT_TIMEOUT_S = 600.0
TAIL_CHARS = 4000


class BlenderNotFound(FileNotFoundError):
    pass


def _as_program(v) -> str | None:
    if not v:
        return None
    v = str(v)
    return shutil.which(v) or (v if Path(v).is_file() else None)


def resolve_blender(explicit: str | os.PathLike | None = None) -> str | None:
    """The Blender executable, or None if there is none. An explicit or configured value that points
    nowhere is not silently replaced by a later candidate (a typo must not run another Blender): it raises
    BlenderNotFound."""
    candidates = [("--blender", explicit), (ENV_VAR, os.environ.get(ENV_VAR)),
                  ("render-qa.toml [blender] exe", config.get_path("blender", "exe", None, None)),
                  (LEGACY_ENV_VAR, os.environ.get(LEGACY_ENV_VAR))]
    for label, v in candidates:
        if v:
            exe = _as_program(v)
            if not exe:
                raise BlenderNotFound(f"{label} points to a missing program: {v}")
            return exe
    return shutil.which("blender")


def build_command(exe, args=(), blend=None) -> list[str]:
    """exe + the fixed flags + optional .blend + the caller's arguments. The caller's arguments come last so
    that `-P script` and `--python-expr` run after the file is loaded."""
    return [str(exe)] + FIXED_FLAGS + ([str(blend)] if blend else []) + [str(a) for a in args]


_VERSION_RE = re.compile(r"^Blender\s+(\S+)", re.M)


def blender_version(exe, timeout: float = 60.0) -> dict:
    """{'version': '5.3.0' or None, 'raw': first lines of `--version`, 'error': str or None}."""
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"version": None, "raw": "", "error": f"{type(e).__name__}: {e}"}
    m = _VERSION_RE.search(r.stdout)
    return {"version": m.group(1) if m else None, "raw": "\n".join(r.stdout.strip().splitlines()[:4]),
            "error": None if m else f"could not parse version (exit {r.returncode})"}


def _kill_tree(p: subprocess.Popen) -> None:
    try:
        root = psutil.Process(p.pid)
        procs = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return
    for q in procs:
        try:
            q.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)


@dataclass
class BlenderResult:
    cmd: list[str]
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str
    duration_s: float
    blender: dict = field(default_factory=dict)      # {'path', 'version', ...}

    @property
    def exit_code(self) -> int:
        """The exit code of blender-run itself: 0, 1 (Blender failed) or 4 (timeout)."""
        return RC_TIMEOUT if self.timed_out else (RC_OK if self.returncode == 0 else RC_FAIL)


def run_blender(args=(), *, blend=None, blender=None, timeout: float | None = DEFAULT_TIMEOUT_S,
                env=None, cwd=None, check_version: bool = True) -> BlenderResult:
    """Run Blender headless with the fixed flags. Raises BlenderNotFound if there is no executable.
    On timeout the process tree is killed and the result has timed_out=True (no exception)."""
    exe = resolve_blender(blender)
    if not exe:
        raise BlenderNotFound(f"Blender not found: pass --blender, set ${ENV_VAR}, or put blender on PATH")
    info = {"path": exe, **(blender_version(exe) if check_version else {})}
    cmd = build_command(exe, args, blend)
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                         errors="replace", env=env, cwd=cwd)
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout or None)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(p)
        out, err = p.communicate()
    except BaseException:
        _kill_tree(p)
        raise
    return BlenderResult(cmd, p.returncode, timed_out, out or "", err or "", time.monotonic() - t0, info)


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="blender-run", usage="blender-run [options] -- BLENDER_ARGS...",
                                 description="Run Blender headless with fail-loud defaults "
                                             "(-b --factory-startup -noaudio --python-exit-code 1).",
                                 epilog="Exit codes: 0 ok; 1 Blender failed; 2 usage; 3 Blender not found; "
                                        "4 timeout; 75 GPU lock not acquired in time.")
    ap.add_argument("--blender", help=f"Blender executable (else ${ENV_VAR}, render-qa.toml, PATH)")
    ap.add_argument("--blend", help=".blend file to open")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                    help=f"seconds before the process tree is killed (default {DEFAULT_TIMEOUT_S:g}; 0 = none)")
    ap.add_argument("--gpu-lock", action="store_true", help="hold the GPU lock while Blender runs")
    ap.add_argument("--owner", default="blender-run", help="text recorded in the GPU lock owner file")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds between GPU lock attempts")
    ap.add_argument("--max-wait", type=float, default=6 * 3600.0, help="give up on the GPU lock after this long")
    ap.add_argument("--quiet", action="store_true", help="do not forward the output of Blender to stderr")
    ap.add_argument("--output", "-o", help="JSON output file (stdout if omitted)")
    ap.add_argument("--group", action="append", help="group label for the summary tool (repeatable)")
    return ap


def main(argv=None) -> int:
    utf8_stdout()
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    opts, rest = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    try:
        a = ap.parse_args(opts)
    except SystemExit as e:
        return int(e.code or 0)
    if a.timeout < 0:
        ap.print_usage(sys.stderr)
        print("blender-run: --timeout must be >= 0", file=sys.stderr)
        return RC_USAGE
    from .gpu_lock import gpu_lock
    try:
        with gpu_lock(a.owner, wait_s=a.wait, max_s=a.max_wait, enabled=a.gpu_lock):
            res = run_blender(rest, blend=a.blend, blender=a.blender, timeout=a.timeout)
    except BlenderNotFound as e:
        print(f"blender-run: {e}", file=sys.stderr)
        return RC_NOT_FOUND
    except OSError as e:
        print(f"blender-run: could not start Blender: {e}", file=sys.stderr)
        return RC_NOT_FOUND
    except SystemExit as e:
        if not isinstance(e.code, str):
            raise
        print(f"blender-run: {e.code}", file=sys.stderr, flush=True)
        return RC_LOCK_TIMEOUT
    if not a.quiet:
        sys.stderr.write(res.stdout + res.stderr)
        sys.stderr.flush()
    rc = res.exit_code
    summary = (f"Blender timed out after {a.timeout:g} s" if res.timed_out
               else f"Blender exited {res.returncode} after {res.duration_s:.1f} s")
    env_ = envelope("blender-run", groups=a.group, result=RESULT_PASS if rc == RC_OK else RESULT_FAIL,
                    summary=summary, criterion="Blender exits 0 within the timeout",
                    data={"blender": res.blender, "cmd": res.cmd, "flags": FIXED_FLAGS,
                          "returncode": res.returncode, "timed_out": res.timed_out,
                          "timeout_s": a.timeout, "duration_s": round(res.duration_s, 3),
                          "exit_code": rc, "gpu_lock": a.gpu_lock,
                          "stdout_tail": res.stdout[-TAIL_CHARS:], "stderr_tail": res.stderr[-TAIL_CHARS:]})
    write_json(env_, a.output)
    return rc


if __name__ == "__main__":
    sys.exit(main())
