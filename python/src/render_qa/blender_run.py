"""blender-run: the one way to start Blender headless.

Every call passes `-b --factory-startup -noaudio --python-exit-code 1`, so a script that raises makes
Blender exit non-zero instead of silently exiting 0, and the user's add-ons and preferences stay out of the
run. The Blender version is recorded in the JSON envelope, a timeout ends the whole process tree, and the
GPU lock is held for the duration of the run (on by default; --no-gpu-lock opts out).

Blender executable lookup (first hit wins): --blender, $RENDER_QA_BLENDER, `[blender] exe` in
render-qa.toml, $PHYSANIM_BLENDER (kept for the physanim tests), then `blender` on PATH. No path is built in.

Usage: blender-run [--blender EXE] [--blend FILE] [--timeout S] [--no-gpu-lock] [-o OUT.json] -- BLENDER_ARGS...

The output of Blender goes to stderr (unless --quiet); the JSON envelope goes to stdout or -o.

Exit codes: 0 Blender succeeded; 1 Blender failed (the real code is in the JSON); 2 usage error;
3 Blender not found, not startable or I/O error; 4 timeout (process tree killed); 75 GPU lock not acquired
in time (only that); 76 a live GPU lock is held under another folder (split). A configuration error is 2; a GPU lock folder
that cannot be resolved is 3. With -o a FAIL envelope is written for every non-zero exit
after argument parsing.
Blender output is shown when the run ends, not live. Killing blender-run (even hard) ends Blender too: kill-on-close
job on Windows; own session plus a parent-death signal on Linux. With the GPU lock (the default) the live process tree is
recorded in the lock, so the lock is not reclaimed while Blender runs.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from . import config
from .common import RESULT_FAIL, RESULT_PASS, envelope, utf8_stdout, write_json
from .proctree import tree_records
from .winjob import popen_in_job

ENV_VAR = "RENDER_QA_BLENDER"
LEGACY_ENV_VAR = "PHYSANIM_BLENDER"
FIXED_FLAGS = ["-b", "--factory-startup", "-noaudio", "--python-exit-code", "1"]
RC_OK, RC_FAIL, RC_USAGE, RC_NOT_FOUND, RC_TIMEOUT, RC_LOCK_TIMEOUT = 0, 1, 2, 3, 4, 75
DEFAULT_TIMEOUT_S = 600.0
TAIL_CHARS = 4000


class BlenderNotFound(FileNotFoundError):
    pass


class BlenderStartError(OSError):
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


def _kill_tree(p: subprocess.Popen, job=None) -> None:
    """End Blender and everything it started: the kill-on-close job (Windows), the process group (POSIX,
    where Blender runs in its own session), and a psutil sweep of whatever is left."""
    try:
        root = psutil.Process(p.pid)
        procs = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        procs = []
    if job is not None:
        job.close()
    elif sys.platform != "win32":
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    for q in procs:
        try:
            q.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)


kill_tree = _kill_tree  # public name for other modules (provenance probes)


def _die_with_parent() -> None:        # pragma: no cover  (runs in the child between fork and exec)
    """Linux: Blender gets SIGKILL when blender-run dies (even by SIGKILL), so it is never orphaned."""
    try:
        import ctypes
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)       # PR_SET_PDEATHSIG
    except Exception:
        pass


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
                env=None, cwd=None, check_version: bool = True, lock=None, poll_s: float = 0.25,
                kill_wait_s: float = 15.0) -> BlenderResult:
    """Run Blender headless with the fixed flags. Raises BlenderNotFound if there is no executable and
    BlenderStartError if it cannot be started. On timeout the process tree is killed and the result has
    timed_out=True (no exception).

    Blender runs as a tracked tree like gpu-run's commands: in a kill-on-close job (Windows) or its own
    session with a parent-death signal (POSIX), so killing blender-run, even hard, ends Blender too. With a
    GPU `lock` (a GpuLock) the live processes of the tree are recorded in it, so the lock is not reclaimed
    while Blender still runs."""
    exe = resolve_blender(blender)
    if not exe:
        raise BlenderNotFound(f"Blender not found: pass --blender, set ${ENV_VAR}, or put blender on PATH")
    info = {"path": exe, **(blender_version(exe) if check_version else {})}
    cmd = build_command(exe, args, blend)
    t0 = time.monotonic()
    kw = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
              env=env, cwd=cwd)
    if sys.platform != "win32":
        kw.update(start_new_session=True, preexec_fn=_die_with_parent if sys.platform.startswith("linux") else None)
    try:
        p, job, _mode = popen_in_job(cmd, **kw)
    except OSError as e:
        raise BlenderStartError(f"could not start {exe}: {e}") from e
    box: dict = {}

    def pump():
        try:
            box["out"], box["err"] = p.communicate()
        except Exception as e:           # pragma: no cover
            box["error"] = e

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    deadline = time.monotonic() + timeout if timeout else None
    timed_out = False
    recorded: set[int] = set()
    try:
        root = psutil.Process(p.pid)
    except psutil.NoSuchProcess:
        root = None
    try:
        while th.is_alive():
            if lock is not None and root is not None:
                recs = tree_records(root)
                pids = {r["pid"] for r in recs}
                if pids and pids != recorded:
                    lock.set_tree(recs)
                    recorded = pids
            if deadline is not None and time.monotonic() > deadline:
                timed_out = True
                _kill_tree(p, job)
                break
            th.join(poll_s)
        th.join(kill_wait_s if timed_out else None)        # bounded after a kill: a stray holder of the pipe
        if th.is_alive():
            for f in (p.stdout, p.stderr):
                try:
                    f.close()
                except Exception:
                    pass
    except BaseException:
        _kill_tree(p, job)
        raise
    finally:
        if p.poll() is None:
            _kill_tree(p, job)
        if job is not None:
            job.close()
    return BlenderResult(cmd, p.returncode if p.returncode is not None else -1, timed_out,
                         box.get("out") or "", box.get("err") or "", time.monotonic() - t0, info)


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="blender-run", usage="blender-run [options] -- BLENDER_ARGS...",
                                 description="Run Blender headless with fail-loud defaults "
                                             "(-b --factory-startup -noaudio --python-exit-code 1).",
                                 epilog="Exit codes: 0 ok; 1 Blender failed; 2 usage/config; 3 Blender not found; "
                                        "4 timeout; 75 GPU lock not acquired in time; 76 GPU lock split.")
    ap.add_argument("--blender", help=f"Blender executable (else ${ENV_VAR}, render-qa.toml, PATH)")
    ap.add_argument("--blend", help=".blend file to open")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                    help=f"seconds before the process tree is killed (default {DEFAULT_TIMEOUT_S:g}; 0 = none)")
    ap.add_argument("--gpu-lock", dest="gpu_lock_flag", action="store_true",
                    help="hold the GPU lock while Blender runs (the default; kept for old command lines)")
    ap.add_argument("--no-gpu-lock", action="store_true",
                    help="do NOT take the GPU lock (only if the caller already holds it); a warning is printed")
    ap.add_argument("--owner", default="blender-run", help="text recorded in the GPU lock owner file")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds between GPU lock attempts")
    ap.add_argument("--max-wait", type=float, default=6 * 3600.0, help="give up on the GPU lock after this long")
    ap.add_argument("--quiet", action="store_true", help="do not forward the output of Blender to stderr")
    ap.add_argument("--output", "-o", help="JSON output file (stdout if omitted)")
    ap.add_argument("--group", action="append", help="group label for the summary tool (repeatable)")
    return ap


def _failure(a, rc: int, summary: str) -> int:
    """Without a Blender run there is no result to report, but with -o a FAIL envelope is still written, so
    the summary tool sees the attempt."""
    print(f"blender-run: {summary}", file=sys.stderr, flush=True)
    if a.output:
        try:
            write_json(envelope("blender-run", groups=a.group, result=RESULT_FAIL, summary=summary,
                                criterion="Blender exits 0 within the timeout",
                                data={"flags": FIXED_FLAGS, "exit_code": rc, "gpu_lock": a.gpu_lock}), a.output)
        except OSError as e:
            print(f"blender-run: could not write {a.output}: {e}", file=sys.stderr)
    return rc


def main(argv=None) -> int:
    utf8_stdout()
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    opts, rest = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    try:
        a = ap.parse_args(opts)
    except SystemExit as e:
        return int(e.code or 0)
    if a.no_gpu_lock and a.gpu_lock_flag:
        ap.print_usage(sys.stderr)
        a.gpu_lock = False
        return _failure(a, RC_USAGE, "--gpu-lock and --no-gpu-lock exclude each other")
    a.gpu_lock = not a.no_gpu_lock         # the GPU lock is on unless the caller opts out
    if a.timeout < 0:
        ap.print_usage(sys.stderr)
        return _failure(a, RC_USAGE, "--timeout must be >= 0")
    if not rest and not a.blend:
        ap.print_usage(sys.stderr)
        return _failure(a, RC_USAGE, "nothing to run: give Blender arguments after -- (or --blend)")
    import contextlib
    from . import config
    from .gpu_lock import _exit_on_termination_signals, gpu_lock, held_by_ancestor
    from .lock_path import LockSetupError
    # Resolve everything that reads the configuration first: a config error is a usage error (2) and must
    # never be mistaken for a lock timeout (75).
    try:
        exe = resolve_blender(a.blender)
        spec = config.gpu_lock_spec() if a.gpu_lock else None
    except LockSetupError as e:
        return _failure(a, int(e.code), e.message)
    except BlenderNotFound as e:
        return _failure(a, RC_NOT_FOUND, str(e))
    except SystemExit as e:
        if not isinstance(e.code, str):
            raise
        return _failure(a, RC_USAGE, f"configuration error: {e.code}")
    if not exe:
        return _failure(a, RC_NOT_FOUND, f"Blender not found: pass --blender, set ${ENV_VAR}, or put blender on PATH")
    try:
        # A parent that holds this very lock for us (pipeline-run, gpu-run, a studio wrapper) is honoured like in
        # gpu-run: take nothing, and pass lock=None (GpuLock/set_tree need the token; the ancestor records the tree).
        inherited = bool(spec) and held_by_ancestor(spec.path)
        if inherited:
            print(f"[blender-run] the GPU lock is held by a parent process; not taking it again: {spec.describe()}",
                  file=sys.stderr, flush=True)
        elif not a.gpu_lock:
            print("[blender-run] WARNING: running WITHOUT the GPU lock (--no-gpu-lock)", file=sys.stderr, flush=True)
        with _exit_on_termination_signals():
            with (contextlib.nullcontext(None) if inherited
                  else gpu_lock(a.owner, wait_s=a.wait, max_s=a.max_wait, enabled=a.gpu_lock,
                               lock=spec.path if spec else None, source=spec.source if spec else None)) as lock:
                res = run_blender(rest, blend=a.blend, blender=exe, timeout=a.timeout, lock=lock)
    except BlenderStartError as e:
        return _failure(a, RC_NOT_FOUND, str(e))
    except LockSetupError as e:            # a lock split (76) or a lock folder that cannot be used (3)
        return _failure(a, int(e.code), e.message)
    except OSError as e:
        return _failure(a, RC_NOT_FOUND, f"I/O error: {e}")
    except SystemExit as e:
        if not isinstance(e.code, str):
            raise
        return _failure(a, RC_LOCK_TIMEOUT, f"GPU lock not acquired: {e.code}")      # the only 75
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
                          "gpu_lock_path": str(spec.path) if spec else None,
                          "gpu_lock_source": spec.source if spec else None,
                          "gpu_lock_inherited": inherited,
                          "stdout_tail": res.stdout[-TAIL_CHARS:], "stderr_tail": res.stderr[-TAIL_CHARS:]})
    write_json(env_, a.output)
    return rc


if __name__ == "__main__":
    sys.exit(main())
