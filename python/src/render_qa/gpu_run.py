"""gpu-run: run one or more commands, holding the GPU lock when the lock is opted in.

The GPU lock is OFF by default. gpu-run takes it only when a folder is set: `--lock DIR`, the environment
variable RENDER_QA_GPU_LOCK or the config key paths.gpu_lock (see gpu_lock). With none of them the commands run
unlocked, right away, and gpu-run only says so on stderr (not an error, not a warning); any number of jobs may
share the GPU. Opted in, the lock is taken once, held for every command, released at the end, also on Ctrl+C /
SIGTERM. Either way each command runs as a tracked process tree (proctree), so exit codes are passed on, a
tree is ended with its job, and with the lock the lock is not reclaimed while any of its processes still
runs, even if gpu-run itself is killed hard. The commands inherit stdout and stderr.

Job marker: every command (and so its whole process tree) sees RENDER_QA_JOB=<id>, a fresh 12-digit hex id per
gpu-run, set also when no lock is used. A render script can refuse to start without it, which keeps renders out
of a plain shell where no process tree is tracked. Set by gpu-run only, never by hand: a value inherited from
outside is overwritten for the commands and restored afterwards. With the kill-on-close job (Windows, the default)
a process a command leaves behind, also a detached one, ends with the job; with --no-job only the descendants
still linked to the command are ended.

Usage: gpu-run [--lock DIR] [--owner TEXT] [--wait S] [--max-wait S] [--stop-on-error] [--no-job]
               -- CMD ... [--next-- CMD ...]

Exit codes: the first non-zero exit code of the commands (0 if all succeeded); 127 for a command that could
not be started; 2 for a usage error; 3 if the opted-in lock cannot be set up (its folder cannot be created);
75 if the lock was not acquired within --max-wait. Nothing runs on 3 or 75.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import re
import secrets
import sys
import time
from pathlib import Path

from .gpu_lock import HELD_ENV, LockSetupError, gpu_lock, gpu_lock_dir, held_by_ancestor
from .proctree import run_tracked
from .config import guard as _config_guard

SEPARATOR = "--next--"
RC_USAGE = 2
RC_NOT_STARTED = 127
RC_LOCK_TIMEOUT = 75     # EX_TEMPFAIL: try again later
RC_LOCK_SETUP = 3        # the opted-in lock cannot be set up (its folder cannot be created)
LOCK_ENV = "RENDER_QA_GPU_LOCK"
JOB_ENV = "RENDER_QA_JOB"   # the job marker: set for the commands of one gpu-run, never by hand


def split_commands(rest: list[str]) -> list[list[str]]:
    cmds, cur = [], []
    for a in rest:
        if a == SEPARATOR:
            cmds.append(cur)
            cur = []
        else:
            cur.append(a)
    cmds.append(cur)
    if any(not c for c in cmds):
        raise ValueError("empty command (check the -- and --next-- separators)")
    return cmds


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gpu-run", usage="gpu-run [options] -- CMD ... [--next-- CMD ...]",
                                 description="Run commands; hold the GPU lock only if it is opted in "
                                             "(--lock DIR, RENDER_QA_GPU_LOCK or paths.gpu_lock). Without a lock "
                                             "setting the commands run unlocked.",
                                 epilog="Exit codes: first non-zero exit code of the commands; 127 = a command "
                                        "could not be started; 2 = usage error; 3 = the lock folder cannot be "
                                        "created (nothing ran); 75 = lock not acquired in time.")
    ap.add_argument("--lock", metavar="DIR", help="opt in to the GPU lock in this folder (overrides the environment "
                                                  "variable and the config key)")
    ap.add_argument("--owner", default="gpu-run", help="text recorded in the lock's owner file")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds between attempts while the lock is busy")
    ap.add_argument("--max-wait", type=float, default=6 * 3600.0, help="give up after this many seconds")
    ap.add_argument("--stop-on-error", action="store_true", help="do not run later commands after a failure")
    ap.add_argument("--no-job", action="store_true", help="do not run the commands in a kill-on-close job (Windows)")
    return ap


@_config_guard
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    opts, rest = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, None)
    try:
        a = ap.parse_args(opts)            # --help prints the help and exits 0
    except SystemExit as e:
        return int(e.code or 0)
    try:
        if rest is None:
            raise ValueError("missing '--' before the command")
        cmds = split_commands(rest)
    except ValueError as e:
        ap.print_usage(sys.stderr)
        print(f"gpu-run: {e}", file=sys.stderr)
        return RC_USAGE
    if a.lock is not None and not a.lock.strip():
        print("gpu-run: --lock needs a folder (a blank value is not a lock setting)", file=sys.stderr)
        return RC_USAGE
    rc = 0
    taken = False
    # Nesting contract (shared with the studio scripts and pipeline-run): the owner text carries [nonce] and the
    # children get STUDIO_GPU_LOCK_HELD=<abs lock dir>|<nonce>, so a wrapper below this process does not wait for it.
    m = re.search(r"\[([0-9a-f]{12})\]\s*$", a.owner)
    nonce = m.group(1) if m else secrets.token_hex(6)
    owner_text = a.owner if m else f"{a.owner} [{nonce}]"
    saved = os.environ.get(HELD_ENV)
    saved_lock = os.environ.get(LOCK_ENV)
    saved_job = os.environ.get(JOB_ENV)
    os.environ[JOB_ENV] = secrets.token_hex(6)   # a new id per gpu-run, also for an unlocked run
    try:
        try:
            lock_dir = Path(a.lock).absolute() if a.lock and a.lock.strip() else gpu_lock_dir()
        except LockSetupError as e:
            print(f"gpu-run: {e.message}", file=sys.stderr, flush=True)
            return RC_LOCK_SETUP
        if lock_dir is None:
            print("[gpu-run] no GPU lock is set (opt-in: --lock DIR, RENDER_QA_GPU_LOCK or paths.gpu_lock); "
                  "running unlocked", file=sys.stderr, flush=True)
        held = lock_dir is not None and held_by_ancestor(lock_dir)  # a parent holds this very lock for us
        use_lock = lock_dir is not None and not held
        with (gpu_lock(owner_text, wait_s=a.wait, max_s=a.max_wait, lock=lock_dir) if use_lock
              else contextlib.nullcontext(None)) as lock:
            if lock is not None:
                taken = True
                os.environ[HELD_ENV] = f"{os.path.abspath(lock.path)}|{nonce}"
                os.environ[LOCK_ENV] = os.path.abspath(lock.path)   # the commands use this very folder
                print(f"[gpu-run] lock acquired after {lock.waited_s:.1f} s: {lock.path}", file=sys.stderr, flush=True)
            elif held:
                print("[gpu-run] the lock is held by a parent process; not taking it again", file=sys.stderr, flush=True)
            for c in cmds:
                t0 = time.time()
                try:
                    r = run_tracked(c, cwd=None, stdout=None, stderr=None, lock=lock, use_job=not a.no_job)
                except OSError as e:
                    print(f"[gpu-run] could not start {c[0]}: {e}", file=sys.stderr, flush=True)
                    r = RC_NOT_STARTED
                print(f"[gpu-run] exit {r} after {time.time() - t0:.1f} s: {c[0]}", file=sys.stderr, flush=True)
                rc = rc or r
                if r and a.stop_on_error:
                    break
    except LockSetupError as e:
        print(f"gpu-run: {e.message}", file=sys.stderr, flush=True)
        return RC_LOCK_SETUP
    except SystemExit as e:
        # gpu_lock reports a timeout as SystemExit(message); signals arrive as SystemExit(int) and pass on
        if not isinstance(e.code, str):
            raise
        print(f"gpu-run: {e.code}", file=sys.stderr, flush=True)
        return RC_LOCK_TIMEOUT
    finally:
        for name, old in ((HELD_ENV, saved), (LOCK_ENV, saved_lock), (JOB_ENV, saved_job)):
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old
    if taken:
        print("[gpu-run] lock released", file=sys.stderr, flush=True)
    elif lock_dir is None:
        print("[gpu-run] done (no lock was used)", file=sys.stderr, flush=True)
    else:
        print("[gpu-run] done (the lock stays with the parent process)", file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
