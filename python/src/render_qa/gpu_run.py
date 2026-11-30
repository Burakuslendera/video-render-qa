"""gpu-run: run one or more commands while holding the GPU lock.

The lock is the same one the measurement tools use (see gpu_lock): taken once, held for every command,
released at the end, also on Ctrl+C / SIGTERM. Each command runs as a tracked process tree (proctree), so the
lock is not reclaimed while any of its processes still runs, even if gpu-run itself is killed hard. The
commands inherit stdout and stderr.

Usage: gpu-run [--owner TEXT] [--wait S] [--max-wait S] [--stop-on-error] [--no-job] -- CMD ... [--next-- CMD ...]

Exit codes: the first non-zero exit code of the commands (0 if all succeeded); 127 for a command that could
not be started; 2 for a usage error; 75 if the lock was not acquired within --max-wait.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import re
import secrets
import sys
import time

from .gpu_lock import HELD_ENV, gpu_lock, held_by_ancestor
from .proctree import run_tracked

SEPARATOR = "--next--"
RC_USAGE = 2
RC_NOT_STARTED = 127
RC_LOCK_TIMEOUT = 75     # EX_TEMPFAIL: try again later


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
                                 description="Run commands while holding the GPU lock.",
                                 epilog="Exit codes: first non-zero exit code of the commands; 127 = a command "
                                        "could not be started; 2 = usage error; 75 = lock not acquired in time.")
    ap.add_argument("--owner", default="gpu-run", help="text recorded in the lock's owner file")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds between attempts while the lock is busy")
    ap.add_argument("--max-wait", type=float, default=6 * 3600.0, help="give up after this many seconds")
    ap.add_argument("--stop-on-error", action="store_true", help="do not run later commands after a failure")
    ap.add_argument("--no-job", action="store_true", help="do not run the commands in a kill-on-close job (Windows)")
    return ap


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
    rc = 0
    taken = False
    # Nesting contract (shared with the studio scripts and pipeline-run): the owner text carries [nonce] and the
    # children get STUDIO_GPU_LOCK_HELD=<abs lock dir>|<nonce>, so a wrapper below this process does not wait for it.
    m = re.search(r"\[([0-9a-f]{12})\]\s*$", a.owner)
    nonce = m.group(1) if m else secrets.token_hex(6)
    owner_text = a.owner if m else f"{a.owner} [{nonce}]"
    saved = os.environ.get(HELD_ENV)
    try:
        held = held_by_ancestor()  # a parent (pipeline-run, gpu_lock_run.py) holds this very lock for us
        with (contextlib.nullcontext(None) if held else gpu_lock(owner_text, wait_s=a.wait, max_s=a.max_wait)) as lock:
            if lock is not None:
                taken = True
                os.environ[HELD_ENV] = f"{os.path.abspath(lock.path)}|{nonce}"
                print(f"[gpu-run] lock acquired after {lock.waited_s:.1f} s: {lock.path}", file=sys.stderr, flush=True)
            else:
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
    except SystemExit as e:
        # gpu_lock reports a timeout as SystemExit(message); signals arrive as SystemExit(int) and pass on
        if not isinstance(e.code, str):
            raise
        print(f"gpu-run: {e.code}", file=sys.stderr, flush=True)
        return RC_LOCK_TIMEOUT
    finally:
        if saved is None:
            os.environ.pop(HELD_ENV, None)
        else:
            os.environ[HELD_ENV] = saved
    print("[gpu-run] lock released" if taken else "[gpu-run] done (the lock stays with the parent process)",
          file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
