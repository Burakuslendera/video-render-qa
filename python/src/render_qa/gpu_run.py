"""gpu-run: run one or more commands while holding the GPU lock.

The lock is the same one the measurement tools use (see gpu_lock): taken once, held for every command,
released at the end, also on Ctrl+C / SIGTERM. Each command runs as a tracked process tree (proctree), so the
lock is not reclaimed while any of its processes still runs, even if gpu-run itself is killed hard.

Usage: gpu-run [--owner TEXT] [--wait S] [--max-wait S] [--stop-on-error] [--no-job] -- CMD ... [--next-- CMD ...]

Exit code: the first non-zero exit code of the commands (0 if all succeeded).
"""
from __future__ import annotations

import argparse
import sys
import time

from .gpu_lock import gpu_lock
from .proctree import run_tracked

SEPARATOR = "--next--"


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
        raise SystemExit("gpu-run: empty command (check the -- and --next-- separators)")
    return cmds


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: gpu-run [options] -- CMD ... [--next-- CMD ...]", file=sys.stderr)
        return 2
    i = argv.index("--")
    ap = argparse.ArgumentParser(prog="gpu-run", description="Run commands while holding the GPU lock.")
    ap.add_argument("--owner", default="gpu-run", help="text recorded in the lock's owner file")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds between attempts while the lock is busy")
    ap.add_argument("--max-wait", type=float, default=6 * 3600.0, help="give up after this many seconds")
    ap.add_argument("--stop-on-error", action="store_true", help="do not run later commands after a failure")
    ap.add_argument("--no-job", action="store_true", help="do not run the commands in a kill-on-close job (Windows)")
    a = ap.parse_args(argv[:i])
    cmds = split_commands(argv[i + 1:])
    rc = 0
    with gpu_lock(a.owner, wait_s=a.wait, max_s=a.max_wait) as lock:
        print(f"[gpu-run] lock acquired after {lock.waited_s:.1f} s: {lock.path}", file=sys.stderr, flush=True)
        for c in cmds:
            t0 = time.time()
            r = run_tracked(c, cwd=None, stdout=None, lock=lock, use_job=not a.no_job)
            print(f"[gpu-run] exit {r} after {time.time() - t0:.1f} s: {c[0]}", file=sys.stderr, flush=True)
            rc = rc or r
            if r and a.stop_on_error:
                break
    print("[gpu-run] lock released", file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
