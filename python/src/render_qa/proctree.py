"""Run a GPU command so that the GPU lock follows its whole process tree.

The command runs in a kill-on-close job on Windows (see winjob), and while it runs the live processes of its
tree are recorded in the lock's owner file, so the lock is never reclaimed while any of them still runs, even
when the tool holding the lock was killed hard. Used by seek-parity; resource-sampler does the same inside
its sampling loop.
"""
from __future__ import annotations

import subprocess
import time

import psutil

from .winjob import popen_in_job


def identity(name: str, create_time: float, pid: int) -> dict:
    return {"pid": pid, "create_time": create_time, "name": name}


def tree_records(root: psutil.Process) -> list[dict]:
    """Identity records of `root` and all its descendants that are still running."""
    out = []
    try:
        procs = [root] + root.children(recursive=True)
    except psutil.Error:
        return out
    for p in procs:
        try:
            out.append(identity(p.name(), p.create_time(), p.pid))
        except psutil.Error:
            continue
    return out


def run_tracked(cmd: list[str], cwd, stdout, lock=None, use_job: bool = True, poll_s: float = 0.25,
                stderr=subprocess.STDOUT, env=None, timeout_s: float | None = None) -> int:
    """Run `cmd` to completion inside a job (Windows) and keep `lock`'s tree record current.
    `stderr` defaults to merging into `stdout`; pass None to inherit it. `env` replaces the child environment
    (default: inherit). `timeout_s`: end the command after that many seconds and raise
    `subprocess.TimeoutExpired` (the whole tree is ended).
    Returns the exit code. Whatever is left of the tree when the command returns is ended with the job."""
    p, job, _mode = popen_in_job(cmd, use_job=use_job, cwd=cwd, stdout=stdout, stderr=stderr, env=env)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    try:
        try:
            root = psutil.Process(p.pid)
        except psutil.NoSuchProcess:
            root = None
        recorded: set[int] = set()
        while True:
            if lock is not None and root is not None:
                recs = tree_records(root)
                pids = {r["pid"] for r in recs}
                if pids and pids != recorded:
                    lock.set_tree(recs)
                    recorded = pids
            try:
                return p.wait(poll_s)
            except subprocess.TimeoutExpired:
                if deadline is not None and time.monotonic() > deadline:
                    raise
                continue
    finally:
        if p.poll() is None:
            try:
                for child in psutil.Process(p.pid).children(recursive=True):
                    child.kill()  # no job (POSIX, or --no-job): do not leave the grandchildren behind
            except psutil.Error:
                pass
            p.kill()
            p.wait()
        if job is not None:
            job.close()
