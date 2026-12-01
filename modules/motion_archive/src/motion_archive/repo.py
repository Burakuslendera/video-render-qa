"""``doctor`` and ``sync``: git and LFS handling around the archive folder."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from render_qa import gates as rq_gates

from . import __version__, human
from .archive import Archive
from .errors import ConfigError, GateFailure, IOFailure
from .store import is_pointer

DOCTOR_TOOL = "motion-archive doctor"


def git(base: Path, *args: str, check: bool = False, input: str | None = None, timeout: int = 600):
    try:
        r = subprocess.run(["git", "-C", str(base), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", input=input,
                           timeout=timeout)
    except OSError:
        raise IOFailure("git is not available") from None
    except subprocess.TimeoutExpired:
        raise IOFailure("git timed out") from None
    if check and r.returncode != 0:
        raise GateFailure("git " + args[0] + " failed: " + (r.stderr.strip().splitlines() or ["no message"])[-1][:200])
    return r


def toplevel(base: Path) -> Path | None:
    r = git(base, "rev-parse", "--show-toplevel")
    return Path(r.stdout.strip()).resolve() if r.returncode == 0 and r.stdout.strip() else None


def _g(gid, name, status, value=None, threshold=None, detail=None):
    return rq_gates.make_gate(gid, name, status, value, threshold, None, detail)


def inside_worktree_unignored(top: Path | None, path: Path) -> bool:
    """True when ``path`` is inside the git work tree and not ignored (its content could be committed)."""
    if top is None:
        return False
    try:
        rel = Path(path).resolve().relative_to(top)
    except ValueError:
        return False
    r = git(top, "check-ignore", "-q", "--", rel.as_posix())
    return r.returncode != 0


def doctor(arc: Archive) -> dict:
    cfg = arc.cfg
    gates = []
    top = toplevel(cfg.base)
    gates.append(_g("AD01", "archive is inside a git work tree", "PASS" if top else "FAIL"))
    lfs_bin = shutil.which("git-lfs") is not None
    gates.append(_g("AD02", "git-lfs is installed", "PASS" if lfs_bin else "FAIL"))
    if top:
        clean = git(top, "config", "filter.lfs.clean").stdout.strip()
        gates.append(_g("AD03", "LFS filter is configured", "PASS" if clean else "FAIL",
                        detail={"message": "filter.lfs.clean is set" if clean else
                                "run: git lfs install --local --skip-repo"}))
        rel = (cfg.objects_dir / "00" / "00" / "x.npz").resolve().relative_to(top).as_posix()
        attr = git(top, "check-attr", "filter", "--", rel).stdout.strip().rsplit(":", 1)[-1].strip()
        gates.append(_g("AD04", "archive objects are routed to LFS", "PASS" if attr == "lfs" else "FAIL", attr, "== lfs"))
        hooks = git(top, "config", "core.hooksPath").stdout.strip()
        hp = (top / hooks) if hooks else top / ".git" / "hooks"
        pre = hp / "pre-push"
        has = pre.is_file() and "lfs" in pre.read_text(errors="ignore")
        gates.append(_g("AD05", "pre-push hook runs git lfs pre-push", "PASS" if has else "WARN",
                        detail={"message": "sync --push does not rely on the hook"}))
    else:
        for gid, n in (("AD03", "LFS filter is configured"), ("AD04", "archive objects are routed to LFS"),
                       ("AD05", "pre-push hook runs git lfs pre-push")):
            gates.append(_g(gid, n, "NOTM"))
    try:
        cfg.archive_dir.mkdir(parents=True, exist_ok=True)
        probe = cfg.archive_dir / ".doctor-probe"
        probe.write_bytes(b"x")
        probe.unlink()
        gates.append(_g("AD06", "archive folder is writable", "PASS"))
    except OSError:
        gates.append(_g("AD06", "archive folder is writable", "FAIL"))
    bad_roots = []
    for name in cfg.section("roots"):
        try:
            cfg.named_root(name)
        except ConfigError:
            bad_roots.append(name)
    gates.append(_g("AD07", "named roots are defined", "FAIL" if bad_roots else "PASS", len(bad_roots), "== 0",
                    {"undefined": bad_roots}))
    mode = cfg.human_mode
    if mode == "terminal":
        gates.append(_g("AD08", "human confirmation mode is usable", "PASS", mode,
                        detail={"note": "terminal: a real TTY and a hand-typed number are required"}))
    else:
        lf = cfg.log_file
        if lf is None:
            gates.append(_g("AD08", "human confirmation mode is usable", "FAIL", mode, None,
                            {"message": human.UNSET_MESSAGE}))
        elif not lf.is_file():
            gates.append(_g("AD08", "human confirmation mode is usable", "FAIL", mode, None,
                            {"message": "the configured decisions file does not exist"}))
        elif inside_worktree_unignored(top, lf):
            gates.append(_g("AD08", "human confirmation mode is usable", "FAIL", mode, None,
                            {"message": "the decisions file is inside the work tree and not ignored"}))
        else:
            gates.append(_g("AD08", "human confirmation mode is usable", "PASS", mode))
    return rq_gates.make_result(DOCTOR_TOOL, __version__, gates)


def _staged_objects(top: Path, rel_objects: str) -> list[str]:
    r = git(top, "diff", "--cached", "--name-only", "-z", "--", rel_objects, check=True)
    return [p for p in r.stdout.split("\0") if p]


def sync(arc: Archive, *, message: str, push: bool, remote: str = "origin") -> dict:
    """Stage the archive folder, refuse unless every staged object is an LFS pointer, commit, optionally
    push and then confirm that the remote already has every LFS object. Hooks always run."""
    cfg = arc.cfg
    top = toplevel(cfg.base)
    if top is None:
        raise GateFailure("sync: not a git work tree")
    archive_rel = cfg.archive_dir.resolve().relative_to(top).as_posix()
    rel_objects = f"{archive_rel}/objects"
    probe = f"{rel_objects}/sha256/00/00/x.npz"
    attr = git(top, "check-attr", "filter", "--", probe).stdout.strip().rsplit(":", 1)[-1].strip()
    if attr != "lfs":
        raise GateFailure("sync: archive objects are not routed to LFS (check .gitattributes)")
    if not git(top, "config", "filter.lfs.clean").stdout.strip():
        raise GateFailure("sync: the LFS filter is not configured (run: git lfs install --local --skip-repo)")
    git(top, "add", "--", archive_rel, check=True)
    bad = []
    for path in _staged_objects(top, rel_objects):
        blob = subprocess.run(["git", "-C", str(top), "cat-file", "blob", f":{path}"], capture_output=True)
        if blob.returncode != 0 or not is_pointer(blob.stdout):
            bad.append(path)
    if bad:
        git(top, "reset", "-q", "--", archive_rel)
        raise GateFailure(f"sync: {len(bad)} staged object(s) are not LFS pointers; nothing was committed")
    result = {"committed": False, "pushed": False, "lfs_missing_remote": None}
    if git(top, "diff", "--cached", "--quiet", "--", archive_rel).returncode != 0:
        git(top, "commit", "-m", message, "--", archive_rel, check=True)
        result["committed"] = True
    if push:
        branch = git(top, "rev-parse", "--abbrev-ref", "HEAD", check=True).stdout.strip()
        git(top, "lfs", "push", remote, branch, check=True)     # objects first, so the remote never points at nothing
        git(top, "push", remote, branch, check=True)
        result["pushed"] = True
        # Not measured: after the ref push a dry run compares equal refs and can never report a missing object, so
        # the value stays null. The only guard is the exit code of `git lfs push` above (it raised on failure).
        result["lfs_missing_remote"] = None
        result["remote_lfs_check"] = "not measured; guarded by the exit code of git lfs push only"
    return result
