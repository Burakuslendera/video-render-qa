"""``doctor`` and ``sync``: git and LFS handling around the archive folder."""
from __future__ import annotations

import os
import re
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
        from . import gitsetup
        ign = gitsetup.ignored_probe_paths(cfg, top)
        gates.append(_g("AD09", "archive objects are not ignored by git", "FAIL" if ign else "PASS", len(ign), "== 0",
                        {"ignored_extensions": ign,
                         "message": "run: motion-archive init (it adds the ignore exception) or add !/<root>/objects/** to .gitignore"
                         if ign else "git check-ignore finds no ignore rule for archive objects"}))
        drv = gitsetup.merge_driver_of_catalog(cfg, top)
        gates.append(_g("AD10", "catalog parts merge as a union", "PASS" if drv == "union" else "FAIL", drv, "== union"))
    else:
        for gid, n in (("AD03", "LFS filter is configured"), ("AD04", "archive objects are routed to LFS"),
                       ("AD05", "pre-push hook runs git lfs pre-push"), ("AD09", "archive objects are not ignored by git"),
                       ("AD10", "catalog parts merge as a union")):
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


def _indexed_objects(top: Path, rel_objects: str) -> list[tuple[str, str]]:
    """``[(blob sha, path)]`` of every file of the objects folder that the index holds (staged or committed)."""
    r = git(top, "ls-files", "-s", "-z", "--", rel_objects, check=True)
    out = []
    for rec in r.stdout.split("\0"):
        if not rec:
            continue
        meta, _, path = rec.partition("\t")
        parts = meta.split()
        if len(parts) == 3:
            out.append((parts[1], path))
    return out


def non_pointer_objects(top: Path, rel_objects: str) -> list[str]:
    """Paths of the objects folder whose index blob is not an LFS pointer. This looks at the WHOLE index, not
    only at what was staged just now: a plain blob that an earlier commit already holds must stop a push too."""
    blobs = _indexed_objects(top, rel_objects)
    if not blobs:
        return []
    inp = "".join(b + "\n" for b, _ in blobs)
    chk = subprocess.run(["git", "-C", str(top), "cat-file", "--batch-check"], input=inp.encode("ascii"), capture_output=True)
    if chk.returncode != 0:
        raise GateFailure("sync: git cat-file failed while checking the objects")
    bad = []
    lines = chk.stdout.decode("ascii", "replace").splitlines()
    if len(lines) != len(blobs):
        raise GateFailure("sync: the object check returned an unexpected answer")
    for (blob, path), line in zip(blobs, lines):
        try:
            size = int(line.split()[2])
        except (IndexError, ValueError):
            raise GateFailure("sync: the object check returned an unexpected answer") from None
        if size >= 1024:
            bad.append(path)
            continue
        data = subprocess.run(["git", "-C", str(top), "cat-file", "blob", blob], capture_output=True)
        if data.returncode != 0 or not is_pointer(data.stdout):
            bad.append(path)
    return bad


def _remote_tip(top: Path, remote: str, branch: str) -> str | None:
    """The commit the remote branch points at now (None: no such branch yet, or the remote cannot be read)."""
    r = git(top, "ls-remote", remote, f"refs/heads/{branch}")
    if r.returncode != 0:
        return None
    first = r.stdout.split()
    return first[0] if first and re.fullmatch(r"[0-9a-f]{40,64}", first[0]) else None


def _tree_blobs(top: Path, rev: str, rel_objects: str) -> set[str] | None:
    """Blob ids under the objects folder at ``rev``; None when ``rev`` is not known here."""
    if git(top, "cat-file", "-e", rev + "^{commit}").returncode != 0:
        return None
    r = git(top, "ls-tree", "-r", "-z", rev, "--", rel_objects)
    if r.returncode != 0:
        return None
    out = set()
    for rec in r.stdout.split("\0"):
        meta, _, _path = rec.partition("\t")
        parts = meta.split()
        if len(parts) == 3:
            out.add(parts[2])
    return out


def pushed_pointers(top: Path, rel_objects: str, old_tip: str | None) -> tuple[dict[str, tuple[str, int]], str]:
    """``({path: (oid, size)}, scope)`` of the LFS pointers a push adds: those of the index whose blob the old remote tip
    did not hold. Scope is ``"new"``, or ``"all"`` when the old tip is unknown (first push, or not fetched here)."""
    old = _tree_blobs(top, old_tip, rel_objects) if old_tip else None
    out: dict[str, tuple[str, int]] = {}
    for blob, path in _indexed_objects(top, rel_objects):
        if old is not None and blob in old:
            continue
        data = subprocess.run(["git", "-C", str(top), "cat-file", "blob", blob], capture_output=True).stdout
        m_oid = re.search(rb"^oid sha256:([0-9a-f]{64})$", data, re.M)
        m_sz = re.search(rb"^size (\d+)$", data, re.M)
        if not (is_pointer(data) and m_oid and m_sz):
            raise GateFailure("a committed object is not a well-formed LFS pointer")
        out[path] = (m_oid.group(1).decode(), int(m_sz.group(1)))
    return out, ("new" if old is not None else "all")


def remote_lfs_check(top: Path, remote: str, branch: str, rel_objects: str, old_tip: str | None = None) -> dict:
    """Light remote check after a push: fetch ONLY the objects this push added (``git lfs fetch --include`` into an
    empty throwaway LFS store, shallow ``--depth 1`` branch fetch) and count what arrived with the declared size.
    ``lfs_missing_remote`` is a number only when this was measured; any failure to measure leaves it ``None`` and
    ``remote_lfs_measured`` false (the CLI exits 1). The cost is the size of the new objects, once, in LFS
    bandwidth (GitHub counts it per account)."""
    import shutil
    import tempfile
    res: dict = {"remote_lfs_measured": False, "lfs_missing_remote": None}
    tmp = tempfile.mkdtemp(prefix="ma-lfscheck-")
    try:
        try:
            added, scope = pushed_pointers(top, rel_objects, old_tip)
        except GateFailure as e:
            res["remote_lfs_note"] = str(e)[:120]
            return res
        res["remote_lfs_scope"] = scope
        if not added:
            res.update(remote_lfs_measured=True, lfs_missing_remote=0, remote_lfs_objects=0)
            return res
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        url = git(top, "remote", "get-url", remote).stdout.strip() or remote
        probe = Path(tmp, "probe")                       # an empty repository with an empty LFS store of its own

        def run(*a):
            return subprocess.run(["git", *a], capture_output=True, text=True, env=env)
        ok = (run("init", "-q", str(probe)).returncode == 0
              and run("-C", str(probe), "lfs", "install", "--local", "--skip-repo").returncode == 0
              and run("-C", str(probe), "remote", "add", "origin", url).returncode == 0
              and run("-C", str(probe), "fetch", "-q", "--depth", "1", "origin", branch).returncode == 0)
        head = run("-C", str(probe), "rev-parse", "FETCH_HEAD").stdout.strip() if ok else ""
        if not head:
            res["remote_lfs_note"] = "the remote could not be read; the remote objects were not measured"
            return res
        paths = sorted(added)
        last = None
        for i in range(0, len(paths), 40):                # chunks keep the command line short
            last = run("-C", str(probe), "lfs", "fetch", "origin", head, "--include=" + ",".join(paths[i:i + 40]))
        store = {}
        root = probe / ".git" / "lfs" / "objects"
        if root.is_dir():
            for p in root.rglob("*"):
                if p.is_file() and len(p.name) == 64:
                    store[p.name] = p.stat().st_size
        missing = sorted(o for o, sz in added.values() if store.get(o) != sz)
        if last is not None and last.returncode != 0 and not store and "missing object" not in (last.stderr or ""):
            res["remote_lfs_note"] = "git lfs fetch failed; the remote objects were not measured"
            return res
        res.update(remote_lfs_measured=True, lfs_missing_remote=len(missing), remote_lfs_objects=len(added))
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def sync(arc: Archive, *, message: str, push: bool, remote: str = "origin") -> dict:
    """Stage the archive folder, refuse unless every object of the index is an LFS pointer, commit, optionally
    push and then say honestly what was and was not measured. Hooks always run.

    Refusals (exit 1, nothing committed): LFS routing or filter missing, objects ignored by git (they would be
    left out without a word), a plain git blob among the objects, AR13 at FAIL.
    """
    from . import budget, gitsetup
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
    ign = gitsetup.ignored_probe_paths(cfg, top)
    hidden = git(top, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", rel_objects, check=True).stdout
    hidden_objs = [h for h in hidden.split("\0") if h and not h.endswith(".partial")]
    if ign or hidden_objs:
        raise GateFailure("sync: git ignores archive objects, so they would not be committed "
                          "(run: motion-archive init; nothing was staged)")
    share = budget.measure(arc)
    if share.status == "FAIL":
        raise GateFailure(f"sync: AR13 FAIL, the LFS storage share is {share.share:.2f} of the quota; nothing was staged")
    git(top, "add", "--", archive_rel, check=True)
    bad = non_pointer_objects(top, rel_objects)
    if bad:
        staged = set(_staged_objects(top, rel_objects))
        git(top, "reset", "-q", "--", archive_rel)
        raise GateFailure(f"sync: {len(bad)} object(s) are not LFS pointers ({len([b for b in bad if b in staged])} staged "
                          "now); nothing was committed")
    result = {"committed": False, "pushed": False, "lfs_missing_remote": None, "ar13": share.status,
              "ar13_share": round(share.share, 6)}
    if git(top, "diff", "--cached", "--quiet", "--", archive_rel).returncode != 0:
        git(top, "commit", "-m", message, "--", archive_rel, check=True)
        result["committed"] = True
    if push:
        branch = git(top, "rev-parse", "--abbrev-ref", "HEAD", check=True).stdout.strip()
        old_tip = _remote_tip(top, remote, branch)            # before the push: what the remote held until now
        git(top, "lfs", "push", remote, branch, check=True)     # objects first, so the remote never points at nothing
        git(top, "push", remote, branch, check=True)
        result["pushed"] = True
        result.update(remote_lfs_check(top, remote, branch, rel_objects, old_tip))
        result["ar41"] = {"status": "INFO", "message": "LFS bandwidth is not measurable locally"}
    return result
