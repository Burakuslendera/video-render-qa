#!/usr/bin/env python3
"""d8_prov.py: where did this evidence come from? (package D8)

Every evidence record of D8 carries a ``provenance`` block, so that the gate report can refuse evidence from another
commit, from a dirty tree, or from a copy of the sources that is not the committed one. Standard library only.

    python -I d8_prov.py write-source --out <file>             before copying the tree to a machine without ``.git``
    python -I d8_prov.py stamp-wheel --wheel <whl>             after ``maturin build``: bind the wheel to the head

``collect(root)`` is what the runners call. Two sources:

* ``git``: ``root`` is inside a checkout. head = ``git rev-parse HEAD``, tree = the git tree object of ``root`` (its whole
  committed content), dirty = anything modified or untracked under ``root`` (ignored files do not count).
* ``source-file``: ``root/.d8_source.json`` written by ``write-source`` before the copy (a VM gets a tar of the tracked
  files, no ``.git``). The runner re-hashes every listed file and lists extra files, so a stale or edited copy is
  ``verified: false``. The head and tree come from the file; they are as honest as the copy step.

A runner that cannot establish a head records an empty one; the report treats that as NOTM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SOURCE_FILE = ".d8_source.json"
SCHEMA = "d8-source/1"
# never part of the committed content, whatever the machine: build output, caches, fuzz working directories
# fixtures of the sibling packages that the Rust tests include (golden vectors, reference code); copied and checked with the tree
SIBLINGS = ("../physanim", "../motion_archive")
SKIP_DIRS = {"target", "__pycache__", ".git", ".pytest_cache", "artifacts", "corpus", "coverage"}


def _git(root: Path, *args: str) -> tuple[int, str]:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 127, ""


def blob_id(path: Path) -> str:
    """The git blob id of a working-tree file (line endings normalised, as ``* text=auto eol=lf`` does)."""
    data = path.read_bytes()
    if b"\0" not in data:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (git object id, not security)


def _walk(root: Path) -> set[str]:
    out: set[str] = set()
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            rel = (Path(dirpath) / f).relative_to(root).as_posix()
            if rel == SOURCE_FILE or f.endswith(".pyc"):
                continue
            out.add(rel)
    return out


def from_git(root: Path) -> dict | None:
    code, head = _git(root, "rev-parse", "HEAD")
    if code != 0 or not head:
        return None
    _, tree = _git(root, "rev-parse", "HEAD:./")
    paths = [".", *[sib for sib in SIBLINGS if (root / sib).is_dir()]]
    _, status = _git(root, "status", "--porcelain", "--untracked-files=normal", "--", *paths)
    return {"source": "git", "git_head": head, "tree": tree, "dirty": bool(status), "verified": bool(tree),
            "problems": [] if tree else ["tree id unavailable"], "dirty_entries": status.splitlines()[:5]}


def from_source_file(root: Path) -> dict | None:
    f = root / SOURCE_FILE
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if doc.get("schema") != SCHEMA:
        return None
    files: dict[str, str] = doc.get("files", {})
    problems: list[str] = []
    for rel, want in files.items():
        p = root / rel
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif blob_id(p) != want:
            problems.append(f"changed {rel}")
    seen = _walk(root)
    for sib in SIBLINGS:  # fixtures of the sibling packages: a file that was never listed is as suspect as one in the tree
        if (root / sib).is_dir():
            seen |= {f"{sib}/{rel}" for rel in _walk(root / sib)}
    extra = sorted(seen - set(files))
    problems += [f"extra {rel}" for rel in extra]
    return {"source": "source-file", "git_head": doc.get("git_head", ""), "tree": doc.get("tree", ""),
            "dirty": bool(doc.get("dirty", True)), "verified": not problems and bool(files), "problems": problems[:10],
            "files_checked": len(files)}


def collect(root: Path) -> dict:
    """The provenance block of the sources under ``root`` (``modules/mjbx``)."""
    for fn in (from_git, from_source_file):
        got = fn(root)
        if got:
            return got
    return {"source": "none", "git_head": "", "tree": "", "dirty": True, "verified": False,
            "problems": ["neither a git checkout nor a .d8_source.json"]}


def write_source(root: Path, out: Path) -> dict:
    """Describe the committed tree under ``root`` so a copy without ``.git`` can be checked on the other side."""
    prov = from_git(root)
    if prov is None:
        raise SystemExit("not a git checkout")
    code, listing = _git(root, "ls-files", "-s", "--", ".", *[sib for sib in SIBLINGS if (root / sib).is_dir()])
    files = {}
    for line in listing.splitlines():
        meta, rel = line.split("\t", 1)
        files[rel] = meta.split()[1]
    doc = {"schema": SCHEMA, "git_head": prov["git_head"], "tree": prov["tree"], "dirty": prov["dirty"], "files": files}
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="ascii")
    return doc


def stamp_wheel(wheel: Path, root: Path) -> dict:
    """Write ``<wheel>.d8-build.json``: the wheel's sha256 and the commit it was built from (call right after the build)."""
    prov = collect(root)
    doc = {"schema": "d8-wheel/1", "wheel": wheel.name, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
           "git_head": prov["git_head"], "tree": prov["tree"], "dirty": prov["dirty"], "verified": prov["verified"]}
    Path(str(wheel) + ".d8-build.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="ascii")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write-source")
    w.add_argument("--out", required=True)
    w.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    s = sub.add_parser("stamp-wheel")
    s.add_argument("--wheel", required=True)
    s.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args(argv)
    if a.cmd == "write-source":
        doc = write_source(Path(a.root), Path(a.out))
        print(f"{a.out}: head {doc['git_head'][:12]} tree {doc['tree'][:12]} dirty {doc['dirty']} files {len(doc['files'])}")
    else:
        doc = stamp_wheel(Path(a.wheel), Path(a.root))
        print(f"{a.wheel}: sha256 {doc['sha256'][:16]} head {doc['git_head'][:12]} dirty {doc['dirty']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
