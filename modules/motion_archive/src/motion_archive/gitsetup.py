"""Target repository setup: what the host repository must say so that archive objects reach git-LFS.

Everything here is measured with git itself (``check-ignore``, ``check-attr``), never assumed from the text of a
file: a host repository often ignores ``*.npz`` or ``*.png`` and a plain ``git add`` then drops the objects
without a word.
"""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .errors import GateFailure
from .repo import git, toplevel

SAMPLE_OBJECT = "sha256/00/00/{h}.{ext}"
_PROBE_HEX = "0" * 64
# extensions the archive writes (motion-l1 npz, text objects, images of a look) and the host repository tends to ignore
PROBE_EXTS = ("npz", "json", "xml", "toml", "png", "bin", "npy")


def _rel_objects(cfg: Config, top: Path) -> str:
    return (cfg.archive_dir.resolve() / "objects").relative_to(top).as_posix()


def ignored_probe_paths(cfg: Config, top: Path) -> list[str]:
    """The probe paths that git ignores. Empty means every extension the archive writes is tracked."""
    rel = _rel_objects(cfg, top)
    bad = []
    for ext in PROBE_EXTS:
        path = f"{rel}/{SAMPLE_OBJECT.format(h=_PROBE_HEX, ext=ext)}"
        if git(top, "check-ignore", "-q", "--", path).returncode == 0:
            bad.append(ext)
    return bad


def ensure_objects_not_ignored(cfg: Config, top: Path) -> dict:
    """Append ``!/<root>/objects/**`` to the work tree's ``.gitignore`` when objects are ignored, then measure again.

    Returns ``{"ignored_before": [...], "ignored_after": [...], "written": bool}``. ``ignored_after`` is not
    empty when something else (a global excludes file, an ignored parent folder) still wins; the caller refuses.
    """
    before = ignored_probe_paths(cfg, top)
    written = False
    if before:
        rel = _rel_objects(cfg, top)
        line = f"!/{rel}/**"
        gi = top / ".gitignore"
        text = gi.read_text(encoding="utf-8") if gi.exists() else ""
        if line not in text.splitlines():
            body = text + ("" if (not text or text.endswith("\n")) else "\n") + line + "\n"
            gi.write_text(body, encoding="utf-8", newline="\n")
            written = True
    after = ignored_probe_paths(cfg, top) if before else []
    return {"ignored_before": before, "ignored_after": after, "written": written}


def merge_driver_of_catalog(cfg: Config, top: Path) -> str:
    rel = cfg.catalog_dir.resolve().relative_to(top).as_posix()
    out = git(top, "check-attr", "merge", "--", f"{rel}/2026-01.jsonl").stdout.strip()
    return out.rsplit(":", 1)[-1].strip()


def require_git_tree(cfg: Config) -> Path:
    top = toplevel(cfg.base)
    if top is None:
        raise GateFailure("the archive folder is not inside a git work tree")
    return top
