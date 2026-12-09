"""Shared check for the stored-result privacy tests: a whole result holds no absolute path, no temp-dir segment
and no home-folder or account name. The names are read at run time, never written literally."""
import getpass
import re
from pathlib import Path

# a drive path, a UNC path or a rooted POSIX path under a usual top folder
ABS = re.compile(r"[A-Za-z]:[\\/]|\\\\[\w$.-]+\\|(?<![\w.])/(?:home|tmp|var|usr|Users|private|mnt|hm)/")


def strings(obj):
    """Every string in a nested structure, dict keys included."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(k)
            yield from strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings(v)


def assert_no_leak(obj, tmp_path: Path, extra=()):
    found = list(strings(obj))
    for s in found:
        assert not ABS.search(s), f"an absolute path is stored: {s!r}"
    blob = "\n".join(found).lower()
    segs = [str(tmp_path), tmp_path.parent.name, "pytest-of", Path.home().name, getpass.getuser(), *extra]
    for seg in segs:
        if len(seg) >= 3:
            assert seg.lower() not in blob, "a temp-dir segment, home-folder or account name is stored"
