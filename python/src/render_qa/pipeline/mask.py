"""Mask machine-specific paths in text that is written to shared files (table.md, table.json, gate-result.json).

The home directory becomes ``~``, any other absolute path is reduced to its file name (or ``<dir>`` when it has
none), and the user name is replaced wherever it still appears.
"""
from __future__ import annotations

import getpass
import os
import re
from pathlib import Path

from .. import provenance

# a quoted absolute path (may contain spaces), or an unquoted one up to white space or a delimiter
_QUOTED = re.compile(r"""(['"])((?:[A-Za-z]:[\\/]|\\\\|/)[^'"\r\n]*)\1""")
_BARE = re.compile(r"""(?<![\w.~-])((?:[A-Za-z]:[\\/]|\\\\|/)[^\s'"<>|*?,;)]+)""")


def _user_names() -> set[str]:
    names = set()
    try:
        names.add(getpass.getuser())
    except Exception:  # noqa: BLE001  no user name available: nothing to add
        pass
    home = Path.home().name
    if home:
        names.add(home)
    return {n for n in names if len(n) >= 3}


def _reduce(p: str) -> str:
    return provenance._display_value(p)


def _under_home(m: re.Match) -> str:
    """``HOME`` alone -> ``~``; ``HOME/a/b/c.txt`` -> ``~/c.txt``."""
    parts = [p for p in re.split(r"[\\/]", m.group("rest") or "") if p]
    return "~/" + parts[-1] if parts else "~"


def mask(text: object) -> str:
    s = str(text)
    home = str(Path.home())
    for form in {home, home.replace("\\", "/"), os.path.realpath(home)}:
        if form and len(form) > 3:
            # the whole subtree below home is hidden: only the last name is kept (session ids, project and
            # user folder names in between do not appear in a shared file)
            s = re.sub(re.escape(form) + r"(?P<rest>[\\/][^\s'\"<>|*?,;)]*)?", _under_home, s, flags=re.I)
    s = _QUOTED.sub(lambda m: m.group(1) + _reduce(m.group(2)) + m.group(1), s)
    s = _BARE.sub(lambda m: _reduce(m.group(1)), s)
    for n in _user_names():
        s = re.sub(re.escape(n), "<user>", s, flags=re.I)
    return s
