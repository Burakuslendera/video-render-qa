"""Free-text and structure scrubbing for stored results: absolute paths become base names, the account and
home-folder name becomes ``<user>``. ``common.redact_command`` does the same for an argv; this module is for
text that is not an argv (lock owner labels, reasons, messages) and for nested values."""
from __future__ import annotations

import re

from .common import _account_names, _path_basename

# a drive path (letter, colon, separator), a UNC path (two backslashes, host, share) or a rooted POSIX path with at
# least two parts; it runs to white space or a closing quote/bracket, but a space inside is kept when a separator
# still follows in the same word group (a folder name with a space)
_PATH = re.compile(
    r"""(?:(?<![:\w./\\])[A-Za-z]:[\\/]|(?<![:\w./\\])\\\\|(?<![:\w./\\~])/(?=[\w.~-]+/))"""
    r"""(?:[^\s"'<>|*?,;)\]}]| (?=[^\\/\s"']*[\\/]))*""")


def _one(m: re.Match) -> str:
    s = m.group(0)
    trail = ""
    while s and s[-1] in ".:":
        trail, s = s[-1] + trail, s[:-1]
    return (_path_basename(s) or s) + trail


def scrub_text(text: str) -> str:
    """``text`` with every absolute path reduced to its base name and the account name replaced by ``<user>``."""
    if not isinstance(text, str) or not text:
        return text
    text = _PATH.sub(_one, text)
    for n in sorted(_account_names(), key=len, reverse=True):
        text = re.sub(re.escape(n), "<user>", text, flags=re.I)
    return text


def scrub_value(v):
    """``scrub_text`` applied to every string in a nested dict/list (keys are kept)."""
    if isinstance(v, str):
        return scrub_text(v)
    if isinstance(v, dict):
        return {k: scrub_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [scrub_value(x) for x in v]
    return v
