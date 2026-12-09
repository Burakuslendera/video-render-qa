"""Free-text and structure scrubbing for stored results: absolute paths become base names, the account and
home-folder name (and its Windows 8.3 short spellings) becomes ``<user>``. ``common.redact_command`` does the
same for an argv; this module is for text that is not an argv (lock owner labels, reasons, messages, tool
output) and for nested values. ``safe_name`` is the one helper for a stored base name."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

from .common import _account_names, _path_basename, _short_home_patterns

# a drive path (letter, colon, separator; also right after a colon, as in "label:" + path), a UNC path (two
# backslashes, host, share) or a rooted POSIX path with at least two parts; it runs to white space or a closing
# quote/bracket, but a space inside is kept when a separator still follows in the same word group
_PATH = re.compile(
    r"""(?:(?<![\w./\\])[A-Za-z]:[\\/]|(?<![:\w./\\])\\\\|(?<![:\w./\\~])/(?=[\w.~-]+/))"""
    r"""(?:[^\s"'<>|*?,;)\]}]| (?=[^\\/\s"']*[\\/]))*""")
_FILE_URL = re.compile(r"file://(\S*)", re.I)


def _one(m: re.Match) -> str:
    s = m.group(0)
    trail = ""
    while s and s[-1] in ".:":
        trail, s = s[-1] + trail, s[:-1]
    return (_path_basename(s) or s) + trail


def _file_url(m: re.Match) -> str:
    """a ``file://`` URL -> the decoded path, which the path pass then reduces to its base name."""
    rest = unquote(m.group(1))
    if re.match(r"/[A-Za-z]:[\\/]", rest):
        rest = rest[1:]
    return rest


def scrub_text(text: str) -> str:
    """``text`` with every absolute path (also in a ``file://`` URL) reduced to its base name and the account
    name and its 8.3 short spellings replaced by ``<user>``. Other URLs are only scrubbed of those names."""
    if not isinstance(text, str) or not text:
        return text
    text = _FILE_URL.sub(_file_url, text)
    text = _PATH.sub(_one, text)
    for n in sorted(_account_names(), key=len, reverse=True):
        text = re.sub(re.escape(n), "<user>", text, flags=re.I)
    for pat in _short_home_patterns():
        text = pat.sub("<user>", text)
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


def safe_name(path) -> str:
    """The base name of a path for storage, with the account name scrubbed (running from the home folder, `.`
    resolves to a name that is the account name)."""
    s = str(path)
    name = Path(s).name or Path(s).resolve().name or s
    return scrub_text(name)
