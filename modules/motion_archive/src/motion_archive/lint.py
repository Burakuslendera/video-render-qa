"""Lint for every catalog line and every text object (LFS content is invisible to leak-guard).

Rules: built-in leak-guard rules (e-mail address, absolute user / home / drive path), non-ASCII text,
the target repository's ``extraPatterns`` and ``scopedPatterns`` (JSON file named in the config), the
maintainer's private pattern file (``$LEAK_GUARD_PATTERNS`` or ``~/.config/leak-guard/patterns.txt``) and
a forbidden-word list kept in the target repository. Matched text is never returned or printed: a
violation names the rule and the location only.

Nothing in the catalog may be non-ASCII, including ``confirmation.quote``: human confirmation quotes are
English, printable ASCII (see ``human.validate_confirmation``). Every string is linted as written.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .errors import ConfigError, LintFailure
from .ids import iter_strings

TEXT_EXTENSIONS = frozenset({"json", "xml", "toml", "txt", "md", "jsonl"})

_BUILTIN = [
    ("e-mail address", re.compile(
        r"(?<![A-Za-z0-9._%+-])(?!noreply@)(?![0-9]*\+?[A-Za-z0-9-]+@users\.noreply\.github\.com)"
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("absolute user path", re.compile(r"\b[A-Za-z]:[\\/]+(Users|Documents and Settings)[\\/]", re.I)),
    ("absolute home path", re.compile(r"(^|[\s\"'(=])/(home|Users)/[^\s/]+")),
    ("absolute drive path", re.compile(r"\b[A-Za-z]:[\\/]+[A-Za-z0-9_.-]+")),
]
_NON_ASCII = ("non-ASCII text", re.compile(r"[^\x00-\x7F]"))


@dataclass(frozen=True)
class Violation:
    rule: str
    location: str

    def as_tuple(self):
        return (self.rule, self.location)


@dataclass
class Rules:
    patterns: list = field(default_factory=list)          # [(name, compiled)] applied everywhere
    scoped: list = field(default_factory=list)            # [(name, compiled, except_globs)]
    words: list = field(default_factory=list)             # compiled word patterns
    ascii_only: bool = True
    archive_root: str = "archive"                          # configured archive folder (virtual lint paths)

    # -- construction -------------------------------------------------------------------------

    @classmethod
    def load(cls, *, base: Path, leak_guard_config: str = "", forbidden_words_file: str = "",
             ascii_only: bool = True, env: Mapping[str, str] | None = None,
             private_patterns: str = "required", archive_root: str = "archive") -> "Rules":
        """``private_patterns``: ``required`` (default) refuses to run without the maintainer's private pattern
        file, like leak-guard does; ``off`` is an explicit opt-out written in the shared config."""
        env = os.environ if env is None else env
        r = cls(ascii_only=ascii_only, archive_root=archive_root)
        if leak_guard_config:
            p = (base / leak_guard_config)
            try:
                cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError) as e:
                raise ConfigError(f"lint: cannot read leak-guard config ({type(e).__name__})") from None
            for i, s in enumerate(cfg.get("extraPatterns", [])):
                r.patterns.append((f"repo pattern #{i + 1}", _compile(s, "i")))
            for i, e in enumerate(cfg.get("scopedPatterns", [])):
                if not isinstance(e, dict) or not isinstance(e.get("pattern"), str):
                    raise ConfigError(f"lint: scopedPatterns[{i}] needs a pattern string")
                flags = str(e.get("flags", "iu")).replace("g", "").replace("y", "")
                r.scoped.append((f"scoped pattern #{i + 1}", _compile(e["pattern"], flags),
                                 [str(x).replace("\\", "/") for x in e.get("exceptPaths", [])]))
        pf = env.get("LEAK_GUARD_PATTERNS")
        priv = Path(pf) if pf else Path.home() / ".config" / "leak-guard" / "patterns.txt"
        if priv.is_file():
            n = 0
            for line in priv.read_text(encoding="utf-8-sig").splitlines():
                line = re.sub(r"(^|\s)#.*$", "", line).strip()
                if line:
                    n += 1
                    r.patterns.append((f"private pattern #{n}", _compile(line, "i")))
        elif pf:
            raise ConfigError("lint: LEAK_GUARD_PATTERNS names a file that does not exist")
        elif private_patterns != "off":
            raise ConfigError("lint: the private pattern file was not found (set LEAK_GUARD_PATTERNS, create "
                              "~/.config/leak-guard/patterns.txt, or set lint.private_patterns = \"off\" on purpose)")
        if forbidden_words_file:
            p = base / forbidden_words_file
            try:
                lines = p.read_text(encoding="utf-8-sig").splitlines()
            except OSError:
                raise ConfigError("lint: forbidden_words_file cannot be read") from None
            for ln in lines:
                w = ln.strip()
                if w and not w.startswith("#"):
                    r.words.append(_Rx(re.compile(r"(?<![A-Za-z0-9])" + re.escape(_mask_traps(w)) + r"(?![A-Za-z0-9])", re.I), True))
        return r

    # -- checking -----------------------------------------------------------------------------

    def check_text(self, text: str, location: str, *, virtual_path: str = "",
                   escaped_only: bool = False) -> list[Violation]:
        """``escaped_only``: non-ASCII text is allowed; patterns see the JSON-escaped form (what git shows)."""
        out: list[Violation] = []
        nfc = unicodedata.normalize("NFC", text)
        seen = json.dumps(nfc, ensure_ascii=True) if escaped_only else nfc
        for name, rx in _BUILTIN:
            if rx.search(seen):
                out.append(Violation(name, location))
        if self.ascii_only and not escaped_only and _NON_ASCII[1].search(nfc):
            out.append(Violation(_NON_ASCII[0], location))
        for name, rx in self.patterns:
            if rx.search(seen):
                out.append(Violation(name, location))
        vp = virtual_path.replace("\\", "/")
        for name, rx, excepts in self.scoped:
            if any(_glob(vp, g) for g in excepts):
                continue
            if rx.search(seen):
                out.append(Violation(name, location))
        for i, rx in enumerate(self.words):
            if rx.search(nfc) or (escaped_only and rx.search(seen)):
                out.append(Violation(f"forbidden word #{i + 1}", location))
        return out

    def check_json(self, obj: Any, location: str, *, virtual_path: str = "") -> list[Violation]:
        out: list[Violation] = []
        for path, s, _is_key in iter_strings(obj):
            loc = location + "#" + ".".join(str(p) for p in path)
            out.extend(self.check_text(s, loc, virtual_path=virtual_path))
        return out


# Python's re.IGNORECASE folds dotless i, dotted I, long s and the Kelvin letter into ASCII letters, so a class such as
# [<Turkish letters>] would match every ASCII "i" or "I". JavaScript (the leak-guard) does not fold them. The four
# characters are therefore moved to private-use code points in the pattern and in the text before matching.
_FOLD_TRAPS = {"\u0131": "\ue001", "\u0130": "\ue002", "\u017f": "\ue003", "\u212a": "\ue004"}
_TRAP_TABLE = {ord(k): v for k, v in _FOLD_TRAPS.items()}
_TRAP_ESCAPES = {"u0131": "\ue001", "u0130": "\ue002", "u017f": "\ue003", "u212a": "\ue004"}


def _mask_traps(text: str) -> str:
    return text.translate(_TRAP_TABLE)


def _mask_pattern(pattern: str) -> str:
    out = _mask_traps(pattern)
    for esc, ch in _TRAP_ESCAPES.items():
        out = re.sub(r"\\" + esc, ch, out, flags=re.I)
    return out


class _Rx:
    """A compiled pattern with ASCII-safe case folding; only ``search`` is needed by the rules."""

    def __init__(self, rx, masked: bool):
        self._rx = rx
        self._masked = masked
        self.pattern = rx.pattern

    def search(self, text: str):
        return self._rx.search(_mask_traps(text) if self._masked else text)


def _compile(pattern: str, flags: str):
    f = 0
    ci = "i" in flags
    if ci:
        f |= re.I
        pattern = _mask_pattern(pattern)
    try:
        return _Rx(re.compile(pattern, f), ci)
    except re.error:
        raise ConfigError("lint: a configured pattern is not a valid regular expression") from None


def _glob(path: str, glob: str) -> bool:
    glob = glob.replace("\\", "/")
    if any(c in glob for c in "*?"):
        return fnmatch.fnmatchcase(path, glob)
    return path == glob or path.startswith(glob.rstrip("/") + "/")


def lint_text_object(rules: Rules, data: bytes, ext: str, location: str) -> list[Violation]:
    """Text objects must be UTF-8 and pass every rule; binary extensions are not text."""
    if ext not in TEXT_EXTENSIONS:
        return []
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [Violation("not valid UTF-8 text", location)]
    return rules.check_text(text, location, virtual_path=f"{rules.archive_root}/objects/x.{ext}")


def require_clean(violations: Iterable[Violation]) -> None:
    v = list(violations)
    if v:
        raise LintFailure([x.as_tuple() for x in v])
