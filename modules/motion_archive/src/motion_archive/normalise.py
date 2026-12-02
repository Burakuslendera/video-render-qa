"""O1 normalisation: leaf accounting (AR16), the deterministic originals zip, and the source-tree fingerprint (AR38).

An imported legacy record keeps its originals where they are (plus one local zip outside the repository). The
archive receives an English-keyed copy. ``check_normalisation`` proves, independently of the adapter, that no
leaf of an original JSON document is lost: every leaf is mapped to a new place, dropped for a reason from a
closed list, or kept only as a hash. Matched text is never printed; reports carry counts and hash prefixes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import ids
from .errors import GateFailure, IOFailure, UsageError

DROP_REASONS = ("absolute_path", "machine_local", "duplicate_of_field", "derived_recomputable")
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_PATHLIKE = re.compile(r"^(?:[A-Za-z]:[\\/]|/(?:home|Users|mnt|media|var|tmp)/|\\\\)")


# ---------------------------------------------------------------- leaves

def pointer(parts: Iterable[Any]) -> str:
    """RFC 6901 style pointer: unambiguous for keys that contain dots, brackets or slashes."""
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def leaves(obj: Any, _parts: tuple = ()) -> dict[str, Any]:
    """Every leaf of a JSON document by pointer. Scalars and empty containers are leaves, so an empty
    list or object is accounted for too."""
    if isinstance(obj, Mapping) and obj:
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out.update(leaves(v, _parts + (k,)))
        return out
    if isinstance(obj, (list, tuple)) and obj:
        out = {}
        for i, v in enumerate(obj):
            out.update(leaves(v, _parts + (i,)))
        return out
    return {pointer(_parts): obj if not isinstance(obj, tuple) else list(obj)}


def get_pointer(doc: Any, ptr: str) -> tuple[bool, Any]:
    cur = doc
    if ptr == "":
        return True, cur
    for raw in ptr.split("/")[1:]:
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, Mapping):
            if key not in cur:
                return False, None
            cur = cur[key]
        elif isinstance(cur, list):
            if not key.isdigit() or int(key) >= len(cur):
                return False, None
            cur = cur[int(key)]
        else:
            return False, None
    return True, cur


def leaf_equal(a: Any, b: Any) -> bool:
    """Equality with ``repr`` semantics for floats: type must agree (a bool is not an int), floats compare by repr."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, float) and isinstance(b, float):
            return repr(a) == repr(b)
        if isinstance(a, float) and isinstance(b, str):      # hashed JSON carries decimals as repr strings
            return repr(a) == b
        return False
    return type(a) is type(b) and a == b


def leaf_sha256(value: Any) -> str:
    """Hash kept for a redacted leaf: sha256 of the canonical JSON of the value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                                     allow_nan=True).encode("ascii")).hexdigest()


def path_sha256(ptr: str) -> str:
    return hashlib.sha256(ptr.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- key map

@dataclass
class KeyMap:
    """Where every leaf of one original JSON document went.

    ``targets``: original pointer -> one of
    ``"/new/pointer"`` (a leaf of ``new_doc``), ``{"dropped": reason, "recompute": {"tool", "from"} | None}``
    or ``{"redacted": sha256}``. ``value_map`` is keyed by the NEW pointer: ``{new_pointer: {old: new}}``."""
    source: Path
    new_doc: dict
    targets: dict[str, Any]
    value_map: dict[str, dict[str, str]] = field(default_factory=dict)

    def validate(self) -> None:
        """Shape errors are usage errors (exit 2), never an AR16 verdict."""
        for orig, t in self.targets.items():
            if isinstance(t, str):
                continue
            if isinstance(t, Mapping) and set(t) == {"redacted"} and isinstance(t["redacted"], str) \
                    and ids.HEX64_RE.fullmatch(t["redacted"]):
                continue
            if isinstance(t, Mapping) and "dropped" in t and set(t) <= {"dropped", "recompute", "sha256"}:
                if "sha256" in t and not (t["dropped"] == "absolute_path" and isinstance(t["sha256"], str)
                                          and ids.HEX64_RE.fullmatch(t["sha256"])):
                    raise UsageError("a dropped leaf may carry a sha256 only for an absolute_path drop")
                if t["dropped"] not in DROP_REASONS:
                    raise UsageError("a dropped leaf has a reason outside the closed list: "
                                     + ", ".join(DROP_REASONS))
                rc = t.get("recompute")
                if rc is not None and not (isinstance(rc, Mapping) and set(rc) == {"tool", "from"}
                                           and isinstance(rc["tool"], str)
                                           and isinstance(rc["from"], list) and rc["from"]
                                           and all(isinstance(x, str) for x in rc["from"])):
                    raise UsageError("recompute must be {tool: str, from: [pointer, ...]}")
                if rc is not None and t["dropped"] != "derived_recomputable":
                    raise UsageError("recompute is only meaningful with derived_recomputable")
                continue
            raise UsageError("a key map target must be a new pointer, a dropped record or a redacted hash")


def auto_key_map(source: Path, doc: Any, *, rules=None, location: str = "legacy") -> KeyMap:
    """Identity mapping with the two safe automatic rules: a string that looks like an absolute path is dropped
    (``absolute_path``); a string that the lint rejects is kept only as a hash. Everything else maps to the
    same pointer in the new document, which is built here (so it is clean by construction)."""
    targets: dict[str, Any] = {}
    new_doc = json.loads(json.dumps(doc))
    for ptr, val in leaves(doc).items():
        if isinstance(val, str) and _PATHLIKE.search(val):
            targets[ptr] = {"dropped": "absolute_path", "recompute": None, "sha256": leaf_sha256(val)}
            _set_pointer(new_doc, ptr, None, remove=True)
        elif rules is not None and (
                (isinstance(val, str) and rules.check_text(val, location))
                or any(rules.check_text(k.replace("~1", "/").replace("~0", "~"), location) for k in ptr.split("/")[1:])):
            targets[ptr] = {"redacted": leaf_sha256(val)}
            _set_pointer(new_doc, ptr, None, remove=True)
        else:
            targets[ptr] = ptr
    return KeyMap(Path(source), new_doc, targets)


def _set_pointer(doc: Any, ptr: str, value: Any, *, remove: bool = False) -> None:
    parts = [p.replace("~1", "/").replace("~0", "~") for p in ptr.split("/")[1:]]
    cur = doc
    for p in parts[:-1]:
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    last = parts[-1]
    if remove:
        if isinstance(cur, list):
            cur[int(last)] = None          # keep the position: the other pointers must stay valid
        else:
            cur.pop(last, None)
    elif isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


# ---------------------------------------------------------------- AR16

_NUMERIC = (int, float)


def _under(orig: Mapping[str, Any], prefix: str) -> list[tuple[str, Any]]:
    if prefix in orig:
        return [(prefix, orig[prefix])]
    pre = prefix.rstrip("/") + "/"
    return sorted((k, v) for k, v in orig.items() if k.startswith(pre))


def _rc_copy(orig, src):
    items = _under(orig, src[0])
    if len(items) != 1:
        raise ValueError("copy needs exactly one leaf")
    return items[0][1]


def _rc_count(orig, src):
    return len(_under(orig, src[0]))


def _numbers(orig, src):
    vals = []
    for s in src:
        for _k, v in _under(orig, s):
            if isinstance(v, bool) or not isinstance(v, _NUMERIC):
                raise ValueError("not numeric")
            vals.append(v)
    if not vals:
        raise ValueError("nothing to reduce")
    return vals


def _rc_sum(orig, src):
    v = _numbers(orig, src)
    return math.fsum(v) if any(isinstance(x, float) for x in v) else sum(v)


RECOMPUTE_TOOLS = {"copy": _rc_copy, "count": _rc_count, "sum": _rc_sum,
                   "max": lambda o, s: max(_numbers(o, s)), "min": lambda o, s: min(_numbers(o, s))}


@dataclass
class Ar16:
    leaves: int = 0
    mapped: int = 0
    dropped: int = 0
    redacted: int = 0
    missing: int = 0              # original leaves with no target
    extra: int = 0                # targets that name no original leaf
    value_diffs: int = 0
    unrecomputable: int = 0
    recompute_diffs: int = 0

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.value_diffs or self.unrecomputable or self.recompute_diffs) \
            and self.leaves == self.mapped + self.dropped + self.redacted

    def add(self, o: "Ar16") -> None:
        for f in self.__dataclass_fields__:
            setattr(self, f, getattr(self, f) + getattr(o, f))

    def as_detail(self) -> dict:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


def check_normalisation(km: KeyMap) -> Ar16:
    """Independent leaf check of one original JSON against its key map (never trusts the adapter's own claim)."""
    km.validate()
    try:
        orig_doc = json.loads(Path(km.source).read_text(encoding="utf-8-sig"))
    except OSError:
        raise IOFailure("an original JSON document cannot be read") from None
    except json.JSONDecodeError:
        raise UsageError("an original document is not valid JSON") from None
    orig = leaves(orig_doc)
    r = Ar16(leaves=len(orig))
    r.missing = len([p for p in orig if p not in km.targets])
    r.extra = len([p for p in km.targets if p not in orig])
    for ptr, val in orig.items():
        t = km.targets.get(ptr)
        if t is None:
            continue
        if isinstance(t, str):
            found, new = get_pointer(km.new_doc, t)
            vm = km.value_map.get(t, {})
            expect = vm[val] if isinstance(val, str) and val in vm else val
            if found and leaf_equal(expect, new):
                r.mapped += 1
            else:
                r.value_diffs += 1
        elif "redacted" in t:
            if leaf_sha256(val) == t["redacted"]:
                r.redacted += 1
            else:
                r.value_diffs += 1
        else:
            rc = t.get("recompute")
            if t["dropped"] == "derived_recomputable":
                if rc is None:
                    r.unrecomputable += 1
                    continue
                fn = RECOMPUTE_TOOLS.get(rc["tool"])
                try:
                    got = fn(orig, rc["from"]) if fn else None
                except ValueError:
                    fn = None
                if fn is None:
                    r.unrecomputable += 1
                    continue
                if not leaf_equal(got, val):
                    r.recompute_diffs += 1
                    continue
            r.dropped += 1
    return r


def key_map_doc(kms: Iterable[KeyMap], value_map_sha256: str | None = None) -> dict:
    """``key-map/1``: original key names appear only as hashes."""
    docs = []
    for km in kms:
        entries = []
        for ptr, t in sorted(km.targets.items()):
            entries.append({"orig_path_sha256": path_sha256(ptr), "to": t})
        docs.append({"source_sha256": ids.sha256_file(km.source), "leaves": len(km.targets), "map": entries,
                     "value_map_sha256": value_map_sha256})
    return {"schema": "key-map/1", "documents": docs}


# ---------------------------------------------------------------- originals zip (O1)

def zip_inside_repo(zip_dir: Path, *tops: Path | None) -> bool:
    z = Path(zip_dir).resolve()
    for t in tops:
        if t is None:
            continue
        try:
            z.relative_to(Path(t).resolve())
            return True
        except ValueError:
            continue
    return False


def write_originals_zip(dest: Path, members: Mapping[str, Path]) -> dict:
    """Write a deterministic zip (sorted members, fixed date, DEFLATE), then read it back and compare every member
    with its source. Returns ``{sha256, size, members: [{name_sha256, sha256, size}]}``. A failure raises and leaves
    no zip behind under ``dest``."""
    dest = Path(dest)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise IOFailure("the originals zip folder cannot be created") from None
    tmp = dest.parent / f".{dest.name}.{secrets.token_hex(4)}.partial"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name in sorted(members):
                zi = zipfile.ZipInfo(name, ZIP_DATE)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                zi.create_system = 3
                z.writestr(zi, Path(members[name]).read_bytes())
        info = []
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise GateFailure("AR38: the originals zip failed its own integrity test")
            for name in sorted(members):
                data = z.read(name)
                src = ids.sha256_file(members[name])
                if ids.sha256_bytes(data) != src:
                    raise GateFailure("AR38: a zip member differs from its original")
                info.append({"name_sha256": ids.sha256_bytes(name.encode("utf-8")), "sha256": src,
                             "size": len(data)})
        if dest.is_dir():
            raise IOFailure("the originals zip target is a folder")
        os.replace(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise IOFailure("the originals zip cannot be written") from None
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"sha256": ids.sha256_file(dest), "size": dest.stat().st_size, "members": info}


def verify_originals_zip(dest: Path, expect: Mapping[str, Any]) -> bool:
    """Does the zip on disk still hold the recorded members with the recorded hashes?"""
    try:
        if ids.sha256_file(dest) != expect["sha256"]:
            return False
        with zipfile.ZipFile(dest) as z:
            got = sorted((ids.sha256_bytes(n.encode("utf-8")), ids.sha256_bytes(z.read(n)), len(z.read(n)))
                         for n in z.namelist())
        want = sorted((m["name_sha256"], m["sha256"], m["size"]) for m in expect["members"])
        return got == want
    except (OSError, zipfile.BadZipFile, KeyError):
        return False


# ---------------------------------------------------------------- AR38 helper

def tree_fingerprint(root: Path) -> str:
    """sha256 over (relative path, size, mtime_ns) of every file under ``root``. Cheap; any write, delete,
    rename or touch of a source file changes it."""
    h = hashlib.sha256()
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0"
                     + str(st.st_size).encode() + b"\0" + str(st.st_mtime_ns).encode() + b"\n")
    return h.hexdigest()
