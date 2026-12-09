"""glyph-check: does a font's cmap cover the characters a render needs? (gate-result/1, namespace GL)

  GL01  font covers the Turkish default set   the twelve letters U+00E7 U+00C7 U+011F U+011E U+0131 U+0130
                                              U+00F6 U+00D6 U+015F U+015E U+00FC U+00DC (always checked unless
                                              --no-default-set)
  GL02  font covers the given text            every non-whitespace, non-control character of --chars and
                                              --text-file (only emitted when such text is given)

Both are contracts, not style: the cmap lookup is exact, so a missing character is a measured fact and FAILs.

The reader is a small built-in sfnt/cmap parser (standard library only, no fontTools). It reads TrueType and
OpenType-CFF fonts (``0x00010000``, ``true``, ``OTTO``) and TrueType collections (``ttcf``, face chosen with
``--face``). WOFF and WOFF2 are refused ("unsupported container"): decompress them first. Every offset and length
is bounds-checked, loop counts are capped by the table sizes, and a damaged file is a clean error (exit 2), never a
hang or a traceback.

Several ``--font`` options give the UNION of their coverage, so the order does not change the verdict. ffmpeg
``drawtext`` takes exactly ONE font file and has no fallback: to check what drawtext will draw, pass that font alone;
a union can PASS text that drawtext renders as missing-glyph boxes. A collection face is chosen per font with
``PATH#N``; ``--face`` is only the default for collections and is ignored for plain fonts.

From one font the best Unicode cmap subtable is used, in this order: (3,10), (0,4) and (0,6), (3,1), other (0,*); within
one platform/encoding format 12 comes first. Subtables with an unsupported format are skipped and every subtable is
tried at most once, under one work budget shared by all attempts (a crafted font cannot repeat an expensive failing
parse). A code point is covered when it maps to a glyph id that is not 0 and below ``maxp.numGlyphs``. A font with no
Unicode subtable (Mac Roman or symbol only) contributes nothing and is listed in ``detail.skipped_fonts``; if no font
has one the run is an error.

Limit: cmap coverage does not prove the glyph is drawn. A font can map a code point to a glyph with an empty
outline (a ``.notdef``-like box or blank). That is not measured here.

  python -m render_qa.glyph_check --font F.ttf [--font G.ttf] [--chars TEXT] [--text-file T.txt]
         [--face N] [--no-default-set] [-o result.json]
"""
from __future__ import annotations

import argparse
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

from . import gates as G
from .config import guard as _config_guard
from .pathscrub import safe_name, scrub_text

TOOL = "render_qa.glyph_check"
TOOL_VERSION = "0.1.0"

# U+00E7 U+00C7 U+011F U+011E U+0131 U+0130 U+00F6 U+00D6 U+015F U+015E U+00FC U+00DC, written as escapes so this
# file stays ASCII (the repository leak-guard rejects non-English letters).
DEFAULT_SET = "\u00e7\u00c7\u011f\u011e\u0131\u0130\u00f6\u00d6\u015f\u015e\u00fc\u00dc"

MAX_FONT_BYTES = 512 * 1024 * 1024   # threshold-source: M (resource bound, not a quality threshold: the largest CJK fonts are ~100 MB; bigger is not a font)
MAX_TEXT_BYTES = 64 * 1024 * 1024    # threshold-source: M (resource bound for --text-file, not a quality threshold)
MAX_LISTED_MISSING = 50              # threshold-source: M (report size cap only: the missing count is always exact)
MAX_FACES = 4096                     # threshold-source: M (loop cap for a ttcf offset list, bounded further by the file size)
MAX_SUBTABLE_TRIES = 4               # threshold-source: M (attempt cap: a real font has at most a handful of Unicode subtables)
MAX_CMAP_WORK = 0x20000 + 0x110000   # threshold-source: M (shared budget of code points enumerated over ALL subtable attempts of one font: one capped format 4 plus one full format 12; a real font needs less than half of it)
MAX_CODEPOINT = 0x10FFFF             # threshold-source: M (Unicode code space)
MAX_BMP_SPAN = 0x10000 + 0x10000     # threshold-source: M (format 4 maps at most the 65536 BMP code points; segments of a valid font do not overlap, the cap stops a crafted font that repeats the whole range)
MAX_FMT12_SPAN = 2 * (MAX_CODEPOINT + 1)   # threshold-source: M (format 12 groups are sorted and disjoint in a valid font; twice the code space is the loop cap)

_GATE_DEFAULT = "GL01"
_GATE_TEXT = "GL02"


class FontError(ValueError):
    """The font cannot be read as an sfnt with a Unicode cmap. The message is safe to print."""


class UnsupportedContainer(FontError):
    pass


# ---------------------------------------------------------------- byte access

class _Reader:
    """Bounds-checked big-endian reads over one bytes object."""

    def __init__(self, data: bytes):
        self.d = data

    def u16(self, off: int) -> int:
        if off < 0 or off + 2 > len(self.d):
            raise FontError("truncated or damaged font: read past the end of the file")
        return struct.unpack_from(">H", self.d, off)[0]

    def u32(self, off: int) -> int:
        if off < 0 or off + 4 > len(self.d):
            raise FontError("truncated or damaged font: read past the end of the file")
        return struct.unpack_from(">I", self.d, off)[0]

    def need(self, off: int, n: int, what: str) -> None:
        if off < 0 or n < 0 or off + n > len(self.d):
            raise FontError(f"truncated or damaged font: {what} lies outside the file")


# ---------------------------------------------------------------- sfnt container

_SFNT_MAGICS = (b"\x00\x01\x00\x00", b"true", b"OTTO")


def _face_offset(r: _Reader, face: int, explicit: bool = True) -> int:
    d = r.d
    if len(d) < 12:
        raise FontError("not a font: file is too small")
    magic = bytes(d[:4])
    if magic in (b"wOFF", b"wOF2"):
        raise UnsupportedContainer("unsupported container: WOFF/WOFF2 (decompress to TTF/OTF first)")
    if magic == b"ttcf":
        n = r.u32(8)
        if n == 0 or n > MAX_FACES:
            raise FontError("damaged font collection: bad face count")
        if not 0 <= face < n:
            raise FontError(f"face index {face} is outside the collection (it has {n} faces)")
        r.need(12, 4 * n, "collection offset list")
        return r.u32(12 + 4 * face)
    if face != 0 and explicit:
        raise FontError("a face index is only valid for a font collection (.ttc)")
    if magic not in _SFNT_MAGICS:
        raise FontError("not an sfnt font (unknown file signature)")
    return 0


def _find_table(r: _Reader, face_off: int, tag: bytes) -> tuple[int, int]:
    """(offset, length) of a table of the face at `face_off`."""
    r.need(face_off, 12, "table directory header")
    if bytes(r.d[face_off:face_off + 4]) not in _SFNT_MAGICS:
        raise FontError("damaged font: the face header is not an sfnt header")
    n = r.u16(face_off + 4)
    r.need(face_off + 12, 16 * n, "table directory")
    for i in range(n):       # n <= 65535 and the directory is inside the file
        rec = face_off + 12 + 16 * i
        if bytes(r.d[rec:rec + 4]) == tag:
            off, length = r.u32(rec + 8), r.u32(rec + 12)
            r.need(off, length, f"{tag.decode('ascii')} table")
            return off, length
    raise FontError(f"font has no {tag.decode('ascii')} table")


# ---------------------------------------------------------------- cmap subtables

class _Budget:
    """One work budget for a whole font: the code points enumerated by ALL subtable attempts together. A crafted
    font cannot make the reader repeat an expensive failing parse (many encoding records, or one record that
    fails late) because every attempt spends from the same budget, and running out is a clean FontError that is
    not retried with another subtable."""

    def __init__(self, limit: int):
        self.left = limit

    def spend(self, n: int) -> None:
        self.left -= n
        if self.left < 0:
            raise _BudgetExceeded("damaged font: cmap needs more work than any real font (work budget exceeded)")


class _BudgetExceeded(FontError):
    pass


class NoUnicodeCmap(FontError):
    """The font has a cmap but no Unicode subtable we can read (Mac Roman only, Windows symbol only)."""


def _fmt0(r: _Reader, off: int, end: int, ng: int | None, bud: _Budget) -> set[int]:
    if off + 6 + 256 > end:
        raise FontError("damaged font: cmap format 0 subtable overruns its table")
    r.need(off, 6 + 256, "cmap format 0 subtable")
    bud.spend(256)
    return {c for c in range(256) if r.d[off + 6 + c] != 0 and (ng is None or r.d[off + 6 + c] < ng)}


def _fmt6(r: _Reader, off: int, end: int, ng: int | None, bud: _Budget) -> set[int]:
    first, count = r.u16(off + 6), r.u16(off + 8)
    if first + count > 0x10000:
        raise FontError("damaged font: cmap format 6 range passes U+FFFF")
    if off + 10 + 2 * count > end:
        raise FontError("damaged font: cmap format 6 subtable overruns its table")
    bud.spend(count)
    return {first + i for i in range(count)
            if (g := r.u16(off + 10 + 2 * i)) != 0 and (ng is None or g < ng)}


def _fmt4(r: _Reader, off: int, end: int, ng: int | None, bud: _Budget) -> set[int]:
    seg2 = r.u16(off + 6)
    if seg2 % 2:
        raise FontError("damaged font: cmap format 4 has an odd segCountX2")
    seg = seg2 // 2
    ends = off + 14
    starts = ends + seg2 + 2
    deltas = starts + seg2
    ranges = deltas + seg2
    glyphs = ranges + seg2
    if glyphs > end:
        raise FontError("damaged font: cmap format 4 arrays overrun the table")
    out: set[int] = set()
    span = 0
    for i in range(seg):
        lo, hi = r.u16(starts + 2 * i), r.u16(ends + 2 * i)
        if hi < lo:
            raise FontError("damaged font: cmap format 4 segment ends before it starts")
        span += hi - lo + 1
        if span > MAX_BMP_SPAN:
            raise FontError("damaged font: cmap format 4 segments cover more than the code space")
        bud.spend(hi - lo + 1)
        delta, ro = r.u16(deltas + 2 * i), r.u16(ranges + 2 * i)
        if ro == 0:
            for c in range(lo, hi + 1):
                gid = (c + delta) & 0xFFFF
                if c != 0xFFFF and gid != 0 and (ng is None or gid < ng):
                    out.add(c)
        else:
            base = ranges + 2 * i + ro
            if base + 2 * (hi - lo + 1) > end:        # the glyph array is inside the cmap table, not just the file
                raise FontError("damaged font: cmap format 4 range offset points outside the table")
            for c in range(lo, hi + 1):
                if c == 0xFFFF:
                    continue
                g = r.u16(base + 2 * (c - lo))
                gid = (g + delta) & 0xFFFF
                if g != 0 and gid != 0 and (ng is None or gid < ng):
                    out.add(c)
    return out


def _fmt12(r: _Reader, off: int, end: int, ng: int | None, bud: _Budget) -> set[int]:
    n = r.u32(off + 12)
    if off + 16 + 12 * n > end:
        raise FontError("damaged font: cmap format 12 groups overrun the table")
    out: set[int] = set()
    span = 0
    for i in range(n):       # n is bounded by the table length checked above
        g = off + 16 + 12 * i
        lo, hi, gid = r.u32(g), r.u32(g + 4), r.u32(g + 8)
        if hi < lo or hi > MAX_CODEPOINT:
            raise FontError("damaged font: cmap format 12 group is out of range")
        span += hi - lo + 1
        if span > MAX_FMT12_SPAN:
            raise FontError("damaged font: cmap format 12 groups cover more than the code space")
        bud.spend(hi - lo + 1)
        first = lo + 1 if gid == 0 else lo            # gid + (c - lo) is 0 only for c == lo with gid == 0
        if ng is not None:
            hi = min(hi, lo + (ng - 1 - gid) if ng - 1 >= gid else lo - 1)   # glyph ids at or past numGlyphs are not covered
        out.update(range(first, hi + 1))
    return out


_READERS = {0: _fmt0, 4: _fmt4, 6: _fmt6, 12: _fmt12}


def _rank(platform: int, encoding: int, fmt: int) -> int | None:
    """Preference of a subtable (lower is better); None when it is not a Unicode subtable.
    Order: (3,10); (0,4) and (0,6); (3,1); other (0,*). Within one platform/encoding, format 12 before the rest."""
    if platform == 3 and encoding == 10:
        base = 0
    elif platform == 0 and encoding in (4, 6):
        base = 1
    elif platform == 3 and encoding == 1:
        base = 2
    elif platform == 0:
        base = 3
    else:
        return None           # Mac Roman, Windows symbol or Shift-JIS and the like: not Unicode
    return base * 2 + (0 if fmt == 12 else 1)


def _num_glyphs(r: _Reader, face_off: int) -> int | None:
    try:
        off, length = _find_table(r, face_off, b"maxp")
    except FontError:
        return None
    return r.u16(off + 4) if length >= 6 else None


def cmap_codepoints(data: bytes, face: int = 0, *, explicit_face: bool = True) -> set[int]:
    """The set of code points the font maps to a glyph (see the module docstring). Raises FontError.
    `face` picks the face of a collection; for a plain font it must be 0 unless `explicit_face` is false, in
    which case it is ignored."""
    r = _Reader(data)
    face_off = _face_offset(r, face, explicit_face)
    cm, cm_len = _find_table(r, face_off, b"cmap")
    if cm_len < 4:
        raise FontError("damaged font: cmap table is too short")
    ng = _num_glyphs(r, face_off)
    n = r.u16(cm + 2)
    r.need(cm + 4, 8 * n, "cmap encoding records")
    cands: dict[int, tuple[int, int]] = {}      # subtable offset -> best (rank, record index): one attempt per subtable
    for i in range(n):
        plat, enc, sub = r.u16(cm + 4 + 8 * i), r.u16(cm + 6 + 8 * i), r.u32(cm + 8 + 8 * i)
        if sub + 4 > cm_len:
            continue                        # a record pointing outside the table is ignored; the others may be fine
        fmt = r.u16(cm + sub)
        rk = _rank(plat, enc, fmt)
        if rk is not None and fmt in _READERS:
            cands[cm + sub] = min(cands.get(cm + sub, (rk, i)), (rk, i))
    if not cands:
        raise NoUnicodeCmap("font has no readable Unicode cmap subtable (formats 0, 4, 6, 12)")
    order = sorted((rk, i, off) for off, (rk, i) in cands.items())[:MAX_SUBTABLE_TRIES]
    bud = _Budget(MAX_CMAP_WORK)
    last: FontError | None = None
    for _, _, off in order:
        try:
            return _READERS[r.u16(off)](r, off, cm + cm_len, ng, bud)
        except _BudgetExceeded:
            raise                    # the budget is shared: another subtable cannot be afforded either
        except FontError as e:       # a damaged preferred subtable: try the next one, keep the error if none works
            last = e
    assert last is not None
    raise last


def split_font_arg(arg: str) -> tuple[str, int | None]:
    """`path` or `path#N` (face N of a collection). An existing file named like `a#1` wins over the suffix."""
    if "#" in arg and not Path(arg).is_file():
        head, _, tail = arg.rpartition("#")
        if tail.isdigit() and head:
            return head, int(tail)
    return arg, None


def read_font(path: str | Path, face: int = 0, *, explicit_face: bool = True) -> set[int]:
    p = Path(path)
    size = p.stat().st_size
    if size > MAX_FONT_BYTES:
        raise FontError("not a font: file is larger than the size cap")
    return cmap_codepoints(p.read_bytes(), face, explicit_face=explicit_face)


# ---------------------------------------------------------------- text

def _is_variation_selector(ch: str) -> bool:
    o = ord(ch)
    return 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF


def collect_chars(text: str) -> list[str]:
    """Distinct characters of `text` in first-seen order, without whitespace, control (Cc) and format (Cf, for
    example a byte-order mark or a zero-width joiner) characters and without variation selectors (U+FE00-FE0F,
    U+E0100-E01EF): those are not drawn as a glyph of their own and most fonts do not map them. Combining marks
    such as U+0307 and U+0327 stay required."""
    seen: dict[str, None] = {}
    for ch in text:
        if ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf") or _is_variation_selector(ch):
            continue
        seen.setdefault(ch, None)
    return list(seen)


def read_text_file(path: str | Path) -> str:
    p = Path(path)
    if p.stat().st_size > MAX_TEXT_BYTES:
        raise ValueError("--text-file is larger than the size cap")
    try:
        return p.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("--text-file is not valid UTF-8") from None


# ---------------------------------------------------------------- gates

def _cp(ch: str) -> str:
    return f"U+{ord(ch):04X}"


def _gate(gid: str, name: str, chars: Sequence[str], covered: set[int], fonts: Sequence[str],
          skipped: Sequence[dict] = ()) -> dict:
    missing = [c for c in chars if ord(c) not in covered]
    detail = {
        "fonts": list(fonts),
        "skipped_fonts": list(skipped),
        "required_count": len(chars),
        "missing_count": len(missing),
        "missing": [{"codepoint": _cp(c), "char": c} for c in missing[:MAX_LISTED_MISSING]],
        "missing_listed_cap": MAX_LISTED_MISSING,
        "coverage": "union of the listed fonts' Unicode cmap; a mapped code point is not proof of a non-empty outline",
    }
    # threshold-source: M (a cmap lookup is exact: a code point is mapped or it is not, so a miss may FAIL)
    return G.make_gate(gid, name, G.FAIL if missing else G.PASS, len(missing), "0 missing", None, detail)


def run(fonts: Sequence[str | Path], *, chars: str = "", text: str = "", face: int = 0,
        default_set: bool = True) -> dict:
    """Check the fonts' union coverage and return a gate-result/1 document. Raises FontError / OSError / ValueError.
    A font argument may be `path#N` (face N of a collection); `face` is the default for collections only and is
    ignored for a plain font. A font with no Unicode cmap (Mac Roman or symbol only) contributes nothing and is
    listed in `detail.skipped_fonts`; if no font has one the run is an error."""
    if not fonts:
        raise ValueError("at least one --font is required")
    extra = collect_chars(chars + "\n" + text)
    if not default_set and not extra:
        raise ValueError("nothing to check: give --chars or --text-file, or drop --no-default-set")
    covered: set[int] = set()
    names: list[str] = []
    skipped: list[dict] = []
    inputs: dict[str, str] = {}
    used = 0
    for i, f in enumerate(fonts):
        path, own_face = split_font_arg(str(f))
        base = safe_name(path)
        label = base if base not in inputs else f"{i}_{base}"
        try:
            covered |= read_font(path, own_face if own_face is not None else face, explicit_face=own_face is not None)
            used += 1
        except NoUnicodeCmap as e:
            skipped.append({"font": label, "reason": str(e)})
        except FontError as e:
            raise FontError(f"{label}: {e}") from None
        inputs[label] = G.sha256_file(path)
        names.append(label)
    if not used:
        raise FontError("no font has a readable Unicode cmap: " + "; ".join(f"{d['font']}: {d['reason']}" for d in skipped))
    gate_list = []
    if default_set:
        gate_list.append(_gate(_GATE_DEFAULT, "font covers the Turkish default set", list(DEFAULT_SET), covered, names, skipped))
    if extra:
        gate_list.append(_gate(_GATE_TEXT, "font covers the given text", extra, covered, names, skipped))
    return G.make_result(TOOL, TOOL_VERSION, gate_list, inputs)


class _ScrubbingParser(argparse.ArgumentParser):
    """argparse echoes unrecognised arguments (possibly absolute paths) before any scrub: scrub them here."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(G.EXIT_USAGE, f"{self.prog}: error: {scrub_text(message)}\n")


@_config_guard
def main(argv: Sequence[str] | None = None) -> int:
    ap = _ScrubbingParser(prog="glyph-check", description="Check that font cmaps cover the Turkish letters "
                                 "and any extra text (gates GL01-GL02).")
    ap.add_argument("--font", action="append", required=True, metavar="PATH",
                    help="TTF/OTF/TTC font, or PATH#N for face N of a collection; repeatable. Several fonts: coverage is the "
                         "union (ffmpeg drawtext takes ONE font file: check that font alone)")
    ap.add_argument("--chars", default="", help="extra characters to require")
    ap.add_argument("--text-file", action="append", default=[], metavar="PATH",
                    help="UTF-8 text file whose characters are required (repeatable)")
    ap.add_argument("--face", type=int, default=0, help="default face index for .ttc collections (default 0); ignored for plain fonts; PATH#N overrides it")
    ap.add_argument("--no-default-set", action="store_true", help="do not require the Turkish default set")
    ap.add_argument("-o", "--output", default=None, help="JSON output file (stdout if omitted)")
    try:
        x = ap.parse_args(argv)
    except SystemExit as e:
        return G.EXIT_USAGE if e.code else 0
    try:
        text = "\n".join(read_text_file(p) for p in x.text_file)
        doc = run(x.font, chars=x.chars, text=text, face=x.face, default_set=not x.no_default_set)
    except FontError as e:
        print(f"usage error: {scrub_text(str(e))}", file=sys.stderr)
        return G.EXIT_USAGE
    except ValueError as e:
        print(f"usage error: {scrub_text(str(e))}", file=sys.stderr)
        return G.EXIT_USAGE
    except OSError as e:
        print(f"io error: {type(e).__name__}: {scrub_text(str(e))}", file=sys.stderr)
        return G.EXIT_IO
    except Exception as e:  # noqa: BLE001 - exit-code contract: internal errors are 4, never FAIL
        print(f"internal error: {type(e).__name__}: {scrub_text(str(e))}", file=sys.stderr)
        return G.EXIT_INTERNAL
    if x.output:
        try:
            G.write(x.output, doc)
        except OSError as e:
            print(f"io error: {type(e).__name__}: {scrub_text(str(e))}", file=sys.stderr)
            return G.EXIT_IO
    else:
        print(G.dumps(doc))
    return G.exit_code(doc)


if __name__ == "__main__":
    sys.exit(main())
