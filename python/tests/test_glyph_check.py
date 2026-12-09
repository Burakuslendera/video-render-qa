"""glyph-check (GL01-GL02): the built-in cmap reader and the gates. Fonts are built in memory (a bare sfnt with one
cmap table); no font file is committed. Non-ASCII characters are written as escapes (the repository leak-guard)."""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from render_qa import gates as G
from render_qa import glyph_check as gc

TR = gc.DEFAULT_SET
G_BREVE = "\u011f"
ALL_BUT_G_BREVE = [ord(c) for c in TR if c != G_BREVE]


# ---------------------------------------------------------------- synthetic fonts

def fmt4(mapping: dict[int, int], use_range_offset: bool = False) -> bytes:
    """Format 4 subtable for {code: gid}; one segment per code (idDelta) or, with use_range_offset, glyphIdArray."""
    codes = sorted(mapping)
    segs = [(c, c) for c in codes] + [(0xFFFF, 0xFFFF)]
    n = len(segs)
    ends = [e for _, e in segs]
    starts = [s for s, _ in segs]
    deltas, ros, garr = [], [], []
    for i, (s, e) in enumerate(segs):
        if s == 0xFFFF:
            deltas.append(1)
            ros.append(0)
        elif use_range_offset:
            deltas.append(0)
            ros.append(2 * (n - i) + 2 * len(garr))
            garr.append(mapping[s])
        else:
            deltas.append((mapping[s] - s) & 0xFFFF)
            ros.append(0)
    body = struct.pack(">4H", 2 * n, 0, 0, 0)
    body += b"".join(struct.pack(">H", v) for v in ends) + b"\0\0"
    body += b"".join(struct.pack(">H", v) for v in starts)
    body += b"".join(struct.pack(">H", v) for v in deltas)
    body += b"".join(struct.pack(">H", v) for v in ros)
    body += b"".join(struct.pack(">H", v) for v in garr)
    return struct.pack(">HHH", 4, 6 + len(body), 0) + body


def fmt12(groups: list[tuple[int, int, int]]) -> bytes:
    body = b"".join(struct.pack(">3I", *g) for g in groups)
    return struct.pack(">HHIII", 12, 0, 16 + len(body), 0, len(groups)) + body


def fmt6(first: int, gids: list[int]) -> bytes:
    body = b"".join(struct.pack(">H", g) for g in gids)
    return struct.pack(">6H", 6, 10 + len(body), 0, first, len(gids), 0)[:10] + body


def cmap_table(subtables: list[tuple[int, int, bytes]]) -> bytes:
    head = struct.pack(">HH", 0, len(subtables))
    off = 4 + 8 * len(subtables)
    recs, blob = b"", b""
    for plat, enc, sub in subtables:
        recs += struct.pack(">HHI", plat, enc, off + len(blob))
        blob += sub
    return head + recs + blob


def sfnt(tables: dict[bytes, bytes], magic: bytes = b"\x00\x01\x00\x00", base: int = 0) -> bytes:
    n = len(tables)
    off = base + 12 + 16 * n
    recs, blob = b"", b""
    for tag, data in tables.items():
        recs += struct.pack(">4sIII", tag, 0, off + len(blob), len(data))
        blob += data + b"\0" * (-len(data) % 4)
    return magic + struct.pack(">HHHH", n, 0, 0, 0) + recs + blob


def font(codes, kind="fmt4", **kw) -> bytes:
    mapping = {c: 3 + i for i, c in enumerate(sorted(codes))}
    if kind == "fmt4":
        sub = [(3, 1, fmt4(mapping, kw.get("ro", False)))]
    elif kind == "fmt12":
        sub = [(3, 10, fmt12([(c, c, g) for c, g in mapping.items()]))]
    else:
        raise AssertionError(kind)
    return sfnt({b"cmap": cmap_table(sub)})


BASIC = [ord(c) for c in "AaBb0"]


def write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return p


# ---------------------------------------------------------------- the reader

@pytest.mark.parametrize("kind,ro", [("fmt4", False), ("fmt4", True), ("fmt12", False)])
def test_reader_returns_exactly_the_mapped_codepoints(kind, ro):
    codes = BASIC + [ord(c) for c in TR]
    assert gc.cmap_codepoints(font(codes, kind, ro=ro)) == set(codes)


def test_format12_supplementary_plane_and_notdef_start():
    data = sfnt({b"cmap": cmap_table([(3, 10, fmt12([(0x1F600, 0x1F602, 5), (0x41, 0x43, 0)]))])})
    got = gc.cmap_codepoints(data)
    assert got == {0x1F600, 0x1F601, 0x1F602, 0x42, 0x43}      # 0x41 maps to glyph 0 (.notdef): not covered


def test_format4_glyph_zero_is_not_covered():
    assert gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(3, 1, fmt4({0x41: 0, 0x42: 4}))])})) == {0x42}


def test_format6_and_preference_order():
    f6 = fmt6(0x41, [1, 0, 2])
    assert gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(0, 3, f6)])})) == {0x41, 0x43}
    # (3,10) format 12 wins over (3,1) format 4
    data = sfnt({b"cmap": cmap_table([(3, 1, fmt4({0x41: 1})), (3, 10, fmt12([(0x1F600, 0x1F600, 2)]))])})
    assert gc.cmap_codepoints(data) == {0x1F600}


def test_non_unicode_subtable_only_is_an_error():
    with pytest.raises(gc.FontError, match="Unicode cmap"):
        gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(1, 0, fmt6(0, [1]))])}))


def test_otto_magic_is_read():
    data = sfnt({b"cmap": cmap_table([(3, 1, fmt4({0x41: 1}))])}, magic=b"OTTO")
    assert gc.cmap_codepoints(data) == {0x41}


def test_ttc_face_selection():
    t0 = {b"cmap": cmap_table([(3, 1, fmt4({0x41: 1}))])}
    t1 = {b"cmap": cmap_table([(3, 1, fmt4({0x42: 1}))])}
    hdr_len = 12 + 8
    f0 = sfnt(t0, base=hdr_len)
    f1 = sfnt(t1, base=hdr_len + len(f0))
    ttc = b"ttcf" + struct.pack(">HHI", 1, 0, 2) + struct.pack(">2I", hdr_len, hdr_len + len(f0)) + f0 + f1
    assert gc.cmap_codepoints(ttc, 0) == {0x41}
    assert gc.cmap_codepoints(ttc, 1) == {0x42}
    with pytest.raises(gc.FontError, match="outside the collection"):
        gc.cmap_codepoints(ttc, 2)
    with pytest.raises(gc.FontError, match="only valid for a font collection"):
        gc.cmap_codepoints(font(BASIC), 1)


@pytest.mark.parametrize("magic", [b"wOFF", b"wOF2"])
def test_woff_is_an_unsupported_container(magic):
    with pytest.raises(gc.UnsupportedContainer, match="unsupported container"):
        gc.cmap_codepoints(magic + b"\0" * 60)


def test_every_truncation_of_a_font_fails_cleanly_or_reads():
    good = font(BASIC + [ord(c) for c in TR], "fmt4", ro=True)
    for n in range(len(good)):
        try:
            gc.cmap_codepoints(good[:n])
        except gc.FontError:
            pass                      # a clean error; any other exception type fails the test


def test_malicious_tables_fail_cleanly():
    cm = cmap_table([(3, 10, fmt12([(0, 0x10FFFF, 1)] * 5))])     # repeated full-range groups: span cap
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(sfnt({b"cmap": cm}))
    huge = struct.pack(">HHIII", 12, 0, 16, 0, 0xFFFFFFFF)         # claims 4 billion groups
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(3, 10, huge)])}))
    bad_off = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 1, 0x7FFFFFFF)
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(sfnt({b"cmap": bad_off}))
    # table directory claims a table outside the file
    data = bytearray(font(BASIC))
    struct.pack_into(">I", data, 12 + 12, 0x7FFFFFF0)
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(bytes(data))
    # range offset pointing outside the file
    sub = bytearray(fmt4({0x41: 1}, use_range_offset=True))
    struct.pack_into(">H", sub, 6 + 8 + 2 * 2 + 2 + 2 * 2 + 2 * 2, 0xFFF0)
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(3, 1, bytes(sub))])}))


def test_garbage_and_empty_files():
    for blob in (b"", b"abc", b"\x00" * 100, b"%PDF-1.7" + b"\0" * 40):
        with pytest.raises(gc.FontError):
            gc.cmap_codepoints(blob)


# ---------------------------------------------------------------- text

def test_collect_chars_skips_whitespace_control_and_bom():
    text = "\ufeffa b\tb\n\x00\u200d" + G_BREVE + "a"
    assert gc.collect_chars(text) == ["a", "b", G_BREVE]


# ---------------------------------------------------------------- gates

def test_pass_with_full_turkish_font(tmp_path):
    f = write(tmp_path, "tr.ttf", font(BASIC + [ord(c) for c in TR]))
    doc = gc.run([f])
    G.validate(doc, strict=True)
    assert [g["id"] for g in doc["gates"]] == ["GL01"]
    assert doc["gates"][0]["status"] == "PASS" and doc["gates"][0]["value"] == 0
    assert G.exit_code(doc) == 0


def test_font_missing_g_breve_fails_the_default_set(tmp_path):
    f = write(tmp_path, "nogbreve.ttf", font(BASIC + ALL_BUT_G_BREVE))
    doc = gc.run([f])
    g = doc["gates"][0]
    assert g["status"] == "FAIL" and g["value"] == 1
    assert g["detail"]["missing"] == [{"codepoint": "U+011F", "char": G_BREVE}]
    assert g["detail"]["fonts"] == ["nogbreve.ttf"]
    assert G.exit_code(doc) == 1
    assert "\\u011f" in G.dumps(doc)      # ASCII-only JSON


def test_extra_text_gate_and_no_default_set(tmp_path):
    f = write(tmp_path, "a.ttf", font(BASIC))
    doc = gc.run([f], chars="Aa", text="b\nZ", default_set=False)
    assert [g["id"] for g in doc["gates"]] == ["GL02"]
    g = doc["gates"][0]
    assert g["status"] == "FAIL" and g["detail"]["missing"] == [{"codepoint": "U+005A", "char": "Z"}]
    assert gc.run([f], chars="Aab", default_set=False)["gates"][0]["status"] == "PASS"


def test_nothing_to_check_is_a_usage_error(tmp_path):
    f = write(tmp_path, "a.ttf", font(BASIC))
    with pytest.raises(ValueError, match="nothing to check"):
        gc.run([f], default_set=False)


def test_fallback_chain_is_the_union(tmp_path):
    a = write(tmp_path, "a.ttf", font(BASIC + ALL_BUT_G_BREVE))
    b = write(tmp_path, "b.ttf", font([ord(G_BREVE)]))
    assert gc.run([a])["gates"][0]["status"] == "FAIL"
    assert gc.run([a, b])["gates"][0]["status"] == "PASS"
    assert gc.run([b, a])["gates"][0]["status"] == "PASS"       # order does not change coverage


def test_missing_list_is_capped_but_count_is_exact(tmp_path):
    f = write(tmp_path, "a.ttf", font(BASIC))
    text = "".join(chr(0x4E00 + i) for i in range(120))
    g = gc.run([f], text=text, default_set=False)["gates"][0]
    assert g["value"] == 120 and len(g["detail"]["missing"]) == gc.MAX_LISTED_MISSING


# ---------------------------------------------------------------- command line

def cli(*args):
    return subprocess.run([sys.executable, "-m", "render_qa.glyph_check", *map(str, args)], capture_output=True,
                          text=True, encoding="utf-8")


def test_cli_pass_fail_and_text_file(tmp_path):
    full = write(tmp_path, "full.ttf", font(BASIC + [ord(c) for c in TR]))
    out = tmp_path / "r.json"
    p = cli("--font", full, "-o", out)
    assert p.returncode == 0, p.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["gates"][0]["status"] == "PASS"
    txt = tmp_path / "t.txt"
    txt.write_text("Aa \u00e7 \u4e2d\n", encoding="utf-8")
    p = cli("--font", full, "--text-file", txt, "-o", out)
    assert p.returncode == 1
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [g["id"] for g in doc["gates"]] == ["GL01", "GL02"]
    assert doc["gates"][1]["detail"]["missing"][0]["codepoint"] == "U+4E2D"


def test_cli_errors_exit_codes(tmp_path):
    ok = write(tmp_path, "ok.ttf", font(BASIC))
    assert cli("--font", write(tmp_path, "w.woff", b"wOFF" + b"\0" * 80)).returncode == 2
    assert "unsupported container" in cli("--font", tmp_path / "w.woff").stderr
    assert cli("--font", write(tmp_path, "cut.ttf", font(BASIC)[:20])).returncode == 2
    assert cli("--font", tmp_path / "missing.ttf").returncode == 3
    assert cli().returncode == 2
    assert cli("--font", ok, "--no-default-set").returncode == 2
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe\xfa")
    assert cli("--font", ok, "--text-file", bad).returncode == 2
    assert cli("--font", ok, "--face", "3").returncode == 2


def test_gate_namespace_registered():
    assert "GL" in G.NAMESPACES


# ---------------------------------------------------------------- a real system font, when there is one

def _system_font():
    for c in ("C:" + chr(92) + "Windows" + chr(92) + "Fonts" + chr(92) + "arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf"):
        if os.path.isfile(c):
            return Path(c)
    return None


@pytest.mark.skipif(_system_font() is None, reason="no known system font on this machine")
def test_real_system_font_covers_turkish():
    f = _system_font()
    cps = gc.read_font(f)
    assert {ord(c) for c in TR} <= cps and ord("A") in cps
