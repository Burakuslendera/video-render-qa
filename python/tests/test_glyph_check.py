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
    assert cli("--font", ok, "--face", "3", "--chars", "A", "--no-default-set").returncode == 0     # --face is ignored for a plain font
    assert cli("--font", str(ok) + "#3", "--chars", "A").returncode == 2        # an explicit face on a plain font is an error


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


# ---------------------------------------------------------------- review round 1

def fmt4_segments(segs):
    """Format 4 from [(lo, hi, delta, glyphs_or_None)]: glyphs given -> idRangeOffset into glyphIdArray (one entry
    per code), else delta only. The final 0xFFFF segment is added."""
    segs = list(segs) + [(0xFFFF, 0xFFFF, 1, None)]
    n = len(segs)
    garr, ros = [], []
    for i, (lo, hi, delta, glyphs) in enumerate(segs):
        if glyphs is None:
            ros.append(0)
        else:
            assert len(glyphs) == hi - lo + 1
            ros.append(2 * (n - i) + 2 * len(garr))
            garr.extend(glyphs)
    body = struct.pack(">4H", 2 * n, 0, 0, 0)
    body += b"".join(struct.pack(">H", s[1]) for s in segs) + b"\0\0"
    body += b"".join(struct.pack(">H", s[0]) for s in segs)
    body += b"".join(struct.pack(">H", s[2] & 0xFFFF) for s in segs)
    body += b"".join(struct.pack(">H", v) for v in ros)
    body += b"".join(struct.pack(">H", v) for v in garr)
    return struct.pack(">HHH", 4, 6 + len(body), 0) + body


def maxp(num_glyphs):
    return struct.pack(">IH", 0x00005000, num_glyphs)


def test_format4_multi_code_segments_with_range_offsets_and_nonzero_delta():
    # codes 0x41..0x44 read glyphIdArray [5, 0, 7, 9]; delta 3 is added to non-zero entries only
    sub = fmt4_segments([(0x41, 0x44, 3, [5, 0, 7, 9]), (0x50, 0x52, 0xFFFF, None)])
    got = gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(3, 1, sub)])}))
    # 0x42 reads glyph 0 (not mapped, delta not applied); 0x50..0x52 use delta 0xFFFF: gid = code - 1, never 0 here
    assert got == {0x41, 0x43, 0x44, 0x50, 0x51, 0x52}


def test_format4_range_offset_that_wraps_to_glyph_zero_is_not_covered():
    sub = fmt4_segments([(0x41, 0x42, 0xFFFF, [1, 2])])           # 1 + 0xFFFF -> 0 (notdef); 2 + 0xFFFF -> 1
    assert gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(3, 1, sub)])})) == {0x42}


def test_format0_reads_and_honours_the_table_end():
    body = bytes(65) + bytes([1]) + bytes(190)                    # code 65 maps to glyph 1
    sub = struct.pack(">HHH", 0, 262, 0) + body
    assert gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(0, 3, sub)])})) == {65}
    cut = cmap_table([(0, 3, sub)])[:-10]                        # the subtable is cut short inside the table
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(sfnt({b"cmap": cut}))


def test_num_glyphs_limits_coverage():
    cm = cmap_table([(3, 1, fmt4({0x41: 2, 0x42: 9}))])
    assert gc.cmap_codepoints(sfnt({b"cmap": cm, b"maxp": maxp(5)})) == {0x41}      # gid 9 >= numGlyphs
    cm12 = cmap_table([(3, 10, fmt12([(0x41, 0x44, 3)]))])                          # gids 3, 4, 5, 6
    assert gc.cmap_codepoints(sfnt({b"cmap": cm12, b"maxp": maxp(5)})) == {0x41, 0x42}
    assert gc.cmap_codepoints(sfnt({b"cmap": cm12, b"maxp": maxp(3)})) == set()


def test_format6_may_not_pass_the_bmp():
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(sfnt({b"cmap": cmap_table([(0, 3, fmt6(0xFFFF, [1, 1]))])}))


def _fmt4_expensive_and_damaged():
    """Two 0..0xFFFE range-offset segments (65535 reads each) and a last segment that ends before it starts."""
    segs = [(0, 0xFFFE, 0, None), (0, 0xFFFE, 0, None), (5, 4, 0, None)]
    n = len(segs) + 1
    garr = [1] * 0xFFFF
    body = struct.pack(">4H", 2 * n, 0, 0, 0)
    ends = [e for _, e, _, _ in segs] + [0xFFFF]
    starts = [s for s, _, _, _ in segs] + [0xFFFF]
    ros = [2 * (n - 0), 2 * (n - 1), 0, 0]
    body += b"".join(struct.pack(">H", v) for v in ends) + b"\0\0"
    body += b"".join(struct.pack(">H", v) for v in starts)
    body += b"".join(struct.pack(">H", v) for v in [0, 0, 0, 1])
    body += b"".join(struct.pack(">H", v) for v in ros)
    body += b"".join(struct.pack(">H", v) for v in garr)
    return struct.pack(">HHH", 4, 0, 0) + body


def _cmap_many_records(sub, nrec):
    recs = b"".join(struct.pack(">HHI", 3, 1, 4 + 8 * nrec) for _ in range(nrec))
    return struct.pack(">HH", 0, nrec) + recs + sub


def test_many_records_pointing_at_one_damaged_subtable_finish_fast():
    import time
    sub = _fmt4_expensive_and_damaged()
    for nrec in (1, 20, 65535):
        data = sfnt({b"cmap": _cmap_many_records(sub, nrec)})
        t = time.perf_counter()
        with pytest.raises(gc.FontError):
            gc.cmap_codepoints(data)
        assert time.perf_counter() - t < 3.0, nrec          # was 0.36 s per record: hours at 65535


def test_many_distinct_damaged_subtables_share_one_work_budget():
    import time
    sub = _fmt4_expensive_and_damaged()
    nrec = 40
    recs = b"".join(struct.pack(">HHI", 3, 1, 4 + 8 * nrec + k * len(sub)) for k in range(nrec))
    data = sfnt({b"cmap": struct.pack(">HH", 0, nrec) + recs + sub * nrec})
    t = time.perf_counter()
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(data)
    assert time.perf_counter() - t < 3.0


def test_many_format12_groups_in_many_records_finish_fast():
    import time
    groups = [(0, 0x10FFFF, 1)] * 3
    sub = fmt12(groups)
    nrec = 2000
    recs = b"".join(struct.pack(">HHI", 3, 10, 4 + 8 * nrec) for _ in range(nrec))
    data = sfnt({b"cmap": struct.pack(">HH", 0, nrec) + recs + sub})
    t = time.perf_counter()
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(data)
    assert time.perf_counter() - t < 3.0


def test_range_offset_is_bounded_by_the_cmap_table_not_the_file():
    sub = bytearray(fmt4_segments([(0x41, 0x43, 0, [1, 2, 3])]))
    cm = cmap_table([(3, 1, bytes(sub[:-4]))])                    # the glyph array is cut: its tail is NOT in the table
    data = sfnt({b"cmap": cm, b"post": bytes(64)})                # but the next table follows in the file
    with pytest.raises(gc.FontError):
        gc.cmap_codepoints(data)


def test_face_is_chosen_per_font_with_hash_and_ignored_for_plain_fonts(tmp_path):
    t0 = {b"cmap": cmap_table([(3, 1, fmt4({0x41: 1}))])}
    t1 = {b"cmap": cmap_table([(3, 1, fmt4({0x42: 1}))])}
    f0 = sfnt(t0, base=20)
    f1 = sfnt(t1, base=20 + len(f0))
    ttc = write(tmp_path, "c.ttc", b"ttcf" + struct.pack(">HHI", 1, 0, 2) + struct.pack(">2I", 20, 20 + len(f0)) + f0 + f1)
    plain = write(tmp_path, "p.ttf", font(BASIC))
    doc = gc.run([plain, f"{ttc}#1"], chars="Bb", default_set=False)          # face 1 of the collection has 'B'
    assert doc["gates"][0]["status"] == "PASS"
    doc = gc.run([plain, ttc], chars="B", default_set=False, face=1)             # --face 1 reaches the collection only
    assert doc["gates"][0]["status"] == "PASS"
    with pytest.raises(gc.FontError, match="only valid for a font collection"):
        gc.run([f"{plain}#1"], chars="A", default_set=False)                    # explicit face on a plain font
    p = cli("--font", plain, "--font", f"{ttc}#1", "--face", "1", "--chars", "Bb", "--no-default-set")
    assert p.returncode == 0, p.stderr
    assert gc.split_font_arg(str(plain))[1] is None


def test_font_without_unicode_cmap_is_skipped_in_a_chain(tmp_path):
    mac = write(tmp_path, "mac.ttf", sfnt({b"cmap": cmap_table([(1, 0, fmt6(0, [1]))])}))
    full = write(tmp_path, "full.ttf", font(BASIC + [ord(c) for c in TR]))
    doc = gc.run([mac, full])
    assert doc["gates"][0]["status"] == "PASS"
    assert doc["gates"][0]["detail"]["skipped_fonts"][0]["font"] == "mac.ttf"
    with pytest.raises(gc.FontError, match="no font has a readable Unicode cmap"):
        gc.run([mac])
    assert cli("--font", mac).returncode == 2
    assert cli("--font", mac, "--font", full).returncode == 0


def test_variation_selectors_are_not_required_but_combining_marks_are():
    assert gc.collect_chars("a️\U000e0100b") == ["a", "b"]
    assert gc.collect_chars("ȧ̧") == ["a", "̇", "̧"]


def test_stray_argument_paths_are_scrubbed_from_stderr(tmp_path):
    p = cli("--font", tmp_path / "x.ttf", tmp_path / "stray" / "arg")
    assert p.returncode == 2
    assert str(tmp_path) not in p.stderr and "unrecognized arguments" in p.stderr
