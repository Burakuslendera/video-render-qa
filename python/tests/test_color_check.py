import subprocess

import numpy as np
from PIL import Image

from conftest import needs_ffmpeg, read_envelope
from render_qa import color_check

BG, INK, ACCENT = "#EBEBEB", "#282828", "#1E5AC8"


def _flat_frame(w=256, h=144):
    img = np.full((h, w, 3), (0xEB, 0xEB, 0xEB), np.uint8)
    img[20:60, 20:120] = (0x28, 0x28, 0x28)
    img[80:130, 150:240] = (0x1E, 0x5A, 0xC8)
    return img


def test_png_palette_mode_exact(tmp_path):
    p = tmp_path / "f.png"
    Image.fromarray(_flat_frame()).save(p)
    out = tmp_path / "o.json"
    rc = color_check.main([str(p), "--palette", f"bg={BG}", "--palette", f"ink={INK}", "--palette", f"accent={ACCENT}",
                           "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    assert rc == 0 and z["result"] == "PASS"
    assert all(m["de2000"] == 0 for m in z["data"]["measurements"])


def test_two_unit_shift_fails_on_channel_check(tmp_path):
    img = _flat_frame()
    img[:] = np.clip(img.astype(int) - 2, 0, 255).astype(np.uint8)
    p = tmp_path / "f.png"
    Image.fromarray(img).save(p)
    out = tmp_path / "o.json"
    rc = color_check.main([str(p), "--region", f"bg:200,10,40,40={BG}", "--no-machine", "-o", str(out)])
    m = read_envelope(out)["data"]["measurements"][0]
    assert rc == 1
    assert m["de2000"] < 1.0 and m["channel_diff_max"] == 2


def test_palette_from_config_file(tmp_path):
    (tmp_path / "render-qa.toml").write_text(f'[color_check.palette]\nbg = "{BG}"\n', encoding="utf-8")
    p = tmp_path / "f.png"
    Image.fromarray(_flat_frame()).save(p)
    out = tmp_path / "o.json"
    assert color_check.main([str(p), "--no-machine", "-o", str(out)]) == 0
    assert [m["name"] for m in read_envelope(out)["data"]["measurements"]] == ["bg"]


def test_nothing_to_check_is_an_error(tmp_path):
    p = tmp_path / "f.png"
    Image.fromarray(_flat_frame()).save(p)
    try:
        color_check.main([str(p), "--no-machine"])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("expected a usage error")


@needs_ffmpeg
def test_tagged_bt709_video_flat_area(tmp_path):
    p = tmp_path / "f.png"
    Image.fromarray(_flat_frame()).save(p)
    vid = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(p), "-frames:v", "3",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
                    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
                    "-color_primaries", "bt709", "-color_trc", "bt709", str(vid)], check=True)
    out = tmp_path / "o.json"
    rc = color_check.main([str(vid), "--frames", "1", "--region", f"bg:180,10,60,50={BG}", "--no-machine",
                           "-o", str(out)])
    z = read_envelope(out)
    assert z["data"]["tag_check"]["matches"], z["data"]["tag_check"]
    m = z["data"]["measurements"][0]
    assert m["de2000"] <= 1.0 and m["channel_diff_max"] <= 1
    assert rc == 0


# ---------------------------------------------------------------- channel limit "auto"

CREAM = "#F4EFE4"
CREAM_RGB = (0xF4, 0xEF, 0xE4)
ACCURATE = ":flags=accurate_rnd+full_chroma_int"
TAGS = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
RECIPE_VF = f"{color_check.DEFAULT_ENCODE_FILTER}{ACCURATE},{TAGS}"
DEFAULT_VF = f"{color_check.DEFAULT_ENCODE_FILTER},{TAGS}"


def _flat_video(tmp_path, rgb, vf=DEFAULT_VF, name="v.mp4"):
    """rgb: a colour triple (64x64 flat frame) or a ready HxWx3 uint8 image."""
    png = tmp_path / f"{name}.png"
    img = rgb if isinstance(rgb, np.ndarray) else np.full((64, 64, 3), rgb, np.uint8)
    Image.fromarray(img).save(png)
    vid = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(png), "-frames:v", "3", "-vf", vf,
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-color_range", "tv",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(vid)],
                   check=True)
    return vid


def _check(tmp_path, src, *extra):
    out = tmp_path / "o.json"
    frames = ["--frames", "1"] if str(src).endswith(".mp4") else []
    rc = color_check.main([str(src), *frames, "--region", f"c:8,8,16,16={CREAM}", "--no-machine",
                           "-o", str(out), *extra])
    z = read_envelope(out)
    return rc, z["data"]["measurements"][0], z


def test_floor_cream_is_one():
    # exhaustive +-4 code search around the ideal BT.709 TV code (221.49, 122.67, 130.64)
    r = color_check.best_reachable_dch(CREAM_RGB, "bt709", "tv")
    assert r["best_dch"] == 1
    assert [round(v) for v in r["ideal_yuv"]] == [221, 123, 131]


def test_floor_of_neutral_greys_is_zero():
    for v in (0x28, 0xEB, 0xF0, 0xFF, 0x00):
        assert color_check.best_reachable_dch((v, v, v))["best_dch"] == 0


@needs_ffmpeg
def test_floor_from_model_equals_floor_from_ffmpeg_decode_tolerance_zero():
    """Every candidate code is decoded as a flat 16x16 block (interior pixel) through the checker's own ffmpeg
    filter; the best channel difference must equal the float-model floor for every colour. (Single codes can
    differ by 1 between the two decoders, about 1.7% of them; the floor, which is what the report uses, does not.)"""
    import random
    from render_qa.common import decode_filter
    flt, _ = decode_filter({"pix_fmt": "yuv420p"}, "bt709", "tv")
    B = 16
    random.seed(5)
    colours = [CREAM_RGB, (0x28,) * 3, (0xF0,) * 3, (0x1E, 0x5A, 0xC8), (13, 40, 247)]
    colours += [tuple(random.randrange(256) for _ in range(3)) for _ in range(35)]
    for rgb in colours:
        c0 = np.round(color_check._ideal_yuv(rgb, "bt709", "tv")).astype(int)
        s = np.arange(-4, 5)
        grid = np.clip(np.stack(np.meshgrid(s, s, s, indexing="ij"), -1).reshape(-1, 3) + c0, 0, 255)
        n, cols = len(grid), 27
        rows = -(-n // cols)

        def up(a, k):
            return np.repeat(np.repeat(a.reshape(rows, cols), k, 0), k, 1).astype(np.uint8)

        raw = up(grid[:, 0], B).tobytes() + up(grid[:, 1], B // 2).tobytes() + up(grid[:, 2], B // 2).tobytes()
        p = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                            f"{cols * B}x{rows * B}", "-i", "-", "-vf", flt, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           input=raw, capture_output=True, check=True)
        got = np.frombuffer(p.stdout, np.uint8).reshape(rows * B, cols * B, 3)[B // 2::B, B // 2::B].reshape(-1, 3)
        ff_floor = int(np.abs(got.astype(int) - np.array(rgb)).max(axis=1).min())
        assert ff_floor == color_check.best_reachable_dch(rgb)["best_dch"], rgb


@needs_ffmpeg
def test_realized_cream_default_chain_is_two_accurate_chain_is_one():
    d = color_check.realized_dch([CREAM, "#282828"], "bt709", "tv", color_check.DEFAULT_ENCODE_FILTER)
    r = color_check.realized_dch([CREAM, "#282828"], "bt709", "tv", color_check.DEFAULT_ENCODE_FILTER + ACCURATE)
    assert (d[CREAM]["dch"], d["#282828"]["dch"]) == (2, 0)
    assert (r[CREAM]["dch"], r["#282828"]["dch"]) == (1, 0)


@needs_ffmpeg
def test_realized_probe_equals_real_qp0_encode_tolerance_zero(tmp_path):
    from render_qa.common import decode_filter, read_video_frames, video_info
    for i, rgb in enumerate((CREAM_RGB, (0x1E, 0x5A, 0xC8), (13, 40, 247), (0x28,) * 3)):
        hx = "#%02X%02X%02X" % rgb
        vid = _flat_video(tmp_path, rgb, name=f"p{i}.mp4")
        frame = read_video_frames(vid, [1], decode_filter(video_info(vid))[0])[1]
        real = [int(v) for v in np.median(frame[20:44, 20:44].reshape(-1, 3), axis=0)]
        probe = color_check.realized_dch([hx], "bt709", "tv", color_check.DEFAULT_ENCODE_FILTER)[hx]
        assert real == probe["rgb"], (hx, real, probe)


@needs_ffmpeg
def test_auto_cream_passes_and_reports_encoder_rounding_loss(tmp_path):
    vid = _flat_video(tmp_path, CREAM_RGB)
    rc, m, z = _check(tmp_path, vid)
    assert rc == 0 and m["passed"] and m["channel_diff_max"] == 2 and m["channel_limit"] == 2
    assert m["reachable"]["floor"] == 1 and m["reachable"]["realized"] == 2
    assert m["reachable"]["encoder_rounding_loss"] is True
    assert any("encoder_rounding_loss" in n and CREAM in n for n in z["data"]["notes"])
    assert "encoder_rounding_loss" in z["summary"]
    # the old fixed limit of 1 (explicit flag) still works and still rejects this render
    rc_old, m_old, _ = _check(tmp_path, vid, "--channel-threshold", "1")
    assert rc_old == 1 and not m_old["passed"] and m_old["channel_limit"] == 1


@needs_ffmpeg
def test_auto_with_accurate_encode_filter_limit_is_one_and_no_note(tmp_path):
    flt = color_check.DEFAULT_ENCODE_FILTER + ACCURATE
    rc, m, z = _check(tmp_path, _flat_video(tmp_path, CREAM_RGB, RECIPE_VF), "--encode-filter", flt)
    assert rc == 0 and m["channel_limit"] == 1 and m["channel_diff_max"] == 1 and not z["data"]["notes"]
    # a render made WITHOUT the accurate flags does not meet the stricter chain
    rc2, m2, _ = _check(tmp_path, _flat_video(tmp_path, CREAM_RGB, name="d.mp4"), "--encode-filter", flt)
    assert rc2 == 1 and m2["channel_diff_max"] == 2 > m2["channel_limit"]


@needs_ffmpeg
def test_encode_filter_from_config_file(tmp_path):
    flt = color_check.DEFAULT_ENCODE_FILTER + ACCURATE
    (tmp_path / "render-qa.toml").write_text(f'[color_check]\nencode_filter = "{flt}"\n', encoding="utf-8")
    rc, m, z = _check(tmp_path, _flat_video(tmp_path, CREAM_RGB, RECIPE_VF))
    assert rc == 0 and m["channel_limit"] == 1 and z["data"]["encode_filter"] == flt


@needs_ffmpeg
def test_auto_plus_minus_three_code_error_fails(tmp_path):
    for sign in (+1, -1):
        rgb = tuple(c + 3 * sign for c in CREAM_RGB)
        rc, m, _ = _check(tmp_path, _flat_video(tmp_path, rgb, name=f"v{sign}.mp4"))
        assert rc == 1 and not m["passed"] and m["channel_diff_max"] > m["channel_limit"]


def test_auto_png_keeps_limit_one_and_fails_two_and_three(tmp_path):
    for delta, ok in ((0, True), (1, True), (2, False), (3, False), (-3, False)):
        p = tmp_path / f"p{delta}.png"
        Image.fromarray(np.full((32, 32, 3), [c + delta for c in CREAM_RGB], np.uint8)).save(p)
        rc, m, _ = _check(tmp_path, p)
        assert m["channel_limit"] == 1 and (rc == 0) == ok, (delta, m)


def test_explicit_channel_threshold_value_is_honoured(tmp_path):
    p = tmp_path / "p.png"
    Image.fromarray(np.full((32, 32, 3), [c - 2 for c in CREAM_RGB], np.uint8)).save(p)
    rc1, m1, _ = _check(tmp_path, p, "--channel-threshold", "1")
    rc3, m3, _ = _check(tmp_path, p, "--channel-threshold", "3")
    assert (rc1, m1["channel_limit"]) == (1, 1) and (rc3, m3["channel_limit"]) == (0, 3)


def test_channel_threshold_rejects_garbage(tmp_path):
    p = tmp_path / "p.png"
    Image.fromarray(np.full((32, 32, 3), CREAM_RGB, np.uint8)).save(p)
    for bad in ("two", "-1"):
        try:
            color_check.main([str(p), "--region", f"c:0,0,8,8={CREAM}", "--channel-threshold", bad, "--no-machine"])
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError("expected a usage error")


def _decode_mosaic(tmp_path, colors, name):
    """Encode flat 32 px patches (qp0, default chain) and read each patch centre with the checker's decode."""
    from render_qa.common import decode_filter, read_video_frames, video_info
    P, cols = 32, 8
    rows = -(-len(colors) // cols)
    img = np.zeros((rows * P, cols * P, 3), np.uint8)
    for i, c in enumerate(colors):
        r, k = divmod(i, cols)
        img[r * P:(r + 1) * P, k * P:(k + 1) * P] = c
    vid = _flat_video(tmp_path, img, name=name)
    frame = read_video_frames(vid, [1], decode_filter(video_info(vid))[0])[1]
    out = []
    for i in range(len(colors)):
        r, k = divmod(i, cols)
        out.append(np.median(frame[r * P + 8:(r + 1) * P - 8, k * P + 8:(k + 1) * P - 8].reshape(-1, 3), axis=0))
    return out


@needs_ffmpeg
def test_two_code_single_channel_errors_are_caught_and_correct_renders_never_fail(tmp_path):
    """50 colours (seed 42): correct render vs. the same render with one channel off by +-2 code."""
    import random
    random.seed(42)
    base = [tuple(random.randrange(3, 253) for _ in range(3)) for _ in range(48)] + [CREAM_RGB, (0x1E, 0x5A, 0xC8)]
    bad = []
    for t in base:
        ch, s = random.randrange(3), random.choice((-2, 2))
        b = list(t)
        b[ch] += s
        bad.append(tuple(b))
    hexes = ["#%02X%02X%02X" % t for t in base]
    limits = color_check.realized_dch(hexes, "bt709", "tv", color_check.DEFAULT_ENCODE_FILTER)
    ok_dch = [int(np.abs(c - np.array(t)).max()) for c, t in zip(_decode_mosaic(tmp_path, base, "ok.mp4"), base)]
    bad_dch = [int(np.abs(c - np.array(t)).max()) for c, t in zip(_decode_mosaic(tmp_path, bad, "bad.mp4"), base)]
    lim = [max(1, limits[h]["dch"]) for h in hexes]
    auto_false = sum(o > lim_ for o, lim_ in zip(ok_dch, lim))
    auto_caught = sum(b > lim_ for b, lim_ in zip(bad_dch, lim))
    old_false, old_caught = sum(o > 1 for o in ok_dch), sum(b > 1 for b in bad_dch)
    print(f"auto: correct-render FAIL {auto_false}/50, 2-code error caught {auto_caught}/50 | "
          f"old fixed 1: correct-render FAIL {old_false}/50, caught {old_caught}/50")
    assert auto_false == 0 and auto_caught >= 32
    assert old_false > auto_false


@needs_ffmpeg
def test_decode_matrix_mismatch_keeps_limit_one_and_fails(tmp_path):
    # bt709/tv video decoded as bt601: the probe would measure the mismatch itself; limit must stay 1
    blue = (0x1E, 0x5A, 0xC8)  # saturated: bt601 vs bt709 decoding differs clearly (cream hardly does)
    vid = _flat_video(tmp_path, blue)
    out = tmp_path / "o601.json"
    rc = color_check.main([str(vid), "--frames", "1", "--region", "c:8,8,16,16=#1E5AC8", "--matrix", "bt601",
                           "--no-tag-check", "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    m = z["data"]["measurements"][0]
    assert rc == 1 and not m["passed"] and m["channel_limit"] == 1 and m["channel_diff_max"] > 1
    assert m["reachable"]["encode_decode_mismatch"] and not m["reachable"]["encoder_rounding_loss"]
    assert any(n.startswith("encode_decode_mismatch") for n in z["data"]["notes"])
    assert not any("accurate_rnd" in n for n in z["data"]["notes"])


@needs_ffmpeg
def test_encode_filter_with_other_matrix_or_range_keeps_limit_one_and_fails(tmp_path):
    vid = _flat_video(tmp_path, CREAM_RGB)
    for flt in ("scale=out_color_matrix=bt601:out_range=pc", "scale=out_color_matrix=bt709:out_range=pc",
                "scale=out_color_matrix=bt601:out_range=tv"):
        rc, m, z = _check(tmp_path, vid, "--encode-filter", flt)
        assert rc == 1 and not m["passed"] and m["channel_limit"] == 1, flt
        assert "encode_decode_mismatch" in m["reachable"], flt
        assert any(n.startswith("encode_decode_mismatch") for n in z["data"]["notes"]), flt


def test_large_realized_over_floor_is_treated_as_mismatch():
    decode = {"matrix": "bt709", "range": "tv"}
    limit, info = color_check.channel_limit("auto", CREAM, decode, {"dch": 5, "rgb": [0, 0, 0]})
    assert limit == 1 and info["encode_decode_mismatch"]
    limit, info = color_check.channel_limit("auto", CREAM, decode, {"dch": 2, "rgb": [0, 0, 0]})
    assert limit == 2 and info["encoder_rounding_loss"] and "encode_decode_mismatch" not in info


def test_encode_decode_conflict_parser():
    d = {"matrix": "bt709", "range": "tv"}
    assert color_check.encode_decode_conflict("scale=out_color_matrix=bt709:out_range=tv", d) is None
    assert color_check.encode_decode_conflict("scale=out_range=limited", d) is None
    assert color_check.encode_decode_conflict("scale=out_range=full", d)
    assert color_check.encode_decode_conflict("scale=out_color_matrix=bt601", d)
    assert color_check.encode_decode_conflict("scale=out_color_matrix=smpte170m", {"matrix": "bt601", "range": "tv"}) is None


@needs_ffmpeg
def test_invalid_encode_filter_gives_a_friendly_error(tmp_path):
    vid = _flat_video(tmp_path, CREAM_RGB)
    try:
        _check(tmp_path, vid, "--encode-filter", "nosuchfilter=1")
    except SystemExit as e:
        assert "rejected the encode filter" in str(e.code) and "nosuchfilter" in str(e.code)
    else:
        raise AssertionError("expected SystemExit")
