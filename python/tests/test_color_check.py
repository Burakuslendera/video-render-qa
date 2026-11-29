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


# ---------------------------------------------------------------- channel limit "auto" (best reachable code)

CREAM = "#F4EFE4"
CREAM_RGB = (0xF4, 0xEF, 0xE4)
RECIPE_VF = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
             "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
DEFAULT_VF = ("scale=out_color_matrix=bt709:out_range=tv,"
              "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")


def _flat_video(tmp_path, rgb, vf=RECIPE_VF, name="v.mp4"):
    png = tmp_path / f"{name}.png"
    Image.fromarray(np.full((64, 64, 3), rgb, np.uint8)).save(png)
    vid = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(png), "-frames:v", "3", "-vf", vf,
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-color_range", "tv",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(vid)],
                   check=True)
    return vid


def _check(tmp_path, src, *extra):
    out = tmp_path / "o.json"
    rc = color_check.main([str(src), "--frames", "1", "--region", f"c:8,8,16,16={CREAM}", "--no-machine",
                           "-o", str(out), *extra] if str(src).endswith(".mp4") else
                          [str(src), "--region", f"c:8,8,16,16={CREAM}", "--no-machine", "-o", str(out), *extra])
    return rc, read_envelope(out)["data"]["measurements"][0]


def test_best_reachable_model_cream_is_one():
    # exhaustive +-4 code search around the ideal BT.709 TV code (221.49, 122.67, 130.64)
    r = color_check.best_reachable_dch(CREAM_RGB, "bt709", "tv", use_ffmpeg=False)
    assert r["best_dch"] == 1 and r["source"] == "model"
    assert [round(v) for v in r["ideal_yuv"]] == [221, 123, 131]


def test_best_reachable_exact_colors_are_zero_or_one():
    assert color_check.best_reachable_dch((0xEB, 0xEB, 0xEB), use_ffmpeg=False)["best_dch"] == 0
    assert color_check.best_reachable_dch((255, 255, 255), use_ffmpeg=False)["best_dch"] == 0


@needs_ffmpeg
def test_best_reachable_ffmpeg_cream_is_one_and_matches_model_within_one():
    for rgb in (CREAM_RGB, (0x28, 0x28, 0x28), (0x1E, 0x5A, 0xC8), (0xEB, 0xEB, 0xEB), (165, 77, 202)):
        exact = color_check.best_reachable_dch(rgb)
        model = color_check.best_reachable_dch(rgb, use_ffmpeg=False)
        assert exact["source"] == "ffmpeg"
        assert abs(exact["best_dch"] - model["best_dch"]) <= 1
    assert color_check.best_reachable_dch(CREAM_RGB)["best_dch"] == 1


@needs_ffmpeg
def test_auto_cream_passes_with_recipe_encode(tmp_path):
    rc, m = _check(tmp_path, _flat_video(tmp_path, CREAM_RGB))
    assert rc == 0 and m["passed"] and m["channel_diff_max"] <= m["channel_limit"] == 2


@needs_ffmpeg
def test_auto_cream_passes_with_default_swscale_encode_where_old_default_fails(tmp_path):
    vid = _flat_video(tmp_path, CREAM_RGB, DEFAULT_VF)
    rc, m = _check(tmp_path, vid)
    assert rc == 0 and m["channel_diff_max"] == 2 and m["channel_limit"] == 2 and m["de2000"] <= 1.0
    # the old fixed limit of 1 (explicit flag) still works and still rejects this render
    rc_old, m_old = _check(tmp_path, vid, "--channel-threshold", "1")
    assert rc_old == 1 and not m_old["passed"] and m_old["channel_limit"] == 1


@needs_ffmpeg
def test_auto_plus_minus_three_code_error_fails(tmp_path):
    for sign in (+1, -1):
        rgb = tuple(c + 3 * sign for c in CREAM_RGB)
        rc, m = _check(tmp_path, _flat_video(tmp_path, rgb, name=f"v{sign}.mp4"))
        assert rc == 1 and not m["passed"] and m["channel_diff_max"] > m["channel_limit"]


def test_auto_png_keeps_limit_one_and_fails_two_and_three(tmp_path):
    for delta, ok in ((0, True), (1, True), (2, False), (3, False), (-3, False)):
        p = tmp_path / f"p{delta}.png"
        Image.fromarray(np.full((32, 32, 3), [c + delta for c in CREAM_RGB], np.uint8)).save(p)
        rc, m = _check(tmp_path, p)
        assert m["channel_limit"] == 1 and (rc == 0) == ok, (delta, m)


def test_explicit_channel_threshold_value_is_honoured(tmp_path):
    p = tmp_path / "p.png"
    Image.fromarray(np.full((32, 32, 3), [c - 2 for c in CREAM_RGB], np.uint8)).save(p)
    rc1, m1 = _check(tmp_path, p, "--channel-threshold", "1")
    rc3, m3 = _check(tmp_path, p, "--channel-threshold", "3")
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
