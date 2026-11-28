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
