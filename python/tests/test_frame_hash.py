import subprocess

from PIL import Image, PngImagePlugin

from conftest import needs_ffmpeg, read_envelope, scene, write_sequence
from render_qa import frame_hash


def test_identical_sequences_pass_even_with_different_png_encoding(tmp_path):
    write_sequence(tmp_path / "a", 12)
    write_sequence(tmp_path / "b", 12, compress_level=1)  # same pixels, different file bytes
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Comment", "metadata must not affect the pixel hash")
    Image.fromarray(scene(seed=5)).save(tmp_path / "b" / "frame-005.png", pnginfo=meta)
    out = tmp_path / "cmp.json"
    rc = frame_hash.main(["compare", str(tmp_path / "a"), str(tmp_path / "b"), "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    assert rc == 0
    assert z["tool"] == "frame-hash.compare" and z["result"] == "PASS"
    assert z["data"]["identical"] and z["data"]["common_frames"] == 12


def test_single_pixel_change_is_found(tmp_path):
    write_sequence(tmp_path / "a", 10)
    write_sequence(tmp_path / "b", 10)
    p = tmp_path / "b" / "frame-007.png"
    im = Image.open(p)
    im.load()
    px = im.load()
    r, g, b = px[100, 50][:3]
    px[100, 50] = (r ^ 1, g, b)
    im.save(p)
    out = tmp_path / "cmp.json"
    rc = frame_hash.main(["compare", str(tmp_path / "a"), str(tmp_path / "b"), "--pixel", "--no-machine",
                          "-o", str(out)])
    d = read_envelope(out)["data"]
    assert rc == 1
    assert d["differing_frames"] == 1 and d["first_differing_frame"] == 7
    pix = d["first_differing_pixels"]
    assert pix["diff_pixels"] == 1 and pix["max_diff"] == 1
    assert pix["bbox_xywh"] == [100, 50, 1, 1]
    assert pix["psnr_db"] > 100


def test_missing_frames_fail(tmp_path):
    write_sequence(tmp_path / "a", 5)
    write_sequence(tmp_path / "b", 4)
    s = frame_hash.compare(frame_hash.hash_input(str(tmp_path / "a")), frame_hash.hash_input(str(tmp_path / "b")))
    assert not s["identical"] and s["only_a_first20"] == [4]


def test_hash_json_roundtrip(tmp_path):
    write_sequence(tmp_path / "a", 3)
    out = tmp_path / "h.json"
    assert frame_hash.main(["hash", str(tmp_path / "a"), "--no-machine", "-o", str(out),
                            "--framemd5", str(tmp_path / "h.framemd5")]) == 0
    z = read_envelope(out)
    assert z["result"] == "INFO" and z["data"]["frame_count"] == 3
    again = frame_hash.hash_input(str(out))
    assert again["frames"] == z["data"]["frames"]


def test_parse_framemd5_and_md5_list():
    text = ("#format: frame checksums\n#stream#, dts, pts, duration, size, hash\n"
            "0,          0,          0,        1,  1382400, 0123456789abcdef0123456789abcdef\n"
            "1,          0,          0,     1024,     4096, ffffffffffffffffffffffffffffffff\n"
            "0,          1,          1,        1,  1382400, fedcba9876543210fedcba9876543210\n")
    frames = frame_hash.parse_framemd5(text)
    assert [f["frame"] for f in frames] == [0, 1]  # audio stream (1) ignored
    assert frames[1]["md5"] == "fedcba9876543210fedcba9876543210"
    lst = frame_hash.parse_md5_list("0123456789abcdef0123456789abcdef *frame-012.png\n")
    assert lst == [{"frame": 12, "name": "frame-012.png", "md5": "0123456789abcdef0123456789abcdef"}]


@needs_ffmpeg
def test_lossless_video_matches_its_framemd5(tmp_path):
    write_sequence(tmp_path / "seq", 6)
    vid = tmp_path / "v.nut"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(tmp_path / "seq" / "frame-%03d.png"),
                    "-c:v", "ffv1", "-pix_fmt", "rgb24", str(vid)], check=True)
    a = frame_hash.hash_input(str(vid), pix="rgb24")
    b = frame_hash.hash_input(str(tmp_path / "seq"), pix="rgb24")
    assert len(a["frames"]) == 6
    # same pixels hashed as rgb24: the video framemd5 equals the PNG pixel md5 per frame
    assert [f["md5"] for f in a["frames"]] == [f["md5"] for f in b["frames"]]
