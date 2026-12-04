import math

import numpy as np
import pytest
from PIL import Image

import render_qa
from conftest import needs_ffmpeg, read_envelope, scene, write_sequence
from render_qa import frame_diff
from synth_media import write_video


def save(path, arr):
    Image.fromarray(arr).save(path)
    return str(path)


def bump(img, rect, delta):
    x0, y0, x1, y1 = rect
    out = img.astype(np.int16)
    out[y0:y1, x0:x1] += delta
    return np.clip(out, 0, 255).astype(np.uint8)


def test_compare_identical_frames():
    a = scene(seed=1)
    c = frame_diff.compare(a, a.copy())
    assert c["identical"] and c["psnr_db"] is None and c["max_diff"] == 0
    assert c["differing_pixels"] == 0 and c["bbox_px"] is None


def test_compare_known_difference_numbers():
    a = scene(seed=1)
    b = bump(a, (10, 20, 30, 50), -10) if a[20:50, 10:30].min() >= 10 else bump(a, (10, 20, 30, 50), 10)
    c = frame_diff.compare(a, b)
    d = np.abs(a.astype(int) - b.astype(int))
    assert c["max_diff"] == int(d.max()) and c["max_diff"] <= 10
    assert c["bbox_px"][0] >= 10 and c["bbox_px"][1] >= 20 and c["bbox_px"][2] <= 30 and c["bbox_px"][3] <= 50
    mse = float((d.astype(float) ** 2).mean())
    assert c["psnr_db"] == pytest.approx(10 * math.log10(255 ** 2 / mse), abs=1e-3)
    assert c["differing_pixels"] == int((d.max(axis=2) > 0).sum())


def test_psnr_of_a_uniform_offset_is_exact():
    a = np.full((8, 8, 3), 100, np.uint8)
    c = frame_diff.compare(a, a + 5)
    assert c["psnr_db"] == pytest.approx(10 * math.log10(255 ** 2 / 25), abs=1e-3)
    assert c["max_diff"] == 5 and c["differing_fraction"] == 1.0


def test_size_mismatch_is_an_error():
    with pytest.raises(ValueError, match="sizes differ"):
        frame_diff.compare(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 5, 3), np.uint8))


def test_heatmap_is_black_where_equal_and_bright_where_different():
    a = np.full((20, 20, 3), 50, np.uint8)
    b = bump(a, (5, 5, 10, 10), 40)
    h = frame_diff.heatmap(a, b, 32)
    assert h.shape == (20, 20, 3)
    assert not h[:5].any() and not h[:, :5].any()
    assert (h[5:10, 5:10] == 255).all()           # 40 >= scale: white
    mid = frame_diff.heatmap(a, bump(a, (0, 0, 20, 20), 8), 32)[0, 0]
    assert mid[0] > 0 and mid[2] == 0             # small difference: red-ish, not white


def test_single_frames_identical_pass_and_difference_fails_with_heatmap(tmp_path):
    base = scene(seed=3)
    a = save(tmp_path / "a.png", base)
    same = save(tmp_path / "b.png", base)
    out = tmp_path / "o.json"
    assert frame_diff.main([a, same, "--no-machine", "-o", str(out)]) == 0
    z = read_envelope(out)
    assert z["result"] == "PASS" and z["data"]["identical"] and z["version"] == render_qa.__version__
    assert z["tool"] == "frame-diff" and z["data"]["ffmpeg"] is None

    other = save(tmp_path / "c.png", bump(base, (40, 30, 90, 60), 25))
    hm = tmp_path / "out" / "heat.png"
    rc = frame_diff.main([a, other, "--no-machine", "-o", str(out), "--heatmap", str(hm)])
    z = read_envelope(out)
    assert rc == 1 and z["result"] == "FAIL"
    assert z["data"]["max_diff"] > 0 and z["data"]["bbox_px"][:2] == [40, 30]
    heat = np.asarray(Image.open(hm))
    assert heat.shape == (180, 320, 3) and heat[30:60, 40:90].any() and not heat[:30].any()
    # a loose threshold turns the same pair into a PASS
    assert frame_diff.main([a, other, "--no-machine", "-o", str(out), "--max-diff", "255"]) == 0
    # but not when a minimum PSNR is demanded and not met
    assert frame_diff.main([a, other, "--no-machine", "-o", str(out), "--max-diff", "255", "--min-psnr", "90"]) == 1


def test_single_frame_size_mismatch_exits(tmp_path):
    a = save(tmp_path / "a.png", scene(seed=1))
    b = save(tmp_path / "b.png", scene(width=300, seed=1))
    with pytest.raises(SystemExit, match="sizes differ"):
        frame_diff.main([a, b, "--no-machine"])


def make_dir(path, n, change=None):
    d = write_sequence(path, n, prefix="element-")
    for k, delta in (change or {}).items():
        save(d[k], bump(scene(seed=k), (30, 30, 80, 70), delta))
    return str(path)


def test_sequences_identical_pass(tmp_path):
    a, b = make_dir(tmp_path / "a", 5), make_dir(tmp_path / "b", 5)
    out = tmp_path / "o.json"
    assert frame_diff.main([a, b, "--no-machine", "-o", str(out)]) == 0
    d = read_envelope(out)["data"]
    assert d["mode"] == "sequence" and d["frames_compared"] == 5 and d["differing_frames"] == 0
    assert d["worst_frame"] is None and d["length_match"]


def test_sequences_report_the_differing_frames_and_the_worst(tmp_path):
    a = make_dir(tmp_path / "a", 8)
    b = make_dir(tmp_path / "b", 8, change={3: 15, 6: 60})
    out = tmp_path / "o.json"
    hm = tmp_path / "worst.png"
    rc = frame_diff.main([a, b, "--no-machine", "-o", str(out), "--heatmap", str(hm)])
    z = read_envelope(out)
    d = z["data"]
    assert rc == 1 and z["result"] == "FAIL"
    assert d["differing_frame_list"] == [3, 6] and d["identical_frames"] == 6
    assert d["worst_frame"]["frame"] == 6 and d["max_diff"] >= d["worst_frame"]["max_diff"] > 15
    assert d["heatmap"]["frame"] == 6
    heat = np.asarray(Image.open(hm))
    assert heat[30:70, 30:80].any() and not heat[:20].any()


def test_a_shorter_sequence_fails_even_when_the_prefix_matches(tmp_path):
    a, b = make_dir(tmp_path / "a", 6), make_dir(tmp_path / "b", 5)
    out = tmp_path / "o.json"
    rc = frame_diff.main([a, b, "--no-machine", "-o", str(out)])
    d = read_envelope(out)["data"]
    assert rc == 1 and d["frames_a"] == 6 and d["frames_b"] == 5 and not d["length_match"]
    assert d["differing_frames"] == 0


def test_single_frame_against_sequence_is_refused(tmp_path):
    a = make_dir(tmp_path / "a", 3)
    f = save(tmp_path / "f.png", scene(seed=0))
    with pytest.raises(SystemExit, match="not one of each"):
        frame_diff.main([a, f, "--no-machine"])


@needs_ffmpeg
def test_video_sequences_and_a_video_frame_selector(tmp_path):
    frames = [scene(seed=1, shift=(i, 0)) for i in range(10)]
    bad = [f.copy() for f in frames]
    bad[4] = bump(bad[4], (40, 30, 100, 90), 50)
    v1 = write_video(tmp_path / "a.mp4", frames)
    v2 = write_video(tmp_path / "b.mp4", frames)
    v3 = write_video(tmp_path / "c.mp4", bad)
    out = tmp_path / "o.json"
    assert frame_diff.main([str(v1), str(v2), "--no-machine", "-o", str(out)]) == 0
    assert read_envelope(out)["data"]["frames_compared"] == 10
    assert frame_diff.main([str(v1), str(v3), "--no-machine", "-o", str(out)]) == 1
    d = read_envelope(out)["data"]
    # lossy re-encoding perturbs neighbouring frames a little; the edited frame is still by far the worst
    assert d["worst_frame"]["frame"] == 4 and d["worst_frame"]["max_diff"] > 30
    # single frame of a video against the same frame of the other video (tolerance for encoder noise)
    assert frame_diff.main([f"{v1}@3", f"{v3}@3", "--no-machine", "-o", str(out), "--max-diff", "8"]) == 0
    assert frame_diff.main([f"{v1}@4", f"{v3}@4", "--no-machine", "-o", str(out), "--max-diff", "8"]) == 1


def test_a_gapped_image_directory_is_refused(tmp_path):
    a = make_dir(tmp_path / "a", 3)
    b = make_dir(tmp_path / "b", 3)
    (tmp_path / "b" / "element-001.png").rename(tmp_path / "b" / "element-005.png")
    for pair in ((a, b), (b, a)):
        with pytest.raises(SystemExit, match="gap"):
            frame_diff.main([*pair, "--no-machine"])


def test_sequence_records_file_numbers_when_they_differ(tmp_path):
    a = make_dir(tmp_path / "a", 3)
    write_sequence(tmp_path / "b", 3, prefix="element-", start=10)
    out = tmp_path / "o.json"
    assert frame_diff.main([a, str(tmp_path / "b"), "--no-machine", "-o", str(out)]) == 1
    # same content only by seed, so frames differ; the point is that B's numbers are kept
    d = read_envelope(out)["data"]
    assert d["worst_frame"]["frame_b"] >= 10


def test_json_has_names_not_paths_and_images_need_no_ffmpeg(tmp_path, monkeypatch):
    def boom():
        raise SystemExit("ffmpeg not found")
    monkeypatch.setattr(frame_diff, "ffmpeg_version", boom)
    a = save(tmp_path / "a.png", scene(seed=3))
    b = save(tmp_path / "b.png", scene(seed=3))
    out = tmp_path / "o.json"
    assert frame_diff.main([a, b, "--no-machine", "-o", str(out)]) == 0
    d = read_envelope(out)["data"]
    assert d["a"]["path"] == "a.png" and d["b"]["path"] == "b.png" and d["ffmpeg"] is None
