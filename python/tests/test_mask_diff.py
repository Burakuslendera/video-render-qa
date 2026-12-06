"""mask-diff: exact mask and outside, opaque and edge within tolerance; every check has a negative control."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from render_qa import mask_diff
from render_qa.mask_diff import compare_frame, numbered, run

W, H = 12, 8
BG = np.array([40, 160, 120], np.uint8)


def source(n=3):
    """n insert frames 4x3: row 0 opaque, row 1 half transparent, row 2 transparent (frame index in the red channel)."""
    out = []
    for k in range(n):
        a = np.zeros((3, 4, 4), np.uint8)
        a[0] = (10 + k, 200, 50, 255)
        a[1] = (100 + k, 30, 220, 128)
        out.append(a)
    return out


def composite(ref_rgb, src, x, y):
    """The expected frame: the straight-alpha composite of the source over the reference, rounded to nearest."""
    out = ref_rgb.copy()
    a = src[:, :, 3:4].astype(np.float64) / 255.0
    blend = np.floor(src[:, :, :3] * a + out[y:y + 3, x:x + 4].astype(np.float64) * (1 - a) + 0.5).astype(np.uint8)
    out[y:y + 3, x:x + 4] = blend
    return out


def save(d: Path, name: str, rgb: np.ndarray):
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(d / name)


def build(tmp_path: Path, start=2, x=3, y=2, total=8, mutate=None):
    ins = source()
    ref = np.zeros((H, W, 3), np.uint8)
    ref[:] = BG
    for k, s in enumerate(ins):
        Image.fromarray(s, "RGBA").save(_dir(tmp_path, "insert") / f"f{k:03d}.png")
    for f in range(total):
        ref_f = ref.copy()
        ref_f[7, f % W] = (255, 255, 255)  # a 2D mark that moves every frame, outside the insert rectangle
        k = f - start
        got = composite(ref_f, ins[k], x, y) if 0 <= k < len(ins) else ref_f
        if mutate:
            got = mutate(f, got.copy())
        save(tmp_path / "ref", f"e{f:04d}.png", ref_f)
        save(tmp_path / "got", f"e{f:04d}.png", got)
    return tmp_path / "got", tmp_path / "ref", tmp_path / "insert"


def _dir(tmp_path, name):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_exact_composite_passes(tmp_path):
    got, ref, ins = build(tmp_path)
    r = run(got, ref, ins, start=2, x=3, y=2)
    assert r["failing_frames"] == [] and r["mask_violations"] == 0 and r["outside_violations"] == 0
    assert r["insert_frames_checked"] == 3 and r["edge_max"] == 0 and r["opaque_max"] == 0


def test_a_pixel_on_the_transparent_mask_fails(tmp_path):
    def poke(f, a):
        if f == 3:
            a[2 + 2, 3 + 1] = (41, 160, 120)  # transparent row of the insert, one level off the background
        return a
    got, ref, ins = build(tmp_path, mutate=poke)
    r = run(got, ref, ins, start=2, x=3, y=2)
    assert r["failing_frames"] == [3] and r["mask_violations"] == 1


def test_a_pixel_outside_the_insert_and_outside_its_frames_fails(tmp_path):
    def poke(f, a):
        if f in (0, 3):
            a[0, 0] = (0, 0, 0)  # f=0 is before the insert (2D layer alone), f=3 is outside the rectangle
        return a
    got, ref, ins = build(tmp_path, mutate=poke)
    r = run(got, ref, ins, start=2, x=3, y=2)
    assert r["failing_frames"] == [0, 3] and r["outside_violations"] == 2


def test_opaque_and_edge_tolerance(tmp_path):
    def poke(f, a):
        if f == 2:
            a[2, 3] = a[2, 3] + 1       # opaque pixel, one level off: inside the default tolerance
        if f == 3:
            a[3, 4] = a[3, 4] + 1       # edge pixel, one level off
        if f == 4:
            a[2, 3] = a[2, 3] + 2       # opaque pixel, two levels off
        return a
    got, ref, ins = build(tmp_path, mutate=poke)
    r = run(got, ref, ins, start=2, x=3, y=2)
    assert r["failing_frames"] == [4] and r["opaque_max"] == 2 and r["edge_max"] == 1
    assert run(got, ref, ins, start=2, x=3, y=2, tol=2)["failing_frames"] == []
    assert run(got, ref, ins, start=2, x=3, y=2, tol=0)["failing_frames"] == [2, 3, 4]


def test_a_misplaced_or_late_insert_fails(tmp_path):
    got, ref, ins = build(tmp_path)
    assert run(got, ref, ins, start=2, x=4, y=2)["failing_frames"]
    assert run(got, ref, ins, start=3, x=3, y=2)["failing_frames"]


def test_inputs_are_checked(tmp_path):
    got, ref, ins = build(tmp_path)
    with pytest.raises(ValueError, match="not inside"):
        run(got, ref, ins, start=2, x=10, y=2)
    Path(ref / "e0003.png").unlink()
    with pytest.raises(ValueError, match="not the same set"):
        run(got, ref, ins, start=2, x=3, y=2)


def test_numbering_is_the_last_digit_group(tmp_path):
    _dir(tmp_path, "d")
    for n in ("element-0007.png", "f012.png", "x3_0001.png"):
        (tmp_path / "d" / n).write_bytes(b"")
    assert sorted(numbered(tmp_path / "d")) == [1, 7, 12]


def test_cli_exit_codes_and_json(tmp_path, capsys):
    got, ref, ins = build(tmp_path)
    out = tmp_path / "o.json"
    base = [str(got), str(ref), str(ins), "--from", "2", "--x", "3", "--y", "2", "--no-machine", "-o", str(out)]
    assert mask_diff.main(base) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["tool"] == "mask-diff"
    assert mask_diff.main([str(got), str(ref), str(ins), "--from", "3", "--x", "3", "--y", "2", "--no-machine", "-o", str(out)]) == 1
    assert mask_diff.main([str(got), str(ref), str(ins), "--from", "2", "--x", "30", "--y", "2", "--no-machine", "-o", str(out)]) == 2


def test_nothing_checked_is_not_a_pass(tmp_path):
    got, ref, ins = build(tmp_path)
    with pytest.raises(ValueError, match="nothing was checked"):
        run(got, ref, ins, start=100, x=3, y=2)
    assert mask_diff.main([str(got), str(ref), str(ins), "--from", "100", "--x", "3", "--y", "2", "--no-machine",
                           "-o", str(tmp_path / "o.json")]) == 2


def test_negative_tolerance_and_duplicate_numbers_are_refused(tmp_path):
    got, ref, ins = build(tmp_path)
    with pytest.raises(ValueError, match="negative"):
        run(got, ref, ins, start=2, x=3, y=2, tol=-1)
    (ins / "f0001.png").write_bytes((ins / "f001.png").read_bytes())
    with pytest.raises(ValueError, match="same frame number"):
        run(got, ref, ins, start=2, x=3, y=2)


def test_a_gap_in_the_insert_numbering_is_refused(tmp_path):
    got, ref, ins = build(tmp_path)
    (ins / "f001.png").rename(ins / "f005.png")
    with pytest.raises(ValueError, match="consecutively"):
        run(got, ref, ins, start=2, x=3, y=2)


def _one(src_rgba, ref_rgb, got_rgb):
    """compare_frame on a 1x1 insert placed at (1, 1) of a 3x3 frame whose reference is ref_rgb everywhere."""
    ref = np.zeros((3, 3, 4), np.uint8)
    ref[:, :, :3] = ref_rgb
    got = ref.copy()
    got[1, 1, :3] = got_rgb
    return compare_frame(got, ref, np.array([[src_rgba]], np.uint8), 1, 1)


def test_alpha_1_and_254_are_edge_pixels_not_mask_or_opaque():
    # alpha 1 over (40,160,120): the composite is one level off the reference, which is an edge pixel, not a mask violation
    c = _one((255, 255, 255, 1), (40, 160, 120), (41, 160, 121))
    assert c["mask_violations"] == 0 and c["edge_pixels"] == 1 and c["edge_max"] == 0
    # alpha 254 over black: the composite is 254, the source 255; judged as an edge pixel (exact), not as an opaque one
    c = _one((255, 255, 255, 254), (0, 0, 0), (254, 254, 254))
    assert c["opaque_pixels"] == 0 and c["edge_max"] == 0 and c["opaque_max"] == 0


def test_the_edge_composite_uses_the_reference_pixel_under_the_insert(tmp_path):
    """A reference that is not uniform: a composite taken from a neighbouring reference pixel must fail."""
    ref = np.zeros((6, 6, 4), np.uint8)
    for y in range(6):
        ref[y, :, :3] = (10 * y, 30 * y, 5 * y)
    src = np.zeros((2, 2, 4), np.uint8)
    src[:] = (200, 100, 50, 128)
    got = ref.copy()
    a = src[:, :, 3:4].astype(np.int32)
    got[2:4, 2:4, :3] = ((src[:, :, :3].astype(np.int32) * a + ref[2:4, 2:4, :3].astype(np.int32) * (255 - a) + 127) // 255).astype(np.uint8)
    assert compare_frame(got, ref, src, 2, 2)["edge_max"] == 0
    wrong = ref.copy()
    wrong[2:4, 2:4, :3] = ((src[:, :, :3].astype(np.int32) * a + ref[3:5, 2:4, :3].astype(np.int32) * (255 - a) + 127) // 255).astype(np.uint8)
    assert compare_frame(wrong, ref, src, 2, 2)["edge_max"] > 1
