import numpy as np
from PIL import Image

from conftest import read_envelope, scene
from render_qa import cut_jump


def _save(path, arr):
    Image.fromarray(arr).save(path)
    return str(path)


def test_same_frame_passes(tmp_path):
    a = _save(tmp_path / "a.png", scene(seed=3))
    out = tmp_path / "o.json"
    assert cut_jump.main([a, a, "--no-machine", "-o", str(out)]) == 0
    d = read_envelope(out)["data"]
    assert d["color"]["pixel_de2000_mean"] == 0
    assert d["position"]["shift_px"] < 0.05


def test_known_shift_is_measured_and_fails(tmp_path):
    base = scene(seed=3)
    shifted = np.full_like(base, (235, 235, 235))
    shifted[:-2, 3:] = base[2:, :-3]  # b(x, y) = a(x - 3, y + 2) => dx = +3, dy = -2
    a = _save(tmp_path / "a.png", base)
    b = _save(tmp_path / "b.png", shifted)
    out = tmp_path / "o.json"
    rc = cut_jump.main([a, b, "--scale", "1", "--no-machine", "-o", str(out)])
    pos = read_envelope(out)["data"]["position"]
    assert rc == 1
    assert pos["shift_reliable"]
    assert abs(pos["shift_dx_px"] - 3) < 0.25 and abs(pos["shift_dy_px"] + 2) < 0.25


def test_small_brightness_change_passes(tmp_path):
    base = scene(seed=3)
    a = _save(tmp_path / "a.png", base)
    b = _save(tmp_path / "b.png", np.clip(base.astype(int) + 3, 0, 255).astype(np.uint8))
    out = tmp_path / "o.json"
    assert cut_jump.main([a, b, "--no-machine", "-o", str(out), "--diff-png", str(tmp_path / "d.png")]) == 0
    d = read_envelope(out)["data"]
    assert 0 < d["color"]["pixel_de2000_mean"] < 2.0
    assert d["position"]["shift_px"] < 0.5
    assert (tmp_path / "d.png").is_file()


def test_sequence_source_selectors(tmp_path):
    from render_qa.common import read_source
    d = tmp_path / "seq"
    d.mkdir()
    for i in (3, 7, 11):
        _save(d / f"f_{i}.png", scene(seed=i))
    assert read_source(f"{d}@first")[1]["frame"] == 3
    assert read_source(f"{d}@last")[1]["frame"] == 11
    assert read_source(f"{d}@7")[1]["frame"] == 7
