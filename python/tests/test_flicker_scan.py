import json

import numpy as np
import pytest

import render_qa
from conftest import needs_ffmpeg, read_envelope, scene, write_sequence
from render_qa import flicker_scan
from synth_media import write_video

W, H, TS = 240, 120, 20          # 12 x 6 = 72 tiles


def base_frames(n=20, drift=False):
    """Static scene (or a slow horizontal drift of one disc) as grey 8-bit frames."""
    out = []
    for i in range(n):
        rgb = scene(W, H, seed=2, shift=(i // 4, 0) if drift else (0, 0))
        out.append(rgb.mean(axis=2).astype(np.uint8))
    return out


def flash(frames, at, rect, delta, length=1):
    x0, y0, x1, y1 = rect
    for k in range(at, at + length):
        f = frames[k].astype(np.int16)
        f[y0:y1, x0:x1] += delta
        frames[k] = np.clip(f, 0, 255).astype(np.uint8)
    return frames


def run(frames, **kw):
    return flicker_scan.scan(frames, tile=TS, **kw)


def test_static_clip_is_clean():
    r = run(base_frames())
    assert r["spike_count"] == 0 and r["gspike_frames"] == []
    assert r["static"]["floor_max"] == 0
    assert all(v["events"] == 0 for z in r["shimmer"].values() for v in z.values())


def test_slow_drift_is_not_flicker():
    r = run(base_frames(30, drift=True))
    assert r["spike_count"] == 0 and r["gspike_frames"] == []


def test_one_frame_flash_is_found_with_its_extent():
    rect = (40, 20, 120, 80)             # 4 x 3 tiles, aligned to the 20 px grid
    r = run(flash(base_frames(), at=9, rect=rect, delta=60))
    assert r["spike_count"] == 1
    s = r["spikes_top"][0]
    assert s["frame"] == 9
    assert s["tiles"] == 12
    assert s["area_fraction"] == pytest.approx(12 / 72, abs=1e-5)
    assert s["bbox_px"] == [40, 20, 120, 80]
    assert s["max_mad"] > 20 and s["max_ratio"] > 2.5
    assert r["spike_strong"] == 1


def test_unaligned_flash_extent_covers_the_touched_tiles():
    r = run(flash(base_frames(), at=5, rect=(45, 25, 95, 55), delta=80))
    s = r["spikes_top"][0]
    x0, y0, x1, y1 = s["bbox_px"]
    assert x0 <= 45 and y0 <= 25 and x1 >= 95 and y1 >= 55
    assert (x1 - x0) % TS == 0 and (y1 - y0) % TS == 0


def test_full_frame_flash_is_a_global_spike():
    r = run(flash(base_frames(), at=7, rect=(0, 0, W, H), delta=40))
    assert r["gspike_frames"] == [7]
    assert r["spikes_top"][0]["tiles"] == 72 and r["spikes_top"][0]["area_fraction"] == 1.0
    assert 7 in r["pop_frames"][0]


@pytest.mark.parametrize("length", [2, 3])
def test_multi_frame_flash_is_found_with_its_length_and_extent(length):
    r = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60, length=length))
    assert r["spike_count"] == 0                      # the single-frame metric stays as it was
    assert r["flash_count"] == 1
    f = r["flashes_top"][0]
    assert (f["frame"], f["length_frames"], f["tiles"]) == (9, length, 12)
    assert f["bbox_px"] == [40, 20, 120, 80] and f["area_fraction"] == pytest.approx(12 / 72, abs=1e-5)
    assert r["flash_frames"] == [[9, length]]


def test_a_flash_longer_than_the_limit_is_a_documented_blind_spot():
    r = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60, length=4))
    assert r["flash_count"] == 0 and r["spike_count"] == 0
    assert run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60, length=4),
                max_flash_frames=4)["flash_count"] == 1


def test_a_one_frame_flash_is_not_also_a_flash():
    r = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60))
    assert r["spike_count"] == 1 and r["flash_count"] == 0


def ramp_frames(values, at=6):
    frames = base_frames(24)
    for i, v in enumerate(values):
        frames = flash(frames, at=at + i, rect=(40, 20, 120, 80), delta=v)
    return frames


@pytest.mark.parametrize("name,values", [
    ("slow fade up, hold", [10, 20, 30, 40, 50, 60, 60, 60, 60, 60]),
    ("slow fade up and down, 6 wide", [10, 20, 30, 30, 20, 10]),
    ("slow fade up and down, 8 wide", [8, 16, 24, 32, 32, 24, 16, 8]),
    ("fade up over 6, instant off", [10, 20, 30, 40, 50, 60]),
])
def test_slow_fades_are_not_flashes(name, values):
    r = run(ramp_frames(values))
    assert r["flash_count"] == 0, name


def test_flash_search_can_be_turned_off():
    r = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60, length=2), max_flash_frames=1)
    assert r["flash_count"] == 0


@needs_ffmpeg
def test_cli_default_result_fails_on_a_two_frame_flash(tmp_path):
    frames = [np.stack([g] * 3, axis=-1) for g in flash(base_frames(24), at=11, rect=(40, 20, 120, 80), delta=70, length=2)]
    v = write_video(tmp_path / "f2.mp4", frames)
    out = tmp_path / "o.json"
    rc = flicker_scan.main([str(v), "--width", str(W), "--height", str(H), "--tile", str(TS), "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    assert rc == 1 and z["result"] == "FAIL" and z["data"]["flash_frames"] == [[11, 2]]


@needs_ffmpeg
@pytest.mark.parametrize("start,first", [(1.01, 31), (1.049, 32), (1.0, 30), (0.0, 0)])
def test_start_off_a_frame_boundary_rounds_up_and_numbers_stay_absolute(tmp_path, start, first):
    frames = [np.stack([g] * 3, axis=-1) for g in flash(base_frames(60), at=40, rect=(40, 20, 120, 80), delta=70)]
    v = write_video(tmp_path / "s.mp4", frames)
    out = tmp_path / "o.json"
    flicker_scan.main([str(v), "--start", str(start), "--width", str(W), "--height", str(H), "--tile", str(TS),
                       "--no-machine", "--info", "-o", str(out)])
    d = read_envelope(out)["data"]
    assert d["source"]["first_frame"] == first and d["frame_offset"] == first
    assert d["frames"] == 60 - first
    assert d["spikes_top"][0]["frame"] == 40


@needs_ffmpeg
def test_image_directory_numbers_come_from_the_file_names(tmp_path):
    from PIL import Image
    d = tmp_path / "seq"
    d.mkdir()
    for i, g in enumerate(flash(base_frames(30), at=10, rect=(40, 20, 120, 80), delta=70)):
        Image.fromarray(g).save(d / f"element-{190 + i:04d}.png")
    out = tmp_path / "o.json"
    flicker_scan.main([str(d), "--width", str(W), "--height", str(H), "--tile", str(TS), "--no-machine", "--info",
                       "-o", str(out)])
    r = read_envelope(out)["data"]
    assert r["spikes_top"][0]["frame"] == 200 and r["source"]["first_frame"] == 190
    flicker_scan.main([str(d), "--start", "0.2", "--width", str(W), "--height", str(H), "--tile", str(TS),
                       "--no-machine", "--info", "-o", str(out)])
    r = read_envelope(out)["data"]
    assert r["source"]["first_frame"] == 196 and r["spikes_top"][0]["frame"] == 200


def test_flash_below_the_threshold_is_ignored():
    r = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=1))
    assert r["spike_count"] == 0


def test_frame_offset_shifts_reported_frames():
    r = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60), frame_offset=100)
    assert r["spikes_top"][0]["frame"] == 109 and r["spike_frames"] == [109]


def test_alternating_texture_is_shimmer_and_a_static_one_is_not():
    rng = np.random.default_rng(0)
    tex = rng.integers(0, 2, (H, W)).astype(np.float32)
    frames = [np.full((H, W), 120, np.uint8) for _ in range(20)]
    for i in range(20):
        frames[i] = np.clip(120 + tex * (6 if i % 2 else 2), 0, 255).astype(np.uint8)
    assert run(frames)["shimmer"]["tile_std"]["0.75"]["events"] > 0
    assert run([frames[0]] * 20)["shimmer"]["tile_std"]["0.75"]["events"] == 0


def test_series_is_optional():
    assert "series" not in run(base_frames())
    assert len(run(base_frames(), series=True)["series"]["mean_abs_diff"]) == 20


def test_too_few_frames_and_bad_tile_size_are_errors():
    with pytest.raises(ValueError, match="at least 3"):
        run(base_frames(2))
    with pytest.raises(ValueError, match="multiple"):
        flicker_scan.scan(base_frames(5), tile=50)


@needs_ffmpeg
def test_cli_on_a_video_with_a_flash_fails_and_reports_the_extent(tmp_path):
    frames = [np.stack([g] * 3, axis=-1) for g in
              flash(base_frames(24), at=11, rect=(40, 20, 120, 80), delta=70)]
    v = write_video(tmp_path / "flash.mp4", frames)
    out = tmp_path / "o.json"
    rc = flicker_scan.main([str(v), "--width", str(W), "--height", str(H), "--tile", str(TS), "--no-machine",
                            "-o", str(out)])
    z = read_envelope(out)
    assert rc == 1 and z["result"] == "FAIL"
    assert z["version"] == render_qa.__version__ and z["tool"] == "flicker-scan"
    d = z["data"]
    assert d["ffmpeg"].lower().startswith("ffmpeg")
    assert d["spikes_top"][0]["frame"] == 11
    assert d["spikes_top"][0]["bbox_px"][:2] == [40, 20] and d["spikes_top"][0]["tiles"] >= 12
    assert d["fps"] == 30


@needs_ffmpeg
def test_cli_on_a_clean_video_passes_and_info_never_fails(tmp_path):
    frames = [np.stack([g] * 3, axis=-1) for g in base_frames(24, drift=True)]
    v = write_video(tmp_path / "clean.mp4", frames)
    out = tmp_path / "o.json"
    args = [str(v), "--width", str(W), "--height", str(H), "--tile", str(TS), "--no-machine", "-o", str(out)]
    assert flicker_scan.main(args) == 0
    assert read_envelope(out)["result"] == "PASS"
    bad = [np.stack([g] * 3, axis=-1) for g in flash(base_frames(24), at=11, rect=(40, 20, 120, 80), delta=70)]
    v2 = write_video(tmp_path / "bad.mp4", bad)
    assert flicker_scan.main([str(v2), *args[1:], "--info"]) == 0
    assert read_envelope(out)["result"] == "INFO"
    assert flicker_scan.main([str(v2), *args[1:], "--max-events", "5"]) == 0


@needs_ffmpeg
def test_cli_on_an_image_directory_and_a_window(tmp_path):
    from PIL import Image
    d = tmp_path / "seq"
    d.mkdir()
    for i, g in enumerate(flash(base_frames(30), at=14, rect=(40, 20, 120, 80), delta=70)):
        Image.fromarray(g).save(d / f"element-{i:03d}.png")
    out = tmp_path / "o.json"
    rc = flicker_scan.main([str(d), "--fps", "30", "--start", "0.3", "--width", str(W), "--height", str(H),
                            "--tile", str(TS), "--no-machine", "-o", str(out)])
    d_ = read_envelope(out)["data"]
    assert rc == 1
    assert d_["frame_offset"] == 9 and d_["source"]["kind"] == "images"
    assert d_["spikes_top"][0]["frame"] == 14          # absolute index, not window-relative


def test_json_output_has_no_machine_paths(tmp_path):
    z = json.dumps(run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60)))
    assert ":\\" not in z and ":/" not in z
