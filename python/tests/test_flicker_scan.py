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


@pytest.mark.parametrize("values", [[80, 40], [80, 50], [90, 60, 30], [70, 35]])
def test_decaying_flashes_are_found(values):
    frames = base_frames()
    for i, v in enumerate(values):
        frames = flash(frames, at=9 + i, rect=(40, 20, 120, 80), delta=v)
    r = run(frames)
    assert r["flash_frames"] == [[9, len(values)]], values
    assert r["flashes_top"][0]["tiles"] == 12 and r["flashes_top"][0]["bbox_px"] == [40, 20, 120, 80]


def test_a_flash_that_ends_on_the_last_frame_is_found_and_the_edge_is_the_only_blind_spot():
    frames = flash(base_frames(12), at=9, rect=(40, 20, 120, 80), delta=60, length=2)
    assert run(frames)["flash_frames"] == [[9, 2]]


def held_motion(hold, step, n=40, size=20):
    """A bright square on a textured ground that moves `step` px every `hold` frames (frame-rate-converted or
    stepped animation); the ground is static."""
    rng = np.random.default_rng(5)
    ground = rng.integers(100, 140, (H, W)).astype(np.int16)
    frames = []
    for i in range(n):
        x = 6 + step * (i // hold)
        f = ground.copy()
        f[40:40 + size, x:x + size] += 70
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


@pytest.mark.parametrize("hold,step", [(2, 10), (2, 14), (3, 9), (2, 18), (3, 12)])
def test_held_frame_motion_is_not_a_flash(hold, step):
    r = run(held_motion(hold, step))
    assert (r["spike_count"], r["flash_count"], len(r["gspike_frames"])) == (0, 0, 0), (hold, step)


def test_smooth_motion_is_not_a_flash():
    r = run(held_motion(1, 6))
    assert (r["spike_count"], r["flash_count"]) == (0, 0)


def test_a_flash_next_to_a_moving_object_is_still_found():
    frames = held_motion(2, 10)
    frames = flash(frames, at=30, rect=(160, 80, 220, 120), delta=70, length=2)
    assert run(frames)["flash_frames"] == [[30, 2]]


def test_window_context_reports_a_flash_at_the_window_start_and_only_events_in_the_window():
    frames = flash(base_frames(40), at=20, rect=(40, 20, 120, 80), delta=60, length=2)
    full = run(frames)
    assert full["flash_frames"] == [[20, 2]]
    # the window starts exactly at the flash; 6 context frames before it
    r = flicker_scan.scan(frames[14:], tile=TS, frame_offset=20, pre_roll=6)
    assert r["flash_frames"] == [[20, 2]] and r["frames"] == 20 and r["context_frames"] == {"before": 6, "after": 0}
    # without the context the frame before the flash is missing and it is not seen
    assert flicker_scan.scan(frames[20:], tile=TS, frame_offset=20)["flash_count"] == 0
    # a flash entirely in the context is not reported
    r = flicker_scan.scan(frames[14:], tile=TS, frame_offset=24, pre_roll=10)
    assert r["flash_count"] == 0 and r["frames"] == 16
    # window end: the flash is after the window, in the post-roll
    r = flicker_scan.scan(frames[:30], tile=TS, frame_offset=0, window_frames=20)
    assert r["flash_count"] == 0 and r["frames"] == 20 and r["context_frames"]["after"] == 10


@needs_ffmpeg
def test_cli_window_starting_on_a_flash_fails_and_decaying_encoded_flash_fails(tmp_path):
    frames = base_frames(60)
    frames = flash(frames, at=40, rect=(40, 20, 120, 80), delta=70)
    frames = flash(frames, at=41, rect=(40, 20, 120, 80), delta=35)
    v = write_video(tmp_path / "w.mp4", [np.stack([g] * 3, axis=-1) for g in frames])
    out = tmp_path / "o.json"
    args = ["--width", str(W), "--height", str(H), "--tile", str(TS), "--no-machine", "-o", str(out)]
    assert flicker_scan.main([str(v), *args]) == 1
    assert read_envelope(out)["data"]["flash_frames"] == [[40, 2]]
    assert flicker_scan.main([str(v), "--start", "1.31", *args]) == 1           # window begins at frame 40
    d = read_envelope(out)["data"]
    assert d["source"]["first_frame"] == 40 and d["flash_frames"] == [[40, 2]]
    assert flicker_scan.main([str(v), "--start", "0.2", "--duration", "0.5", *args]) == 0   # flash is outside
    assert read_envelope(out)["data"]["frames"] == 15


@needs_ffmpeg
def test_fps_flag_must_agree_with_a_video(tmp_path):
    v = write_video(tmp_path / "v.mp4", [np.stack([g] * 3, axis=-1) for g in base_frames(12)], fps=30)
    args = [str(v), "--width", str(W), "--height", str(H), "--tile", str(TS), "--no-machine", "--info"]
    with pytest.raises(SystemExit, match="differs"):
        flicker_scan.main([*args, "--fps", "60"])
    assert flicker_scan.main([*args, "--fps", "30"]) == 0


def test_max_flash_frames_must_be_positive(tmp_path):
    with pytest.raises(SystemExit, match="at least 1"):
        flicker_scan.main([str(tmp_path), "--max-flash-frames", "0", "--no-machine"])


def test_weak_single_tile_pops_are_listed_but_do_not_count():
    frames = flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=2)       # one tile, +2 grey levels
    r = run(frames)
    assert r["spike_count"] == 1 and r["spikes_top"][0]["max_mad"] < 3.0
    assert r["spike_counted"] == 0
    assert run(frames, verdict_min_mad=1.0)["spike_counted"] == 1
    strong = run(flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=8))
    assert strong["spike_counted"] == 1


@needs_ffmpeg
def test_clean_grainy_encode_passes_and_real_flashes_fail(tmp_path):
    # measured on 36 clean encodes (grain 1-3, crf 18-28, 4 seeds): the largest weak pop is MAD 2.23; real flashes
    # that are found give MAD 5 or more (strong ones 35+). The default verdict floor (3.0) sits between.
    import subprocess
    from render_qa.common import ffmpeg_path
    w, h = 960, 540
    yy, xx = np.mgrid[0:h, 0:w]
    ground = 120 + 30 * np.sin(xx / 23) * np.cos(yy / 17)
    rng = np.random.default_rng(int(3.0 * 10 + 18))
    out = tmp_path / "clean.mp4"
    p = subprocess.Popen([ffmpeg_path(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
                          "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out)],
                         stdin=subprocess.PIPE)
    for i in range(150):
        f = np.where((xx - (60 + 4 * i) % w) ** 2 + (yy - 270) ** 2 < 50 ** 2, 40, ground)
        p.stdin.write(np.clip(f + rng.normal(0, 3.0, (h, w)), 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    res = tmp_path / "o.json"
    assert flicker_scan.main([str(out), "--no-machine", "-o", str(res)]) == 0
    d = read_envelope(res)["data"]
    assert d["spike_counted"] == 0 and d["flash_count"] == 0
    assert max([s["max_mad"] for s in d["spikes_top"]] + [0]) < 3.0
    # the same grain with a real one-frame flash and a real two-frame flash fails
    rng = np.random.default_rng(7)
    for length in (1, 2):
        bad = tmp_path / f"bad{length}.mp4"
        p = subprocess.Popen([ffmpeg_path(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                              f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                              str(bad)], stdin=subprocess.PIPE)
        for i in range(60):
            f = ground.copy()
            if 30 <= i < 30 + length:
                f[120:240, 300:480] += 50
            p.stdin.write(np.clip(f + rng.normal(0, 3.0, (h, w)), 0, 255).astype(np.uint8).tobytes())
        p.stdin.close()
        assert p.wait() == 0
        assert flicker_scan.main([str(bad), "--no-machine", "-o", str(res)]) == 1, length


def _cli_dir(tmp_path, frames, name="seq"):
    from PIL import Image
    d = tmp_path / name
    d.mkdir()
    for i, g in enumerate(frames):
        Image.fromarray(g).save(d / f"element-{i:03d}.png")
    return d


def _cli(d, tmp_path, *extra):
    out = tmp_path / "o.json"
    rc = flicker_scan.main([str(d), "--fps", "30", "--width", str(W), "--height", str(H), "--tile", str(TS),
                            "--no-machine", "-o", str(out), *extra])
    return rc, read_envelope(out)["data"]


@needs_ffmpeg
def test_cli_local_single_frame_pop_above_the_floor_fails_without_a_global_spike(tmp_path):
    # one tile at +8: tile MAD 8 (above the 3.0 floor), mean luma shifts by about 0.1 (below the global-spike limit)
    d = _cli_dir(tmp_path, flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=8))
    rc, data = _cli(d, tmp_path)
    assert data["gspike_frames"] == [] and data["flash_count"] == 0
    assert data["spike_counted"] == 1
    assert rc == 1


@needs_ffmpeg
def test_cli_local_single_frame_pop_below_the_floor_passes(tmp_path):
    d = _cli_dir(tmp_path, flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=2))
    rc, data = _cli(d, tmp_path)
    assert data["spike_count"] == 1 and data["spike_counted"] == 0
    assert data["gspike_frames"] == [] and data["flash_count"] == 0
    assert rc == 0


@needs_ffmpeg
def test_cli_verdict_min_mad_is_passed_through_to_the_scan(tmp_path):
    d = _cli_dir(tmp_path, flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=2))
    rc, data = _cli(d, tmp_path, "--verdict-min-mad", "1.0")
    assert data["spike_counted"] == 1 and rc == 1
    assert data["thresholds"]["verdict_min_spike_mad"] == 1.0
    rc, data = _cli(d, tmp_path, "--verdict-min-mad", "20")
    assert data["spike_counted"] == 0 and rc == 0
    strong = _cli_dir(tmp_path, flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=8), "strong")
    assert _cli(strong, tmp_path, "--verdict-min-mad", "20")[0] == 0


@needs_ffmpeg
def test_the_verdict_floor_is_not_applied_to_two_frame_flashes(tmp_path):
    frames = flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=2, length=2)    # weak 2-frame flash
    r = run(frames)
    assert r["flash_count"] == 1 and r["flashes_top"][0]["max_mad"] < 3.0
    assert r["spike_counted"] == 0
    rc, data = _cli(_cli_dir(tmp_path, frames), tmp_path)
    assert data["flash_count"] == 1 and data["spike_counted"] == 0
    assert rc == 1


def _write_intended(tmp_path, events, name="intended.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"schema": "intended-events/1", "events": events}), encoding="utf-8")
    return p


def test_undeclared_events_count_as_defects_matching_legacy_formula():
    r_spike = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60))
    assert r_spike["intended_events"] == []
    assert r_spike["source_cut_events"] == []
    assert r_spike["defect_count"] == r_spike["spike_counted"] + r_spike["flash_count"] + len(r_spike["gspike_frames"])
    assert r_spike["defect_count"] >= 1

    r_flash = run(flash(base_frames(), at=9, rect=(40, 20, 120, 80), delta=60, length=2))
    assert r_flash["defect_count"] == 1
    assert r_flash["intended_events"] == [] and r_flash["source_cut_events"] == []


@pytest.mark.parametrize("kind", ["flash", "pop", "glitch"])
def test_declared_intended_event_moves_spike_and_gspike_out_of_defects(kind):
    from render_qa.intended import IntendedEvent

    frames = flash(base_frames(30), at=10, rect=(0, 0, W, H), delta=50)
    ev = IntendedEvent(frame_range=(10, 10), kind=kind, reason="stylistic impact hit", id="hit-1")
    r = run(frames, intended=[ev])
    assert r["defect_count"] == 0
    assert r["source_cut_events"] == []
    sources = {item["source"] for item in r["intended_events"]}
    assert sources == {"spike", "gspike"}
    for item in r["intended_events"]:
        assert item["frames"] == [10, 10]
        assert item["kind"] == kind
        assert item["reason"] == "stylistic impact hit"
        assert item["id"] == "hit-1"


def test_declared_intended_flash_partial_overlap_still_counts_as_defect():
    from render_qa.intended import IntendedEvent

    frames = flash(base_frames(30), at=10, rect=(40, 20, 120, 80), delta=60, length=2)
    # Only frame 10 is declared, but the flash spans [10, 11]
    ev = IntendedEvent(frame_range=(10, 10), kind="flash", reason="single-frame strobe")
    r = run(frames, intended=[ev])
    assert r["defect_count"] == 1
    assert r["intended_events"] == []


def test_real_defect_elsewhere_still_fails_when_other_event_is_declared():
    from render_qa.intended import IntendedEvent

    frames = flash(base_frames(30), at=10, rect=(40, 20, 60, 40), delta=60)
    frames = flash(frames, at=20, rect=(40, 20, 60, 40), delta=60)
    ev = IntendedEvent(frame_range=(10, 10), kind="pop", reason="intentional pop", id="pop-10")
    r = run(frames, intended=[ev])
    assert len(r["intended_events"]) == 1
    assert r["intended_events"][0]["frames"] == [10, 10]
    assert r["defect_count"] == 1


def test_declared_source_cut_moves_event_to_source_cut_events():
    from render_qa.intended import parse_cut_frames

    frames = flash(base_frames(30), at=12, rect=(40, 20, 60, 40), delta=60)
    r = run(frames, source_cuts=parse_cut_frames("12"))
    assert r["defect_count"] == 0
    assert r["intended_events"] == []
    assert len(r["source_cut_events"]) == 1
    assert r["source_cut_events"][0] == {
        "source": "spike",
        "frames": [12, 12],
        "kind": "cut",
        "reason": "declared source cut",
        "id": None,
    }


@needs_ffmpeg
def test_cli_intended_json_passes_for_declared_flash_and_fails_for_undeclared(tmp_path):
    frames = flash(base_frames(30), at=10, rect=(40, 20, 120, 80), delta=70, length=2)
    d = _cli_dir(tmp_path, frames, "flash_seq")

    rc_fail, data_fail = _cli(d, tmp_path)
    assert rc_fail == 1
    assert data_fail["defect_count"] == 1

    intended_file = _write_intended(
        tmp_path,
        [{"frame_range": [10, 11], "kind": "flash", "reason": "lightning transition", "id": "fx-1"}],
    )
    out = tmp_path / "pass.json"
    rc_pass = flicker_scan.main([
        str(d), "--fps", "30", "--width", str(W), "--height", str(H), "--tile", str(TS),
        "--intended", str(intended_file), "--no-machine", "-o", str(out),
    ])
    env = read_envelope(out)
    assert rc_pass == 0
    assert env["result"] == "PASS"
    assert env["data"]["defect_count"] == 0
    assert len(env["data"]["intended_events"]) == 1
    assert env["data"]["intended_events"][0]["id"] == "fx-1"
    assert "INFO" in env["summary"]


@needs_ffmpeg
def test_cli_cuts_and_kind_cut_pass_as_source_cuts(tmp_path):
    frames = flash(base_frames(30), at=12, rect=(40, 20, 60, 40), delta=60)
    d = _cli_dir(tmp_path, frames, "cut_seq")

    rc_cuts, data_cuts = _cli(d, tmp_path, "--cuts", "12")
    assert rc_cuts == 0
    assert data_cuts["defect_count"] == 0
    assert len(data_cuts["source_cut_events"]) == 1
    assert data_cuts["source_cut_events"][0]["kind"] == "cut"

    cut_file = _write_intended(
        tmp_path,
        [{"frame_range": [12, 12], "kind": "cut", "reason": "camera cut A->B", "id": "cut-1"}],
        name="cuts.json",
    )
    rc_json, data_json = _cli(d, tmp_path, "--intended", str(cut_file))
    assert rc_json == 0
    assert data_json["defect_count"] == 0
    assert len(data_json["source_cut_events"]) == 1
    assert data_json["source_cut_events"][0]["id"] == "cut-1"


@needs_ffmpeg
def test_cli_spilling_or_unmatched_defect_still_fails(tmp_path):
    frames = flash(base_frames(30), at=10, rect=(40, 20, 120, 80), delta=70, length=2)
    d = _cli_dir(tmp_path, frames, "spill_seq")
    intended_file = _write_intended(
        tmp_path,
        [{"frame_range": [10, 10], "kind": "flash", "reason": "too narrow range"}],
    )
    rc, data = _cli(d, tmp_path, "--intended", str(intended_file))
    assert rc == 1
    assert data["defect_count"] >= 1


@needs_ffmpeg
def test_cli_intended_abuse_and_errors_exit_2(tmp_path, capsys):
    d = _cli_dir(tmp_path, base_frames(30), "abuse_seq")
    base_args = [str(d), "--fps", "30", "--width", str(W), "--height", str(H), "--tile", str(TS), "--no-machine"]

    # Empty reason
    bad_reason = _write_intended(
        tmp_path,
        [{"frame_range": [5, 5], "kind": "flash", "reason": "   "}],
        name="bad_reason.json",
    )
    assert flicker_scan.main([*base_args, "--intended", str(bad_reason)]) == 2
    assert "reason" in capsys.readouterr().err.lower()

    # Over-long range (> max_frames=15 for flash)
    too_long = _write_intended(
        tmp_path,
        [{"frame_range": [0, 20], "kind": "flash", "reason": "try to mask whole clip"}],
        name="too_long.json",
    )
    assert flicker_scan.main([*base_args, "--intended", str(too_long)]) == 2
    assert "max_frames" in capsys.readouterr().err

    # Excessive coverage (> 25% of 30 frames = 7.5 frames, using valid 5-frame chunks)
    too_much_cov = _write_intended(
        tmp_path,
        [
            {"frame_range": [0, 4], "kind": "flash", "reason": "chunk 1"},
            {"frame_range": [10, 14], "kind": "flash", "reason": "chunk 2"},
        ],
        name="too_much_cov.json",
    )
    assert flicker_scan.main([*base_args, "--intended", str(too_much_cov)]) == 2
    assert "coverage" in capsys.readouterr().err.lower()

    # Missing file
    assert flicker_scan.main([*base_args, "--intended", str(tmp_path / "does_not_exist.json")]) == 2
    assert capsys.readouterr().err.strip() != ""

    # Malformed --cuts
    assert flicker_scan.main([*base_args, "--cuts", "10,abc"]) == 2
    assert capsys.readouterr().err.strip() != ""

    # Empty --intended path must not be silently ignored
    assert flicker_scan.main([*base_args, "--intended", ""]) == 2
    assert capsys.readouterr().err.strip() != ""


def test_coverage_validation_respects_nonzero_frame_offset():
    from render_qa.intended import IntendedError, IntendedEvent

    events = [
        IntendedEvent(frame_range=(105, 109), kind="flash", reason="offset chunk 1"),
        IntendedEvent(frame_range=(115, 119), kind="flash", reason="offset chunk 2"),
    ]
    with pytest.raises(IntendedError, match="coverage"):
        run(base_frames(30), frame_offset=100, intended=events)


def _grid_576_small_pop_frames(n=20):
    """576-tile (480x270, tile=15 -> 32x18) clip with a 4-tile high-MAD single-frame pop."""
    w, h = 480, 270
    frames = [scene(w, h, seed=2).mean(axis=2).astype(np.uint8) for _ in range(n)]
    return flash(frames, at=9, rect=(30, 15, 60, 45), delta=-40)


def test_small_area_high_mad_single_frame_pop_is_listed_but_excluded_by_default_area_floor():
    frames = _grid_576_small_pop_frames()
    r = flicker_scan.scan(frames, tile=15)
    assert r["analysis"]["tiles"] == 576
    assert r["thresholds"]["verdict_min_spike_area"] == pytest.approx(flicker_scan.STRONG_SPIKE_MIN_AREA)
    assert r["spike_count"] == 1
    assert len(r["spikes_top"]) == 1
    s = r["spikes_top"][0]
    assert s["frame"] == 9
    assert s["tiles"] == 4
    assert s["area_fraction"] < flicker_scan.STRONG_SPIKE_MIN_AREA
    assert s["max_mad"] > flicker_scan.STRONG_SPIKE_MAD
    assert r["gspike_frames"] == [] and r["flash_count"] == 0
    assert r["spike_counted"] == 0
    assert r["defect_count"] == 0

    r_zero = flicker_scan.scan(frames, tile=15, verdict_min_area=0.0)
    assert r_zero["thresholds"]["verdict_min_spike_area"] == 0.0
    assert r_zero["spike_counted"] >= 1
    assert r_zero["defect_count"] >= 1


@needs_ffmpeg
def test_cli_verdict_min_area_default_passes_and_zero_fails_on_small_area_pop(tmp_path):
    d = _cli_dir(tmp_path, _grid_576_small_pop_frames(), "small_pop_seq")
    out = tmp_path / "o.json"
    base_args = [
        str(d), "--fps", "30", "--width", "480", "--height", "270", "--tile", "15",
        "--no-machine", "-o", str(out),
    ]

    rc_default = flicker_scan.main(base_args)
    env_default = read_envelope(out)
    data_default = env_default["data"]
    assert rc_default == 0 and env_default["result"] == "PASS"
    assert data_default["thresholds"]["verdict_min_spike_area"] == pytest.approx(flicker_scan.STRONG_SPIKE_MIN_AREA)
    assert len(data_default["spikes_top"]) == 1
    assert data_default["spikes_top"][0]["area_fraction"] < flicker_scan.STRONG_SPIKE_MIN_AREA
    assert data_default["spike_counted"] == 0
    assert data_default["defect_count"] == 0

    rc_zero = flicker_scan.main([*base_args, "--verdict-min-area", "0.0"])
    env_zero = read_envelope(out)
    data_zero = env_zero["data"]
    assert rc_zero == 1 and env_zero["result"] == "FAIL"
    assert data_zero["thresholds"]["verdict_min_spike_area"] == 0.0
    assert data_zero["spike_counted"] >= 1
    assert data_zero["defect_count"] >= 1


@pytest.mark.parametrize("bad_value", ["-0.1", "1.5"])
def test_cli_verdict_min_area_out_of_range_exits_2(tmp_path, capsys, bad_value):
    argv = [str(tmp_path), "--verdict-min-area", bad_value, "--no-machine"]
    try:
        code = flicker_scan.main(argv)
    except SystemExit as exc:
        code = exc.code
    assert code == 2
    assert capsys.readouterr().err.strip() != ""



GW, GH, GTS = 480, 270, 15       # 32 x 18 = 576 tiles; 7 tiles = 1.215% of the frame, 6 tiles = 1.042%
SEVEN_TILES = 7 / 576


def _row_pop_frames(tiles, n=20):
    """Clip with a one-frame, strong single-frame pop that covers exactly `tiles` tiles in one row."""
    frames = [scene(GW, GH, seed=2).mean(axis=2).astype(np.uint8) for _ in range(n)]
    return flash(frames, at=9, rect=(30, 15, 30 + GTS * tiles, 30), delta=-40)


def _verdict_via_scan_and_cli(tmp_path, frames, **scan_kw):
    """Run the same clip through scan() and through the CLI; return (scan result, CLI envelope)."""
    r = flicker_scan.scan(frames, tile=GTS, **scan_kw)
    extra = [] if "verdict_min_area" not in scan_kw else ["--verdict-min-area", repr(scan_kw["verdict_min_area"])]
    d = _cli_dir(tmp_path, frames, "pop_seq")
    out = tmp_path / "o.json"
    rc = flicker_scan.main([str(d), "--fps", "30", "--width", str(GW), "--height", str(GH), "--tile", str(GTS),
                            "--no-machine", "-o", str(out), *extra])
    env = read_envelope(out)
    assert (rc == 0) == (env["result"] == "PASS")
    return r, env


@needs_ffmpeg
def test_six_tile_pop_passes_and_seven_tile_pop_fails_at_the_default_floor(tmp_path):
    six, env6 = _verdict_via_scan_and_cli(tmp_path, _row_pop_frames(6))
    assert six["spikes_top"][0]["tiles"] == 6 and six["spikes_top"][0]["area_fraction"] == pytest.approx(6 / 576, abs=1e-5)
    assert six["spike_counted"] == 0 and six["defect_count"] == 0 and six["spikes_top"][0]["counted"] is False
    assert env6["result"] == "PASS" and env6["data"]["spike_counted"] == 0
    assert "(not counted)" in env6["summary"]

    d = tmp_path / "seven"
    d.mkdir()
    seven, env7 = _verdict_via_scan_and_cli(d, _row_pop_frames(7))
    assert seven["spikes_top"][0]["tiles"] == 7 and seven["spikes_top"][0]["area_fraction"] == pytest.approx(SEVEN_TILES, abs=1e-5)
    assert seven["spike_counted"] == 1 and seven["defect_count"] == 1 and seven["spikes_top"][0]["counted"] is True
    assert env7["result"] == "FAIL" and env7["data"]["spike_counted"] == 1
    assert "(not counted)" not in env7["summary"] and "at least 1.2% of the frame" in env7["summary"]
    assert "at least 1.2% of the frame" in env7["criterion"]


def test_area_floor_comparison_is_inclusive_and_exact():
    frames = _row_pop_frames(7)
    exact = flicker_scan.scan(frames, tile=GTS, verdict_min_area=SEVEN_TILES)      # tile share equals the floor
    assert exact["spike_counted"] == 1 and exact["defect_count"] == 1
    just_above = flicker_scan.scan(frames, tile=GTS, verdict_min_area=float(np.nextafter(SEVEN_TILES, 1.0)))
    assert just_above["spike_counted"] == 0 and just_above["defect_count"] == 0
    six = flicker_scan.scan(_row_pop_frames(6), tile=GTS, verdict_min_area=6 / 576)
    assert six["spike_counted"] == 1                                              # 6 tiles count once the floor is 6 tiles


def test_counted_pops_are_listed_before_uncounted_ones_with_higher_mad():
    frames = _row_pop_frames(7)
    frames = flash(frames, at=14, rect=(30, 150, 45, 165), delta=-100)             # 1 tile, stronger but below the floor
    r = flicker_scan.scan(frames, tile=GTS)
    assert r["spike_count"] == 2 and r["spike_counted"] == 1
    assert [s["frame"] for s in r["spikes_top"]] == [9, 14]
    assert r["spikes_top"][0]["counted"] and not r["spikes_top"][1]["counted"]
    assert r["spikes_top"][1]["max_mad"] > r["spikes_top"][0]["max_mad"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 1.5])
def test_scan_rejects_an_invalid_verdict_min_area(bad):
    with pytest.raises(ValueError, match="verdict_min_area"):
        flicker_scan.scan(base_frames(), tile=TS, verdict_min_area=bad)


def test_area_floor_is_a_share_of_the_frame_so_the_tile_count_follows_the_tile_size():
    """The floor is 1.2% of the frame, not a tile count: the same physical pop counts on a coarse and on a fine grid,
    and a pop smaller than the floor does not count on a fine grid (here 10 x 10 px = 0.35% of 240 x 120)."""
    big = flash(base_frames(), at=9, rect=(40, 20, 60, 40), delta=60)              # 20 x 20 px = 1.39%
    coarse = flicker_scan.scan(big, tile=20)                                        # 1 of 72 tiles
    fine = flicker_scan.scan(big, tile=10)                                          # 4 of 288 tiles
    assert coarse["spikes_top"][0]["tiles"] == 1 and fine["spikes_top"][0]["tiles"] == 4
    assert coarse["spike_counted"] == 1 and fine["spike_counted"] == 1

    small = flash(base_frames(), at=9, rect=(40, 20, 50, 30), delta=60)            # 10 x 10 px = 0.35%
    fine_small = flicker_scan.scan(small, tile=10)
    assert fine_small["spike_count"] == 1 and fine_small["spikes_top"][0]["tiles"] == 1
    assert fine_small["spike_counted"] == 0 and fine_small["defect_count"] == 0
