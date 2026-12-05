import numpy as np
import pytest

import render_qa
from conftest import needs_ffmpeg, read_envelope
from render_qa import grid_shimmer
from synth_media import write_video


def stds(values_by_frame, shape=(3, 4)):
    """Tile standard deviations (frames, ty, tx) from one value per frame, same on every tile."""
    return np.array([np.full(shape, v, np.float32) for v in values_by_frame])


def test_static_ground_has_background_tiles_and_zero_rate():
    r = grid_shimmer.shimmer_rates(stds([4.0] * 10), (0.3, 0.6), bg_std=10)
    assert r["bg_tile_frames"] == 8 * 12
    z = r["by_z"]["0.3"]
    assert z["events"] == 0 and z["rate_per_1k_bg_tile_frames"] == 0.0


def test_alternating_spread_is_counted_exactly():
    # 10 frames, std alternates 4 / 5: every interior frame is a zigzag on all 12 tiles
    r = grid_shimmer.shimmer_rates(stds([4, 5] * 5), (0.3, 1.5), bg_std=10)
    z = r["by_z"]["0.3"]
    assert z["events"] == 8 * 12
    assert z["frames_with_events"] == 8
    assert z["rate_per_1k_bg_tile_frames"] == 1000.0
    assert r["by_z"]["1.5"]["events"] == 0          # amplitude 1 stays below Z=1.5


def test_content_tiles_are_not_background():
    # std far above the background limit everywhere: nothing measured, rate is null (not 0)
    r = grid_shimmer.shimmer_rates(stds([40, 50] * 5), (0.3,), bg_std=10)
    assert r["bg_tile_frames"] == 0
    z = r["by_z"]["0.3"]
    assert z["events"] == 0 and z["rate_per_1k_bg_tile_frames"] is None


def test_mixed_tiles_only_background_ones_count():
    a = stds([4, 5] * 5)
    a[:, 0, :] = np.array([40, 50] * 5, np.float32)[:, None]    # one row is content
    r = grid_shimmer.shimmer_rates(a, (0.3,), bg_std=10)
    assert r["by_z"]["0.3"]["events"] == 8 * 8
    assert r["bg_tile_frames"] == 8 * 8


def test_too_few_frames_is_an_error():
    with pytest.raises(ValueError, match="at least 3"):
        grid_shimmer.shimmer_rates(stds([4, 5]), (0.3,), bg_std=10)


def ground(n, alternate):
    """Paper ground with thin vertical grid lines (a small source; the tool scales it to each viewing size);
    the line contrast alternates when asked."""
    frames = []
    for i in range(n):
        f = np.full((270, 480, 3), 230, np.uint8)
        amp = (20, 32)[i % 2] if alternate else 20
        f[:, ::10] -= amp
        frames.append(f)
    return frames


@needs_ffmpeg
def test_cli_steady_ground_reports_zero_and_alternating_ground_shimmers(tmp_path):
    out = tmp_path / "o.json"
    steady = write_video(tmp_path / "steady.mp4", ground(10, False))
    assert grid_shimmer.main([str(steady), "--no-machine", "-o", str(out)]) == 0
    z = read_envelope(out)
    assert z["version"] == render_qa.__version__ and z["tool"] == "grid-shimmer" and z["result"] == "INFO"
    assert all(v == 0.0 for v in z["data"]["headline_rate_per_1k"].values())
    assert set(z["data"]["headline_rate_per_1k"]) == {"540p", "720p", "1080p"}

    shim = write_video(tmp_path / "shim.mp4", ground(10, True))
    rc = grid_shimmer.main([str(shim), "--no-machine", "-o", str(out), "--max-rate", "5"])
    z = read_envelope(out)
    rates = z["data"]["headline_rate_per_1k"]
    assert rc == 1 and z["result"] == "FAIL"
    assert all(v > 100 for v in rates.values())
    assert z["data"]["ffmpeg"].lower().startswith("ffmpeg")


@needs_ffmpeg
def test_cli_without_background_is_not_measured(tmp_path):
    rng = np.random.default_rng(3)
    noisy = [rng.integers(0, 256, (270, 480, 3), dtype=np.uint8) for _ in range(4)]
    v = write_video(tmp_path / "noise.mp4", noisy)
    out = tmp_path / "o.json"
    rc = grid_shimmer.main([str(v), "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    assert rc == 1 and z["result"] == "NOTM"
    assert z["data"]["headline_rate_per_1k"]["540p"] is None
