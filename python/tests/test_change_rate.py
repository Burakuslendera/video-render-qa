"""change-rate: picture changes per minute on a rendered clip (an INFO indicator)."""
import json
import subprocess
import sys

import numpy as np

from conftest import needs_ffmpeg
from synth_media import H, W, moving_frames, write_video

pytestmark = needs_ffmpeg

FPS = 10
PALETTE = [(20, 30, 60), (230, 220, 190), (200, 40, 40), (40, 160, 70), (240, 240, 250), (30, 30, 30)]


def shot(k):
    f = np.full((H, W, 3), PALETTE[k % len(PALETTE)], np.uint8)
    f[40:140, 60:260] = PALETTE[(k + 3) % len(PALETTE)]
    return f


def cli(tmp_path, video, *args):
    out = tmp_path / "res" / "cr.json"
    p = subprocess.run([sys.executable, "-m", "render_qa.change_rate", str(video), "--no-machine", "-o", str(out),
                        *args], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(out.read_text(encoding="utf-8"))


def test_cuts_every_three_seconds(tmp_path):
    frames = [shot(i // 30) for i in range(300)]          # 30 s at 10 fps, a new shot every 3 s
    v = write_video(tmp_path / "cuts.mp4", frames, fps=FPS)
    z = cli(tmp_path, v)
    d = z["data"]
    assert z["result"] == "INFO" and d["changes"] == 9 and d["changes_per_minute"] == 18.0
    assert d["change_frames"] == [30 * k for k in range(1, 10)]
    assert d["interval_s"]["median"] == 3.0 and d["interval_s"]["p10"] == 3.0 and d["input"] == "cuts.mp4"


def test_one_second_crossfade_at_30_fps_is_one_gradual_event(tmp_path):
    a, b = np.full((H, W, 3), 30.0), np.full((H, W, 3), 230.0)
    frames = [a.astype(np.uint8)] * 40 + [((1 - t) * a + t * b).astype(np.uint8) for t in np.linspace(0, 1, 30)]         + [b.astype(np.uint8)] * 40
    d = cli(tmp_path, write_video(tmp_path / "fade.mp4", frames, fps=30))["data"]
    assert d["changes"] == 1 and d["by_kind"]["gradual"] == 1 and d["events"][0]["duration_frames"] >= 25


def test_cuts_every_seven_frames_are_not_chained_into_one(tmp_path):
    frames = [shot(i // 7) for i in range(140)]
    d = cli(tmp_path, write_video(tmp_path / "montage.mp4", frames, fps=30))["data"]
    assert d["changes"] >= 15


def test_long_pan_is_one_sustained_event_with_its_duration(tmp_path):
    base = np.tile(np.repeat(np.array([[40, 220]] * 2, np.uint8).reshape(1, 4), 10, axis=1), (H, 20))[:, :W * 2]
    frames = []
    for i in range(120):
        g = np.roll(base, 5 * i, axis=1)[:, :W]
        frames.append(np.stack([g, g, g], axis=2))
    d = cli(tmp_path, write_video(tmp_path / "pan.mp4", frames, fps=30))["data"]
    assert d["changes"] == 1 and d["by_kind"]["sustained"] == 1 and d["events"][0]["duration_frames"] > 60


def test_zero_or_negative_size_exits_2_without_hanging(tmp_path):
    v = write_video(tmp_path / "v.mp4", moving_frames(6), fps=FPS)
    for args in (["--width", "0"], ["--height", "0"], ["--width", "-20"], ["--width", "10"]):
        p = subprocess.run([sys.executable, "-m", "render_qa.change_rate", str(v), "--no-machine", *args],
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 2, args


def test_variable_frame_rate_note_and_short_clip_note():
    from render_qa import change_rate as cr
    assert cr.rate_note("30/1", "30/1") is None
    n = cr.rate_note("30/1", "12/1")
    assert n["note"] == "variable_frame_rate" and n["used"] == "avg_frame_rate"
    assert cr.rate_note("0/0", "30/1") is None


def test_short_clip_is_noted(tmp_path):
    d = cli(tmp_path, write_video(tmp_path / "still.mp4", [shot(0)] * 20, fps=FPS))["data"]
    assert any(n["note"] == "short_clip" for n in d["notes"])


def test_static_clip_has_no_change(tmp_path):
    d = cli(tmp_path, write_video(tmp_path / "still.mp4", [shot(0)] * 60, fps=FPS))["data"]
    assert d["changes"] == 0 and d["changes_per_minute"] == 0 and d["interval_s"]["median"] is None
    assert d["change_frames"] == []


def test_small_moving_object_is_not_a_picture_change(tmp_path):
    d = cli(tmp_path, write_video(tmp_path / "move.mp4", moving_frames(90), fps=FPS))["data"]
    assert d["changes"] == 0 and 0 < d["max_area_share"] < 0.25


def test_unreadable_source_exits_2(tmp_path):
    p = subprocess.run([sys.executable, "-m", "render_qa.change_rate", str(tmp_path / "nope.mp4"), "--no-machine"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and str(tmp_path) not in p.stderr
