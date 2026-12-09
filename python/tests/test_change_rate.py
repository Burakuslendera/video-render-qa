"""change-rate: picture changes per minute on a rendered clip (an INFO indicator)."""
import json
import subprocess
import sys

import numpy as np
import pytest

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


def grey(x):
    return np.full((H, W, 3), x, np.uint8)


def fade_frames(shape, n_fade, hold=20, tail=30, cut_after=None):
    t = np.linspace(0, 1, n_fade)
    w = t if shape == "linear" else 3 * t ** 2 - 2 * t ** 3
    frames = [grey(30)] * hold + [grey(30 + 200 * x) for x in w] + [grey(230)] * tail
    if cut_after is not None:                       # a hard cut to another grey ``cut_after`` frames after the fade
        k = hold + n_fade + cut_after
        frames = frames[:k] + [grey(120)] * (len(frames) - k)
    return frames


def test_fades_are_one_gradual_event_with_the_right_span(tmp_path):
    for shape, n in (("linear", 30), ("smoothstep", 30), ("smoothstep", 20)):
        d = cli(tmp_path, write_video(tmp_path / "fade.mp4", fade_frames(shape, n), fps=30))["data"]
        assert d["changes"] == 1 and d["by_kind"]["gradual"] == 1, (shape, n, d["events"])
        e = d["events"][0]
        assert abs(e["frame"] - 21) <= 2 and abs(e["duration_frames"] - (n - 1)) <= 3, (shape, n, e)


def test_a_cut_after_a_fade_is_its_own_event(tmp_path):
    d = cli(tmp_path, write_video(tmp_path / "fc.mp4", fade_frames("linear", 30, cut_after=8), fps=30))["data"]
    assert d["by_kind"]["gradual"] == 1 and d["by_kind"]["cut"] == 1 and d["changes"] == 2
    d = cli(tmp_path, write_video(tmp_path / "fc2.mp4", fade_frames("smoothstep", 30, cut_after=8), fps=30))["data"]
    assert d["by_kind"]["gradual"] == 1 and d["by_kind"]["cut"] == 1 and d["changes"] == 2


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


def test_variable_frame_rate_clip_is_noted_and_measured_with_the_average_rate(tmp_path):
    from render_qa import change_rate as cr
    from render_qa.common import ffmpeg_path
    src = write_video(tmp_path / "cfr.mp4", [shot(0)] * 30 + [shot(1)] * 30, fps=30)
    vfr = tmp_path / "vfr.mp4"
    # frames 0-29 at 30 fps, frames 30-59 at 5 fps: variable frame rate
    subprocess.run([ffmpeg_path(), "-v", "error", "-y", "-i", str(src), "-vf",
                    "setpts='if(lt(N,30),N/30,1+(N-30)/5)/TB'", "-fps_mode", "vfr", "-c:v", "libx264",
                    str(vfr)], check=True)
    note = cr.probe_rates(vfr)
    if note is None:
        pytest.skip("this ffmpeg build wrote a constant-rate container for the variable-timestamp clip")
    assert note["note"] == "variable_frame_rate"
    d = cli(tmp_path, vfr)["data"]
    assert any(n["note"] == "variable_frame_rate" for n in d["notes"]) and abs(d["fps"] - note["avg_fps"]) < 1e-6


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
