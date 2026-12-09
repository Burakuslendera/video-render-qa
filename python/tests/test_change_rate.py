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


def test_a_crossfade_is_one_event(tmp_path):
    a, b = shot(0).astype(float), shot(1).astype(float)
    frames = [shot(0)] * 20 + [((1 - t) * a + t * b).astype(np.uint8) for t in np.linspace(0, 1, 6)[1:-1]] \
        + [shot(1)] * 20
    d = cli(tmp_path, write_video(tmp_path / "fade.mp4", frames, fps=FPS))["data"]
    assert d["changes"] == 1 and d["change_frames_before_merge"] >= 1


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
