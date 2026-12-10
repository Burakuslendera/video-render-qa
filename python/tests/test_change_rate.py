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


# --- scenario matrix (fast subset), ground truth by construction, in memory at 320 x 180 and 30 fps ---------------

def g2(x, n=1):
    return [np.full((H, W), int(round(x)), np.uint8) for _ in range(n)]


def ramp(a, b, n, shape="linear"):
    t = np.linspace(0, 1, n)
    w = t if shape == "linear" else 3 * t ** 2 - 2 * t ** 3
    return [np.full((H, W), a + (b - a) * x).astype(np.uint8) for x in w]


def grain(frames, amp=3):
    return [np.clip(f.astype(int) + np.random.default_rng(i).integers(-amp, amp + 1, f.shape), 0, 255).astype(np.uint8)
            for i, f in enumerate(frames)]


def smooth_texture(width, seed=7):
    x = np.random.default_rng(seed).integers(0, 256, (H, width)).astype(float)
    k = np.ones(15) / 15
    x = np.apply_along_axis(lambda m: np.convolve(m, k, "same"), 1, x)
    x = np.apply_along_axis(lambda m: np.convolve(m, k, "same"), 0, x)
    return np.clip((x - x.mean()) * 4 + 128, 0, 255).astype(np.uint8)


def events_of(frames, fps=30):
    from render_qa import change_rate as cr
    merge, slow = max(1, round(0.2 * fps)), max(2, round(0.5 * fps))
    st = cr.scan(enumerate(frames), tile=20, level=8.0, area=0.25, slow=slow)
    ev, _ = cr.build_events(st["step"], st["residual"], st["window"], level=8.0, merge=merge, slow=slow, area=0.25,
                            means=st["means"])
    return [(e["frame"], e["kind"], e["duration_frames"]) for e in ev]


def test_eased_fades_of_any_length_are_one_gradual_event_without_duplicates():
    # review r3 finding 1: 10/8/6-frame smoothstep fades gave 4 overlapping events each, 4 frames gave 1 sustained
    for n in (10, 8, 6, 4):
        assert events_of(g2(30, 20) + ramp(30, 230, n, "smooth") + g2(230, 30)) == [(21, "gradual", n - 1)], n


def test_single_steps_are_cuts_whatever_their_size_and_flashes_are_one_cut():
    assert events_of(g2(100, 20) + g2(120, 30)) == [(20, "cut", 1)]                 # r3 finding 4: similar greys
    assert events_of(g2(30, 20) + g2(230, 30)) == [(20, "cut", 1)]
    assert events_of(g2(60, 20) + g2(85) + g2(60, 30)) == [(20, "cut", 2)]          # r3 finding 2: dim flash, once
    assert events_of(g2(60, 20) + g2(255) + g2(60, 30)) == [(20, "cut", 2)]
    assert events_of(g2(60, 20) + g2(255, 2) + g2(60, 30)) == [(20, "cut", 3)]
    shades = [40, 200, 90, 160, 60, 220]
    ev = events_of([g2(shades[(i // 7) % 6])[0] for i in range(140)])
    assert ev == [(7 * k, "cut", 1) for k in range(1, 20)]


def test_a_cut_right_next_to_a_fade_stays_its_own_event():
    assert events_of(g2(30, 20) + ramp(30, 230, 30) + g2(120, 40)) == [(21, "gradual", 29), (50, "cut", 1)]
    assert events_of(g2(30, 20) + ramp(120, 230, 30) + g2(230, 30)) == [(20, "cut", 1), (21, "gradual", 29)]


def test_grain_is_no_change_and_does_not_move_the_start_of_a_fade():
    assert events_of(grain(g2(128, 90))) == []
    # r3 finding 3: the old fixed activity level put this fade at (7, 56); the level now follows the noise floor
    (f, kind, dur), = events_of(grain(g2(30, 20) + ramp(30, 230, 30) + g2(230, 30)))
    assert kind == "gradual" and abs(f - 21) <= 1 and abs(dur - 29) <= 2
    tex1 = np.random.default_rng(0).integers(60, 200, (H, W)).astype(np.uint8)
    tex2 = np.random.default_rng(1).integers(60, 200, (H, W)).astype(np.uint8)
    dis = [tex1] * 20 + [((1 - x) * tex1 + x * tex2).astype(np.uint8) for x in np.linspace(0, 1, 30)] + [tex2] * 30
    assert events_of(dis) == [(21, "gradual", 29)]


def test_a_slow_pan_is_one_sustained_event_and_a_static_texture_is_none():
    tex = smooth_texture(W + 300)
    frames = [tex[:, 2 * max(0, min(i - 20, 140)):][:, :W].copy() for i in range(180)]
    assert events_of(frames) == [(21, "sustained", 140)]
    assert events_of([tex[:, :W].copy()] * 60) == []


def test_matrix_subset_through_a_crf_28_encode(tmp_path):
    rgb = lambda fr: [np.repeat(f[:, :, None], 3, axis=2) for f in fr]          # noqa: E731
    frames = (g2(30, 30) + ramp(30, 130, 8, "smooth") + g2(130, 30) + g2(155) + g2(130, 31) + g2(150, 30))
    v = write_video(tmp_path / "m28.mp4", rgb(frames), fps=30, crf=28)
    d = cli(tmp_path, v)["data"]
    assert [(e["frame"], e["kind"]) for e in d["events"]] == [(31, "gradual"), (68, "cut"), (100, "cut")], d["events"]
    assert d["events"][0]["duration_frames"] in (6, 7, 8)
    d = cli(tmp_path, write_video(tmp_path / "g28.mp4", rgb(grain(g2(128, 60))), fps=30, crf=28))["data"]
    assert d["changes"] == 0
    # the crf-28 slow pan bounds MOTION_RATIO: its residual is 0.53 to 0.75 of the step, a fade's at least 0.98
    tex = smooth_texture(W + 300)
    pan = [tex[:, 2 * max(0, min(i - 20, 140)):][:, :W].copy() for i in range(180)]
    d = cli(tmp_path, write_video(tmp_path / "p28.mp4", rgb(pan), fps=30, crf=28))["data"]
    assert d["changes"] == 1 and d["by_kind"]["sustained"] == 1, d["events"]
    assert abs(d["events"][0]["frame"] - 21) <= 2 and abs(d["events"][0]["duration_frames"] - 140) <= 14


def test_a_clip_that_pans_all_the_time_has_no_measured_noise_floor(tmp_path):
    base = np.tile(np.repeat(np.array([[40, 220]] * 2, np.uint8).reshape(1, 4), 10, axis=1), (H, 20))[:, :W * 2]
    frames = [np.stack([np.roll(base, 5 * i, axis=1)[:, :W]] * 3, axis=2) for i in range(60)]
    d = cli(tmp_path, write_video(tmp_path / "allpan.mp4", frames, fps=30))["data"]
    assert d["noise_floor"] is None
    assert [n["reason"] for n in d["notes"] if n["note"] == "noise_floor_unmeasured"] == ["few_quiet_frames"]
    assert d["by_kind"]["sustained"] == 1
    d = cli(tmp_path, write_video(tmp_path / "still.mp4", [shot(0)] * 60, fps=30))["data"]
    assert d["noise_floor"] == 0 and not any(n["note"] == "noise_floor_unmeasured" for n in d["notes"])


def test_noise_floor_is_reported_and_heavy_noise_is_noted(tmp_path):
    rgb = lambda fr: [np.repeat(f[:, :, None], 3, axis=2) for f in fr]          # noqa: E731
    d = cli(tmp_path, write_video(tmp_path / "clean.mp4", rgb(g2(128, 30)), fps=30))["data"]
    assert d["noise_floor"] == 0 and d["activity_level"] > 0
    assert not any(n["note"] == "noise_above_tile_level" for n in d["notes"])
    d = cli(tmp_path, write_video(tmp_path / "noisy.mp4", rgb(grain(g2(128, 30), amp=30)), fps=30))["data"]
    assert d["activity_level"] >= 8.0 and any(n["note"] == "noise_above_tile_level" for n in d["notes"])


def blocks(seed):
    return np.kron(np.random.default_rng(seed).uniform(40, 220, (19, 33)), np.ones((10, 10)))[:H, :W].astype(np.uint8)


def test_long_fades_between_short_holds_are_one_gradual_event():
    # review r4 finding 1: the fade's own steps were more than half of the noise sample and raised the floor
    # above them (2 s fade to black between 20-frame holds -> 0 events); a 2 s dim fade (0.5 level per frame) and a
    # 3 s dissolve vanished the same way
    assert events_of(g2(100, 20) + ramp(100, 0, 60) + g2(0, 20)) == [(21, "gradual", 59)]
    (f, kind, dur), = events_of(g2(60, 20) + ramp(60, 30, 60) + g2(30, 20))
    assert kind == "gradual" and abs(f - 21) <= 3 and abs(dur - 59) <= 6
    a, b = blocks(11), blocks(12)
    dis = [a] * 20 + [((1 - x) * a + x * b).astype(np.uint8) for x in np.linspace(0, 1, 90)] + [b] * 20
    assert events_of(dis) == [(21, "gradual", 89)]
    up = ramp(0, 100, 30)
    ev = events_of((g2(100, 30) + ramp(100, 0, 30) + g2(0, 30) + up) * 2)      # half of the clip is fading
    assert ev == [(31, "gradual", 29), (91, "gradual", 29), (151, "gradual", 29), (211, "gradual", 29)]


def test_two_cuts_one_or_two_frames_apart_are_one_cut_not_sustained():
    # review r4 finding 2: these were (20, sustained, 2) and (20, sustained, 3)
    a, b, c = blocks(11), blocks(12), blocks(13)
    assert events_of([a] * 20 + [b] + [c] * 30) == [(20, "cut", 2)]
    assert events_of([a] * 20 + [b] * 2 + [c] * 30) == [(20, "cut", 3)]
    assert events_of([a] * 20 + [b] * 7 + [c] * 30) == [(20, "cut", 1), (27, "cut", 1)]


def test_a_dim_slow_fade_through_a_crf_28_encode_is_one_event(tmp_path):
    rgb = [np.repeat(f[:, :, None], 3, axis=2) for f in g2(60, 20) + ramp(60, 30, 60) + g2(30, 20)]
    d = cli(tmp_path, write_video(tmp_path / "dim28.mp4", rgb, fps=30, crf=28))["data"]
    assert d["changes"] == 1 and d["by_kind"]["gradual"] == 1, d["events"]


def test_a_clip_shorter_than_the_window_names_short_clip_as_the_reason(tmp_path):
    # review r4 finding 3
    d = cli(tmp_path, write_video(tmp_path / "tiny.mp4", [shot(0)] * 4 + [shot(1)] * 4, fps=30))["data"]
    assert d["noise_floor"] is None and d["change_frames"] == [4]
    assert [n["reason"] for n in d["notes"] if n["note"] == "noise_floor_unmeasured"] == ["short_clip"]
