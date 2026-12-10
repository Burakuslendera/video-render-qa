"""timeline-jitter: velocity sign flips on sampled tracks (an INFO indicator)."""
import json
import subprocess
import sys

import numpy as np
import pytest

from render_qa import timeline_jitter as tj

KW = dict(window=10, deadband=0.05, max_flips=2, min_velocity=None)


def smooth(n=61, rng_=100.0):
    t = np.arange(n) / (n - 1)
    return list(range(n)), list(rng_ * (3 * t ** 2 - 2 * t ** 3))


def track(frames, values, **extra):
    return {"element": "card", "property": "x", "frames": frames, "values": values, **extra}


def doc(*tracks):
    return {"schema": tj.SCHEMA, "fps": 30, "tracks": list(tracks)}


def cli(tmp_path, d, *args, ok=(0,)):
    src = tmp_path / "in" / "samples.json"
    src.parent.mkdir(exist_ok=True)
    src.write_text(d if isinstance(d, str) else json.dumps(d), encoding="utf-8")
    out = tmp_path / "res" / "tj.json"
    p = subprocess.run([sys.executable, "-m", "render_qa.timeline_jitter", str(src), "--no-machine", "-o", str(out),
                        *args], capture_output=True, text=True)
    assert p.returncode in ok, p.stderr
    return p, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_smooth_ease_has_no_span():
    f, v = smooth()
    out = tj.analyse(tj.validate(doc(track(f, v))), **KW)
    assert out["spans"] == [] and out["counts"]["spans"] == 0


def test_velocity_is_divided_by_the_frame_distance():
    assert tj.velocities([0, 1, 12], [0.0, 1.0, 12.0]) == [(1, 1.0), (12, 1.0)]


def test_injected_zigzag_gives_one_span_at_the_right_frames():
    f, v = smooth()
    for k in (31, 33, 35, 37):
        v[k] += 5.0
    out = tj.analyse(tj.validate(doc(track(f, v))), **KW)
    assert out["spans"] == [{"element": "card", "property": "x", "frame_start": 32, "frame_end": 38, "flips": 7}] \
        or len(out["spans"]) == 1
    assert out["spans"] == [{"element": "card", "property": "x", "frame_start": 31, "frame_end": 38, "flips": 8}]


def test_two_flips_are_not_enough():
    f = list(range(12))
    v = [0, 5, 10, 5, 10, 15, 20, 25, 30, 35, 40, 45]          # two sign flips only
    flips, _, _, _ = tj.flip_frames(f, [float(x) for x in v], 0.05, 0.01)
    assert len(flips) == 2
    assert tj.find_spans(flips, 10, 2) == []
    assert len(tj.find_spans(flips, 10, 1)) == 1


def test_flips_far_apart_are_not_a_span():
    assert tj.find_spans([10, 30, 50, 70], 10, 2) == []
    assert tj.find_spans([10, 12, 14, 30], 10, 2) == [(10, 14, 3)]


def test_deadband_ignores_subpixel_noise():
    _, e = smooth()
    v = [0.0] * 15 + e + [100.0] * 15                    # holds at both ends, where only noise moves
    f = list(range(len(v)))
    rng = np.random.default_rng(3)
    noisy = [x + float(rng.uniform(-0.2, 0.2)) for x in v]
    assert tj.analyse(tj.validate(doc(track(f, noisy))), **KW)["spans"] == []
    off = tj.analyse(tj.validate(doc(track(f, noisy))), window=10, deadband=0.0, max_flips=2, min_velocity=0.0)
    assert off["spans"], "without the dead-band the same noise is flagged"


def test_gaps_count_and_a_flip_across_a_gap_is_found():
    f = [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23, 24]
    clean = [0.0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23, 24]
    assert tj.analyse(tj.validate(doc(track(f, clean))), **KW)["spans"] == []
    f2 = list(range(12)) + [30, 31]
    v2 = [0.0, 10, 0, 10, 0, 10, 0, 10, 0, 10, 0, 10, 0, 10]
    out = tj.analyse(tj.validate(doc(track(f2, v2))), **KW)
    assert len(out["spans"]) == 1 and out["track_stats"][0]["gaps"] == 1


def test_reused_amplitude_note():
    f, v = smooth()
    t = tj.validate(doc(track(f, v, unit="px", amplitude=80, source_amplitude=40)))
    n = tj.analyse(t, **KW)["notes"]
    assert n == [{"element": "card", "property": "x", "note": "reused_at_other_amplitude", "amplitude": 80,
                  "source_amplitude": 40, "ratio": 2.0}]
    same = tj.validate(doc(track(f, v, unit="px", amplitude=40, source_amplitude=40.0)))
    assert tj.analyse(same, **KW)["notes"] == []


@pytest.mark.parametrize("bad", [
    [],
    {"schema": "other/1", "fps": 30, "tracks": []},
    {"schema": tj.SCHEMA, "fps": 0, "tracks": [{}]},
    {"schema": tj.SCHEMA, "fps": 30, "tracks": []},
    {"schema": tj.SCHEMA, "fps": 30, "tracks": [1], "extra": 1},
    doc(track([0, 1], [0.0])),                                   # lengths differ
    doc(track([0, 0, 1], [0.0, 1.0, 2.0])),                      # not increasing
    doc(track([2, 1], [0.0, 1.0])),
    doc(track([0, 1.5], [0.0, 1.0])),                            # frame not an int
    doc(track([0, 1], [0.0, float("nan")])),
    doc(track([0, 1], [0.0, "1"])),
    doc(track([0, 1], [0.0, True])),
    doc(track([0, 1], [0.0, 1.0], amplitude=3)),                 # only one amplitude
    doc(track([0, 1], [0.0, 1.0], amplitude=0, source_amplitude=1)),
    doc(track([0, 1], [0.0, 1.0], typo=1)),
    doc(track([0, 1], [0.0, 1.0]), track([0, 1], [0.0, 1.0])),   # duplicate element/property
    doc({"element": "", "property": "x", "frames": [0], "values": [0.0]}),
])
def test_validation_errors(bad):
    with pytest.raises(tj.InputError):
        tj.validate(bad)


def test_cli_validation_error_exits_2_without_a_path(tmp_path):
    p, z = cli(tmp_path, doc(track([0, 1], [0.0])), ok=(2,))
    assert p.returncode == 2 and "differ in length" in p.stderr and str(tmp_path) not in p.stderr
    p, _ = cli(tmp_path, "{not json", ok=(2,))
    assert "not valid JSON" in p.stderr and str(tmp_path) not in p.stderr


def test_cli_result_is_info_exit_0(tmp_path):
    f, v = smooth()
    for k in (31, 33, 35, 37):
        v[k] += 5.0
    p, z = cli(tmp_path, doc(track(f, v, amplitude=2, source_amplitude=1)))
    assert z["tool"] == "timeline-jitter" and z["result"] == "INFO" and z["data"]["counts"]["spans"] == 1
    assert z["data"]["counts"]["reused_at_other_amplitude"] == 1 and z["data"]["input"] == "samples.json"
    p, z = cli(tmp_path, doc(track(*smooth())))
    assert z["result"] == "INFO" and z["data"]["counts"]["spans"] == 0


def test_slide_then_shake_is_detected():
    v = [0.0] * 20 + [1920.0 * (3 * t ** 2 - 2 * t ** 3) for t in np.linspace(0, 1, 30)]
    v += [1920.0 + (8.0 if k % 2 else -8.0) for k in range(40)]
    out = tj.analyse(tj.validate(doc(track(list(range(len(v))), v))), **KW)
    assert out["spans"] and out["spans"][0]["frame_start"] >= 49


def test_outlier_does_not_hide_small_jitter():
    v = [100.0 + (3.0 if k % 2 else -3.0) for k in range(60)]
    v[30] = 1100.0
    out = tj.analyse(tj.validate(doc(track(list(range(60)), v))), **KW)
    assert out["spans"]


def test_rounding_noise_on_a_static_track_is_not_flagged():
    rng = np.random.default_rng(5)
    v = [50.0 + float(rng.uniform(-1e-13, 1e-13)) for _ in range(60)]
    assert tj.analyse(tj.validate(doc(track(list(range(60)), v))), **KW)["spans"] == []


def test_huge_integer_is_an_input_error_not_a_traceback(tmp_path):
    with pytest.raises(tj.InputError):
        tj.validate(doc(track([0, 1], [0.0, 10 ** 400])))
    p, _ = cli(tmp_path, '{"schema": "timeline-samples/1", "fps": 30, "tracks": [{"element": "a", "property": "x", '
               '"frames": [0, 1], "values": [0, ' + "1" + "0" * 400 + ']}]}', ok=(2,))
    assert "Traceback" not in p.stderr


def test_sparse_sampling_and_short_tracks_are_noted():
    sparse = track(list(range(0, 200, 10)), [float(k % 2) * 50 for k in range(20)])
    short = {"element": "b", "property": "y", "frames": [0, 1], "values": [0.0, 1.0]}
    out = tj.analyse(tj.validate(doc(sparse, short)), **KW)
    kinds = {(n["element"], n["note"]) for n in out["notes"]}
    assert ("card", "window_too_sparse") in kinds and ("b", "too_few_samples") in kinds
    assert out["counts"]["not_detectable"] == 2 and out["spans"] == []
    assert out["track_stats"][0]["median_spacing_frames"] in (1.0, 10.0)


def test_negative_amplitude_is_a_mirror_not_a_reuse():
    f, v = smooth()
    t = tj.validate(doc(track(f, v, unit="px", amplitude=-40, source_amplitude=40)))
    assert tj.analyse(t, **KW)["notes"] == []


def spans_of(v, **extra):
    return tj.analyse(tj.validate(doc(track(list(range(len(v))), v, **extra))), **KW)["counts"]["spans"]


def test_short_move_inside_a_long_hold_with_subpixel_noise_is_clean():
    t = np.arange(11) / 10
    v = [0.0] * 200 + list(100.0 * (3 * t ** 2 - 2 * t ** 3)) + [100.0] * 200
    rng = np.random.default_rng(1)
    assert spans_of([x + float(rng.uniform(-0.1, 0.1)) for x in v], unit="px") == 0


def test_jitter_throughout_is_found():
    assert spans_of([100.0 + (3.0 if k % 2 else -3.0) for k in range(60)], unit="px") == 1


def test_ratio_tracks_use_a_small_floor():
    flick = [k / 15 for k in range(16)] + [0.98 - (0.02 if k % 2 else 0.0) for k in range(30)]
    assert spans_of(flick, unit="ratio") >= 1
    wobble = [1.0 + (0.005 if k % 2 else -0.005) for k in range(40)]
    assert spans_of(wobble, unit="ratio") == 1
    assert spans_of(wobble, unit="px") == 0, "the same wobble is below the px floor"


def test_track_min_velocity_and_cli_override():
    wobble = [1.0 + (0.005 if k % 2 else -0.005) for k in range(40)]
    assert spans_of(wobble, min_velocity=0.002) == 1
    out = tj.analyse(tj.validate(doc(track(list(range(40)), wobble, min_velocity=0.002))), **{**KW, "min_velocity": 5.0})
    assert out["counts"]["spans"] == 0


def test_unit_not_declared_note_and_bad_unit():
    f, v = smooth()
    out = tj.analyse(tj.validate(doc(track(f, v))), **KW)
    assert out["counts"]["unit_not_declared"] == 1
    assert tj.analyse(tj.validate(doc(track(f, v, unit="px"))), **KW)["counts"]["unit_not_declared"] == 0
    with pytest.raises(tj.InputError):
        tj.validate(doc(track(f, v, unit="furlong")))
    with pytest.raises(tj.InputError):
        tj.validate(doc(track(f, v, min_velocity=-1)))


def test_subpixel_shimmer_under_the_px_floor_is_hidden_by_default_and_found_with_a_lower_track_floor():
    # documented limit (review r3 finding 5): +-0.2 px alternation is 0.4 px per frame, under the 0.5 px floor
    shimmer = [10.0 + (0.2 if k % 2 else -0.2) for k in range(60)]
    assert spans_of(shimmer, unit="px") == 0
    assert spans_of([10.0 + (0.3 if k % 2 else -0.3) for k in range(60)], unit="px") == 1
    assert spans_of(shimmer, unit="px", min_velocity=0.1) == 1
    assert spans_of(shimmer, unit="deg") == 0 and spans_of(shimmer, unit="deg", min_velocity=0.1) == 1
