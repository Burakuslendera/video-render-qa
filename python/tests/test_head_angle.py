"""Synthetic crowd + ball trajectory (head_dump/1), including the event-list regression and the strict
trajectory-selection rules."""
import json

import numpy as np
import pytest

from conftest import read_envelope
from render_qa import head_angle

T = np.arange(-0.5, 2.5, 1 / 240)
P = np.stack([0.5 * T, np.maximum(0.05, 1.2 + 2.5 * T - 4.9 * T ** 2), 10.0 - 20.0 * T], 1)
FRAMES = ((120, 0.10), (210, 0.55), (300, 0.70), (420, 1.10), (540, 1.60))


def _ball(tt):
    return np.stack([np.interp(tt, T, P[:, i]) for i in range(3)], -1)


def _rotate(v, axis, deg):
    axis = axis / np.linalg.norm(axis)
    th = np.radians(deg)
    return v * np.cos(th) + np.cross(axis, v) * np.sin(th) + axis * np.dot(axis, v) * (1 - np.cos(th))


def _samples(t, p):
    return [{"t": round(float(a), 6), "position": [round(float(v), 6) for v in b]} for a, b in zip(t, p)]


def _trajectory_doc():
    samples = _samples(T, P)
    # event records come BEFORE the samples, as exporters often write them; each has t + position
    events = {"contact": {"t": 0.0, "position": P[120].tolist()},
              "extra_events": [{"t": 1.9, "position": [0.95, 0.05, -28.0], "kind": "marker"},
                                {"t": 2.3, "position": [1.15, 0.05, -36.0], "kind": "marker"}]}
    markers = [{"t": float(a), "position": [0.0, 1.0, 5.0 + a]} for a in np.arange(-0.6, 0.4, 0.05)]
    return {"schema": "trajectory/1",
            "shots": {"clip_a": {"events": {}, "samples": samples[:12]},
                      "clip_b": {"parameters": {"speed": 1.0}, "events": events, "samples": samples,
                                 "markers": markers}}}


@pytest.fixture
def crowd(tmp_path):
    rng = np.random.default_rng(42)
    seats = np.array([[side * (6.0 + 1.0 * row), 0.5 + 0.5 * row, -15.0 + 1.0 * j]
                      for side in (-1, 1) for row in range(4) for j in range(30)])
    head = seats + np.array([0, 0.75, 0])
    delay = rng.uniform(0.05, 0.20, len(head))
    broken = rng.choice(len(head), 6, replace=False)
    (tmp_path / "trajectory.json").write_text(json.dumps(_trajectory_doc()), encoding="utf-8")
    for name, with_errors in (("dump_good.json", False), ("dump_bad.json", True)):
        frames = []
        for frame, ts in FRAMES:
            target = _ball(ts - delay) - head
            direction = target / np.linalg.norm(target, axis=1, keepdims=True)
            direction = np.array([_rotate(v, rng.standard_normal(3), rng.normal(0, 0.3)) for v in direction])
            if with_errors:
                for i in broken:
                    direction[i] = _rotate(direction[i], np.array([0, 1.0, 0]), 8.0)
            frames.append({"frame": frame, "scene_time": ts, "ball": _ball(np.array([ts]))[0].round(5).tolist(),
                           "id": list(range(len(head))), "head": head.round(5).tolist(),
                           "dir": direction.round(6).tolist(), "delay_s": delay.round(5).tolist()})
        (tmp_path / name).write_text(json.dumps({"schema": "head_dump/1", "fps": 30,
                                                 "forward_axis_local": [0, 0, 1], "frames": frames}),
                                     encoding="utf-8")
    return tmp_path, sorted(broken.tolist()), delay


def test_event_samples_are_not_taken_as_the_trajectory():
    doc = _trajectory_doc()
    cands = head_angle.trajectory_candidates(doc["shots"]["clip_b"])
    # the first candidate in document order is the 2-sample event list (the old reader took it)
    assert cands[0][0] == ["events", "extra_events"] and len(cands[0][1]) == 2
    t, p, path, report = head_angle.choose_trajectory(doc, shot="clip_b")
    assert path == "shots/clip_b/samples"
    assert len(t) == len(T)
    ignored = {r["path"] for r in report["ignored"]}
    assert {"shots/clip_b/events/extra_events", "shots/clip_b/markers", "shots/clip_a/samples"} <= ignored


def test_several_shots_without_shot_is_an_error():
    with pytest.raises(SystemExit, match="several candidate sample lists"):
        head_angle.choose_trajectory(_trajectory_doc())


def test_missing_shot_is_an_error():
    with pytest.raises(SystemExit, match="not found"):
        head_angle.choose_trajectory(_trajectory_doc(), shot="clip_x")


def test_ambiguous_shot_is_an_error():
    doc = _trajectory_doc()
    doc["archive"] = {"clip_b": doc["shots"]["clip_b"]}
    with pytest.raises(SystemExit, match="ambiguous"):
        head_angle.choose_trajectory(doc, shot="clip_b")


def test_only_event_lists_is_an_error_not_a_guess():
    doc = {"clip": {"events": {"extra_events": [{"t": 1.9, "position": [0, 0, 0]},
                                                 {"t": 2.3, "position": [0, 0, 1]}]}}}
    with pytest.raises(SystemExit, match="no ball sample list"):
        head_angle.choose_trajectory(doc, shot="clip")


def test_unrecognized_dense_lists_are_an_error():
    dense = _samples(T[:40], P[:40])
    doc = {"clip": {"events": {"extra_events": dense[:2]}, "series_a": dense, "series_b": dense[:30]}}
    with pytest.raises(SystemExit, match="several candidate"):
        head_angle.choose_trajectory(doc, shot="clip")
    # naming one explicitly works
    assert head_angle.choose_trajectory(doc, path="clip/series_a")[2] == "clip/series_a"


def test_too_short_list_is_an_error():
    doc = {"clip": {"samples": _samples(T[:5], P[:5])}}
    with pytest.raises(SystemExit, match="only 5 samples"):
        head_angle.choose_trajectory(doc, shot="clip")


def test_ignored_keys_from_config(tmp_path):
    from render_qa import config
    (tmp_path / "render-qa.toml").write_text('[head_angle]\nignored_keys = ["guide"]\n', encoding="utf-8")
    config.load_file.cache_clear()
    doc = {"clip": {"guide": _samples(T[:20], P[:20]), "series": _samples(T, P)}}
    assert head_angle.choose_trajectory(doc, shot="clip")[2] == "clip/series"


def test_explicit_trajectory_path():
    doc = _trajectory_doc()
    t, _, path, _ = head_angle.choose_trajectory(doc, path="shots/clip_a/samples")
    assert path == "shots/clip_a/samples" and len(t) == 12
    with pytest.raises(SystemExit):
        head_angle.choose_trajectory(doc, path="shots/clip_b/nothing")


def test_flat_and_columnar_trajectory_forms():
    t = [float(i) for i in range(12)]
    columnar = {"t": t, "x": t, "y": [0.0] * 12, "z": [1.0] * 12}
    assert head_angle.choose_trajectory(columnar)[0].tolist() == t
    listed = [{"t": v, "pos": [v, 0, 0]} for v in reversed(t)]
    tt, pp, _, _ = head_angle.choose_trajectory(listed)
    assert tt.tolist() == t and pp[:, 0].tolist() == t  # sorted by time


def test_scene_time_fallbacks():
    assert head_angle._scene_time({"scene_time": 1.5}) == 1.5
    assert head_angle._scene_time({"sceneTime": 2.0}) == 2.0
    assert head_angle._scene_time({"t": 0.25}) == 0.25
    with pytest.raises(SystemExit, match="no scene_time"):
        head_angle._scene_time({"frame": 7})


def test_good_dump_passes(crowd):
    d, _, _ = crowd
    out = d / "good.json"
    rc = head_angle.main(["--dump", str(d / "dump_good.json"), "--trajectory", str(d / "trajectory.json"),
                          "--shot", "clip_b", "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    assert rc == 0, z["summary"]
    assert z["data"]["delayed"]["max"] < 2.0
    assert z["data"]["instant"]["max"] > 5.0  # ignoring the delay would fail: the delayed comparison matters
    assert z["data"]["trajectory_selection"]["chosen"] == "shots/clip_b/samples"
    assert z["data"]["dump_ball_vs_trajectory_m_max"] < 1e-3


def test_bad_dump_fails_and_names_every_broken_spectator(crowd):
    d, broken, _ = crowd
    out = d / "bad.json"
    rc = head_angle.main(["--dump", str(d / "dump_bad.json"), "--trajectory", str(d / "trajectory.json"),
                          "--shot", "clip_b", "--no-machine", "-o", str(out)])
    data = read_envelope(out)["data"]
    assert rc == 1
    assert data["spectator_ids_above_threshold"] == broken
    assert data["delayed"]["above_threshold_count"] == len(broken) * len(FRAMES)


def test_shot_typo_on_the_command_line_fails(crowd):
    d, _, _ = crowd
    with pytest.raises(SystemExit, match="not found"):
        head_angle.main(["--dump", str(d / "dump_good.json"), "--trajectory", str(d / "trajectory.json"),
                         "--shot", "clip_bb", "--no-machine", "-o", str(d / "x.json")])
    assert not (d / "x.json").exists()


def test_delay_fit_recovers_reported_delay(crowd):
    d, _, delay = crowd
    out = d / "fit.json"
    head_angle.main(["--dump", str(d / "dump_good.json"), "--trajectory", str(d / "trajectory.json"),
                     "--shot", "clip_b", "--fit-delay", "--no-machine", "-o", str(out)])
    fit = read_envelope(out)["data"]["delay_fit"]
    assert abs(fit["best_delay_mean_s"] - float(delay.mean())) < 0.01
    assert fit["mean_abs_diff_s"] < 0.01


def test_quaternion_forward_matches_direction():
    # 90 degrees about +Y turns local +Z into world +X
    q = [0.0, np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)]
    assert np.allclose(head_angle.quaternion_forward(q), [1, 0, 0], atol=1e-9)


def test_input_key_aliases_from_config(tmp_path):
    from render_qa import config
    (tmp_path / "render-qa.toml").write_text(
        '[input.key_aliases]\nloc = "position"\nhappenings = "events"\nmore_marks = "extra_events"\n'
        'dense = "samples"\n', encoding="utf-8")
    config.load_file.cache_clear()
    doc = {"shot": {"happenings": {"more_marks": [{"t": 2.0, "loc": [0, 0, 0]}, {"t": 2.1, "loc": [0, 0, 1]}]},
                    "dense": [{"t": float(i) / 10, "loc": [i, 0, 0]} for i in range(30)]}}
    (tmp_path / "traj.json").write_text(json.dumps(doc), encoding="utf-8")
    t, _, path, report = head_angle.read_trajectory(str(tmp_path / "traj.json"), "shot")
    assert path == "shot/samples" and len(t) == 30
    assert report["ignored"] == [{"path": "shot/events/extra_events", "samples": 2}]


def test_shot_and_trajectory_path_together_is_an_error():
    with pytest.raises(SystemExit, match="cannot be combined"):
        head_angle.choose_trajectory(_trajectory_doc(), shot="clip_a", path="shots/clip_b/samples")


def test_stored_result_has_no_absolute_path(crowd):
    from leakcheck import assert_no_leak
    d, _, _ = crowd
    out = d / "res" / "leak.json"
    out.parent.mkdir()
    head_angle.main(["--dump", str(d / "dump_good.json"), "--trajectory", str(d / "trajectory.json"),
                     "--shot", "clip_b", "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    assert z["data"]["dump"] == "dump_good.json" and z["data"]["trajectory"] == "trajectory.json"
    assert_no_leak(z, d)
