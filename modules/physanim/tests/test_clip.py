"""Clip format: pure NumPy, no MuJoCo needed."""
import json

import numpy as np
import pytest

from physanim.clip import (ClipError, arrays_of, check, continuous_quats, joint_keys, load_clip, make_clip,
                           quat_to_mat, root_local, save_clip, validate)


def simple(n=10, fps=30.0):
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    return make_clip(fps, np.zeros((n, 3)), quat, {"a": np.linspace(0, 1, n), "b": np.zeros(n)},
                     foot_contact_left=np.ones(n, bool), contact_frame=3, site_pos=[0.1, 0.2, 0.3])


def test_valid_clip_has_no_problems():
    assert validate(simple()) == []
    assert joint_keys(simple()) == ["a", "b"]


@pytest.mark.parametrize("mutate, needle", [
    (lambda c: c.pop("root_quat"), "missing array 'root_quat'"),
    (lambda c: c.__setitem__("root_quat", c["root_quat"] * 2), "unit quaternion"),
    (lambda c: c.__setitem__("t", c["t"] ** 1.1), "uniformly spaced"),
    (lambda c: c.__setitem__("contact_frame", np.int64(99)), "contact_frame"),
    (lambda c: c.__setitem__("site_pos", np.array([0.1, np.nan, 0.0])), "site_pos must be all finite"),
    (lambda c: c.__setitem__("site_pos", np.full(3, np.inf)), "site_pos must be all finite"),
    (lambda c: c.__setitem__("q_a", np.zeros(4)), "q_a has shape"),
    (lambda c: c.__setitem__("foot_contact_right", np.zeros(10)), "must be bool"),
    (lambda c: [c.pop(k) for k in ("q_a", "q_b")], "no q_<joint>"),
])
def test_problems_are_reported(mutate, needle):
    c = simple()
    mutate(c)
    problems = validate(c)
    assert any(needle in p for p in problems), problems
    with pytest.raises(ClipError):
        check(c)


def test_save_load_roundtrip(tmp_path):
    c = simple()
    npz, js = save_clip(tmp_path / "walk", c, {"site": "tip"})
    assert npz.name == "walk.npz" and js.name == "walk.json"
    back = load_clip(npz)
    for k, v in arrays_of(c).items():
        np.testing.assert_array_equal(back[k], v)
    meta = json.loads(js.read_text(encoding="utf-8"))
    assert meta["format"] == "physanim-clip" and meta["rev"] == 1
    assert meta["frames"] == 10 and meta["site"] == "tip" and meta["joints"] == ["a", "b"]
    assert back["_meta"]["contact_frame"] == 3


def test_save_refuses_invalid(tmp_path):
    c = simple()
    c.pop("t")
    with pytest.raises(ClipError):
        save_clip(tmp_path / "bad.npz", c)


def test_continuous_quats_and_root_local():
    q = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [-0.99, -0.1, 0, 0]], float)
    out = continuous_quats(q)
    assert (out[:, 0] > 0).all()
    yaw90 = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
    np.testing.assert_allclose(quat_to_mat(yaw90) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(root_local([1, 0, 0], yaw90, [1, 1, 0]), [1, 0, 0], atol=1e-12)
