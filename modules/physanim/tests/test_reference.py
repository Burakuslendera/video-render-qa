import copy

import numpy as np
import pytest

from physanim import reference as R


def _quat_track(n, rng):
    """Smooth unit quaternion track with w >= 0 at the start and no sign flips."""
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    ang = np.linspace(0.0, 5.0, n)            # passes through a rotation of pi where w changes sign
    q = np.column_stack([np.cos(ang / 2), np.sin(ang / 2)[:, None] * ax])
    return R.hemisphere_fix(q)


def make(n=60, nq=10, seed=0, t0=-0.25):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, nq))
    q[:, 3:7] = _quat_track(n, rng)
    contact = np.zeros((n, 2), bool)
    contact[:20, 0] = True
    contact[35:, 0] = True
    contact[:, 1] = True
    ref = R.Reference600(t0=t0, q=q, qvel=rng.normal(size=(n, nq - 1)), qacc=rng.normal(size=(n, nq - 1)),
                         contact=contact, contact_names=("foot_right", "foot_left"),
                         events=R.events_from_contact(contact, ("foot_right", "foot_left"), t0),
                         meta={"source": "test", "joint_names": ["a", "b", "c"]})
    return ref


def test_valid_and_time_grid():
    ref = make().validate()
    assert ref.rate_hz == 600 and ref.n == 60
    assert ref.t[0] == ref.t0 and abs(ref.t[-1] - (ref.t0 + 59 / 600)) < 1e-15


def test_events_from_contact_format():
    ref = make()
    kinds = [(e["kind"], e["frame_sub"]) for e in ref.events]
    assert kinds == [("takeoff:foot_right", 20), ("touchdown:foot_right", 35)]
    for e in ref.events:
        assert set(e) == {"kind", "t_sim", "frame_sub"}
        assert e["t_sim"] == ref.t0 + e["frame_sub"] / 600
        assert isinstance(e["frame_sub"], int)


def test_event_between_samples_floors():
    ref = make()
    ref.events = [R.make_event("racket_contact", ref.t0 + 10.4 / 600, ref.t0)]
    assert ref.events[0]["frame_sub"] == 10
    ref.validate()


def test_save_load_roundtrip_exact(tmp_path):
    ref = make()
    ref.events.append(R.make_event("racket_contact", ref.t0 + 40.5 / 600, ref.t0))
    p = ref.save(tmp_path / "r.npz")
    back = R.Reference600.load(p)
    for name in ("q", "qvel", "qacc", "contact"):
        assert np.array_equal(getattr(back, name), getattr(ref, name))
    assert back.t0 == ref.t0 and back.contact_names == ref.contact_names
    assert back.events == ref.events and back.meta == ref.meta
    assert float(np.abs(back.q - ref.q).max()) <= 1e-12


def test_no_qacc_roundtrip(tmp_path):
    ref = make()
    ref.qacc = None
    back = R.Reference600.load(ref.save(tmp_path / "r.npz"))
    assert back.qacc is None


def test_hemisphere_fix_properties():
    rng = np.random.default_rng(3)
    q = _quat_track(80, rng)
    flipped = q.copy()
    flipped[10:30] *= -1
    flipped[50:] *= -1
    fixed = R.hemisphere_fix(flipped)
    assert np.allclose(np.abs(np.einsum("ij,ij->i", fixed, q)), 1.0)
    assert fixed[0, 0] >= 0 and (np.einsum("ij,ij->i", fixed[1:], fixed[:-1]) >= 0).all()
    assert np.array_equal(R.hemisphere_fix(fixed), fixed)


def test_hemisphere_violations_rejected():
    ref = make()
    ref.q[25:, 3:7] *= -1                       # flip mid-track
    with pytest.raises(R.ReferenceError, match="sign flip at sample 25"):
        ref.validate()
    ref = make()
    ref.q[:, 3:7] *= -1                         # whole track negative: sample 0 has w < 0
    with pytest.raises(R.ReferenceError, match="w >= 0"):
        ref.validate()


def test_non_unit_quaternion_rejected():
    ref = make()
    ref.q[5, 3:7] *= 1.01
    with pytest.raises(R.ReferenceError, match="unit"):
        ref.validate()


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.events.append({"kind": "x", "t_sim": r.t0}), "exactly the keys"),
    (lambda r: r.events.append({"kind": "x", "t_sim": r.t0, "frame_sub": 0, "extra": 1}), "exactly the keys"),
    (lambda r: r.events.append({"kind": "Bad Kind", "t_sim": r.t0 + 1.0 / 600, "frame_sub": 1}), "kind"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 50.0 / 600, "frame_sub": 49}), "frame_sub is not"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 50.0 / 600, "frame_sub": 50.0}), "must be an int"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 5.0, "frame_sub": 3000}), "outside"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 2.0 / 600, "frame_sub": 2}), "sorted"),
    (lambda r: setattr(r, "meta", {"x": float("nan")}), "JSON"),
    (lambda r: setattr(r, "contact", r.contact.astype(np.uint8)), "bool"),
    (lambda r: setattr(r, "qvel", r.qvel[:, :-1].copy()), "qvel must be"),
    (lambda r: setattr(r, "contact_names", ("foot_right", "foot_right")), "unique"),
])
def test_validation_rejects(mutate, match):
    ref = make()
    mutate(ref)
    with pytest.raises(R.ReferenceError, match=match):
        ref.validate()


def test_nonfinite_and_dtype_rejected():
    ref = make()
    ref.q[3, 0] = np.nan
    with pytest.raises(R.ReferenceError, match="non-finite"):
        ref.validate()
    ref = make()
    ref.q = ref.q.astype(np.float32)
    with pytest.raises(R.ReferenceError, match="float64"):
        ref.validate()


def test_sample_zero_flag_has_no_touchdown():
    c = np.array([[True], [True], [False], [False], [True]])
    ev = R.events_from_contact(c, ("foot_left",), 0.0)
    assert [(e["kind"], e["frame_sub"]) for e in ev] == [("takeoff:foot_left", 2), ("touchdown:foot_left", 4)]


def test_deepcopy_independent():
    ref = make()
    c = copy.deepcopy(ref)
    c.q[0, 0] += 1
    assert ref.q[0, 0] != c.q[0, 0]
