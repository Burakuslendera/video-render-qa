"""A7 pure logic: the grid, normalisation, the niche archive, farthest-point and PAM. No archive, no gates."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from motion_archive.errors import UsageError
from motion_archive.generate import diversity as dv
from motion_archive.generate import grid
from motion_archive.generate.api import Axis, SlotSpec, check_compute_s, validate_axes, validate_generator
from motion_archive.generate.toy import ToyGenerator

AXES = [Axis("a", ["x", "y", "z"]), Axis("b", [1, 2]), Axis("c", ["0.5", "1.5", "2.5", "3.5"])]


# ---------------------------------------------------------------- grid

def test_grid_full_product_order_and_indices():
    params, total = grid.build_grid(AXES, 100, 7)
    assert total == 24 and len(params) == 24
    assert [p.index for p in params] == list(range(24))
    expect = [{"a": a, "b": b, "c": c} for a, b, c in itertools.product(["x", "y", "z"], [1, 2], ["0.5", "1.5", "2.5", "3.5"])]
    assert [p.values for p in params] == expect                      # first axis slowest
    assert len({p.seed for p in params}) == 24                        # per-combination seeds differ


def test_grid_subsample_is_deterministic_and_seed_dependent():
    a, _ = grid.build_grid(AXES, 10, 5)
    b, _ = grid.build_grid(AXES, 10, 5)
    c, _ = grid.build_grid(AXES, 10, 6)
    assert [(p.values, p.seed) for p in a] == [(p.values, p.seed) for p in b]
    assert [p.values for p in a] != [p.values for p in c]
    assert len(a) == 10 and len({tuple(p.values.items()) for p in a}) == 10     # no repeated combination
    assert [p.index for p in a] == list(range(10))


def test_grid_subsample_known_answer():
    """The shuffle is SHA-256 only: pin one result so a change of the rule (and so of every recorded recipe) is seen."""
    assert grid.grid_indices(24, 5, 5) == [2, 6, 7, 10, 15]


def test_grid_errors_are_raised():
    with pytest.raises(UsageError):
        grid.build_grid(AXES, 0, 1)
    with pytest.raises(UsageError):
        grid.build_grid(AXES, 5, -1)
    with pytest.raises(UsageError):
        grid.build_grid(AXES, 5, True)
    big = [Axis(f"a{i}", list(range(10))) for i in range(7)]
    with pytest.raises(UsageError):
        grid.build_grid(big, 5, 1)


def test_params_sha256_depends_on_values_and_seed():
    h = grid.params_sha256({"a": "x", "b": 1}, 3)
    assert h == grid.params_sha256({"b": 1, "a": "x"}, 3)
    assert h != grid.params_sha256({"a": "x", "b": 2}, 3) and h != grid.params_sha256({"a": "x", "b": 1}, 4)


# ---------------------------------------------------------------- interface validation

def test_axes_validation():
    ok = [Axis("amp", ["0.5"]), Axis("n", [1, 2])]
    assert validate_axes(ok) == ok
    for bad in ([], [Axis("Amp", ["x"])], [Axis("a", [])], [Axis("a", [1.5])], [Axis("a", [True])],
                [Axis("a", [1, 1])], [Axis("a", [1]), Axis("a", [2])], "no", [Axis("a", [1])] * 0,
                [Axis(f"a{i}", [1]) for i in range(17)]):
        with pytest.raises(UsageError):
            validate_axes(bad)


def test_generator_validation():
    validate_generator(ToyGenerator())

    def mk(**over):
        g = ToyGenerator()
        for k, v in over.items():
            setattr(g, k, v)
        return g
    for over in ({"name": "Bad_Name"}, {"version": ""}, {"needs_gpu": 1}, {"max_batch": 0}, {"max_batch": True},
                 {"budget_s": 0}, {"niche": [("a", 2)]}, {"niche": [("a", 2), ("a", 2)]}, {"niche": [("a", 0), ("b", 2)]},
                 {"niche": [("A", 2), ("b", 2)]}, {"axes": None}):
        with pytest.raises(UsageError):
            validate_generator(mk(**over))


def test_slot_spec_hash_refuses_floats_and_is_stable():
    s = SlotSpec("v", "s", {}, [], {"x": ["0.5"]})
    assert s.sha256() == SlotSpec("v", "s", {}, [], {"x": ["0.5"]}).sha256()
    assert s.sha256() != SlotSpec("v", "s2", {}, [], {"x": ["0.5"]}).sha256()
    with pytest.raises(UsageError):
        SlotSpec("v", "s", {}, [], {"x": 0.5}).sha256()


def test_compute_s_is_a_repr_string():
    assert check_compute_s("0.25") == "0.25"
    for bad in (0.25, "0.250", "-1.0", "nan", "x", None):
        with pytest.raises(UsageError):
            check_compute_s(bad)


# ---------------------------------------------------------------- normalisation

def test_normalise_median_iqr_known_answer():
    rows = [{"a": 1.0, "b": 10.0}, {"a": 2.0, "b": 10.0}, {"a": 3.0, "b": 10.0}, {"a": 4.0, "b": 10.0}, {"a": 5.0, "b": 10.0}]
    n = dv.normalise(rows)
    assert n.names == ["a"] and n.stats == {"a": (3.0, 2.0)}          # b has IQR 0
    assert n.matrix[:, 0].tolist() == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert n.dropped == [("b", "IQR is 0")]


def test_normalise_drops_descriptors_not_measured_for_every_candidate():
    n = dv.normalise([{"a": 1.0, "b": 1.0}, {"a": 2.0}, {"a": 3.0, "b": 2.0}])
    assert n.names == ["a"] and ("b", "not measured for every candidate") in n.dropped


def test_normalise_refuses_non_finite_and_handles_empty():
    with pytest.raises(UsageError):
        dv.normalise([{"a": 1.0}, {"a": float("nan")}])
    assert dv.normalise([]).matrix.shape == (0, 0)
    assert dv.normalise([{"a": 1.0}, {"a": 1.0}]).names == []          # everything dropped: no zero is invented


# ---------------------------------------------------------------- niche archive

def test_niche_cells_and_one_elite_per_filled_cell():
    # 4x4 box over [0, 4): three candidates share cell (1, 2), one each in (0, 0), (3, 3)
    raw = [{"x": 0.1, "y": 0.1}, {"x": 1.1, "y": 2.1}, {"x": 1.4, "y": 2.4}, {"x": 1.9, "y": 2.9},
           {"x": 3.9, "y": 3.9}, {"x": 0.0, "y": 4.0}, {"x": 4.0, "y": 0.0}]
    cells = dv.niche_cells(raw, [("x", 4), ("y", 4)])
    assert cells[0] == (0, 0) and cells[4] == (3, 3) and cells[5] == (0, 3) and cells[6] == (3, 0)
    assert cells[1] == cells[2] == cells[3]
    score = [0.0, 1.0, 5.0, 5.0, 0.0, 0.0, 0.0]
    el = dv.elites(cells, score)
    assert len(el) == len(set(cells))                                  # exactly one per filled cell
    assert 2 in el and 1 not in el and 3 not in el                    # best score wins; tie goes to the smaller index
    assert sorted({cells[i] for i in el}) == sorted(set(cells))


def test_niche_cells_errors_and_flat_dimension():
    with pytest.raises(UsageError):
        dv.niche_cells([{"x": 1.0}, {"y": 1.0}], [("x", 2), ("y", 2)])
    assert dv.niche_cells([{"x": 1.0, "y": 1.0}, {"x": 1.0, "y": 2.0}], [("x", 4), ("y", 2)]) == [(0, 0), (0, 1)]


# ---------------------------------------------------------------- farthest point

POINTS = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, 5.0], [1.0, 1.0]])


def test_farthest_point_known_answer_by_hand():
    score = [5.0, 0.0, 0.0, 0.0, 0.0, 0.0]                             # point 0 is the best
    # start 0; farthest from it is 3 (14.1); then 1 and 2 tie at 10 -> smaller index 1, then 2
    assert dv.farthest_point(POINTS, list(range(6)), score, 4) == [0, 3, 1, 2]
    assert dv.farthest_point(POINTS, list(range(6)), score, 5) == [0, 3, 1, 2, 4]
    # a different best point starts elsewhere: start 3; farthest 0; then 1 vs 2 tie -> 1
    score2 = [0, 0, 0, 9.0, 0, 0]
    assert dv.farthest_point(POINTS, list(range(6)), score2, 3) == [3, 0, 1]


def test_farthest_point_restricted_to_candidates_and_shorter_lists():
    score = [0.0] * 6
    assert dv.farthest_point(POINTS, [1, 2, 4], score, 10) == [1, 2, 4] or sorted(dv.farthest_point(POINTS, [1, 2, 4], score, 10)) == [1, 2, 4]
    assert dv.farthest_point(POINTS, [], score, 3) == []
    assert dv.farthest_point(POINTS, [2], score, 3) == [2]
    with pytest.raises(UsageError):
        dv.farthest_point(POINTS, [0, 1], score, 0)


def test_farthest_point_is_deterministic():
    rng = np.random.default_rng(3)
    m = rng.normal(size=(30, 3))
    sc = list(rng.random(30))
    a = dv.farthest_point(m, list(range(30)), sc, 6)
    assert a == dv.farthest_point(m, list(range(30)), sc, 6) and len(set(a)) == 6


# ---------------------------------------------------------------- PAM

def pam_reference(points, k):
    """Textbook PAM written separately with plain loops (same tie rules: the smaller index wins)."""
    n = len(points)
    d = [[float(np.sqrt(sum((a - b) ** 2 for a, b in zip(points[i], points[j])))) for j in range(n)] for i in range(n)]
    if n <= k:
        return list(range(n))
    tot = [sum(d[i]) for i in range(n)]
    med = [min(range(n), key=lambda i: (tot[i], i))]
    while len(med) < k:
        best, bg = None, -1.0
        for c in range(n):
            if c in med:
                continue
            g = 0.0
            for j in range(n):
                cur = min(d[m][j] for m in med)
                g += max(0.0, cur - d[c][j])
            if best is None or g > bg:
                best, bg = c, g
        med.append(best)

    def cost(ms):
        return sum(min(d[m][j] for m in ms) for j in range(n))
    cur = cost(med)
    while True:
        found = None
        bc = cur
        for p in range(len(med)):
            for h in range(n):
                if h in med:
                    continue
                t = med[:p] + [h] + med[p + 1:]
                c = cost(t)
                if c < bc:
                    bc, found = c, (p, h)
        if not found:
            return sorted(med)
        med[found[0]] = found[1]
        cur = bc


def test_pam_equals_the_reference_on_random_sets():
    rng = np.random.default_rng(11)
    for trial in range(8):
        n = int(rng.integers(8, 20))
        pts = rng.normal(size=(n, 2))
        for k in (1, 2, 3, 4):
            assert dv.pam(pts, list(range(n)), k) == pam_reference(pts.tolist(), k), (trial, k)


def test_pam_finds_the_centres_of_separated_clusters():
    rng = np.random.default_rng(2)
    centres = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]])
    pts = np.concatenate([c + rng.normal(0, 0.5, (6, 2)) for c in centres])
    med = dv.pam(pts, list(range(len(pts))), 3)
    assert sorted(m // 6 for m in med) == [0, 1, 2]                    # one medoid per cluster
    best = min(itertools.combinations(range(len(pts)), 3),
               key=lambda ms: sum(min(np.linalg.norm(pts[m] - pts[j]) for m in ms) for j in range(len(pts))))
    assert med == sorted(best)                                         # here PAM reaches the optimum


def test_pam_small_cases():
    pts = np.array([[0.0], [1.0], [2.0]])
    assert dv.pam(pts, [0, 1, 2], 5) == [0, 1, 2]
    assert dv.pam(pts, [0, 1, 2], 1) == [1]
    assert dv.pam(pts, [0, 2], 1) in ([0], [2]) and dv.pam(pts, [0, 2], 1) == [0]    # tie: the smaller index
    with pytest.raises(UsageError):
        dv.pam(pts, [0, 1], 0)


def test_farthest_point_never_adds_a_point_on_a_taken_point():
    pts = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    assert dv.farthest_point(pts, [0, 1, 2, 3], [0.0] * 4, 4) == [0, 3]       # 1 and 2 would not be different
    assert dv.farthest_point(np.zeros((3, 2)), [0, 1, 2], [0.0] * 3, 3) == [0]
