"""The solve of a candidate does not depend on the other candidates of its batch (issue 74 item 5).

Three perturbed toy jumps with different flight windows are solved alone and in batches of other size, order and
chunking; the results must be bit-identical (``q``, status, iteration counts, residuals, the decisions in the history).
"""
import dataclasses
import math

import numpy as np
import pytest

from flight_toy import feet, jump, reference
from physanim.flight import Candidate, SolverConfig, solve_batch
from physanim.flight import band, centroidal
from physanim.flight import generate as G

PERTS = [(8, 0.9, 1.1, 10), (-6, 1.1, 0.9, -8), (-12, 1.05, 1.0, 6)]


@pytest.fixture(scope="module")
def world():
    pytest.importorskip("mujoco")
    import toy_model
    from physanim.model import load_model
    m = load_model(toy_model.xml())
    Q, flags = jump(m)
    base = reference(m, Q, flags)
    cfg = SolverConfig(feet=feet())
    cands = []
    for p in PERTS:
        q, fl, qf = G.perturb(m, base, G.Perturbation(*p), crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",),
                              min_air=cfg.min_air_samples, pad=int(round(0.2 * 600)), edge=cfg.edge, feet=feet())
        cands.append(Candidate(q=q, flags=fl, q_feet=qf))
    solo = [solve_batch(m, [c], cfg)[0] for c in cands]
    return m, cfg, cands, solo


def _same(a, b):
    assert a.status == b.status and a.iterations == b.iterations and a.converged == b.converged
    assert np.array_equal(a.q, b.q), float(np.abs(a.q - b.q).max())
    assert np.array_equal(a.qvel, b.qvel) and np.array_equal(a.qacc, b.qacc)
    assert a.windows == b.windows and a.flights == b.flights and a.clip_rad == b.clip_rad
    for k in ("com_accel_err_mps2", "L_step_err_nms", "merit", "parts"):
        assert a.residuals[k] == b.residuals[k]
    keys = ("it", "round", "acc", "alpha", "inner", "mu_update", "best_round", "plan_iter", "plan_conv", "merit", "lam")
    ha = [{k: h[k] for k in keys if k in h} for h in a.history]
    hb = [{k: h[k] for k in keys if k in h} for h in b.history]
    assert ha == hb


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2), (2, 0)])
def test_result_does_not_depend_on_batch_composition(world, order):
    m, cfg, cands, solo = world
    res = solve_batch(m, [cands[i] for i in order], cfg)
    for i, r in zip(order, res):
        _same(r, solo[i])


def test_result_does_not_depend_on_chunking(world):
    m, cfg, cands, solo = world
    res = solve_batch(m, cands, dataclasses.replace(cfg, batch_chunk=2))
    for i, r in enumerate(res):
        _same(r, solo[i])


def test_windows_and_motion_outside_own_window_are_the_candidates_own(world):
    m, cfg, cands, solo = world
    # root quaternions that are unit only to 1e-9 (like a real clip): normalising one changes its last bits, so a
    # solver that integrates samples it must not move would show it
    scaled = []
    for c in cands:
        q = c.q.copy()
        q[:, 3:7] *= 1.0 + 1e-9
        scaled.append(Candidate(q=q, flags=c.flags, q_feet=c.q_feet))
    cands = scaled
    cfg = dataclasses.replace(cfg, max_iter=2, final_iter=2, cxy_rounds=1)
    res = solve_batch(m, cands, cfg)
    wins = [r.windows[0] for r in res]
    assert len(set(wins)) == len(wins), "the toy candidates must have different windows for this test"
    for c, r in zip(cands, res):
        lo, hi = r.windows[0]
        assert r.qvel.shape[0] == hi - lo + 1
        assert np.array_equal(r.q[:lo], c.q[:lo]) and np.array_equal(r.q[hi + 1:], c.q[hi + 1:])
        # the fixed edge samples of the own window are the input too (the step is applied to free samples only)
        assert np.array_equal(r.q[lo:lo + cfg.edge], c.q[lo:lo + cfg.edge])


def _poison(monkeypatch, A_bad):
    real = band.solve

    ns = A_bad.shape[0]

    def hit(Ab):
        # the system of the poisoned candidate: its own range (A_bad) sits somewhere inside the batch window
        return any(np.array_equal(Ab[o:o + ns], A_bad) for o in range(Ab.shape[0] - ns + 1))

    def solve(A, rhs):
        if any(hit(A[b]) for b in range(A.shape[0])):
            raise band.BandError("injected")
        return real(A, rhs)
    monkeypatch.setattr(band, "solve", solve)


@pytest.mark.parametrize("call", [0, 1])      # 0: the planner's normal equations, 1: the first LM subproblem
def test_a_failed_factorisation_takes_down_only_its_candidate(world, monkeypatch, call):
    m, cfg, cands, solo = world
    seen = []
    real = band.solve

    def spy(A, rhs):
        seen.append(A.copy())
        return real(A, rhs)
    monkeypatch.setattr(band, "solve", spy)
    solve_batch(m, [cands[1]], dataclasses.replace(cfg, max_iter=1, final_iter=1, cxy_rounds=1))
    A_bad = seen[call][0]
    monkeypatch.setattr(band, "solve", real)
    small = dataclasses.replace(cfg, max_iter=1, final_iter=1, cxy_rounds=1)
    ref = solve_batch(m, [cands[0], cands[2]], small)
    _poison(monkeypatch, A_bad)
    res = solve_batch(m, [cands[0], cands[1], cands[2]], small)
    assert res[1].status == "diverged" and res[1].q is None
    _same(res[0], ref[0])
    _same(res[2], ref[1])


def test_band_solve_each_isolates_a_bad_system():
    rng = np.random.default_rng(3)
    B, n, p, mm = 3, 6, 1, 2
    A = np.zeros((B, n, p + 1, mm, mm))
    for b in range(B):
        for i in range(n):
            M = rng.normal(size=(mm, mm))
            A[b, i, 0] = M @ M.T + 5 * np.eye(mm)
            A[b, i, 1] = 0.1 * rng.normal(size=(mm, mm))
    A[1, 2, 0] = -np.eye(mm)                       # not positive definite
    rhs = rng.normal(size=(B, n, mm))
    x, ok = band.solve_each(A, rhs)
    assert list(ok) == [True, False, True] and not x[1].any()
    for b in (0, 2):
        assert np.array_equal(x[b], band.solve(A[b:b + 1], rhs[b:b + 1])[0])
    with pytest.raises(band.BandError):
        band.solve(A, rhs)


def test_plan_freezes_a_candidate_when_it_is_done():
    """A candidate that converged is not moved by the slower ones: planning it alone or with a hard neighbour gives
    the same path."""
    n, h, M = 40, 1 / 600, 60.0
    z = np.full((1, n), 0.9)
    Fz = np.full((1, n), M * 9.81)
    hull = [[np.array([[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]])] * n]
    N, b, has = centroidal.half_planes(hull)
    ok = has & True
    zero = np.zeros((1, n), bool)

    def args(c0):
        return (c0, np.zeros((1, n, 2)), z, Fz, ok, N, b, zero, zero, zero)
    easy = np.zeros((1, n, 2))
    hard = np.zeros((1, n, 2))
    hard[0, 10:30, 0] = np.linspace(0, 0.3, 20)        # CoM far outside the hull: many Newton iterations
    c_alone, L_alone, i_alone = centroidal.plan(*args(easy), h=h, mass=M)
    c2 = np.concatenate([easy, hard])
    two = [np.concatenate([a, a]) if isinstance(a, np.ndarray) and a.shape[:1] == (1,) else a for a in args(easy)]
    two[0] = c2
    c_both, L_both, i_both = centroidal.plan(*two, h=h, mass=M)
    assert i_both["iterations_each"][0] == i_alone["iterations_each"][0]
    assert i_both["iterations_each"][1] > i_both["iterations_each"][0]
    assert np.array_equal(c_both[0], c_alone[0]) and np.array_equal(L_both[0], L_alone[0])



def test_rowsum_is_exact_and_overflow_gives_inf_or_nan_not_an_exception():
    from physanim.flight.kin import rowsum
    x = np.array([[1e16, 1.0, -1e16], [0.1, 0.1, 0.1]])
    assert list(rowsum(x)) == [1.0, math.fsum([0.1, 0.1, 0.1])]                    
    big = np.full((1, 2, 1), 1.0e308)                         # finite terms, the sum overflows
    assert rowsum(big)[0] == np.inf
    assert np.isnan(rowsum(np.array([[np.inf, -np.inf]]))[0])


def test_edge_two_result_does_not_depend_on_batch_composition(world):
    """``SolverConfig`` accepts ``edge`` 2: the anchors next to the start of a candidate's own range then have free
    samples in their stencils, and a batch whose window starts earlier must not add rows there."""
    m, _, _, _ = world
    cfg = SolverConfig(feet=feet(), edge=2, max_iter=1, final_iter=1, cxy_rounds=1)
    base = reference(m, *jump(m))
    cands = []
    for p in PERTS:
        q, fl, qf = G.perturb(m, base, G.Perturbation(*p), crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",),
                              min_air=cfg.min_air_samples, pad=int(round(0.2 * 600)), edge=2, feet=feet())
        cands.append(Candidate(q=q, flags=fl, q_feet=qf))
    solo = [solve_batch(m, [c], cfg)[0] for c in cands]
    for i, r in zip(range(3), solve_batch(m, cands, cfg)):
        _same(r, solo[i])
    for i, r in zip((2, 1), solve_batch(m, [cands[2], cands[1]], cfg)):
        _same(r, solo[i])


def test_zmp_group_result_is_per_candidate(world):
    """The non-default ``zmp`` row group (diagnostics) is batch independent as well."""
    m, cfg, cands, _ = world
    cfg2 = dataclasses.replace(cfg, groups=cfg.groups + ("zmp",), max_iter=3, final_iter=3, cxy_rounds=1)
    solo = [solve_batch(m, [c], cfg2)[0] for c in cands[:2]]
    both = solve_batch(m, cands[:2], cfg2)
    for r, s in zip(both, solo):
        _same(r, s)


def test_toy_solo_solve_matches_a_pinned_result(world):
    """Golden values of one short toy solve (2 LM iterations, 1 round): a change that moves every result the same way
    (so that solo and batch still agree) fails here. Update the numbers deliberately; they are from one machine and
    one numpy / BLAS build, hence the tolerance."""
    m, _, _, _ = world
    cfg = SolverConfig(feet=feet(), max_iter=2, final_iter=2, cxy_rounds=1)
    base = reference(m, *jump(m))
    q, fl, qf = G.perturb(m, base, G.Perturbation(*PERTS[0]), crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",),
                          min_air=cfg.min_air_samples, pad=int(round(0.2 * 600)), edge=cfg.edge, feet=feet())
    r = solve_batch(m, [Candidate(q=q, flags=fl, q_feet=qf)], cfg)[0]
    assert (r.status, r.iterations) == ("not_converged", 2)
    assert [h.get("inner") for h in r.history] == [None, None, 4, 3, None]      # active-set rounds of the steps
    assert r.residuals["merit"] == pytest.approx(722964363.3449516, rel=1e-8)
    assert float(r.q.sum()) == pytest.approx(780.4019210480192, rel=1e-8)
    assert float(np.abs(r.q).sum()) == pytest.approx(1789.64335008731, rel=1e-8)


def test_planner_cost_and_path_do_not_depend_on_the_window_width():
    """The same plan in a narrow window and padded with samples of another candidate (fixed, outside ``span``) gives a
    bit-identical path and objective: the objective is summed exactly (``rowsum``), whatever the array length."""
    rng = np.random.default_rng(3)
    n, off, pad_n, h, M = 41, 11, 67, 1 / 600, 60.0
    hull = np.array([[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]])
    c_own = np.cumsum(rng.normal(0.0, 0.004, (n, 2)) * 10.0 ** rng.uniform(-3, 0, (n, 2)), axis=0)
    L_own = rng.normal(0.0, 1.0, (n, 2))

    def build(width, o):
        c0 = np.zeros((1, width, 2)); L0 = np.zeros((1, width, 2))
        c0[0, o:o + n], L0[0, o:o + n] = c_own, L_own
        c0[0, :o] = 5.0 + rng.normal(0.0, 1.0, (o, 2)); c0[0, o + n:] = -5.0     # other candidate's samples
        z = np.full((1, width), 0.9); Fz = np.full((1, width), M * 9.81)
        hulls = [[hull] * width]
        N, b, has = centroidal.half_planes(hulls, n_max=8)
        ok = has.copy()
        ok[0, :o + 1] = False; ok[0, o + n - 1:] = False                  # own end samples are not anchors
        fixed = np.ones((1, width), bool); fixed[0, o + 1:o + n - 1] = False
        span = np.zeros((1, width), bool); span[0, o:o + n] = True
        zero = np.zeros((1, width), bool)
        return centroidal.plan(c0, L0, z, Fz, ok, N, b, zero, zero, fixed, h=h, mass=M, span=span)
    c1, L1, i1 = build(n, 0)
    c2, L2, i2 = build(pad_n, off)
    assert i1["active"] > 0                                               # the CoP rows are in play
    assert np.array_equal(c1[0], c2[0, off:off + n]) and np.array_equal(L1[0], L2[0, off:off + n])
    assert i1["cost"][0] == i2["cost"][0]


def _problem_and_state(m, cfg, cands):
    from physanim.flight import solver as S
    from physanim.flight.phases import flights, windows
    st = S._setup(m, cfg)
    n = cands[0].q.shape[0]
    pad = int(round(cfg.pad_s * 600))
    fls = [flights(c.flags, cfg.min_air_samples) for c in cands]
    wins = [windows(f, n, pad, cfg.edge) for f in fls]
    pb = S._problem(st, cands, cfg, fls, wins, list(range(len(cands))))
    return st, pb


def test_row_costs_at_a_disturbed_motion_do_not_depend_on_the_batch_window(world):
    """``rows.evaluate`` at a motion away from the input (prior, jerk and every row group cost something) gives the
    same costs for a candidate alone and next to candidates with other windows."""
    from physanim.flight import rows
    m, cfg, cands, _ = world
    n = cands[0].q.shape[0]
    noise = np.random.default_rng(5).normal(0.0, 2e-3, (n, m.nq))
    noise[:, :7] = 0.0                                                    # hinges only: the quaternion stays unit

    def costs(sel):
        st, pb = _problem_and_state(m, cfg, [cands[i] for i in sel])
        Q = pb.Q0.copy()
        for b in range(len(sel)):
            idx = np.nonzero(pb.free[b])[0] + pb.lo
            Q[b, idx] = Q[b, idx] + noise[idx]
        z = np.zeros((len(sel), pb.nW, 3))
        ev = rows.evaluate(st, cfg, pb, list(range(len(sel))), Q, z, z.copy(), cfg.groups)
        return ev
    solo = [costs([i]) for i in range(3)]
    both = costs([0, 1, 2])
    for i in range(3):
        for k in solo[i].parts:
            assert solo[i].parts[k][0] == both.parts[k][i], k
        assert solo[i].merit[0] == both.merit[i]
        assert solo[i].parts["prior"][0] > 0.0 and solo[i].parts["jerk"][0] > 0.0


def test_half_plane_arrays_have_a_fixed_width(world, monkeypatch):
    """The planner's half-plane arrays are as wide as the most vertices a hull of the flagged sole points can have,
    not the widest hull of the batch, so the reductions over the vertex axis add the same terms in any batch."""
    from physanim.flight import solver as S
    m, cfg, cands, _ = world
    widths = []
    real = S.half_planes

    def spy(hulls, n_max=None):
        N, b, has = real(hulls, n_max=n_max)
        widths.append(N.shape[2])
        return N, b, has
    monkeypatch.setattr(S, "half_planes", spy)
    cfg1 = dataclasses.replace(cfg, max_iter=1, final_iter=1, cxy_rounds=1)
    solve_batch(m, [cands[0]], cfg1)
    solve_batch(m, cands, cfg1)
    st = S._setup(m, cfg)
    want = len(st.feet) * max(8 * len(f.geoms) for f in st.feet)
    assert widths and set(widths) == {want}
