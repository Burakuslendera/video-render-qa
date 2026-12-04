# Flight reference solver (`physanim.flight`)

Corrects a 600 Hz `Reference600` so that every flight is physically consistent and its neighbouring stance stays
supportable, for a whole batch of candidates at once.

- **In flight** (no foot flagged): the whole-body centre of mass (CoM) is ballistic and the angular momentum about
  the CoM is constant. Both are equality constraints (rows J2 and J3).
- **In the neighbouring stance**: the flagged feet keep their poses, the vertical force stays positive, the centre
  of pressure (CoP) stays inside the support polygon, unflagged soles stay above the floor and hinges stay within
  their range.
- **Phase times** come from the 600 Hz contact flags (J1). A flight is `a..b`, with landing at `b + 1`. The flags
  are not re-timed.

The solver is kinematic: no physics rollout and no GPU. A batch is numpy-vectorised per chunk of candidates.

## Unknowns and windows

- The unknowns are per-sample corrections `delta` in velocity space of the selected dofs (the root plus the hinges
  in `SolverConfig.dofs`), applied with `integrate_pos`.
- A window is a flight padded by `pad_s` (0.15 s) on both sides. Overlapping windows are merged. The first and last
  `edge` samples are fixed.
- Outside the windows the motion is untouched.
- Velocities and accelerations of the output are recomputed from `q` over the whole record (see "Output").

## Two-stage solve

A one-stage formulation, with CoP rows on second differences inside one Gauss-Newton problem, was measured to
stall on the reference clip (see "Measured attempts"). The solver therefore follows the centroidal-dynamics plus
full-kinematics decomposition (Dai, Valenzuela and Tedrake 2014) in rounds:

1. **Plan** (`centroidal.plan`, cart-table model of Kajita et al. 2003 with an angular-momentum term).
   - The CoM height `z(t)` and the vertical force are frozen at the current motion.
   - The unknowns are the horizontal CoM path `c_xy` and the horizontal angular momentum `L_xy` about the CoM
     (4 per sample).
   - The CoP is then linear in the unknowns:
     `p_k = c_k - s_k (c_{k+1} - 2 c_k + c_{k-1}) + (-Ld_y, Ld_x) / Fz`, with `s_k = z_k / ((zdd_k + g) h^2)`.
   - Objective: stay close to the current path and momentum; keep the CoP inside the hull by `cxy_margin_m`
     (squared hinge on the half-planes, only where `Fz >= cxy_min_fz_bw`); zero horizontal acceleration on flight
     anchors; constant `L` on the J3 anchors.
   - The objective is convex and C1. It is solved by Newton with a backtracking line search, each step a
     block-banded Cholesky (bandwidth 2).
   - A failed line search is reported as `stalled`, never as converged.
2. **Track** (whole-body Levenberg-Marquardt on an augmented Lagrangian; `rows.evaluate`).
   - Rows:
     - prior: deviation from the input;
     - jerk of the deviation, on every stencil with at least one free sample, so the stencils that reach into the
       fixed edge samples tie the solution to them (no step at the window boundary). At each flag edge, for the
       root translation only, the one stencil that carries the acceleration step (contact on / off) is cut;
       its neighbours stay, so there is no velocity step (one-sample impulse);
     - J2: `com[k+1] - 2 com[k] + com[k-1] + g h^2 = 0` (`mj_jacSubtreeCom`);
     - J3: `L[k+1] = L[k]`, with `L = H v` and `H` from `mj_angmomMat`;
     - stance-foot pose;
     - tracking of the planned `c_xy`, its second difference, and the planned `L_xy`;
     - `edge`: on the anchors whose stencil holds both free and fixed samples, the CoM acceleration of the output
       equals the input's (scale `edge_acc_bw`, 0.02 BW), so the free motion meets the fixed edge samples without
       a force step (displacement maps that vanish smoothly at the edit boundary: Witkin and Popovic 1995, Lee
       and Shin 1999).
   - The one-sided sets (`Fz >= fz_min`, unflagged sole `>= sole_min`, joint limits) are solved as an active set
     inside the linear model. The Fz and CoP rows sit on every anchor whose stencil has a free sample, as the
     jerk rows do: the anchor next to the fixed samples (stencil free, fixed, fixed) has its row.
   - A step is accepted only if it lowers the merit. Before the damping grows, a backtracking line search runs
     along the damped step (`ls_alphas`).
   - Multipliers move when the inner problem has settled.

Rounds: `cxy_rounds` (3), with `max_iter` (12) LM iterations each and `final_iter` (12) in the last round.

After every round an acceptance proxy is evaluated: the model CoP more than 0.02 m outside where `Fz >= 0.3 BW`,
plus the J2 and J3 excess over tolerance. The best round is returned. More rounds or longer rounds were measured
to make the result worse (see below), so the safeguard is part of the method, not a tuning aid.

**Convergence.** A result is `ok` when the returned motion has:

- `max |com second difference + g| <= com_tol_mps2` (0.02 m/s^2) over every flight;
- `max |L[k+1] - L[k]| <= L_conv_bwm * BW / 600`, with `L_conv_bwm = 0.01 BW m`, one tenth of the C33 air-moment
  limit.

`L_tol_nms` (0.002 N m s) is only the J3 row scale. Anything else is `not_converged`, `stalled` or `diverged`,
and the F04 gate is then FAIL. A record without a flight is `skip` (`converged = False`), and F04 is then NOTM:
nothing was solved, so the document cannot pass.

**Whole-output plausibility** (`physanim.flight.plaus`). Before an `ok` is returned, the solver checks its own
result against its input on every sample, window boundaries and flag edges included:

| check | rule [T] |
| --- | --- |
| `com_force` | peak whole-body CoM force from `q` alone (`|c'' + g| / g`) <= 2 x the input's peak |
| `stance_fz` | vertical CoM force >= -0.05 BW on every flagged sample (a support does not pull) |
| `dof_accel` | per velocity dof, peak `|q''|` <= 2 x the input's peak + 10 m/s^2 (root translation) / 100 rad/s^2 |

- The limits were fixed before the fast lane was re-run, not fitted to it.
- A violation turns `ok` into `implausible`, with the reasons in `SolveResult.plausibility`; F04 then fails.
- The same check is the gate F06, measured from the output and the input motion.
- The check is relative to the input. An input that itself carries a one-sample impulse allows an output impulse
  of up to twice its size.

**Joint limits.** The limit rows are soft one-sided rows on `range -/+ limit_margin_rad`. The returned motion is
still clipped to the true range, as a last guard. A clip changes the motion after the solve, so when it cuts
anything (`clip_rad > 0`) both residuals are evaluated again on the clipped motion (`post_clip_com_mps2`,
`post_clip_L_nms`). An `ok` that the clip breaks becomes `not_converged`. The margin (5 mrad) is larger than the
overshoot measured on the fast lane (1.8 mrad), so on the measured runs the clip cuts nothing.

## Batch API

```python
from physanim.flight import Candidate, FootSpec, SolverConfig, solve_batch
cfg = SolverConfig(feet=(FootSpec("foot_r", "foot_r", ("sole_r",)), FootSpec("foot_l", "foot_l", ("sole_l",))))
results = solve_batch(model, [Candidate(q=q, flags=flags, q_feet=q_ref), ...], cfg)
```

- Each candidate has its own motion, flags and stance-foot source.
- `q_feet` can be `(F, n, nq)` (one source per foot): a sample that became stance after a flag shift then holds
  the pose of the stance sample it continues.
- Every input is boundary-checked: finite, unit root quaternion, bool flags of the right shape, closed flights,
  config numbers finite and in range. A bad input raises `SolveError` before anything is solved.
- A failed block factorisation (planner or LM step) makes that candidate `diverged`, never `ok`; the other
  candidates of the chunk are solved on (`band.solve_each` falls back to one system at a time only after the batch
  was rejected); the history of the candidate gets a `failed` entry (`plan` or `lm`).
- **A candidate's result does not depend on the other candidates of its batch** (issue 74 item 5): the same input
  gives a bit-identical `q`, status, iteration count, residuals and `qvel` / `qacc` alone, in any order, in any chunk
  size (`batch_chunk`) and next to candidates with other windows, for any `edge` >= 2: a row exists only where
  its whole stencil lies in the candidate's own range (`tests/test_flight_batch_determinism.py`).
  The couplings that were removed, found by comparing the normal equations of one candidate solved alone and in a
  pair step by step (on main the first difference was 3.7e-12 in `q` on the toy jump):
  1. the merit (cost) was summed with `einsum` over the batch window; the order of that sum depends on the window
     length and alignment, so its last bits changed with the batch and a comparison of merits (accepted step,
     settled) could flip. The costs now use `kin.rowsum`, the exactly rounded sum (`math.fsum`);
  2. the planner (`centroidal.plan`) had acceleration and angular-momentum-rate rows over the whole batch window,
     so samples that belong to another candidate were coupled to this candidate's samples (through 1e12-weighted
     fixed blocks). Those rows now exist only where their stencil lies inside the candidate's own solve range
     (`span`), as in a plan of that range alone;
  3. the planner iterated every candidate until the slowest converged (a converged one kept moving); each
     candidate is now frozen at its own convergence, stall or failed factorisation;
  4. the active-set rounds of the linear subproblem ran until no candidate of the chunk grew its set. For the
     one-sided sets of the default groups this does not change a finished candidate's step (same active set, same
     matrix; measured: restoring the shared rounds changed nothing on the toy candidates), only the recorded
     round count, and the CoP-hull linearisation point it would also update belongs to a row set no group
     produces. Each candidate now keeps the step of the round in which its own set stopped growing and is
     counted on its own;
  5. one failed factorisation rejected the whole chunk (planner and LM step);
  6. `integrate_pos` renormalised the root quaternion of every sample of the batch window, also of samples outside
     the candidate's own windows, so the output differed from the input there by about 1e-16 (now only the
     samples the candidate may move are integrated);
  7. the half-plane arrays of the planner were as wide as the widest hull of the batch (fixed width now), the
     iteration counter was the loop's (now the candidate's own count, as in a solve of it alone), and `windows`,
     `qvel`, `qacc` covered the batch window (now the candidate's own range).
  Which of these were measured as the cause on the toy: the exactly rounded sum in the row groups, the planner span
  mask, the window-integration mask, the windows / qvel / qacc range, the loop counter and the failure isolation (each
  one, put back, changes a result bit). The fixed half-plane width is protected by a test of the width itself; the
  exactly rounded sum of the planner objective is protected by a narrow-versus-padded plan test (alignment dependent
  `ndarray.sum`). The exactly rounded prior cost is defensive: with a sequential `einsum` the zero padding of a wider
  window does not change the sum, and no input was found that makes the plain sum differ.
  `compute_s` and `wall_share_s` are timings and are not part of this statement. The statement is for one machine
  and one numpy / BLAS build; results of different builds can differ in the last bits (thread count of the BLAS
  library does not matter at toy sizes: three toy candidates solved with 1, 2 and 8 OpenBLAS threads give the
  same SHA-256 of all output `q`).

### Generator and sweep (motion-archive contract, AKIS section 4)

`physanim.flight.generate.FlightGenerator` has the `Generator` shape: `name`, `version`, `needs_gpu = False`,
`max_batch`, `budget_s`, `niche`, `axes()`, `run_batch()`, `descriptors()`, `quality()`.

- Its axes perturb the base reference (`physanim.flight.generate.perturb` + `physanim.flight.warp`):
  - `takeoff_shift`: flight take-off timing shift in samples (re-times motion and flags together via `tau(t)`);
  - `flight_scale`: flight duration scale (re-times motion and flags together via `tau(t)`);
  - `crouch`: the caller's crouch dofs over stance, scaled by a quintic `C^2` weight with `crouch_blend = 60` samples (mean stance weight 0.43 inside the solve windows; the first version used a raised-cosine ramp of 30 samples with mean 0.71, so the crouch is weaker than it was, see "Crouch strength against solver acceptance");
  - `arm_phase`: smooth cubic time-delay of the caller's arm dofs, with a quintic `C^2` window envelope;
  - `seed`.
- The engine knows no model or sport names; the dof groups are arguments.
- A base reference without a flight is rejected (`ValueError`): every variant would be a solver `skip`.
- `run_batch` solves all of its params in one `solve_batch` call. It returns each index exactly once; a
  candidate that cannot be built or solved has `l1 = None`.
- It writes per candidate `ref600.npz` (the L1), `gates.json` (gate-result/1) and `run.json`.

#### Perturbation design (`warp.py` + `generate.py`)

The perturbation pipeline addresses three measured input-pull root causes in `perturb` (issue #53 item 1b) without
changing any solver or gate thresholds; vertical CoM stance-pad planning (issue #53 item 1a) remains a separate
follow-up. It reduces the input pull, it does not remove it: see "Fast lane after the C6b generator change" below.

Measured input-pull root causes addressed in `perturb`:

1. **Shifting contact flags without re-timing the motion**: moving flags while leaving `q` unwarped exposed airborne
   samples inside newly flagged stance and misaligned mid-stance foot switches.
2. **`C^1` raised-cosine `crouch` ramp curvature jump**: the raised-cosine envelope had a discontinuous second
   derivative at ramp endpoints, injecting acceleration steps into stance.
3. **`C^1` raised-cosine window envelope (`arm_phase` / `ww`) curvature jump on the frozen boundary**: the window
   envelope placed a second-derivative discontinuity directly on `hi - edge` (the frozen solve-window boundary),
   where the solver cannot edit samples.

Algorithm:

- **Identity short-circuit**: when `takeoff_shift = 0`, `flight_scale = 1.0`, `crouch = 1.0` and `arm_phase = 0`,
  `perturb` returns a bit-for-bit no-op of the base reference without resampling or modifying flags.
- **Globally-`C^2` monotone time-warp `tau(t)`** (`physanim.flight.warp`): over each solve-window interior
  `[lo + edge + inset, hi - edge - inset]` with `inset = 2` (staying strictly inside the free region, away from the
  frozen `edge` stencils), a zero-boundary-curvature monotone cubic B-spline maps output sample time `t` to base
  time. Two outer-pad interior knots enforce `tau' = 1` and `tau'' = 0` at both ends of the warped span; if the
  cubic B-spline does not exist or is not strictly increasing (the shift is too large for the pad in front of the
  flight, the flight is rescaled too far, a pad is shorter than two samples) `perturb` raises `PhaseError`; there is
  no weaker fallback (a C1 PCHIP curve has `tau' != 1` at the joins, and for large shifts it runs backwards in
  time). `run_batch` records such a candidate as an error and does not measure it (Witkin & Popovic 1995).
- **Resampling, contact sync and `q_feet`**: `pos` and `hinges` are resampled along `tau(t)` with cubic splines,
  and root quaternions are hemisphere-aligned, cubic-spline resampled and renormalized, followed by joint-limit
  clamping. Mid-stance per-foot contact flags are synchronized along `tau(t)` so foot switches stay aligned with the
  warped kinematics, and `q_feet` is taken from the warped motion.
- **Quintic `C^2` smootherstep envelopes**: both `crouch` and `arm_phase` use the quintic `C^2` smootherstep
  `10u^3 - 15u^4 + 6u^5` (Perlin 2002) with `inset = 2`, so value, velocity and curvature all vanish smoothly before
  the frozen solve-window boundary. `crouch` is stance-scoped: the weight is the product of a stance ramp and a window
  ramp, both `crouch_blend = 60` samples (the default). That is weaker than the first raised-cosine version: the
  mean stance weight inside the solve windows is 0.43 (0.71 before) and 42 samples reach 0.99 (244 before); a
  stronger crouch was measured to lose solver acceptance (tables below). Only the crouch dofs are clamped to
  their hinge limits, only where the envelope is non-zero.
  `arm_phase` applies a smooth cubic time-delay to the caller's arm dofs with `arm_blend = 80` samples (full delay
  is reached after 80 samples, not 30). The delay is a composition of the time map, `tau_arm(t) = tau(t - a * ww(t))`
  (not `tau(t) - a * ww(t)`): `tau_arm' = tau'(.) * (1 - a * ww')` is positive for `|a| < 42.7` when the arm ramp has its full
  80 samples (solve windows of 160 samples or more), which covers the accepted range where the offset form could run
  backwards. Shorter windows near a clip end can still raise `PhaseError` (span 140 with `a = +-40`: smallest step
  -0.071; span 100 with `a = 30`). `PhaseError` is raised whenever the arm time would run backwards.
- **Accepted range**: `takeoff_shift` and `arm_phase` within +-40 samples (`MAX_TAKEOFF_SHIFT`, `MAX_ARM_PHASE`),
  `flight_scale` in [0.5, 2], `crouch` in [0.5, 1.5]. Inside it the C2 warp still needs room in the pads, which
  depends on the base and on `flight_scale`; where it does not exist `perturb` raises `PhaseError` (for example the
  arm delay of 30 samples with `flight_scale <= 0.75` on the keys46 base). The fast lane (shift +-20, scale 0.85-1.15,
  arm +-30) is feasible for every draw of seeds 0-3 and of 1000 draws (seeds 0-49: 0 refusals; the offset form refused 4).
- **Recorded effect** (`run.json`, key `perturbation`): the warp kind and its join errors (`d1_join_err`,
  `d2_join_max`, `min_dtau`, `max_dtau`), the joint-limit clamp cells and the largest excess per joint and stage
  (resample, crouch, arm), the effective crouch weight (mean stance weight, samples at full weight) and the
  effective arm delay.

#### Sweep

`physanim.flight.sweep.run_sweep` implements the selection side for a test or a caller without the archive:

- a deterministic grid subsample (`k`, seed);
- the gate filter: only overall PASS / WARN survive, and NOTM never does;
- descriptors normalised by median / IQR (an IQR = 0 dimension is dropped and recorded);
- MAP-Elites style elites per niche cell (Mouret and Clune 2015; elite-per-cell only, no mutation loop);
- Gonzalez (1985) farthest-point order of the elites, starting from the best quality, ties to the smaller index.
- After the elites, the farthest-point order continues over the other survivors until `n_show`. So when there
  are no more survivors than `n_show`, every survivor is shown, whatever its niche cell (AKIS 4.5), and fewer
  niche cells than `n_show` never shorten the selection.
- The selection is always reported (`selection`: `n_requested`, `n_survivors`, `n_shown`, `shortfall`), so the
  owner can use the shown ones, generate more or stop.

The rest of the sweep is kept only as the `sweep/1` recipe:

- generator name, version, file sha256 and its own checkout state;
- the engine commit and dirty flag, read from the engine's own checkout. When git cannot tell, `dirty` is
  `"unknown"`, never `false`;
- slot sha256;
- `params_source`: with explicit params, the params themselves (`params`) and no grid (`axes` / `seed` null);
  otherwise the grid axes and seed;
- `k`, `max_batch`, backend, normalisation, dropped dims, niche, diversity, `selection`;
- rows `{i, params_sha256, verdict, gates, descriptors, niche_cell, rank, compute_s}`.

Floats are repr strings.

## Gates (`physanim.flight.measure`, gate-result/1)

| id | gate | limit |
| --- | --- | --- |
| F01 | air force residual: `max |qfrc_inverse[0:3]| / BW` over airborne samples (contacts disabled) | <= 0.3 BW |
| F02 | CoP more than 0.02 m outside the hull of the flagged soles, among stance samples with `Fz >= 0.3 BW` | <= 5 % |
| F03 | lowest point of an unflagged sole | >= -5 mm |
| F04 | solver converged and plausible (see above); `skip` is NOTM | status ok |
| F05 | hinge samples beyond range + 1e-6 rad | 0 |
| F06 | whole-output plausibility against the input motion (NOTM without it) | see above |
| F07 | flagged (stance) sole penetration over the judged span, the `stance_penetration.output` number of `run.json`; WARN only (C6a-W, issue #89) | PASS <= 5 mm, WARN above, NOTM when not measured; never FAIL |
| C33 | `physanim.flight_metrics` + `check_limits`, enforce semantics (PASS only if every row is ok) | defaults |
| C35 | `physanim.kinks.com_accel_kink_from_reference` | defaults |

- F01, F02 and F03 are the studio `physics_check` formulas, re-implemented here and cross-checked on the same
  arrays.
- A gate that cannot be measured is NOTM, with the error in `detail`.
- Before the document is returned, one accounting check runs: one row per id, known statuses only, and no PASS
  without a finite value.
- `exit_code` is 0 only for an overall PASS / WARN. FAIL > NOTM > WARN > PASS; SKIP alone is NOTM.

## Output

`measure.output_reference` builds the solved `Reference600`:

- `qvel` / `qacc` are recomputed from `q` everywhere. The input's velocities at clamped samples were not
  consistent with `q`, so the angular momentum was off by up to 4.28 N m s.
- A hinge held at a limit on three consecutive samples is `clamped` there, with exactly zero velocity and
  acceleration (rule `zero_clamped`).
- Contact events are regenerated from the flags; other events are kept.
- `meta.flight_solver` records the solver, its version, the status and the params.

## Measured attempts (keys46 r1, one candidate, CPU)

The input fails the acceptance: air 1.91 BW, CoP outside 4.65 %, unflagged sole -24.8 mm. Every attempt below was
measured with the acceptance formulas.

| attempt | result |
| --- | --- |
| equality rows only (prior, jerk, J2, J3) | J2 1.5e-6, J3 2e-5 in 3 Gauss-Newton steps |
| + foot / Fz / sole / limits, LM | air 0.000, but CoP outside 31 % (CoP not constrained) |
| hinge CoP rows (ratio form) | stalled; ill-conditioned at small Fz |
| hinge CoP rows (moment form) + active set | no progress (4.64 %) |
| CoP target rows alone | 0.45 % |
| CoP target rows + J2 / J3 | stalled at J2 6.09 m/s^2, 8.7 %; identical without L, foot or sole rows (the conflict is J2 vs CoP) |
| soft CoP rows | J2 / J3 met, 8.7 %; soft-to-stiff continuation 9.9 %; looser jerk worse |
| centroidal LP per stance (diagnostic) | feasible, CoP 6 cm inside with `Ld = 0`: the stall is the optimiser, not the data |
| solver CoP model vs inverse dynamics | median 0.2 mm apart: not a model error |
| step-length scan at the stall | alpha 0.1 descends, alpha 1 overshoots (frozen `H`): line search added -> 7.8 % |
| plan `c_xy` only, track position | 31-37 % (position tracking cannot set the acceleration) |
| + acceleration tracking | first round better, then the plan diverged (`Ld` free in the body) |
| **plan `(c_xy, L_xy)`, track `c`, `cdd`, `L` (this solver)** | **air 0.000 BW, CoP outside 0.64 %, sole -4.0 mm, C33 PASS, C35 PASS, status ok** |
| more rounds / longer last round | worse (4.6 % / 18 %): the best-round safeguard |

Fast lane (20 seeded perturbations, `fast_lane_params(20, 0)`):

| attempt | result |
| --- | --- |
| crouch / arm perturbation over the whole record | seed 0: F02 22 %, 114 of 216 bad samples outside the solve window (the solver cannot fix them) -> perturbation confined to the solve windows |
| window-confined perturbation, limit margin 0.1 mrad | C33 18 / 20. Seeds 3 and 5 fail with air moment 0.10 / 0.17 BW m in the last flight; seed 0 has F01 0.22 BW while the solver reports ok |
| hypothesis: zero_clamped velocities | refuted: plain central differences give the same 113.4 N m |
| hypothesis: final hinge clip (up to 1.8 mrad, a step in q) | confirmed: without the clip, air moment 0.008 / 0.012 BW m and F01 0.002 / 0.001 BW |
| limit margin 2 mrad / 5 mrad | clip 0 on seeds 0, 3, 5; C33 PASS on all three; F01 0.001-0.002 BW |

Audit of PR #52 (window boundary and gate coverage):

| finding | measured cause | fix | result (keys46 r1) |
| --- | --- | --- | --- |
| position step at the solve-window boundary: root 12-15 mm, hinges 23-28 mrad in one sample; stance CoM force up to 401 BW | jerk rows only where both stencil ends were free: nothing tied the free motion to the fixed edge samples | jerk rows on every stencil with a free sample | CoM force peak 3.18 BW (input 3.47); stance Fz >= +0.03 BW |
| take-off / landing: the last stance sample already flies, the push moves into one sample (5-17 BW) | root-translation jerk cut three stencils wide at a flag edge | cut only the stencil that carries the acceleration step | toy sin4: edge sample keeps pushing (2.6 BW), step at the flag edge |
| no gate saw either defect | gates judge airborne samples, a fraction of supported stance, flight interiors | whole-output plausibility in the solver (status `implausible`) and gate F06 | F06 PASS |

Fast lane after the audit fixes (the plausibility check is new, so this is the first time it is measured there):

| attempt | result (seeds 8, 12 unless noted) |
| --- | --- |
| audit fixes only (fast lane v4) | C33 20 / 20; 14 implausible. Every large violation sits on the sample `hi - 2` (stencil free, fixed, fixed): a stance pull of -1.5 .. -3.6 BW (seeds 1, 4, 8, 12) or a one-sample peak of 6.4 .. 8.8 BW (seeds 0, 3, 6, 10, 17, 19, inside 2x the input) |
| inputs | 19 of 20 perturbed inputs pull in stance themselves (-0.17 .. -1.88 BW; base +0.10): the flags move, the motion does not |
| pad 0.15 -> 0.30 s | refuted: the pull moves with the boundary (-4.14 / -3.42 BW) |
| jerk scale / 4 | refuted: not converged, CoP 19 %, pull unchanged |
| profile of the pad | the output keeps the CoM 30-36 mm off the input for 70 samples after landing and returns it in the last 40, braking at free fall (Fz -0.1 BW): it arrives at the fixed samples still moving (0.08 m/s) |
| Fz / CoP rows on the edge anchor | pull -3.30 -> -1.48 / -3.64 -> -2.08 BW, still converged |
| + `edge` rows, 0.02 BW (adopted) | pull -0.79 / -0.99 BW; seed 0 peak at `hi - 2` gone; still converged |
| + `edge` rows, 0.002 BW | pull gone, but not converged on seeds 0, 8, 12 (CoP 15-19 %, seed 0 C33 FAIL): rejected |
| + pad 0.3 s / + prior taper towards the edges | no gain (-1.38 BW; taper identical to 3 decimals: the prior is too weak to shape the return) |
| fast lane with the adopted rows (all 20) | C33 20 / 20; ok 7 (was 5), implausible 9 (was 14), not_converged 4 (was 1); worst stance pull -0.99 BW (was -3.64); all gates 3 / 20 (2, 11, 13; was 4: seed 5 is now not_converged with F03 -5.45 mm) |

The rest of the pull is a formulation limit, not a tuning one: the vertical CoM in the stance pad is not planned,
so nothing asks for an early, gentle return. A planned `c_z` for the pads (with `Fz >= 0` and C1 / C2 boundary
conditions, as the horizontal planner) is the next step. Until then the plausibility check reports these
results as `implausible` and they never pass.

Fast lane after the C6b generator change (`fast_lane_params(20, seed)`, the same solver and gates; sets 0-2 are
the tuning sets of the method, set 3 was run once at the end and not tuned on):

| set | solver status ok / implausible / not_converged | F02 | F03 | F04 | F06 | all 8 gates |
| --- | --- | --- | --- | --- | --- | --- |
| 0, main | 7 / 9 / 4 | 13 | 8 | 7 | 8 | 3 |
| 0, C6b | 20 / 0 / 0 | 18 | 11 | 20 | 20 | 11 (gains 8, regressions 0) |
| 1, main | 8 / 8 / 4 | 17 | 4 | 8 | 9 | 1 |
| 1, C6b | 15 / 1 / 4 | 18 | 6 | 15 | 19 | 5 (gains 4, regressions 0) |
| 2, main | 11 / 8 / 1 | 15 | 5 | 11 | 11 | 3 |
| 2, C6b | 18 / 0 / 2 | 15 | 7 | 18 | 20 | 4 (gains 2, regressions 1: seed 15) |
| 3 (held out), main | 11 / 6 / 3 | 14 | 4 | 11 | 13 | 1 |
| 3 (held out), C6b | 20 / 0 / 0 | 17 | 7 | 20 | 20 | 6 (gains 5, regressions 0) |

- The benefit is at solver level: `ok`, F04 and F06 rise on every set. The all-gates gain is smaller on the other
  sets than on set 0 because F03 (a sole 5-10 mm below the floor) still fails on 13-14 of 20 candidates on sets 1-3.
  Every remaining F03 failure sits on the left foot one sample before its contact flag turns on (item 1a of #53).
- F06 limits are relative to the input, and the perturbed input is part of what this change alters. Counts of
  all-gates passes over sets 0-3 by the origin of the F06 limit: the PR's own input 26, the main input 25 (robust
  count). Set 3 seed 15 passes F06 only through the input-relative limit (elbow_left 682.7 at this head against 530.5
  with the limit taken from the main input and 510.9 from the base clip). With the limit taken from the base clip
  (strictest, all gates) main has 5 (3 + 0 + 2 + 0), the first version of this change (0a69325) 21 (10 + 2 + 4 + 5) and
  this head 20 (9 + 2 + 4 + 5); the main-input limit gives 8 / 25 / 25 and the own-input limit 8 / 26 / 26. This head
  loses these under the base-clip limit: set 0 seeds 3 (634.8) and 19 (588.4), set 1 seeds 1 (783.1), 8 (815.5) and
  19 (641.2), set 3 seed 15 (682.7); peak elbow accelerations in rad/s^2.
- Gate-level regressions against main, all of them at this head (a gate that passed on main and does not pass now):
  F02 on set 0 seeds 1 and 12, set 1 seed 3, set 2 seeds 3, 15 and 19, set 3 seeds 14 and 19 (CoP outside the
  support 2-4 % on main, 5.2-11.3 % now, limit 5 %); F04 on set 2 seed 10 (ok -> not_converged). Only set 2
  seed 15 also loses the all-gates verdict. New regression against main from the arm composition: F02 on set 2
  seed 19 rose from 4.36 % (first version) to 11.29 % (main 2.87 %); it is deterministic, the candidate solved
  alone gives the same value, so it is not a batch effect. The arm composition moves F02 per candidate in both
  directions (set 2 seed 19 4.36 -> 11.29 %, set 3 seed 13 4.79 -> 2.36 %, set 3 seed 0 1.95 -> 3.16 %); F02
  passes are 68 -> 68 over sets 0-3 (18 / 18 / 15 / 17 against 18 / 17 / 16 / 17).
- Ablation of six F02 regressions of the first version, measured on 0a69325 (not repeated on this head; one
  candidate each, F02 as shipped / with `crouch = 1.0` / with `arm_phase = 0`): set 0 seed 1 5.19 / 7.31 / 5.45 %,
  seed 12 5.21 / 2.81 / 5.20 %; set 1 seed 3 6.52 / 6.67 / 5.35 %, seed 7 5.08 / 4.38 / 4.04 %; set 2 seed 3
  8.86 / 2.45 / 2.22 %, seed 15 9.97 / 2.35 / 9.01 %. Four of the six pass without the crouch (seed 3 of set 2 also
  without the arm delay); set 0 seed 1 and set 1 seed 3 do not depend on it and were not traced further. Set 1
  seed 7 (and set 3 seed 3) no longer regress at this head.
- The inputs still pull in stance, at this head: 17 of 20 on set 0 (worst -0.980 BW, main 19 of 20, -1.882 BW), 17 on
  set 1 (worst -0.859), 18 on set 2 (worst -0.765), 12 on set 3 (worst -1.353). The three roots reduce the pull, they
  do not remove it; the solver removes most of the rest (worst output stance Fz -0.040 BW on set 0).
- Effective perturbation: the C2 crouch envelopes (60-sample ramps in an 86-sample pad) give a mean stance weight of
  0.43 inside the windows (0.71 with the old 30-sample raised cosine; 0.30 inside one 86-sample pad on its own) and
  42 samples at full weight (244 before);
  `arm_phase` reaches its full delay after 80 samples (30 before). A crouch of the old strength was measured and
  costs the solver more than it gains (table below).

Crouch strength against solver acceptance (sets 0-2 are the tuning sets; the sets each attempt was measured on are named):

| attempt | result |
| --- | --- |
| stance and window ramps 60 / 60 (shipped) | set 0: 20 / 0 / 0, all gates 11; sets 1 and 2: 5 and 4 |
| ramps 30 / 30 (the old ramp length, strength 0.71; sets 0 and 2, set 1 not finished) | set 0: ok 9 (was 20), all gates 6; set 2: ok 12, all gates 2; set 1 not finished |
| stance ramp 30, window ramp 60 (strength 0.65; set 0 only) | set 0: ok 14, F04 14, all gates 8 |
| ramps 60 / 60 with the crouch amplitude x1.65 (old mean strength; set 0 only) | set 0: ok 15, F03 4 (was 11), all gates 3 |
| seed 15 of set 2 alone (one candidate), ramps 30/60, 60/30, 45/45 | F02 8.9-9.3 % FAIL in every variant (not_converged in all three); only the x1.65 amplitude passes it (4.1 %), and then the lane loses |

So the held-out gain is limited by two things that this generator cannot change: the solver does not accept a
crouch of the old strength (it needs gentle 60-sample ramps, which cap the strength), and F03 on the left foot.

Round 2: one jerk-limited profile per pad instead of the product of two ramps, and the arm delay as a composition.
In an 86-sample pad the product of two 60-sample smootherstep ramps reaches a mean weight of only 0.30 (peak
0.74, max |w''| 3.4e-3, max |w'''| 3.2e-4). A linear program over the sampled weight under the same two
bounds (value, slope and curvature zero at both ends) reaches 0.43, so the product leaves a third of the
smoothness budget unused. Two profiles with the same bounds were built and measured on the same fast lane (the
stance gaps between two flights kept the two-ramp product in both; the reference is the shipped envelope,
`crouch_blend = 60`):

| variant | mean weight in a pad / over the windows of the 80 fast-lane inputs | solver result |
| --- | --- | --- |
| shipped product of two ramps | 0.30 / 0.435 | sets 0-2 all gates 11 / 5 / 4 |
| 1: symmetric double-S bump (`w''` piecewise linear, jerk `J`, acceleration `A` taken from the product; Biagiotti and Melchiorri 2008, sec. 3.4), scaled to peak 1 | 0.44 / 0.491 | set 0 only (stopped there, the acceptance rule was already broken): ok 16, implausible 1, not_converged 3 (20 / 0 / 0), all gates 6 (11; five passes lost: seeds 0, 3, 13, 17, 19), F02 15 (18), F03 8 (11), F04 16 (20) |
| 2: rest-to-rest double-S (rise to the largest height the pad allows, hold, fall; same `A` and `J`) | 0.39 (peak 0.78) / 0.460 | set 0: ok 19, all gates 11 (same set), F02 20 (18), F03 11 (11), F04 19 (20); set 1: ok 17 (15), all gates 5 (same set), F02 18 (17), F03 6 (6); set 2: ok 17 (18), all gates 4 but not the same four: seed 6 is lost (F03 -5.16 mm against the -5.0 mm limit, -4.90 mm with the product) and seed 8 is gained (F02 4.96 % instead of 6.07 %), F03 6 (7) |

Variant 2 lost an all-gates pass that the product has, so by the acceptance rule (no all-gates pass lost on sets 0-2)
neither profile was adopted, and set 3 was not run for them. The mean weight over the windows rises by 5.7 %
(variant 2) and 13 % (variant 1), and the F03 and all-gates results move in the direction of the earlier amplitude
and ramp-length attempts: a stronger crouch costs left-foot F03 and solver acceptance. A parallel read-only analysis
of the F03 failures (C6a pre-analysis, not independently verified here) names the same mechanism: the failures with
`crouch > 1` come from a left ankle that already sits at its -50 deg limit in the base clip, which sinks the left
foot when the solved root drops. F03 failures per set (of 20), main / shipped / variant 2: set 0 12 / 9 / 9, set 1
16 / 14 / 14, set 2 15 / 13 / 14 (variant 1, set 0: 12).

Arm delay composition (`tau_arm(t) = tau(t - a * ww(t))` instead of `tau(t) - a * ww(t)`), measured on the shipped
crouch envelope against the previous head (0a69325): sets 0-2 give the same all-gates sets (11 / 5 / 4) and the same
F03 counts (11 / 6 / 7 passes). F02 moves per candidate in both directions: set 2 seed 19 4.36 -> 11.29 % (a new gate
regression against main, 2.87 %; deterministic, the candidate solved alone gives the same value), set 3 seed 13
4.79 -> 2.36 %, set 3 seed 0 1.95 -> 3.16 %; F02 passes over sets 0-3 are 68 -> 68 (18 / 18 / 15 / 17 against
18 / 17 / 16 / 17). Held-out set 3 (run once): all gates 6 (same set), F04 20 (19). The q arrays differ from the
first version only in the arm columns (flags and q_feet bit-identical; 80 of 80 candidates, max 0.160 rad). The
refusals of the offset form disappear: 0 of 1000 fast-lane draws (4 before), and the smallest step of `tau_arm` on
the six refused corners of the default axes grid is 0.26-0.28 (the offset form went down to -0.12).
F06 caveat: set 3 seed 15 passes F06 only through the input-relative limit (elbow_left 682.7 against 530.5 with
the limit taken from the main input and 510.9 from the base clip), so the robust all-gates total over sets 0-3 is
25 (F06 limit from the main input), not 26. With the limit taken from the base clip the arm composition has 20
against 21 for the previous head and 5 for main: set 0 seed 19 (elbow_left peak acceleration 588 against 491
rad/s^2; base limit 511, main limit 767).

## Stance contact (C6a)

Measured on 07c75d0 (fast-lane seeds 0-3): 36 of 60 candidates of sets 0-2 failed F03. Two regimes, one common root.

- **Common root: the base clip sinks into the floor.** The flagged sole of the keys46 base is below the floor
  (left foot: -24.7 mm before its landing flag, -14.9 mm at the flag, -5 mm still 14 samples later). The solver
  tracks the stance-foot pose of the candidate, so every output, the passing reference included, keeps the flagged
  stance foot about 15.8-17.4 mm under the floor; F03 only sees the unflagged samples next to it. The number was
  not measured before: `run.json` now carries `stance_penetration` (deepest flagged sole below the floor over the
  judged span, input and output: `{max_m, sample, foot}`; `null` when no flagged sample was measured, never 0).
  It is a measurement, not a gate: F03 still judges the unflagged samples only, so a flagged sole that sinks more
  than F03's own 5 mm tolerance is recorded in `run.json` but does not change any gate verdict or the overall result
  (a WARN-only gate for it is a separate follow-up, since added as F07). No gate, threshold or tolerance changed.
- **Regime A (crouch > 1).** Deeper knees and hips need more ankle dorsiflexion to keep the foot flat. The base left
  ankle is within 0.03-0.06 rad of its -50 deg limit for ~110 samples; the scaled ankle is clamped while knee and hip
  keep deepening, the input holds a foot that is not flat, and the solved foot tips onto its toes and sinks.
  Measured: `crouch = 1` fixes 7 of 7 failing seeds, a root-height compensation of the input fixes 0 of 7 (the
  pelvis height of the output follows from the stance feet and the joint angles, not from the input root height),
  loosening the ankle limit fixes 2 of 7, tightening it at `crouch = 1` creates 5 of 5 failures.
- **Regime B (window end).** The samples after a solve window are frozen at the base. The last window ends 90 samples
  after the last flight; the left foot of the base is still 5 mm below the floor 14 samples after its landing flag
  (flag sample 1089), so a window that ends right behind it leaves no room to lift the foot: the unflagged samples
  before the landing sink to -5 .. -7 mm. `takeoff_shift = 0` fixes 5 of 5 (the window ends later).

What was done (all in the generator; the solver, its rows, the gates and the reference solve are untouched):

1. **Contact-aware stance targets** (`contact.floor_lift`, `perturb(feet=...)`): the stance-foot target of every
   flagged, solver-free sample is raised by the depth of its sole below the floor (a root height offset of `q_feet`;
   the foot orientation is unchanged), so the target rests on the floor. The unflagged samples are not constrained
   by the target. Contact-aware retargeting in the sense of the footskate clean-up literature (Kovar, Schreiner and
   Gleicher 2002: keep the planted foot at a consistent place; here the clip's own plant height is the error).
2. **Limit-aware crouch** (`warp.limit_aware_gain`): the crouch envelope is multiplied by a gain in [0, 1] that keeps
   every crouch dof `crouch_margin = 0.03` rad inside its range (the margin the base keeps at `crouch = 1`: 0.029-0.036
   rad; the solver's soft limit band is 0.005 rad), eroded over `crouch_radius = 40` samples and Gaussian-smoothed
   (sigma 10, support 40), so it is smooth and never above the raw gain. A first version with a plain
   `smoothmin` cap made the input implausible (input stance Fz down to -9.8 BW, 2 of 3 seeds `implausible`).
3. **Window pad of the generator** (`generate.pad_rule`, computed from the base clip; keys46 gives 0.23 s; update
   2026-12-03: until then the value was the hand-set constant `CANDIDATE_PAD_S = 0.23`, now removed): candidates are
   solved with `pad_s >= rule` (`FlightGenerator` replaces the config's `pad_s` by the larger of the two, `max(cfg.pad_s,
   rule)`, and records the rule in `run.json` as `pad_rule`: `s_end`, `pad_samples`, `pad_s`, `margin`, `satisfiable`,
   `reason`). Where the rule does not apply (no sunk sole after the last flight, a sunk run that reaches the last
   sample, or no pad that satisfies it inside the record) it is 0.0 and the config stands, with the reason recorded.
   Value and margin are unchanged (M = 20, no headroom: a change needs new pre-registered held-out sets). `solve_batch` with the config as given, the
   reference solve, is not changed. The value comes from a rule fixed before any gate sweep (next paragraph), not
   from the gate counts. A first version used 0.2; the round-1 audit found that 0.2 -> 0.22 alone moves set 0
   from 15 of 20 to 20 of 20 all-gates passes (five seeds change sides), i.e. 0.2 sat on a fragile edge.

   **Pad rule** (pre-registered, `S_end` and the corners are measured on the base clip and the axis ranges, no gate
   is involved): `S_end` is the last sample of the first contiguous run of samples after the last base flight whose
   lowest sole point is below -1 mm (keys46: samples 1045..1114, the left flag is at 1089). A candidate window is
   `[lo, hi]`; the solver moves the samples up to `hi - edge`, and the C2 envelopes start `inset` samples earlier. The
   rule asks that for every corner of the fast-lane envelope (`takeoff_shift` +-20 x `flight_scale` 0.85 / 1.15; the
   landing edge is monotone in both) `hi - edge - inset - S_end >= 20` samples (one 30 fps frame). That needs
   133 samples (0.2217 s); rounded up to the 0.01 s grid: 0.23 s (slack 25 samples; 0.22 has 19, 0.20 has 7). The
   number 20 is an assumption of the rule, stated before the sweep and not varied afterwards. Stability of the
   verdicts around the chosen value is reported in the table below; if it is not stable the text says so.

   Correction of Amendment 1 (2026-12-03): the amendment of the pre-registered plan (the "first contiguous run"
   definition, written before any sweep) said that the unamended definition (the last sunk sample after the last
   flight, here sample 1429 of an unrelated later episode on 1366..1429) "would give a pad of 0.44 s". That number
   is wrong: the unamended `S_end = 1429` needs 448 samples, 0.75 s (`test_keys46_unamended_s_end_needs_075_not_044`).
   The amendment does not change the shipped value, but it shortened the pad by more than the text said.

Measured results (fast lane, `fast_lane_params(20, seed)`, 07c75d0 against this head with `CANDIDATE_PAD_S = 0.23`; every
gate counted over 20, all gates = F01-F06, C33, C35, F06 limit from the candidate's own input). The pad was fixed by the
rule above before the sweep; sets 0-2 were used for the pad sweep (stability report only), sets 4 and 5 are held out
(new rng seeds, run once on the frozen code), set 3 was the held-out set of the first version and is only secondary now.

| set | ok / impl. / not conv. | F02 | F03 | F04 | F06 | all gates | lost vs main | gained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 20/0/0 -> 20/0/0 | 18 -> 20 | 11 -> 20 | 20 -> 20 | 20 -> 20 | 11 -> 20 | none | 9 |
| 1 | 15/1/4 -> 20/0/0 | 18 -> 20 | 6 -> 20 | 15 -> 20 | 19 -> 20 | 5 -> 20 | none | 15 |
| 2 | 18/0/2 -> 19/0/1 | 15 -> 19 | 7 -> 20 | 18 -> 19 | 20 -> 20 | 4 -> 19 | none | 15 |
| 3 (secondary) | 20/0/0 -> 20/0/0 | 17 -> 20 | 7 -> 20 | 20 -> 20 | 20 -> 20 | 6 -> 20 | none | 14 |
| 4 (held out) | 18/0/2 -> 20/0/0 | 19 -> 19 | 7 -> 20 | 18 -> 20 | 18 -> 20 | 6 -> 19 | none | 13 |
| 5 (held out) | 15/0/5 -> 19/0/1 | 16 -> 20 | 10 -> 20 | 15 -> 19 | 19 -> 20 | 8 -> 19 | none | 11 |

F01, F05, C33, C35: 20/20 on every set. F03 fails main -> this head: sets 0-3 9, 14, 13, 13 -> 0; held-out sets 4 and 5
13 and 10 -> 0 (23 of 40 -> 0).

Held-out sets 4 and 5 (one run each of the frozen code, 07c75d0 run beside it, same worker split): 40 candidates, all
gates 14 -> 38, lost 0, gained 24. Failures of the head: set 4 seed 1 (F02 9.9 %, status ok), set 5 seed 1 (F04, status
`not_converged`; main also fails F04 there). No other gate fails; no `implausible`.

Pad sweep (sets 0-2, 60 candidates per pad, all-gates passes; the 0.01 s grid 0.20-0.26 plus 0.18 and 0.30; 0.19, 0.27-0.29
were not run):

| pad (s) | set 0 | set 1 | set 2 | total |
| --- | --- | --- | --- | --- |
| 0.18 | 13 | 18 | 15 | 46 |
| 0.20 (first version) | 15 | 19 | 17 | 51 |
| 0.21 | 18 | 19 | 18 | 55 |
| 0.22 | 20 | 19 | 18 | 57 |
| **0.23 (rule)** | 20 | 20 | 19 | 59 |
| 0.24 | 20 | 20 | 19 | 59 |
| 0.25 | 20 | 20 | 19 | 59 |
| 0.26 | 20 | 20 | 19 | 59 |
| 0.30 | 20 | 20 | 20 | 60 |

Stability, stated before the sweep: strict-stable means identical per-seed verdicts at pad -0.01, pad, pad +0.01. The
verdicts are identical on all 60 candidates at 0.23, 0.24, 0.25 and 0.26 (0.30 differs on one seed, set 2 seed 2, which passes there): 0.24 and 0.25 are strict-stable, and the rule value 0.23 is
the lower edge of that band 0.23-0.26: 0.22 differs from it on two seeds (set 1 seed 4 and set 2 seed 10 fail at 0.20-0.22 and pass at
0.23-0.25), so 0.23 itself is NOT strict-stable (its lower neighbour flips), it is count-stable (per-set counts differ by
<= 1 and none is below main). Below the band the verdicts keep moving with the pad: 0.20 vs 0.23 differs on 8 candidates
(set 0 seeds 1, 3, 5, 16, 17; set 1 seed 4; set 2 seeds 10, 19), 0.21 vs 0.23 on 4. The rule asks for 133 samples
(0.2217 s); 0.22 has 132 and sits one sample short, which matches where the verdicts stop moving, but that is an
observation on 60 candidates of one clip, not a proof.

- Lost all-gates passes of the first version (pad 0.20, set 0 seeds 3, 5, 17): they pass at 0.23 (F06 `dof_accel` of seed 3
  and F02 of seeds 5 and 17 depended on the window end; the lift alone and the pad alone move F02 of these seeds in both
  directions, issue #74 items 3-5).
- Stance-foot sinking (`stance_penetration.output`, mm, median main -> this head): 15.6 -> 5.0 (set 0), 15.8 -> 5.2 (set 1),
  16.1 -> 5.3 (set 2), 15.4 -> 5.0 (set 3); the largest 17.4 -> 6.4 (sets 0-2). **Correction of the first text**
  ("what is left sits at the frozen window edges" was wrong): over sets 0-2 (60 candidates) the deepest flagged sole of the
  output is on a sample the solver may move in 60 of 60 cases (median 5.2, largest 6.4 mm, 35 of 60 deeper than F03's own
  5 mm), where the lifted stance target is at floor level; the round-1 audit measured the foot body 3.3-5.9 mm below its
  target there (a tracking gap of the solver on free samples; tilt <= 1.8 deg, ankle 0.4-0.8 rad from its limit; the
  cause is not measured: hypothesis, the CoM / posture terms follow the unlifted input). The frozen samples (base values)
  add a second, smaller part: the flagged sole there is at most 3.4 mm below the floor (right foot, sample 1394). This
  sinking is measured in `run.json`; update 2026-12-03: gate F07 now judges it, WARN only (below). Re-evaluated on the
  stored run outputs of these sets (no new solve): held-out set 4, 15 of 20 candidates are WARN (largest 6.2 mm), held-out
  set 5, 11 of 20 (6.5 mm), sets 0-2, 35 of 60 (6.4 mm); the number of candidates without any WARN or FAIL falls from
  19, 19 and 59 to 4, 8 and 24. No candidate is FAIL because of F07 and none is NOTM.
- keys46 r1, the reference: `solve_batch` with the config as given is not touched; the solved `q` is bit-identical to 07c75d0
  (max difference 0.0) and the perturbation identity is exact.

## Measurements after PR #69 (issue #74 items 2 - 5; fast lane sets 0 - 3, keys46 r1, CPU)

Measured at the head of this change (main c33d5c1 plus this PR; 85 commits after PR #69's merge 07c75d0, among them the
stance-contact work C6a), `fast_lane_params(20, seed)` for seeds 0 - 3, the generator's own pad rule (0.23 s).
Solver status over the 80 candidates: 79 `ok`, 1 `not_converged` (set 2 index 2, F02 9.33 %, not on the issue's list).

- **Item 2, F06 limit reference** (all of F01 - F06, C33, C35 PASS; F07 is WARN-only and not counted; per set 0 / 1 / 2 / 3):
  limit from the candidate's own input 20 / 20 / 19 / 20 = **79**; from the unperturbed base clip 18 / 17 / 19 / 18 =
  **72**; from the input the generator of main before PR #69 (e24c838) makes for the same parameters 20 / 20 / 19 / 20
  = **79**. At PR #69 the same three counts were 26 / 20 / 25 (own / base / main input). The reference is still the
  owner's decision in #53 item 2; this only reports the counts. With F07 required to PASS as well the head has 9 + 7 +
  8 + 11 = 35 candidates.
- **Items 3 and 4, F02 of the listed candidates** (percent of stance samples with the CoP more than 20 mm out of the
  support polygon; limit 5; pre69 = e24c838, pr69 = 07c75d0 as in the issue, head = this change):

  | candidate | pre69 | pr69 | head |
  | --- | ---: | ---: | ---: |
  | set 0 seed 1 | 2.36 (implausible) | 5.28 | 3.53 |
  | set 0 seed 12 | 2.09 (implausible) | 5.21 | 4.25 |
  | set 1 seed 3 | 3.84 (not converged) | 6.06 | 3.08 |
  | set 2 seed 3 | 3.06 | 8.42 | 2.32 |
  | set 2 seed 10 | 5.29 | 5.32 (not converged) | 4.19 |
  | set 2 seed 15 | 1.83 | 10.06 | 1.55 |
  | set 2 seed 19 | 2.87 (implausible) | 11.29 | 2.18 |
  | set 3 seed 13 | 1.86 | 2.36 | 3.01 |
  | set 3 seed 14 | 3.25 | 5.51 | 2.19 |
  | set 3 seed 19 | 3.64 | 6.96 | 1.85 |

  The pr69 column reproduces the issue's numbers (set 2 seed 19 11.29, set 3 seed 13 2.36, set 3 seed 19 6.96).
  At the head every listed candidate passes F02, and every one except set 3 seed 13 is below its pre69 value where the
  pre69 candidate was `ok`; set 3 seed 13 is 3.01 against 1.86 (both pass). The regressions of PR #69 are therefore
  not present at the head; they were not traced to one change (85 commits lie between).
- **Item 3, arm delay and F02** (head, one candidate solved alone with the arm delay and with `arm_phase` 0;
  angular-momentum rate about the CoM from `H(q) v`, arms alone versus the whole body). F02: set 2 seed 19 2.18 %
  (25 of 1146 samples) with the delay, 1.56 % (18 of 1154) without; set 3 seed 13 3.01 % (34 of 1128) against
  2.74 % (31 of 1130). The CoP shift the arms alone cause, `Ld_arm / Fz`, at the stance samples with the CoP out:

  | candidate | run | outside samples | mean shift mm | median shift mm | n >= 20 mm | median Fz BW |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | set 2 seed 19 | delay 16 | 25 | 25.6 | 5.6 | 9 | 0.55 |
  | set 2 seed 19 | no delay | 18 | 27.9 | 25.0 | 10 | 0.54 |
  | set 3 seed 13 | delay -17 | 34 | 25.1 | 10.8 | 11 | 0.83 |
  | set 3 seed 13 | no delay | 31 | 18.2 | 7.7 | 7 | 1.13 |

  The arms contribute about 20 - 28 mm at the low-force samples in both runs (the with-delay mean is carried by a few
  samples: medians 5.6 and 10.8 mm), so this trace does not show why the delay adds 7 and 3 outside samples. The
  cause of the delay's effect on F02 is not established at the head, and the +6.9 point effect seen at PR #69 does
  not reproduce (the head effect is +0.6 and +0.3 points). Peak horizontal angular-momentum rate of the arms is
  131 - 137 N m of 898 - 994 N m for the whole body; the arm peak acceleration is 294 -> 358 rad/s^2 (set 2 seed 19).
- **Item 5, batch dependence**: the issue's F02 5.19 % / 5.48 % spread for set 0 seed 1 was not reproduced, and its
  cause is not established. At 07c75d0 (PR #69's merge) the candidate has F02 5.2783 % alone and 5.2783 % in a batch of
  four (neither is 5.19 or 5.48); a batch of 5 and a batch of 7 (the 4-worker and 3-worker cuts) were started but
  killed unfinished after about an hour because the machine was starved, so other cuts at that commit are untested. On main
  (c33d5c1, without this change) the candidate has F02 3.5262206 % alone and in each of four batch compositions
  (max |dq| 1.6e-8 / 3.6e-8); the head lane run (with this change, one batched run) gives 3.5262206 % as well, so
  the change does not move this result. A solo-versus-batch check of the real model with the change is not done. The spread may have come from a different index, config or commit than the ones
  re-run here. What was measured and fixed is the batch dependence of the solver itself (toy model: one candidate
  differed by 3.4e-12 before, 0.0 after; see the batch API section above), which is bit-identical across batch
  compositions after the change.


## Follow-ups

- The studio `audit_kink.py` reads a clip, not a `Reference600`: on a solver output the studio side reports C35
  NOTM (`KeyError: 't'`). The C35 verdicts above are the engine's `physanim.kinks`. An adapter belongs to the
  studio integration (C7).
- Vertical CoM stance-pad planning (issue #53 item 1a; see the fast-lane table above) remains a separate follow-up.
- Generator-side input pull (issue #53 item 1b) is reduced in `warp.py` + `generate.py` with no changes to solver or
  gate thresholds, not removed: see the fast-lane table below for what is left. An optional generator-side input
  plausibility screen remains a separate diagnostic enhancement.
