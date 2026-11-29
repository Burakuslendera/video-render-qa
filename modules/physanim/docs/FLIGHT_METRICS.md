# Flight metrics (`physanim.flight_metrics`)

A feasibility extension for motions with flight phases (jumps, running). It measures a 600 Hz motion
(`Reference600` or a tracker record's `qpos` / `qvel`) against what free fall allows: while no foot is flagged,
the CoM is ballistic and the angular momentum about the CoM is constant. It only measures; it does not repair.

API: `flight_metrics(model, q, qvel, air, ...)`, `flight_metrics_from_reference(model, ref)`, `air_mask(flags)`,
`phases_from_mask`, `check_limits(metrics, limits)`. Bad input raises `FlightError` (callers report NOTM).
No scipy: `mj_kinematics`, `mj_comPos` and `mj_angmomMat` give the angular momentum about the subtree CoM.

| metric | definition | unit | provisional limit [T] |
| --- | --- | --- | --- |
| airborne phase | maximal run of samples with no foot flagged, >= 6 samples; open at sample 0 / last sample | | |
| `L` | angular momentum of the whole body about its CoM (world frame), `dL_max_xyz`, `dL_end_xyz` per phase | N m s | |
| `air_moment_resid` | max `\|dL/dt\|`, central difference over the phase interior (`edge` samples left out at both ends, default 1) | N m, BW m | 0.10 BW m |
| `com_accel_dev` | `\|a_fit - g\|` of a free-acceleration CoM fit over the interior (J2) | m/s^2 | 0.5 |
| `com_fit_resid` | largest CoM distance from the fixed-gravity fit | m | 0.002 |
| `takeoff_timing_err` | flag duration minus the ballistic flight time from the fitted take-off velocity to the CoM height of the landing sample (J7) | s | 1/600 |
| `limit_exceed_samples` | samples with a hinge beyond its range (J8) | count | 0 |
| `inverse_moment_resid` | instantaneous moment about the CoM from `mj_inverse` with the given `qacc` (needs `qacc`), same interior as the residual (honours `edge`); differs from the fd residual when `qacc` is not the grid derivative of `qvel` (keys46 r1: 901 vs 871 N m) | N m | |

Notes and limits:

* All limits are provisional and uncalibrated. `edge` is the plan's "landing slope allowance": an interpretation,
  not a measured rule. The tracker's stance flags sit about half a key (10 samples) after the authored key
  (REFERENCE600.md, "Events"), so a residual that is large only in the first / last samples of a phase points at
  the flag edge, not at the flight itself.
* The timing metric is blind to a flag edge that moves along the true parabola (the landing height is read from
  the landing sample itself). It catches a flight whose duration and velocity disagree (e.g. a slowed-down clip),
  not a landing flag that is merely early.
* The racket-peak check of the plan is not part of this module (gate C36).
* A phase that cannot be measured is never dropped from the aggregate: a closed phase with no ballistic flight time
  (landing above what the fitted CoM can reach) is counted in `timing_unmeasured`, a phase with an interior shorter
  than 3 samples in `phases_unmeasured`; `check_limits` then returns `ok = None` (not measured) for the affected rows
  unless a limit already failed.
* `edge` leaves samples out of the residual: with `edge` >= 5 a 2-sample push at the start of a flight is not seen
  (audit 2026-11-29). The gate uses `edge = 1`; a larger value must come with an edge-independent check such as
  `dL_end_xyz`. `mj_inverse` (with `qacc`) is used for the optional instantaneous residual only.
