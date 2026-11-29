# CoM acceleration kink metric (`physanim.kinks`)

Single source of the measurement behind studio gate C35 and the later `mjbx check X08`. A Rust port must match
`tests/golden/kinks_golden.json` to 1e-9 (absolute); `tests/make_kinks_golden.py` regenerates it and
`tests/test_kinks.py` checks the Python code, an independent loop implementation and the file against each other.

## What it measures

In free flight the whole-body centre of mass (CoM) is ballistic: acceleration `(0, 0, -g)`. A 600 Hz reference
built by splining sparse (30 fps) keys rings at the flight boundaries, and a key that sits a few millimetres off
rings in the whole flight. Both show up as CoM acceleration that is not ballistic. The metric is the largest such
deviation inside the flights, in m/s^2, with its frame. It is a reference-quality check; it does not replace the
air-moment / force residuals of `feasibility`.

## Definition

Input: CoM `c[k]` (n, 3), k = 0..n-1, on the 600 Hz grid; stance flags (n, F) (True = foot down, the
`Reference600.contact_flags` meaning). Parameters (defaults): `rate_hz` 600, `gravity` 9.81, `median_win` 5,
`min_flight` 12 samples, `threshold` 5.0 m/s^2. World z is up.

1. `a[k] = (c[k+1] - 2 c[k] + c[k-1]) * rate_hz^2`, k = 1..n-2; `NaN` at k = 0 and k = n-1.
2. `m[k]` = component-wise median of `a[k-h .. k+h]`, `h = (median_win - 1) / 2`; `NaN` unless all 2h+1 values are finite.
3. Flight = maximal run of samples with no foot flagged, at least `min_flight` long. The judged samples of a flight
   `k0..k1` are `k0+h+1 .. k1-h-1`: the ones whose second-difference stencils and median window lie fully inside
   the flight. (Take-off and landing step the true CoM acceleration by tens of m/s^2; the stencil of the first
   flight sample already reaches the last stance sample.)
4. `r[k] = sqrt(mx^2 + my^2 + (mz + g)^2)` for `m[k] = (mx, my, mz)`.
5. Value = `max r[k]` over all judged samples; frame = the first `k` reaching it. Per flight: start, end, peak, peak frame.
   `raw_value` / `raw_frame` repeat step 4-5 with `a` instead of `m` (reported, never gated).
6. Status: `FAIL` if value > threshold; `SKIP` if there is no flight; `NOTM` if some flight has no judged sample (too
   short for the window); else `PASS`. A record where flights exist but none can be judged, and any malformed input
   (shape, dtype, NaN/inf, 1-2 samples, flag/CoM length mismatch, bad parameter), raises `KinkError`
   (a `ValueError`); the caller reports NOTM. Nothing measurable is skipped silently.

Why the median: a joint clamp holds a hinge at its limit, which is a one-sample CoM velocity step (0.12 m/s on a
real serve, 37 m/s^2 in the raw second difference). The median of 5 removes anything up to 2 samples long and keeps
what lasts 3 or more; key ringing and key offsets last about 40 samples (2 key intervals).

## API

`com_trajectory(model, q, body=None)` (FK CoM of the root subtree; not body 0, which would average in static props),
`com_accel`, `running_median`, `flight_runs`, `com_accel_kink(com, contact_flags, ...)`,
`com_accel_kink_from_q(model, q, contact_flags)` (600 Hz qpos record),
`com_accel_kink_from_reference(ref600, model)` (validates the `Reference600`, uses its `t0`).
Result: `KinkResult` (`status, value, frame, time_s, raw_value, raw_frame, threshold, flights, unmeasured_flights, ...`).

## Calibration (measured; threshold is provisional [T])

Synthetic hop (ballistic flight 0.2-0.6 s, keys at 30 fps, 600 Hz by cubic spline):

| case | value (m/s^2) | status |
| --- | --- | --- |
| analytic 600 Hz, no spline | 9e-11 | PASS |
| through the spline, take-off acceleration step 9.81 | 3.97 (rings at the take-off key) | PASS, margin 1.03 |
| one key 0.5 mm / 1.0 mm off | 3.97 / 3.97 (below the take-off ringing) | PASS |
| one key 1.5 mm off | 5.45 (isolated bump: 5.77, closed form 4.39 d / h^2 = 5.93) | FAIL, margin 0.45 |
| 600 Hz one-sample velocity step 0.12 m/s (clamp edge) | raw 72.0, value unchanged (3.97) | PASS |
| +1.4 m/s^2 acceleration step (the documented clamp-edge bump, 22.0 vs 20.6) | 1.40 | PASS, margin 3.6 |

The threshold 5.0 sits between the spline's own take-off ringing (4.0) and a 1.5 mm key error (5.5-5.9); it is about
a 1.25 mm key error. It is provisional: real references that are fine for the tracker already sit near it (see the
measurements in the package report), so it needs calibrating against more clean references before it is a hard
production gate.

## Measured on real 600 Hz references (tracker reference, athlete model)

| reference | value (m/s^2) | peak frame (600 Hz) | raw | status |
| --- | --- | --- | --- | --- |
| side shuffle `keys46 r1`, hop flight (3 key frames) | 21.0 | 159 | 22.1 | FAIL (other 3 flights 3.6, 4.0, 1.2) |
| same shuffle, ballistic re-authored variant | 6.2 | 133 | 6.2 | FAIL (other flights <= 1.0) |
| transition clip `rf4 r2` (the "49-89" case) | 44.2 | 861 | 174.7 | FAIL |
| serve, tennis range profile, 188 clamped samples | 4.94 | 836 | 37.2 at clamp edge 820 | PASS, margin 0.06 |
| serve, default range profile, 1170 clamped samples | 14.0 | 939 | 101.3 | FAIL |

The "49-89 m/s^2" quoted for flight edges is the x acceleration at 30 fps key frames next to landings of the
`rf4 r2` clip, measured with two chained `numpy.gradient` calls (49.5, 89.0, -49.6, -60.9, -54.0 at five keys;
reproduced exactly). `keys46 r1` gives 17.8 in the same form (one key, the hop), 18.3 with the 3-point difference.
The serve sits 1.2 % under the threshold: its flight is not ballistic by 3-5 m/s^2 over the clamped stretch (the
clamp release drops it to 0.65), so the threshold cannot be tightened without failing it.
