# CoM acceleration kink metric (`physanim.kinks`)

Single source of the measurement behind studio gate C35 and the later `mjbx check X08`. A Rust port must match
`tests/golden/kinks_golden.json` to 1e-9 (absolute); `tests/make_kinks_golden.py` regenerates it and
`tests/test_kinks.py` checks the Python code, an independent loop implementation and the file against each other.
The thresholds are calibrated by `tests/calibrate_kinks.py` (see "Calibration").

## What it measures

In free flight the whole-body centre of mass (CoM) is ballistic: acceleration `(0, 0, -g)`. A 600 Hz reference
built by splining sparse (30 fps) keys rings at the flight boundaries, and a key that sits a few millimetres off
rings in the whole flight. Both show up as CoM acceleration that is not ballistic. Three terms are measured inside
the flights, each with its frame. It is a reference-quality check; it does not replace the air-moment / force
residuals of `feasibility`.

## Definition

Input: CoM `c[k]` (n, 3), k = 0..n-1, on the 600 Hz grid; stance flags (n, F) (True = foot down, the
`Reference600.contact_flags` meaning). Parameters (defaults): `rate_hz` 600, `gravity` 9.81, `median_win` 5
(`h` = 2), `min_flight` 12 samples, `edge_guard` 13 samples, `threshold` 6.0 m/s^2, `dv_threshold` 0.3 m/s,
`spike_threshold` 0.5 m/s. World z is up. `bal = (0, 0, -g)`.

1. `a[k] = (c[k+1] - 2 c[k] + c[k-1]) * rate_hz^2`, k = 1..n-2; `NaN` at k = 0 and k = n-1.
2. `m[k]` = component-wise median of `a[k-h .. k+h]`; `NaN` unless all 2h+1 values are finite.
3. Flight = maximal run of samples with no foot flagged, at least `min_flight` long. The judged samples of a flight
   `k0..k1` are `k0+g .. k1-g`, `g = edge_guard` (13). Why 13: the stance flags come from 30 fps keys, so a flag
   edge sits up to half a key interval (10 samples) away from the physical take-off or landing, and the stencil and
   median window reach 3 more. A guard of 3 judged the take-off ringing of a clean hop and failed 4 of 19 take-off
   phases (5.3 to 6.6 m/s^2). A flight needs `2 g + 1` = 27 samples to have one judged sample.
4. Term `accel`: `r[k] = sqrt(mx^2 + my^2 + (mz + g)^2)` for `m[k] = (mx, my, mz)`. Value = `max r[k]` over all judged
   samples; frame = the first `k` reaching it. Per flight: start, end, peak, peak frame.
   `raw_value` / `raw_frame` repeat it with `a` instead of `m` (reported, never gated).
5. Term `dv` (m/s): `dv[k] = |sum_{i=k-h..k+h} (a[i] - bal)| / rate_hz`, the velocity change over the median window
   that ballistic flight does not explain. The median of step 2 erases a one-sample acceleration spike, which is
   exactly what a real velocity step is (3 m/s gives `accel` 0); `dv` sees it (3.0).
6. Term `spike` (m/s): `v[j] = (c[j+1] - c[j]) * rate_hz`, `spike[k] = |v[k] - median(v[k-h .. k+h])|` (per component,
   then the norm). A one-sample displacement (a 100 mm teleport gives 60 m/s) that `accel` and `dv` may miss.
7. Status: `FAIL` if any term is above its threshold (`failed` lists them, `terms` holds value / frame / threshold of
   each); `SKIP` if there is no flight; `NOTM` if some flight has no judged sample (shorter than 27 samples, or too
   close to the ends of the record); else `PASS`. A value equal to its threshold passes. A record where flights exist
   but none can be judged, and any malformed input (shape, dtype, NaN/inf, 1-2 samples, flag/CoM length mismatch,
   bad parameter, a CoM so large that the second difference overflows), raises `KinkError` (a `ValueError`); the
   caller reports NOTM. Nothing measurable is skipped silently.

Why the median: a joint clamp holds a hinge at its limit, which is a one-sample CoM velocity step (0.12 m/s on a
real serve, 37 m/s^2 in the raw second difference). The median of 5 removes anything up to 2 samples long and keeps
what lasts 3 or more; key ringing and key offsets last about 40 samples (2 key intervals). The clamp step is far
below the `dv` limit (0.12 vs 0.3).

## API

`com_trajectory(model, q, body=None)` (FK CoM of the root subtree; not body 0, which would average in static props),
`com_accel`, `running_median`, `window_sum`, `velocity`, `flight_runs`, `com_accel_kink(com, contact_flags, ...)`,
`com_accel_kink_from_q(model, q, contact_flags)` (600 Hz qpos record),
`com_accel_kink_from_reference(ref600, model)` (validates the `Reference600`, uses its `t0` and `rate_hz`).
Result: `KinkResult` (`status, value, frame, time_s, raw_value, raw_frame, threshold, terms, failed, flights,
unmeasured_flights, ...`). `value` / `frame` are the `accel` term; the other two are in `terms`.
A caller with another rate passes `rate_hz` and scales `edge_guard` (= ceil(rate / 60) + 3) and `min_flight`
(= 20 ms); the studio gate does.

## Calibration (measured; thresholds are provisional [T])

`python tests/calibrate_kinks.py` reproduces the numbers below. Clean set: 20 take-off phases of a clean ballistic
hop (the physical take-off moves one 600 Hz sample at a time across a 30 fps key interval, a different landing
phase each) put through the 30 fps spline with nearest-key stance flags (what a clip to reference conversion does),
plus 6 real clean references (optimised or ballistically authored: `c1_ballistic_r1`, `serve`, `split_step`,
`run_forward_3p3`, `shuffle_left/right_opt_k26f`).

| statistic (m/s^2) | 20 synthetic phases | 26 = + 6 real |
| --- | --- | --- |
| p50 | 1.44 | 1.44 |
| p90 | 3.07 | 3.18 |
| p95 | 3.34 | 3.81 |
| max | 3.97 (take-off phase 0) | 4.94 (serve) |

`accel` threshold = `max(p95 + 1.0, 1.2 * max)` = `max(4.81, 5.93)` = 5.93, rounded up to **6.0 m/s^2**
(about a 1.65 mm key slip). `tests/test_kinks.py::test_threshold_follows_the_documented_calibration_formula`
recomputes it.

Slip curve (one key of the spline x metres off, mid flight, every take-off phase gives the same number):

| key slip | 1.0 mm | 1.5 mm | 2.0 mm |
| --- | --- | --- | --- |
| `accel` (m/s^2) | 3.63 | 5.45 | 7.26 |
| status | PASS | PASS (margin 0.55) | FAIL (margin 1.26) |

The old acceptance "1.5 mm FAILs" no longer holds together with "every clean take-off phase passes": with edge
ringing up to 6.6 m/s^2 no threshold separated them. With the guard of 13 the acceptance is "2 mm FAILs (7.26)".

`dv` and `spike` limits: clean references stay at `dv` <= 0.062 m/s (serve), `spike` <= 0.017 m/s (serve); the
limits 0.3 and 0.5 sit 4.8 and 29 times above. The documented clamp edge (a 0.12 m/s step) gives `dv` 0.12.

Synthetic cases (0.8 s hop, flight 0.2-0.6 s):

| case | accel | dv | spike | status |
| --- | --- | --- | --- | --- |
| analytic 600 Hz, no spline | 9e-11 | 0 | 0 | PASS |
| clean, through the spline, worst of 20 phases | 3.97 | 0.033 | 0.000 | PASS, margin 2.0 |
| 2 mm key slip | 7.26 | 0.059 | 0.001 | FAIL (accel) |
| 600 Hz one-sample velocity step 0.12 m/s (clamp edge) | unchanged | 0.12 | 0.000 | PASS |
| +1.4 m/s^2 acceleration step (the documented clamp-edge bump, 22.0 vs 20.6) | 1.40 | small | 0 | PASS, margin 4.6 |
| 3 m/s velocity step in flight | 0.0 | 3.00 | 0.000 | FAIL (dv; the median erases it from accel) |
| 100 mm teleport, one sample | 0.0 | 60 | 60 | FAIL (dv, spike) |
| second flight of 20 samples next to a good flight | | | | NOTM |

## Measured on real 600 Hz references (tracker reference, athlete model, final definition)

Frame numbers are samples of the reference, which starts `pre` (default 0.5 s = 300 samples) before clip frame 0;
subtract 300 for the clip axis. All rows: enforce mode.

| reference | accel (m/s^2) | peak frame | raw | dv (m/s) | spike (m/s) | status |
| --- | --- | --- | --- | --- | --- | --- |
| `c1_ballistic_r1` (ballistic re-authored keys46) | 3.06 | 449 | 3.08 | 0.025 | 0.002 | PASS |
| serve, tennis range profile | 4.94 | 1136 | 37.2 | 0.062 | 0.017 | PASS, margin 1.06 |
| `split_step` | 0.11 | 476 | 0.12 | 0.001 | 0.000 | PASS |
| `run_forward_3p3` | 1.85 | 751 | 7.5 | 0.015 | 0.006 | PASS |
| `shuffle_left_opt_k26f` / `shuffle_right_opt_k26f` | 0.68 / 0.56 | 788 / 790 | 0.69 / 0.70 | 0.006 / 0.005 | 0.000 | PASS |
| side shuffle `keys46 r1`, hop flight (3 key frames) | 21.0 | 459 (clip sample 159) | 22.1 | 0.17 | 0.002 | FAIL (other flights 3.3, 3.8, 1.4) |
| `smash_jump` | 21.6 | 863 | 35.5 | 0.18 | 0.006 | FAIL (a 20-sample flight is not judged) |
| transition clip `rf4 r2` (the "49-89" case) | 44.1 | 1163 | 159.0 | 0.37 | 0.127 | FAIL, GROSS |

Earlier (guard 3) measurements of the same clips differ at the flight edges only: `keys46 r1` 21.0 at the same
frame, `rf4 r2` 44.2.

The "49-89 m/s^2" quoted for flight edges is the x acceleration at 30 fps key frames next to landings of the
`rf4 r2` clip, measured with two chained `numpy.gradient` calls (49.5, 89.0, -49.6, -60.9, -54.0 at five keys;
reproduced exactly). `keys46 r1` gives 17.8 in the same form (one key, the hop), 18.3 with the 3-point difference.

## Not done here (follow-ups)

Ground-phase seams and take-off/landing events (the stance flags are taken as given), the enforce decision (the
studio gate reports a FAIL as WARN until more clean references are measured), wiring into `audit.py`, shared phase
helpers with the flight metrics.
