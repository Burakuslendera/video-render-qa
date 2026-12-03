# Reference backend switch (`PHYSANIM_REF_BACKEND`), package D9, milestones M1-M2

The old Python reference code stays the only active output. This package adds a shadow run: the Rust sampler
`mjbx-sample` (through `mjbx sample`) runs next to it on copies of the same inputs and a comparison report is written.
Code: `physanim/ref_backend.py` (switch, call, comparison), hook in `physanim/feasibility.py` (`check`); the studio side
is `physics/ref_shadow.py` and the hook in `track.Reference.__init__` of channel-studio.

| `PHYSANIM_REF_BACKEND` | meaning |
| --- | --- |
| unset, `""`, `py` | the old code only. No Rust import, no subprocess, no environment variable of the Rust side read. This is the default and it does not change in M1-M2. |
| `shadow` | the old code is the output; the Rust sampler runs on copies, a report is written (`shadow-ref/1`, one `gate-result/1` per tangent rule) |
| `rust` | opt-in A/B diagnosis, scratch folder only (`PHYSANIM_REF_SHADOW_OUT`, required). The studio replaces the reference arrays with the Rust ones and refuses to write a record outside that folder. |
| anything else | `ValueError` at once; there is no fallback |

Other variables: `PHYSANIM_REF_TANGENT` (required for `shadow` / `rust`: `bessel`, `pchip`, `akima`, `qvel`, a comma list or
`all` = `bessel,pchip,akima`; every rule is reported separately), `MJBX_BIN` (the `mjbx` executable; no `PATH` search),
`PHYSANIM_REF_SHADOW_OUT` (scratch folder; with `shadow` the engine hook also writes `shadow_ref_report_<clip>_<keys digest>.json` there, the clip name reduced to `[A-Za-z0-9_.-]`), `PHYSANIM_REF_TIMEOUT_S` (one `mjbx` call, default 10 s) and `PHYSANIM_REF_BUDGET_S` (all calls of one shadow run, default 30 s). Basis of the 10 s: a call took 74-190 ms on an idle machine, 1.2-1.6 s next to other heavy jobs and 5.5 s at worst; a timeout is `NOTM`, and shadow mode can never wait minutes.

Shadow mode is diagnostic and never changes or stops the run: a malformed Rust result, an error inside the comparison, an unwritable report folder are rows or fields in the report (`SH01` FAIL, NOTM, `report_write_error`) and a line on stderr. Only a wrong `PHYSANIM_REF_*` setting raises (`ValueError`), and `rust` mode (scratch diagnosis) raises on errors.

## Gates (`SH01`-`SH11`)

Not measured is `NOTM`, never a pass: no binary, a timeout, a `dt` other than 1/600, a missing joint range or model, a
continuity value that is `null` (no junction), a clip whose rigid spans were not sent to the sampler.

| id | what | FAIL | observation (WARN) |
| --- | --- | --- | --- |
| SH01 | the sampler ran and the result is from `mjbx-sample` with `hermite_<rule>+kks` | `SampleError`, wrong `meta.source` / `meta.spline` | |
| SH02 | valid `Reference600`: finite, unit quaternions (1e-6), hemisphere (consecutive dot >= 0), `validate()` | any violation | |
| SH03 | key nodes reproduced (position, hinges, root rotation as geodesic angle) | > 1e-12 | keys off the 600 Hz grid cannot be compared: coverage < 1 is `NOTM` (coverage is reported) |
| SH04 | `c0` / `c1` jumps of the Rust curve from its own report | c0 > 1e-12, c1 > 1e-9 | `null` is NOTM |
| SH05 | strict spans copied exactly | > 1e-12 | rigid spans present but not sent: NOTM |
| SH06 | curve difference to the old code (root position mm, rotation deg, hinge q / v / a; clamped samples separate) | identical to the old code on a curved clip (self comparison) | root pos > 15 mm, rotation > 2 deg, hinge q > 3 deg; hinge v > 2 d/h, hinge a > 4 d/h^2, root v likewise (d = the position limit, h = key spacing: both curves match at the keys, so the difference vanishes at both ends of h; order-of-magnitude, fixed before measuring) |
| SH07 | `zero_clamped`: Rust velocity and acceleration are 0 where clamped, root never clamped | violation | per-hinge clamp count differs from the old code |
| SH08 | `com_accel_kink` (C35 metric) of Rust vs old code, needs a model; measured for only one of the two curves or non-finite is NOTM | Rust `dv` / `spike` above the limit while the old code is below it | Rust above a limit |
| SH09 | `qvel` / `qacc` are the derivatives of the sampler's own `q` / `qvel`: central differences against them, tolerance = round-off floor + truncation error from the local size of the next derivative (see `_g_derivs`), all-zero or non-finite derivatives, too few samples = NOTM | beyond the tolerance, all-zero on a moving curve, non-finite | |
| SH10 | wall time of the Rust call | | > 500 ms (one process start per clip) |
| SH11 | the old code's arrays are byte-identical before and after (sha256) | any change | |

The two backends are not bit-equal by design (global C2 spline vs local C1 Hermite, analytic rotation acceleration,
strict spans, `zero_clamped`); SH06 measures the difference, it does not expect zero. Thresholds marked provisional in the
plan are observation limits, not calibrated acceptance values. A hinge without a range is sent with +-1e9 rad (JSON has no
infinity) and listed in the report context; one such hinge never removes the other hinges' ranges.

SH09 basis: the central difference `(f[i+1]-f[i-1])/(2 dt)` is the mean of `f'` over the stencil and differs from
`f'(t_i)` by `dt^2/6 f'''` inside a piece; at a knot of the C1 curve it is off by `dt/4` times the jump of `q''` (found by
measurement: without this term the tolerance was exceeded exactly at the key samples). The safety factors (4, 0.5, 2) are
margins on these bounds, named in `ref_backend.py`; the real clips (keys46, P1 A/B, three rules) reach at most 0.71 of the
tolerance, while zeroed or scaled derivatives, a one-sample sign flip or a one-sample spike fail.

SH09 acceleration (package A2, issue #93): `qacc` of a Hermite piece is linear, so `qvel` is a quadratic between two knots
and three samples inside one piece give `qacc` exactly. The gate takes the knots (key times of the request, strict-span
edges, the result's key / phase-knot mask) and accepts a sample only if it matches the central difference (no knot inside
`[i-1, i+1]`) or, at a knot, either one-sided second-order difference, within round-off (1e-9 relative; measured 1e-12 on the
real keys). Root angular acceleration is not a polynomial and gets a third-difference allowance (0.34-0.41 of it on the real
clips: measured 0.343 / 0.355 / 0.413). A 1- or 2-sample shift of `qacc` and a +-2 moving average fail (before: they passed 9/9, 6/9 and 7/9), clean data
has no false FAIL at knot samples. Samples with no exact estimate (knots within two samples on both sides, strict-span
rows) keep the earlier coarse rule; `detail.acceleration_exact` / `acceleration_coarse` count them. A knot that the list
does not know is not flagged (the data is still piecewise quadratic): only the sampler's own derivative consistency is judged.

Not in M1-M2: switching the default (M3-M4), moving the old code to `_eski/`, the C33 flight metrics per rule, the PyO3
wheel (package D6; `call_sample` is the one function it replaces), recorded key velocities for the `qvel` rule (a clip
has none: NOTM).

SH09 masks (audit of PR #105): the knot list and the strict-span rows come from the REQUEST. The result's `key_mask` must contain
every on-grid key of the request and may add at most one entry per contact-flag change (the phase knots); its `strict_mask` must
equal the request's span rows; otherwise SH09 is FAIL (a forged all-True mask used to move every sample to the coarse rule and let a
shifted `qacc` pass). Samples left to the coarse rule outside the request's strict spans make SH09 at least WARN; no knot list at
all is NOTM.
