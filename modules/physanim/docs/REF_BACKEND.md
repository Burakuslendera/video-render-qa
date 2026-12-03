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
`PHYSANIM_REF_SHADOW_OUT` (scratch folder; with `shadow` the engine hook also writes `shadow_ref_report_<clip>.json` there).

## Gates (`SH01`-`SH11`)

Not measured is `NOTM`, never a pass: no binary, a timeout, a `dt` other than 1/600, a missing joint range or model, a
continuity value that is `null` (no junction), a clip whose rigid spans were not sent to the sampler.

| id | what | FAIL | observation (WARN) |
| --- | --- | --- | --- |
| SH01 | the sampler ran and the result is from `mjbx-sample` with `hermite_<rule>+kks` | `SampleError`, wrong `meta.source` / `meta.spline` | |
| SH02 | valid `Reference600`: finite, unit quaternions (1e-6), hemisphere (consecutive dot >= 0), `validate()` | any violation | |
| SH03 | key nodes reproduced (position, hinges, root rotation as geodesic angle) | > 1e-12 | |
| SH04 | `c0` / `c1` jumps of the Rust curve from its own report | c0 > 1e-12, c1 > 1e-9 | `null` is NOTM |
| SH05 | strict spans copied exactly | > 1e-12 | rigid spans present but not sent: NOTM |
| SH06 | curve difference to the old code (root position mm, rotation deg, hinge q / v / a; clamped samples separate) | identical to the old code on a curved clip (self comparison) | root pos > 15 mm, rotation > 2 deg, hinge q > 3 deg |
| SH07 | `zero_clamped`: Rust velocity and acceleration are 0 where clamped, root never clamped | violation | per-hinge clamp count differs from the old code |
| SH08 | `com_accel_kink` (C35 metric) of Rust vs old code, needs a model | Rust `dv` / `spike` above the limit while the old code is below it | Rust above a limit |
| SH10 | wall time of the Rust call | | > 500 ms (one process start per clip) |
| SH11 | the old code's arrays are byte-identical before and after (sha256) | any change | |

The two backends are not bit-equal by design (global C2 spline vs local C1 Hermite, analytic rotation acceleration,
strict spans, `zero_clamped`); SH06 measures the difference, it does not expect zero. Thresholds marked provisional in the
plan are observation limits, not calibrated acceptance values. A hinge without a range is sent with +-1e9 rad (JSON has no
infinity) and listed in the report context; one such hinge never removes the other hinges' ranges.

Not in M1-M2: switching the default (M3-M4), moving the old code to `_eski/`, the C33 flight metrics per rule, the PyO3
wheel (package D6; `call_sample` is the one function it replaces), recorded key velocities for the `qvel` rule (a clip
has none: NOTM).
