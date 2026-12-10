# Threshold Sources and Calibration Policy

Every numeric QA gate, guard, and numerical tolerance constant in this repository must declare where its number came from. Unsourced "magic numbers" are rejected by the automated meta-test (`python/tests/test_threshold_sources.py`).

## 1. Classification: `M` vs `S`

Every threshold constant belongs to exactly one of two classes:

| Class | Meaning | Default Gate Behavior | Strict Opt-In |
| --- | --- | --- | --- |
| `M` | **Measured / physical / numerical contract.** Derived from physics, published standards (for example CIE, ITF, ITU/EBU), floating-point or serialization contracts, or a frozen owner-labeled calibration set. | `FAIL` | `FAIL` |
| `S` | **Style / aesthetic / provisional `[T]`.** Visual preference, layout guard tolerance, or a provisional `[T]` bound awaiting Phase 2 calibration. Intended default `WARN`; see section 2a for where this is implemented today. | `WARN` (intended; implemented only where section 2a lists it) | `FAIL` (opt-in strict mode, e.g. `--strict-style` or strict guard mode) |

Rules:
- Do not promote an `S` threshold to `M` without a physical/standard citation or a frozen calibration measurement.
- Provisional `[T]` thresholds must be tagged `S` until calibrated.
- An `M` tag must cite something outside the repository's own tests (a standard, a physical constant, a numerical
  contract, or a frozen calibration set). A tag that only says "per the tests" or "as the test expects" is circular
  and must be `S`.
- A repeatable loudness target that is a platform convention (for example `-14 LUFS`) is `S`, not `M`; EBU R128's own
  broadcast target is `-23 LUFS`, and only its `-1 dBTP` true-peak ceiling is a standard value used here.

## 2. Mandatory Comment Tag Contract

Every threshold constant must carry a source tag matching this regular expression:

```text
threshold-source:\s*(M|S)\s*\([^)]+\)
```

Comment syntax by language:
- **Python** (`.py`): `# threshold-source: M (<citation or measurement>)` or `# threshold-source: S (provisional, agent-set YYYY-MM-DD, pending owner label; <rationale>)`
- **TypeScript** (`.ts`, `.tsx`): `// threshold-source: M (<citation or measurement>)` or `// threshold-source: S (provisional, agent-set YYYY-MM-DD, pending owner label; <rationale>)`
- **Rust** (`.rs`): `// threshold-source: M (<citation or measurement>)` or `// threshold-source: S (provisional, agent-set YYYY-MM-DD, pending owner label; <rationale>)`

Placement rule:
- The tag must appear either on the **same line** as the constant definition (inline comment) or within **up to 2 contiguous comment lines immediately above** the constant (doc comments such as Rust `///` count as comment lines).
- Do not put personal names in public repository tags.
- `S (provisional, agent-set <date>, pending owner label; ...)` means an agent chose the number and no owner
  confirmation is recorded. A tag may read `S (owner, <date>, ...)` only after the owner has confirmed that value and
  the confirmation is recorded in the repository (an issue or PR comment link in the rationale). Until then, do not
  write `owner` in a tag: it would attribute a decision nobody made. Text such as `pre-registered` or `provisional [T]`
  in the rationale marks a number taken from a pre-registered plan.

## 2a. Where `S` becomes `WARN` today

The `S` -> `WARN` policy of section 1 is **not** applied everywhere. Implemented behaviour:

| Place | `S` violation default | Strict opt-in |
| --- | --- | --- |
| `render_qa.screen_gates` S01, S02, S03, S07 | `WARN` (exit 0) | `--strict-style` (`Thresholds(strict_style=True)`) gives `FAIL` (exit 1) |
| `modules/remotion-kit` `TextFloorGuard` | `report` mode (violations logged, render continues) | `mode="throw"` or input prop `guardMode="throw"` |
| `render_qa.cut_jump`, `audio_sync`, `color_check`, `head_angle`, `grid_shimmer`, `machine`, `final_mux` (FM01 to FM03) | `FAIL` (or `NOTM`) | not available; the `S` tag only records provenance |
| `render_qa.flicker_scan` | see its own documentation | see its own documentation |
| `modules/remotion-kit` `CollisionGuard`, `EdgeGuard`, `OverflowGuard`, `RouteGuard` | `throw` (the first violating frame fails the render) | `mode="report"` softens them |
| `modules/physanim`, `modules/mjbx` | per gate and per tool; not governed by `--strict-style` (see each tool's own documentation) | none generic |

So an `S` tag means "provisional or style number, not yet calibrated", and does not by itself make a gate soft.
S05 (tone mapping) is an `M` gate and always fails. Extending `WARN` to the remaining tools would be a behaviour
change and needs its own decision.

### Automated Enforcement (Meta-Test)

`python/tests/test_threshold_sources.py` enforces this contract across all four modules:
- `find_untagged_thresholds(text, suffix)` parses Python files with `ast` (uppercase numeric constants, `Thresholds` dataclass numeric fields, `DEFAULT_LIMITS`, and numeric defaults of function parameters and argparse `default=` values; see the test docstring for the scope limits) and scans TypeScript/Rust files with deterministic regular expressions (`const <UPPER_THRESHOLD_NAME> = <num>` and `pub const <UPPER_THRESHOLD_NAME>: f64/f32 = <num>`).
- Only threshold/tolerance identifiers are targeted so non-threshold constants (such as `EXIT_OK = 0` or `VERSION = 1`) do not trigger false positives.
- `test_all_repo_thresholds_have_source_tags` fails with `file:line:symbol` for any missing tag. Function parameter defaults and argparse `default=` literals whose names carry a threshold token are checked as well; infrastructure knobs (wait and lock timeouts, sampling cadence, caps) are listed in `NON_THRESHOLD_PARAMS` in the test. The scope limits are written in the test's docstring (TypeScript and Rust function defaults and struct fields are not scanned).
- `test_no_tag_claims_an_unrecorded_owner_confirmation` fails for any `S (owner, ...)` tag.
- `TEMPORARY_ALLOWLIST` and `TEMPORARY_OWNER_CLAIM_ALLOWLIST` in the test name files that are excluded for a stated reason (they belong to other open change sets); a stale entry fails the test, so they must be removed as those files are fixed.
- `test_untagged_threshold_triggers_meta_test` verifies that adding an untagged Python, TypeScript, or Rust threshold fails the scanner and adding a valid tag clears it.

## 3. Module Inventory Summary

| Module | Key Threshold Files | `M` Examples (Measured / Contract) | `S` Examples (Style / Provisional `[T]`) |
| --- | --- | --- | --- |
| `python/src/render_qa` | `audio_sync.py`, `color_check.py`, `cut_jump.py`, `flicker_scan.py`, `grid_shimmer.py`, `head_angle.py`, `machine.py`, `screen_gates.py` | `JND_DE2000` (CIE 2000 JND), `ball_radius_m` (ITF), `exposure_tol`, `_REACH_RADIUS`, `MISMATCH_MARGIN` | `ZZ_SKIP`, `STRONG_SPIKE_MAD` (provisional: agent-set at 3.0 inside the gap measured on 54 grainy x264 clips, pending owner calibration per #159), `STRONG_SPIKE_MIN_AREA = 0.012` (provisional: agent-set on a synthetic 10-clip local suite, just above the largest good-clip false-positive pop of 6 of 576 tiles = 1.042%, 7 tiles count; checked only at 960x540 / tile 30; pending owner calibration per #159; `--verdict-min-area 0` restores the old behaviour), `Thresholds.*` (S01/S02/S03/S07 style/provisional bounds), `DEFAULT_WINDOW_FRAMES`, `DEFAULT_DE_THRESHOLD`, `DEFAULT_COLOR_THRESHOLD`, `DEFAULT_BG_STD`, `LOAD_*` machine-idle bounds |
| `modules/remotion-kit` | `src/guards/CollisionGuard.tsx`, `src/guards/EdgeGuard.tsx`, `src/guards/OverflowGuard.tsx`, `src/guards/RouteGuard.tsx`, `src/guards/TextFloorGuard.tsx`, `src/guards/dom.ts`, `src/guards/geom.ts`, `src/cursor/Cursor.tsx`, `src/motion/tokens.ts`, `src/creative/index.ts` | Sub-pixel / floating-point geometry epsilons (for example `geom.ts`, `Cursor.tsx` position epsilon) | `TEXT_FLOOR_PX`, `CollisionGuard`/`OverflowGuard`/`EdgeGuard` pixel tolerances, `RouteGuard` step, cursor timing defaults, neutral motion camera speed limit, `src/creative/index.ts` creative caps (`MAX_OVERLAPPING_FLOURISHES`, `MIN_REASON_LENGTH`, parallax depth clamps, `INTENDED_MAX_FRAMES` and `INTENDED_MAX_COVERAGE_RATIO` mirroring `python/src/render_qa/intended.py`) |
| `modules/physanim` | `src/physanim/feasibility.py`, `src/physanim/flight_metrics.py`, `src/physanim/kinks.py`, `src/physanim/model.py`, `src/physanim/ref_backend.py`, `src/physanim/reference.py`, `src/physanim/verify.py`, `src/physanim/walk_gates.py` | Physical inverse-dynamics limits (`feasibility.DEFAULT_LIMITS`, `TORQUE_EPS`), solver/grid/digest tolerances (`DT_TOL`, `UNIT_TOL`, `DIGEST_ATOL`, `DIGEST_RTOL`, `SELF_COMPARE_EPS`) | Provisional `[T]` flight and kink bounds (`flight_metrics.DEFAULT_LIMITS`, `kinks.FAIL_ABOVE`, `DV_FAIL_ABOVE`, `SPIKE_FAIL_ABOVE`), knot continuity bounds mirrored from tests (`C0_TOL`, `C1_TOL`), walk-gate slide/loop bounds (`SLIDE_WARN_MM`, `SLIDE_FAIL_MM`), warning bands |
| `modules/mjbx` | `crates/mjbx-blender/src/{atransfer,bake,gltf,plan,readback,reduce,transfer}.rs`, `crates/mjbx-core/src/{clipdata,time}.rs`, `crates/mjbx-io/src/{clipfile,check/digest,check/kink,check/mod}.rs`, `crates/mjbx-sample/src/{kks,request,tangent}.rs` | World-space transfer/roundtrip contracts (`ADAPTIVE_FAIL_MM`, `ROUNDTRIP_TOL_M`, `QPOS_TOL`, `SITE_TOL_M`), time/quaternion/digest tolerances (`UNIT_TOL`, `TIME_TOL`, `SUB_TOL`, `ATOL`, `RTOL`, `ANTIPODAL_TOL`, `TIME_EPS`) | Mirrored provisional C3 kink bounds (`check/kink.rs`: `FAIL_ABOVE`, `DV_FAIL_ABOVE`, `SPIKE_FAIL_ABOVE`), transfer/readback warning bands (`DENSE_TRANSFER_WARN_MM`, `FRAME_WARN_TICK_FRACTION`) |

## 4. Phase 2 Calibration Procedure (Section 11.8)

Provisional `[T]` thresholds tagged `S` are promoted to `M` only through a frozen, owner-labeled calibration set following Section 11.8. The first target detector is **`flicker-scan`**.

### Calibration Set Rules
1. **Composition:** Collect approximately **5 good clips** (known clean renders, including expected grain or motion) and **5 bad clips** (known real defects that the detector must catch).
2. **Freeze and hash (Section 11.8):** Assign each clip an immutable owner label (`good` or `bad`) and compute its SHA-256 digest before running threshold selection. Store the clip list, labels, and SHA-256 hashes in a frozen manifest. Never relabel or drop clips after inspecting detector scores.
3. **Measure distributions:** Run the detector (starting with `flicker-scan`) on the entire frozen set and record raw per-clip metric summaries (min, median, p95, max for both `good` and `bad` splits).
4. **Select and verify bound:**
   - Choose the threshold strictly between the worst `good` clip and the mildest `bad` clip, recording the separation margin.
   - If the distributions overlap, do not force an `M` promotion; either refine the metric or keep the threshold as `S` with the overlap documented.
5. **Promote tag and record provenance:**
   - Update the constant's inline/header comment from `S (provisional, agent-set ..., pending owner label; ...)` to `M (calibrated on <manifest-id> <sha256-prefix>: good max <X>, bad min <Y>)`.
   - Update the inventory table in `docs/THRESHOLDS.md`.
   - Add or update unit tests to pin the calibrated constant and verify no regression on synthetic boundary cases.

## 5. Motion indicators (`timeline-jitter`, `change-rate`)

Both tools are indicators: the result is always `INFO` and the exit code is 0 when the input could be measured (2
for an unusable input). No value below can produce `WARN` or `FAIL`, so the `S` tags only record provenance. The
numbers are agent-set starting points, not calibrated against labelled clips.

| Tool | Constant (CLI flag) | Value | Tag | Meaning |
| --- | --- | --- | --- | --- |
| `timeline-jitter` | `DEFAULT_WINDOW_FRAMES` (`--window`) | 10 | `S` | "short span" of the review, in frames |
| `timeline-jitter` | `DEFAULT_DEADBAND` (`--deadband`) | 0.05 | `S` | velocities below this share of the track's typical speed (median `abs(v)` of the moving samples, those above the floor) are ignored |
| `timeline-jitter` | `MIN_VELOCITY_PX` | 0.5 | `S` | velocity floor in px per frame; also the default of a track with no `unit` (note `unit_not_declared`). It hides an alternating +-0.2 px shimmer (0.4 px per frame), which can show on thin anti-aliased lines; +-0.3 px is reported. Give such a track `min_velocity` 0.1, or use `--min-velocity` |
| `timeline-jitter` | `MIN_VELOCITY_DEG` | 0.5 | `S` | velocity floor in degrees per frame; hides an alternating +-0.2 degree rotation shimmer in the same way |
| `timeline-jitter` | `MIN_VELOCITY_RATIO` | 0.002 | `S` | velocity floor per frame for `ratio` tracks (opacity, scale around 0 to 1) |
| `timeline-jitter` | `MAX_ABS_VALUE` | 1e150 | `M` | input contract: larger values are rejected so differences stay finite |
| `timeline-jitter` | `MAX_TRACKS_LISTED` | 500 | `S` | output size cap of `track_stats`; counts stay exact |
| `timeline-jitter` | `DEFAULT_MAX_FLIPS` (`--max-flips`) | 2 | `S` | the review's rule: a span has more than this many sign flips inside the window |
| `timeline-jitter` | `AMPLITUDE_RTOL` | 1e-9 | `M` | floating-point equality tolerance of `amplitude` and `source_amplitude` |
| `timeline-jitter` | `MAX_SPANS_LISTED` | 500 | `S` | output size cap; counts stay exact |
| `change-rate` | `DEFAULT_WIDTH`, `DEFAULT_HEIGHT` (`--width`, `--height`) | 320, 180 | `S` | analysis size (area downscale, grey) |
| `change-rate` | `DEFAULT_TILE` (`--tile`) | 20 | `S` | tile size in analysis px (16 x 9 tiles) |
| `change-rate` | `DEFAULT_TILE_LEVEL` (`--tile-level`) | 8.0 | `S` | mean grey-level difference a tile must exceed |
| `change-rate` | `DEFAULT_AREA` (`--area`) | 0.25 | `S` | share of changed tiles that makes a frame a picture change |
| `change-rate` | `DEFAULT_MERGE_SECONDS` (`--merge-seconds`) | 0.2 | `S` | a cut starting within this time of the previous cut's start joins it (no chaining past the window); a flash up to this long is one cut |
| `change-rate` | `DEFAULT_SLOW_SECONDS` (`--slow-seconds`) | 0.5 | `S` | comparison distance K for the accumulated change of gradual events (cross-fades) |
| `change-rate` | `CUT_RATIO` | 5.0 | `S` | a cut's residual must be this many times every residual within `CUT_WINDOW_FRAMES`; scenario matrix 2026-12-10: largest ratio inside a fade 1.87 (4-frame eased fade), smallest for a cut 15.9 (cut right after a fade, crf 28); zero errors from 2 to 10 |
| `change-rate` | `CUT_EXPLAINED_MAX` | 0.5 | `S` | a step a global shift explains by more than half is not a cut; pan frames that stand out from their neighbours reach 0.21 (crf 18), unrelated-texture cuts at least 0.825; zero errors from 0.3 to 0.9 |
| `change-rate` | `CUT_WINDOW_FRAMES` | 2 | `S` | neighbours on each side a cut must stand out from (a 2-frame flash is one event); matrix insensitive from 1 to 3 |
| `change-rate` | `GAP_FRAMES` | 6 | `S` | quiet frames allowed inside a run (middle of a 2-frame flash, zero steps of a slow 8-bit fade); round 4: a 2 s dim fade (0.5 level per frame) at crf 18 and 28 has runs of 3 zero steps and splits at 0 to 2; zero errors from 3 to 12. Two gradual changes closer than this join |
| `change-rate` | `NOISE_MARGIN` | 0.25 | `S` | least distance of the activity level above the noise floor, grey levels; matrix: zero errors from 0.1 to 0.5, at 1.0 a crf-28 dissolve starts 6 frames late |
| `change-rate` | `NOISE_ACCUMULATION` | 3.0 | `S` | a step is quiet (a noise-floor sample) when the K-frame window change is at most this many times the step; noise frames at most 1.12, fade and dissolve frames at least 8; zero errors from 1.5 to 7 |
| `change-rate` | `NET_PATH_RATIO` | 0.7 | `S` | a run no longer than the merge window whose net change is below this share of the sum of its steps is a `cut` (two cuts 1 or 2 frames apart); such double cuts 0.29 to 0.46, 2- to 8-frame fades 1.00; zero errors from 0.5 to 0.95 |
| `change-rate` | `NOISE_MAD_SIGMAS` | 3.0 | `S` | robust sigmas (1.4826 x MAD) of the activity level above the noise floor; matrix insensitive from 1 to 6 |
| `change-rate` | `MOTION_RATIO` | 0.8 | `S` | a step is camera motion when a global shift leaves less than this share of it; pan frames at most 0.76 (p90, crf 28), cuts between 90 pairs of unrelated textures at least 0.825 (best of 3 shifts lowers it by chance), fades and dissolves at least 0.99 |
| `change-rate` | `MOTION_FRACTION` | 0.5 | `S` | share of a run's active frames explained by a shift from which it is `sustained`; matrix insensitive from 0.3 to 0.9 |
| `change-rate` | `PHASE_REGULARISATION` | 0.01 | `S` | phase-correlation regularisation, share of the strongest cross-power bin; pure phase correlation missed 3 % of the frames of a crf-8 stripe pan, 0.001 to 0.1 miss none |
| `change-rate` | `MAX_SHIFT_SHARE` | 0.25 | `S` | largest global shift tried, share of the analysis height and width |
| `change-rate` | `SHIFT_PEAKS` | 3 | `S` | phase-correlation peaks tried for the global shift; the scenario matrix gives zero errors with 1 and 3 (not constrained) |
| `change-rate` | `SHORT_CLIP_SECONDS` | 10.0 | `S` | clips shorter than this get the `short_clip` note |
| `change-rate` | `VFR_RATE_TOLERANCE` | 0.01 | `S` | relative gap of `r_frame_rate` and `avg_frame_rate` that gives the `variable_frame_rate` note (the average rate is then used) |
| `change-rate` | `MAX_LISTED_EVENTS` | 200 | `S` | output size cap; counts stay exact |

`timeline-samples/1` input: `{"schema", "fps", "tracks": [{"element", "property", "frames", "values",
"unit"?, "min_velocity"?, "amplitude"?, "source_amplitude"?}]}`. `unit` is `px`, `deg` or `ratio` and picks the velocity floor;
`min_velocity` (0 or more, value units per frame) overrides it for the track and `--min-velocity` overrides every track. Frames are strictly increasing non-negative integers, values finite numbers,
both lists of equal length (at most 1e150 in size); `amplitude` and `source_amplitude` come together, are non-zero,
and differ in absolute value for a table reused at another amplitude (a negative amplitude is a mirror). Unknown keys are rejected.
