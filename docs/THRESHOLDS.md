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
| `render_qa.screen_gates` S01 with `--words <word-timings/1 json>` | a static or flat window that overlaps speech is informational detail only (`static_under_speech`); only a silent window is the violation of the row above. `Thresholds.speech_pad_s` = 0.15 s (S, provisional, agent-set 2026-12-10) widens each word before the overlap test (`--speech-pad-s`) | same `--strict-style` |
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

## 5. stitch-audit thresholds (ST01-ST06)

`python/src/render_qa/stitch_audit.py` (issue #189). Only ST01 is an exact contract (`M`: a per-section frame count either equals the expected number or it does not). Every other number below is `S (provisional, agent-set 2026-12-10, pending owner label)`; a violated `S` threshold is `WARN` by default and `FAIL` only with `--strict`. ST06 is a measurement and is `PASS` whenever every seam could be measured (never `WARN` or `FAIL`), ST03 is `PASS` when it finds no mid-motion stop (its duplicate counts are reported either way). A gate that could not be measured (unreadable source, section without a video stream, sections of different size) is `NOTM`.

| Constant | Value | Tag | Meaning |
| --- | --- | --- | --- |
| ST01 frame count | exact equality | `M` | each section frame count equals its `--expected-frames` entry |
| `DUP_EPS_LEVELS` | 0.25 | `S` | frame mean absolute difference (8-bit levels) at or below which a frame is a full duplicate |
| `CELL_DUP_EPS_LEVELS` | 4.0 | `S` | cell mean absolute difference at or below which a grid cell is a duplicate (encoder noise concentrates in a few cells) |
| `DUP_RUN_MIN_FRAMES` / `DUP_RUN_MAX_FRAMES` | 2 / 4 | `S` | run lengths reported as a mid-motion stop (needs real motion before and after) |
| `MOTION_MIN_ACTIVE_CELLS` | 2 | `S` | a transition is real motion when at least this many grid cells changed by more than `CELL_DUP_EPS_LEVELS`; the 8-bit rounding steps of a slow fade change no cell that much, so a fade is not flagged as stops |
| `JOIN_BLOCK_PX` | 8 | `S` | side of the square blocks the join test works on (the 8x8 block of ffmpeg `mpdecimate`); fine enough that a 6x6 cursor is not averaged away as in a 12x8 grid cell |
| `JOIN_MOVING_HI_LEVELS` / `JOIN_MOVING_LO_LEVELS` / `JOIN_MOVING_LO_FRAC` | 12 / 5 / 0.33 | `S` | a transition next to a join is real motion when one 8x8 block changes by more than 12 levels (mean absolute difference), or more blocks than 0.33 x (width/16) x (height/16) change by more than 5: ffmpeg `mpdecimate`'s defaults hi=768, lo=320 (per 8x8 block SAD) and frac=0.33 with its count limit, applied here to non-overlapping blocks of the RGB mean ("mpdecimate-style", not the filter itself) |
| `JOIN_REPEAT_RATIO` | 0.65 | `S` | relative test when a neighbouring transition moves: the join is a repeated frame when its mean difference over the moving blocks (those moving in a neighbouring transition, plus those the join itself changes by more than 12 levels) is at most this fraction of the larger moving neighbour's mean there. Every section starts on a keyframe, so a repeated frame still differs by the keyframe step; the step is a few levels, motion tens. Join matrix of issue #189 (crf 8, 18, 23, 28; 320x180 and 192x108): clean joins 0.74 or more (the lowest a strong ease-out), repeated frames 0.00-0.65, except motion of about 1 px per frame at crf 23-28 (0.69-0.92), where the keyframe step is as large as the motion and a repeat is missed |
| `JOIN_STATIC_MIN_SSIM` | 0.5 | `S` | static test when neither neighbouring transition moves (a hold, or a change below the block floor such as film grain or a slow fade): the join is a repeated frame when every 8x8 luma block of the two join frames keeps an SSIM (Wang et al. 2004) of at least this. Join matrix: a held or repeated frame across the keyframe step 0.77 or more up to crf 28, a cut between two still shots or a local content change -0.15 or less. A clean join inside grain or a slow fade (no change above the block floor next to it) reads 0.73-0.98 and is called a repeat: the encode leaves nothing to tell it from one. The join's test, ratio or SSIM, and differences are listed in ST03 `detail.joins`; a run of duplicates includes the join |
| `CELL_ACTIVE_MAX_DUP_RATIO` | 0.5 | `S` | cells that are duplicates in fewer transitions than this share count as moving, only those can have cell-only duplicates |
| `OUTLIER_MAX_RUN_FRAMES` | 5 | `S` | longest outlier run |
| `OUTLIER_MIN_DIFF_LEVELS` | 2.0 | `S` | minimum difference of every run frame to the frame before and after |
| `OUTLIER_NEIGHBOUR_RATIO` | 0.5 | `S` | frame before vs after the run must differ by less than this fraction of the smallest run-to-neighbour difference (so cuts and pans are not outliers) |
| `OUTLIER_SELF_RATIO` | 0.5 | `S` | frames inside the run differ from each other by less than this fraction of the jump in and out |
| `JOIN_MARGIN_FRAMES` | 2 | `S` | a freeze touches a join when a frozen frame lies within this many frames before it or after it (counted alike on both sides) |
| `STITCH_FREEZE_NOISE_DB` | -45 dB | `S` | ST02 freezedetect noise floor. Not the -60 dB of `final_mux`: every section starts on a keyframe whose first frame differs from the frame before by more than the 0.255 levels of -60 dB, so a freeze at the join is split into two halves shorter than the minimum duration and passes (measured at crf 8, 18 and 23); -45 dB (about 1.4 levels) detects it at all three |
| freezedetect minimum duration | 0.5 s | `S` | `DEFAULT_FREEZE_MIN_DURATION_S` reused from `final_mux` |
| `SOURCE_FPS_REL_TOL` | 1e-3 | `S` | relative frame-rate comparison tolerance (ST05) |
| `PATTERN_MIN_DUPS` / `PATTERN_GAP_SHARE_MIN` / `PATTERN_MIN_PERIOD` | 4 / 0.8 / 2 | `S` | a duplicate pattern is regular when at least 4 duplicates have 80 percent of their gaps within one frame of the median gap and the median gap is at least 2 |
| `DEFAULT_GRID` | 12x8 | `S` | columns x rows of the per-cell duplicate grid |

`--intended events.json` (intended-events/1) excludes ST04 outlier runs fully inside a declared flash, pop, glitch or cut event; frame indices are those of the scanned stream (`--input`, or the sections joined). The excluded runs stay listed in `detail.declared_runs`. A declared `hold` event that fully contains a freeze at a join excludes it from ST02 (listed in `detail.declared_holds`; give the hold range the whole frozen span). When `--input` is given together with `--sections` and the frame counts do not add up, the joins cannot be located: ST03 and ST04 carry `detail.joins_unknown` with the reason; for ST03, which judges the joins, a would-be PASS becomes WARN (never FAIL by itself), while ST04 does not use the joins and keeps its status. Joins are known for ST03 when `--sections` is given (also together with `--input` when the section frame counts add up to the input).

All measurements are made at native size on the encode given; nothing is re-encoded. Measure a low-crf (about 15) native-size encode of the same sections for a borderline result.
