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

## 5. `voice-cut-audit` (`render_qa.voice_cut_audit`, gates `VA00`-`VA06`)

The tool is report-only: a candidate is `INFO` (`WARN` only with `--warn`), never `FAIL`, so every number below is an
`S` default (`Thresholds` dataclass, tags in `python/src/render_qa/voice_cut_audit.py`) except the plosive band edges
and the dB floor. Each value was chosen on a synthetic scenario matrix with known ground truth (48 kHz speech-like
signal: 100-4000 Hz noise plus a 140 Hz harmonic voiced part, 3-6 Hz syllable modulation, 0.3 s pauses; the numbers
are those of `python/tests/test_voice_cut_audit.py`). They have not been calibrated on real narration; promote them
through section 4 once a labelled set exists. Integrated loudness and true peak are not repeated here: `final-mux`
FM03 measures them on the encoded deliverable.

| Gate | Constant | Default | Tag | Measured margin on the synthetic matrix |
| --- | --- | --- | --- | --- |
| VA01 | `min_zero_ms` | 2 ms | S | 1.5 ms run not reported, 3/20/200 ms reported; a -100 dBFS room tone has no 2 ms run of exact zeros |
| VA01 | `edge_guard_ms` | 20 ms | S | a zero run that starts or ends this close to a file edge is not inside speech (a 100 ms run at either end is not reported) |
| VA01 | `flank_ms`, `speech_floor_dbfs` | 100 ms, -45 dBFS | S | speech flanks read -19.6 to -21.3 dBFS, a -75 dBFS pause is far below |
| VA02 | `jump_window_s`, `jump_hop_s` | 0.4 s, 0.1 s | S | momentary-loudness window; the step position resolves to about 0.1-0.3 s (a join inside a 0.3 s pause cannot be placed more precisely) |
| VA02 | `jump_persist_s`, `jump_parts` | 2 s, 4 pieces | S | a +12 dB word of 0.7 s reads 0 dB, a 2.1 s elevated stretch reads 8.5 dB |
| VA02 | `jump_db` | 3 dB (gap of the closest pieces) | S | +-6 dB join reads 4.3-4.5 dB, +3 dB join 1.5 dB, clean speech 0.0 dB over 48 seeds/levels |
| VA02 | `jump_gate_dbfs` | -60 dBFS | S | level windows below this are pauses and stay out of the medians |
| VA03 | `clip_run`, `clip_lsb` | 3 samples, 1 LSB (16 bit) | S | a hard clip gives 50-170 runs; a -0.1 dBFS look-ahead limiter and 40 seeds of clean speech normalised to -0.2 dBFS give none |
| VA03 | `clip_near_fs_dbfs` | -1 dBFS | S | a file clipped and then attenuated by 10 dB is not reported (documented limit) |
| VA03 | `clip_merge_ms` | 50 ms | S | runs closer than this are one candidate |
| VA04 | `plosive_lo_hz`, `plosive_hi_hz` | 85, 385 Hz | M | the plosive "pop" band named in the issue |
| VA04 | `plosive_frame_ms`, `plosive_hop_ms`, `plosive_median_s` | 10 ms, 5 ms, 0.5 s | S | the reference is the median of the speech frames (frames below `plosive_floor_dbfs` left out), so a vowel after a pause is not a burst |
| VA04 | `plosive_burst_db` | 12 dB | S | 30 ms 150 Hz burst reads 15-16 dB, clean speech 5.5-6.2 dB over 48 seeds/levels, a 5 ms click 7.7 dB |
| VA04 | `plosive_min_ms`, `plosive_max_ms`, `plosive_band_fraction`, `plosive_floor_dbfs`, `plosive_min_active` | 10 ms, 50 ms, 0.5, -50 dB, 5 frames | S | burst run 20-25 ms; a 150 ms burst is longer than 50 ms; a 100 ms Hann burst sits exactly at the 50 ms edge and is reported |
| VA05 | `snap_window_s` | 0.2 s | S | words shifted by +150 ms and -120 ms land within 2.5 ms of the truth; +250 ms is out of reach and left alone |
| VA05 | `snap_frame_ms`, `snap_hop_ms`, `snap_moved_ms` | 10 ms, 5 ms, 0.05 ms | S | the envelope grid; edges land within 2.5 ms of the truth on the matrix |
| VA05 | `snap_gap_close_ms`, `snap_min_active_ms`, `snap_activity_frac`, `snap_min_range_db`, `snap_min_word_ms`, `snap_report_ms` | 60 ms, 40 ms, 0.5, 12 dB, 20 ms, 40 ms | S | syllable dips (about 9 dB, 40-60 ms) are closed; an envelope with less than 12 dB spread between its 10th and 90th percentile has no pauses and is not snapped |
| VA06 | `align_coarse_hz`, `align_coarse_smooth_ms`, `align_fine_hz`, `align_fine_smooth_ms`, `align_refine_ms`, `align_max_offset_s`, `align_min_score` | 200 Hz, 20 ms, 1 kHz, 8 ms, 15 ms, 2 s, 0.5 | S | a 37 ms offset is found to 0.0 ms on a 200 Hz / 1 kHz envelope pair (score 0.79-0.99), an unrelated recording scores 0.28 |
| VA06 | `diff_frame_ms`, `diff_db`, `diff_merge_ms`, `diff_min_ms`, `diff_strong_db`, `diff_unmatched_ms`, `report_match_ms`, `diff_margin_ms` | 20 ms, 3 dB, 100 ms, 50 ms, 12 dB, 100 ms, 100 ms, 50 ms | S | a +4 dB gain change from 5 s on is one range 5-8 s; a 20 ms digital-zero edit is kept although shorter than 50 ms (it differs by 100 dB, more than 12 dB), a single +4 dB frame is not; a re-take with the same level and timing within 3 dB is not seen (envelope comparison only) |
| all | `max_candidates` (per gate), `--max-clips`, `CLIP_SECONDS` | 200, 20, 3 s | S | reporting caps and the clip length |

Known limits, all report-only: the digital-zero check needs every channel to be zero; the level step cannot be
placed more exactly than the pauses allow and is not reported within 2.3 s of either end of the file; clipping is only
reported when the channel peak is at or above -1 dBFS; a plosive is found by band energy only (a thump from a hard
cut is reported as well); changed ranges compare short-time level envelopes, not waveforms. A re-take with the same level and word timing is
seen only in fragments (a 1.3 s re-take of 8 s gave three ranges of 0.06-0.3 s), so `--previous` can hide a candidate
that lies in an edited stretch; `detail.candidates_before_filter` always holds the unfiltered count. A Hann burst of
100 ms still has a 50 ms run above the threshold and is reported as a plosive; 150 ms is not.

