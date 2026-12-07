# Threshold Sources and Calibration Policy

Every numeric QA gate, guard, and numerical tolerance constant in this repository must declare where its number came from. Unsourced "magic numbers" are rejected by the automated meta-test (`python/tests/test_threshold_sources.py`).

## 1. Classification: `M` vs `S`

Every threshold constant belongs to exactly one of two classes:

| Class | Meaning | Default Gate Behavior | Strict Opt-In |
| --- | --- | --- | --- |
| `M` | **Measured / physical / numerical contract.** Derived from physics, published standards (for example CIE, ITF, ITU/EBU), floating-point or serialization contracts, or a frozen owner-labeled calibration set. | `FAIL` | `FAIL` |
| `S` | **Style / aesthetic / provisional `[T]`.** Owner-chosen visual preference, layout guard tolerance, or a provisional `[T]` bound awaiting Phase 2 calibration. | `WARN` | `FAIL` (opt-in strict mode, e.g. `--strict-style` or strict guard mode) |

Rules:
- Do not promote an `S` threshold to `M` without a physical/standard citation or a frozen calibration measurement.
- Provisional `[T]` thresholds must be tagged `S` until calibrated.

## 2. Mandatory Comment Tag Contract

Every threshold constant must carry a source tag matching this regular expression:

```text
threshold-source:\s*(M|S)\s*\([^)]+\)
```

Comment syntax by language:
- **Python** (`.py`): `# threshold-source: M (<citation or measurement>)` or `# threshold-source: S (owner, YYYY-MM-DD, <rationale>)`
- **TypeScript** (`.ts`, `.tsx`): `// threshold-source: M (<citation or measurement>)` or `// threshold-source: S (owner, YYYY-MM-DD, <rationale>)`
- **Rust** (`.rs`): `// threshold-source: M (<citation or measurement>)` or `// threshold-source: S (owner, YYYY-MM-DD, <rationale>)`

Placement rule:
- The tag must appear either on the **same line** as the constant definition (inline comment) or within **up to 2 contiguous comment lines immediately above** the constant (doc comments such as Rust `///` count as comment lines).
- Do not put personal names in public repository tags; use `owner` for owner-chosen `S` thresholds.

### Automated Enforcement (Meta-Test)

`python/tests/test_threshold_sources.py` enforces this contract across all four modules:
- `find_untagged_thresholds(text, suffix)` parses Python files with `ast` (uppercase numeric constants, `Thresholds` dataclass numeric fields, and `DEFAULT_LIMITS`) and scans TypeScript/Rust files with deterministic regular expressions (`const <UPPER_THRESHOLD_NAME> = <num>` and `pub const <UPPER_THRESHOLD_NAME>: f64/f32 = <num>`).
- Only threshold/tolerance identifiers are targeted so non-threshold constants (such as `EXIT_OK = 0` or `VERSION = 1`) do not trigger false positives.
- `test_all_repo_thresholds_have_source_tags` fails with `file:line:symbol` for any missing tag.
- `test_untagged_threshold_triggers_meta_test` verifies that adding an untagged Python, TypeScript, or Rust threshold fails the scanner and adding a valid tag clears it.

## 3. Module Inventory Summary

| Module | Key Threshold Files | `M` Examples (Measured / Contract) | `S` Examples (Style / Provisional `[T]`) |
| --- | --- | --- | --- |
| `python/src/render_qa` | `audio_sync.py`, `color_check.py`, `cut_jump.py`, `flicker_scan.py`, `grid_shimmer.py`, `head_angle.py`, `machine.py`, `screen_gates.py` | `JND_DE2000` (CIE 2000 JND), `ball_radius_m` (ITF), `exposure_tol`, `_REACH_RADIUS`, `MISMATCH_MARGIN` | `ZZ_SKIP`, `STRONG_SPIKE_MAD` (provisional: agent-set at 3.0 inside the gap measured on 54 grainy x264 clips, pending owner calibration per #159), `STRONG_SPIKE_MIN_AREA = 0.012` (provisional: agent-set on a synthetic 10-clip local suite, just above the largest good-clip false-positive pop of 6 of 576 tiles = 1.042%, 7 tiles count; checked only at 960x540 / tile 30; pending owner calibration per #159; `--verdict-min-area 0` restores the old behaviour), `Thresholds.*` (S01/S02/S03/S07 style/provisional bounds), `DEFAULT_WINDOW_FRAMES`, `DEFAULT_DE_THRESHOLD`, `DEFAULT_COLOR_THRESHOLD`, `DEFAULT_BG_STD`, `LOAD_*` machine-idle bounds |
| `modules/remotion-kit` | `src/guards/CollisionGuard.tsx`, `src/guards/EdgeGuard.tsx`, `src/guards/OverflowGuard.tsx`, `src/guards/RouteGuard.tsx`, `src/guards/TextFloorGuard.tsx`, `src/guards/dom.ts`, `src/guards/geom.ts`, `src/cursor/Cursor.tsx`, `src/motion/tokens.ts`, `src/creative/index.ts` | Sub-pixel / floating-point geometry epsilons (for example `geom.ts`, `Cursor.tsx` position epsilon) | `TEXT_FLOOR_PX`, `CollisionGuard`/`OverflowGuard`/`EdgeGuard` pixel tolerances, `RouteGuard` step, cursor timing defaults, neutral motion camera speed limit, `src/creative/index.ts` creative caps (`MAX_OVERLAPPING_FLOURISHES`, `MIN_REASON_LENGTH`, parallax depth clamps, `INTENDED_MAX_FRAMES` and `INTENDED_MAX_COVERAGE_RATIO` mirroring `python/src/render_qa/intended.py`) |
| `modules/physanim` | `src/physanim/feasibility.py`, `src/physanim/flight_metrics.py`, `src/physanim/kinks.py`, `src/physanim/model.py`, `src/physanim/ref_backend.py`, `src/physanim/reference.py`, `src/physanim/verify.py`, `src/physanim/walk_gates.py` | Physical inverse-dynamics limits (`feasibility.DEFAULT_LIMITS`, `TORQUE_EPS`), solver/grid/digest tolerances (`DT_TOL`, `UNIT_TOL`, `DIGEST_ATOL`, `DIGEST_RTOL`, `C0_TOL`, `C1_TOL`, `SELF_COMPARE_EPS`) | Provisional `[T]` flight and kink bounds (`flight_metrics.DEFAULT_LIMITS`, `kinks.FAIL_ABOVE`, `DV_FAIL_ABOVE`, `SPIKE_FAIL_ABOVE`), walk-gate slide/loop bounds (`SLIDE_WARN_MM`, `SLIDE_FAIL_MM`), warning bands |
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
   - Update the constant's inline/header comment from `S (owner, ..., provisional ...)` to `M (calibrated on <manifest-id> <sha256-prefix>: good max <X>, bad min <Y>)`.
   - Update the inventory table in `docs/THRESHOLDS.md`.
   - Add or update unit tests to pin the calibrated constant and verify no regression on synthetic boundary cases.
