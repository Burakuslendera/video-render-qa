# Walk gates WK01 - WK03 (package F4h)

Straight-walk preparation. These gates judge a walk clip's CONTACT structure and loop seam. No walking clip
exists yet (it is produced in Test 2, rule K6); the gates are tested on synthetic trajectories only.
Code: `physanim.walk_gates` (NumPy only). Result format: `gate-result/1` (`docs/GATE_RESULT.md`, repository
level). A value that cannot be measured is `NOTM`, never `PASS`.

## Pre-registration (written before any slide measurement was run)

Thresholds and their reasons are fixed here first; the measurement table in the PR body is judged against them.

### WK01 stance foot slide

Input: world position (x, y, z) of the CONTACT POINT of each foot (the planted sole point, not the foot body
origin: a heel-to-toe roll moves the body origin with no slip) and a boolean stance flag per foot per sample.

Measure: for every maximal run of consecutive flagged samples of one foot (at least 2 samples), the DIAMETER of
the horizontal (x, y) positions in the run, in mm (largest pairwise distance; it does not depend on which
sample is taken as the reference). The gate value is the largest diameter over all runs.

| Largest run diameter | Status |
|---|---|
| <= 2 mm | PASS |
| > 2 mm and <= 10 mm | WARN |
| > 10 mm | FAIL |
| not measurable (see below) | NOTM, never PASS |

Reasons for the numbers:

1. The studio plan plants a foot exactly (zero horizontal motion in stance), so the noise floor is storage
   precision (float32 positions, ~1e-4 mm) plus a few flagged edge samples; 2 mm is far above that and
   below what is visible: a full-body 1080p frame is ~0.5 px per mm, so 2 mm is ~1 px, 10 mm is ~5 px of creep.
2. Footskate means a planted end effector that does not stay put (Kovar, Schreiner and Gleicher 2002,
   "Footskate cleanup for motion capture editing", SCA); the planted constraint is exact there, so any
   tolerance is a measurement allowance, not a quality target.
3. Published foot-skating ratios are speed or per-frame skid metrics for noisy generated motion and are far
   looser than needed here: a skid of more than 2.5 cm while the foot is within 5 cm of the floor
   (Karunratanakul et al. 2023, GMD, as used by OmniControl); a contact toe speed above 0.2 m/s (Kimodo
   benchmark, inspired by GMD); contact frames with horizontal foot speed under 10 cm/s (PHUMA). A 10 mm creep
   over a 0.4 s stance is 25 mm/s average: under all three. The existing studio slide gate (audit C16 / T07:
   contact-point travel per 1/30 s frame, p95 <= 2 mm, max <= 5 mm) is also a per-frame travel, so a slow
   creep slips through it. A total-drift measure over the whole stance run is therefore added.
4. FAIL at 10 mm, WARN at 2 mm: two levels so that a marginal clip is reported and kept, a visible one stops.

NOTM when: positions or flags are missing, have a wrong shape or a non-finite value; fps is not a positive
finite number; a foot has no stance run of at least 2 samples; a stance run inside the clip has only 1 sample
(a flag flicker that cannot be judged). FAIL wins over NOTM when both occur (as `mjbx check`).

Amendment 1 (found by the first synthetic run, before any slide number was read; thresholds untouched): a
1-sample run that touches the first or last sample of the clip is a stance cut by the clip edge (a loop clip of
N + 1 samples ends on a touchdown). It has no extent, so it is counted in `detail.edge_cut_runs`, not as a gap.
A foot whose every run is such a stub still has no judged run and is NOTM.

### WK02 no flight phase

Input: stance flags for the feet over the whole judged span.

Rule: at every sample at least one foot is flagged. Any sample with no flagged foot is a flight phase: FAIL.
Value: the longest run of such samples in seconds (0.0 on PASS). PASS needs at least one sample and at least
two foot columns. NOTM for missing, wrong-shaped or non-boolean flags. There is no tolerance: a one-sample
gap is a flight. (A walk's double support must therefore be at least a couple of 600 Hz ticks long; the planner
enforces `MIN_DS_S`.)

### WK03 loop over a full stride pair

Rule (Perry and Burnfield, "Gait Analysis: Normal and Pathological Function": a gait cycle, a stride, runs
from one initial contact of a foot to the next initial contact of the SAME foot, i.e. one right step plus one
left step): the span [i0, i1] of a loop must

1. start and end in the same contact state (the flag pair at i0 equals the flag pair at i1),
2. contain the same number of touchdowns (rising flag edges inside (i0, i1]) of the first and of the second
   foot, at least one each (a whole number of stride pairs; a half cycle has one touchdown of one foot only),
3. close the pose: root lateral error (forward travel is not an error), root height error, root yaw error and
   the largest hinge difference at or below the tolerances 0.05 m, 0.1 rad, 0.1 rad (the defaults of
   `motion_archive.reuse.compute_loop`; here they are written into `detail.tolerances`, the part of issue #79
   that asks whether to record them).

Any rule broken: FAIL (the detail names which). Missing or non-finite input, i1 <= i0, indices out of range:
NOTM. This gate does not change `reuse/1` or `compute_loop` (the owner decision of issue #79 stays open).

Not covered (future work): a cane or crutch (a third contact point); velocity continuity at the seam.
