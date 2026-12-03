# Walk gates WK01 - WK03 (package F4h)

Straight-walk preparation. These gates judge a walk clip's CONTACT structure and loop seam. No walking clip
exists yet (it is produced in Test 2, rule K6); the gates are tested on synthetic trajectories only.
Code: `physanim.walk_gates` (NumPy only). Result format: `gate-result/1` (`docs/GATE_RESULT.md`, repository
level). A value that cannot be measured is `NOTM`, never `PASS`.

## Pre-registration (written before any slide measurement was run)

Thresholds and their reasons are fixed here first; the measurement table in the PR body is judged against them.

### WK01 stance foot slide

Input: world position (x, y, z) of the CONTACT POINT of each foot, defined as ONE FIXED MATERIAL POINT of the sole (for example the ankle
site projected on the sole), not the foot body origin and not the instantaneous centre of pressure: a heel-to-toe
roll moves both of those by ~20 cm with no slip and a boolean stance flag per foot per sample.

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
   precision (float32 positions: ~1e-4 mm near the origin, ~1e-3 mm at 10 m) plus a few flagged edge samples; 2 mm is far above that and
   below what is visible: a full-body 1080p frame is ~0.5 px per mm, so 2 mm is ~1 px, 10 mm is ~5 px of creep.
2. Footskate means a planted end effector that does not stay put (Kovar, Schreiner and Gleicher 2002,
   "Footskate cleanup for motion capture editing", SCA); the planted constraint is exact there, so any
   tolerance is a measurement allowance, not a quality target.
3. Published foot-skating ratios are speed or per-frame skid metrics for noisy generated motion and are far
   looser than needed here: a skid of more than 2.5 cm while the foot is within 5 cm of the floor
   (Karunratanakul et al. 2023, GMD, as used by OmniControl); a contact toe speed above 0.2 m/s (Kimodo
   benchmark, inspired by GMD). A PHUMA "10 cm/s" figure quoted in the first draft could not be verified and is removed. A 10 mm creep
   over a 0.4 s stance is 25 mm/s average: under both. The existing studio slide gate (audit C16 / T07:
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

## Amendment 2 (3 Dec 2026, written BEFORE the dropout and seam measurements of round 1 of the audit)

Reason: the independent audit of PR #102 found two silent passes (a one-sample stance-flag dropout hid a 20 mm
slip; a planted foot 30 mm off across the loop seam passed everything). Rules below are fixed first, numbers
measured afterwards.

1. **Flag source and sample rate.** The stance flags are the PLANNED / intended contact flags of the clip (the
   `contact_flags` of the clip, as the studio plan writes them), at the clip frame rate. WK01 judges the foot
   against its own flag: a flag derived from foot speed would leave a sliding foot unflagged and blind WK01, so it
   must not be used. WK02 sees a flight only if it spans at least one sample: a flight shorter than one sample (at 30
   fps, 33 ms) is invisible; judge WK02 on the 600 Hz flags when they exist.
2. **WK01 bridges short dropouts.** A gap of False samples between two True runs of the SAME foot, of at most
   `DROPOUT_S = 0.1 s` (floor(0.1 * fps) samples: 3 at 30 fps, 60 at 600 fps), is treated as part of one stance and
   the positions inside the gap count toward the run diameter. Reason: a real lift-off of a walking foot lasts
   a swing, about 0.3 - 0.4 s; a 0.1 s hole between two stances is a contact-detection dropout, and a slip
   happens exactly while the flag flickers. Longer gaps split the run as before. The number is a design choice
   (not measured); the test pins the 0.1 s rule at 30 and 600 fps.
3. **WK01 and z.** WK01 judges the horizontal diameter only. Vertical lift and floor penetration belong to the
   `F` gates (F03, F07). A non-finite z (when z is given) in a stance run is NOT MEASURED.
4. **WK02** needs exactly two foot columns (a cane or crutch is out of scope; an always-True third column
   would hide a flight).
5. **WK03 seam closure.** For every foot planted at both i0 and i1, the planted foot offset from the root,
   `|(p_f(i1) - p_f(i0)) - (root(i1) - root(i0))|` in x, y, is judged with the WK01 thresholds: <= 2 mm ok,
   <= 10 mm WARN, > 10 mm FAIL. Positions are therefore a required input of WK03 (missing: NOTM).
6. **WK03 window length.** The window must be a whole number k >= 1 of stride periods. The period comes from
   `stride_frames` (the producer's declared period, e.g. `loop_frames` of the studio plan; the window must be
   exactly k * stride_frames) and, when the clip holds at least two touchdowns of each foot, also from the
   observed touchdown spacing (the window must be within 1 frame of k * mean spacing). With neither available
   the gate is NOT MEASURED. The pose still must close, but a mirror-blind or single-hinge pose cannot prove a
   stride by itself: the length rule and the touchdown counts carry that.
7. **Tolerances.** The WK03 tolerance constants are pinned equal to `motion_archive.reuse` by a test (physanim
   does not import motion_archive).
8. fps may be any real number type (numpy scalars included), not a bool.

## Amendment 3 (3 Dec 2026, audit round 1 of PR #105; item 5 of Amendment 2 is kept above, not deleted)

Item 5 gave the seam as `|(p_f(i1) - p_f(i0)) - (root(i1) - root(i0))|`, a world-frame offset. Issue #103 noted that
a yaw drift inside the 0.1 rad tolerance rotates that offset (a foot 0.83 m from the root moves 74 mm for 0.09 rad)
and raised a false WARN/FAIL when the feet turn with the root. PR #105 first moved the seam to the root's heading
frame only; the audit showed that this turned a world-fixed foot with the same yaw drift into a FAIL (16.5 / 41.3 /
74.3 mm for 0.02 / 0.05 / 0.09 rad on the synthetic walk, before: 0 mm PASS). Which one is right depends on how the
cycle is repeated, and the yaw tolerance allows a heading step at the seam in both cases:

- translation only: the foot offset in the world frame must close (a world-fixed foot is seamless);
- the rigid motion that takes the root pose at i0 to the one at i1: the foot offset in the root's heading frame must
  close (a foot that turns with the root is seamless).

Final rule: `seam_mm = min(max over planted feet of world seam, max over planted feet of heading seam)`. A foot jump is
flagged only when it is a jump under both placements; `detail.seam_world_mm` and `detail.seam_heading_mm` report both.
Measured (walk_synth, N = stride): world-fixed feet, yaw 0.02/0.05/0.09 rad: seam 0 mm PASS; feet turning with the
root: 0 mm PASS; a 30 mm jump of one foot under either: 30 mm FAIL (>= 28 mm). Cost: with a yaw step s the other
placement would show up to about s * (foot distance) (74 mm at 0.09 rad and 0.83 m) and is accepted; the yaw
tolerance itself already accepts that heading step.

### Amendment 3, note of round 2 (3 Dec 2026): `loop_placement`

Round 2 of the audit measured that `min(world, heading)` alone is a new silent PASS against main: a rigidly rotated end
pose at 0.02 / 0.05 / 0.09 / 0.099 rad has a world seam of 16.5 / 41.3 / 74.3 / 81.7 mm (main: FAIL) but passed, and a
one-foot 20 mm slide gave only WARN. The sentence above that the yaw tolerance already accepts that heading step is
withdrawn: a heading step moves a world-frame seam by up to s * (foot distance), and that is a real jump when the loop
is repeated by translation. The placement cannot be read from the data, so the caller states it:

- `loop_placement="translation"`: the seam is the world offset (worst planted foot); `"rigid"`: the offset in the
  root heading frame. Both are exact for their placement, no tolerance is given away.
- `loop_placement=None` (unknown): FAIL still needs a jump under both frames (min over the two frame maxima; one frame
  holds for the whole cycle, a foot never picks its own), but a seam above the WARN threshold in either frame is at
  least WARN, and `detail.placement_unknown` names both seams ("the seam depends on how the loop is repeated").
- Any other value is NOTM. `check_walk` passes the argument through.

Callers: no engine code calls WK03 besides the tests. The studio walk plan (`blender/walk_plan.py`, F4h) repeats a
straight sagittal walk by shifting the cycle along x (translation) and builds `root_yaw` as zeros, so the two frames
coincide there; it should pass `"translation"`. Curved walks are out of its scope.
