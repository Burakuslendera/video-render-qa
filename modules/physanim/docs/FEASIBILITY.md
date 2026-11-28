# Feasibility metrics (`physanim check`)

`physanim check <model.xml> <clip.npz> --config check.json` measures how far a clip is from something the
model could do with its own joint torques while touching the floor only with its feet.

## Method

1. The clip's keys are turned into a qpos table (missing hinges keep `qpos0`) and resampled to a dense grid
   (`rate_hz`, default `1 / timestep` of the model) with a cubic spline per coordinate; root angular
   velocity and acceleration come from the splined quaternion ([spline.py](../src/physanim/spline.py)).
   The default end condition is not-a-knot, which keeps a ballistic root exact up to the clip ends; the
   natural end condition (`"spline_end": "natural"`) forces zero acceleration at both ends.
2. `mj_inverse` runs per sample with contacts and joint limits disabled (free-floating inverse dynamics).
   The generalised force on the free root joint is the wrench the motion needs from outside; on a
   character that may only touch the floor, it must come from the floor through the flagged feet.
3. Key-frame kinematics give foot heights and geom-pair distances.

What the required torques include: with contacts and joint limits off, `mj_inverse` returns the force that
realises the motion against inertia (armature included), gravity, Coriolis terms and the model's passive
forces (joint damping, springs). Dof friction (`frictionloss`) and equality constraints stay enabled, so
their constraint forces are part of the result too. For pure rigid-body torques remove them from the model
(or disable `frictionloss`, `equality`, `damper`, `spring` in its `<option><flag>`). Equality constraints
that tie the character to the world would also absorb part of the root wrench; such models are outside
what this check is meant for.

## Metrics

| metric | meaning | default limit |
| --- | --- | --- |
| `torque_ratio` / `torque_ratio_max` | peak required joint torque / actuator bound in the same direction per actuated hinge, with the time of the peak | <= 1.0 |
| `torque_impossible` / `torque_impossible_count` | hinges that need torque in a direction their actuators cannot push at all (one-way actuators), with the peak torque and its time | 0 |
| `stance_fz_min_bw` | smallest vertical root force over stance samples, in body weights; the floor cannot pull | >= 0.0 |
| `stance_fz_max_bw` | largest vertical root force over stance samples | off |
| `air_force_resid_bw` | largest root force in flight (no foot flagged), in body weights; nothing pushes in the air | off |
| `air_moment_resid_nm` | largest root moment in flight, N m (angular momentum must be conserved) | off |
| `cop_outside_mm_max`, `cop_outside_frac`, `cop_outside_windows` | centre of pressure the floor would need vs. the convex hull of the flagged feet's geoms, over the `cop_samples` stance samples with Fz >= `cop_min_fz_bw` (the fraction uses that count) | off |
| `flag_floating` / `flag_floating_count` | key frames where a flagged foot's lowest point is more than `contact_dz` above the floor | 0 |
| `penetration_mm` / `penetration_mm_max` | non-adjacent geom pairs of the character deeper than `min_depth_mm` at the keys | off |

Torque limits are joint torque intervals `[lo, hi]` (gear x actuator force), summed over the actuators on
each hinge, so asymmetric ranges (`forcerange="-1 10"`, a one-way motor with `ctrlrange="0 1"`) are kept:
a required torque `tau >= 0` is compared with `hi`, `tau < 0` with `lo`. The actuator force is bounded by
`forcerange` if force-limited (any actuator type) and, only for a pure motor (no activation dynamics,
fixed gain, no bias), by `gain x ctrlrange` if control-limited; both bounds are intersected. Servo-like
actuators (position, velocity: they have bias terms and a ctrlrange in joint units) and actuators with
activation dynamics without a forcerange count as unlimited. A joint's own `actuatorfrcrange` is
intersected with the sum. `torque_limits` lists the intervals; hinges with an unlimited actuator are listed
in `torque_unlimited`.
Because the whole ground wrench is assigned to the root, torques of the joints between the root and a
stance foot are not meaningful here; list them in `torque_skip` (substrings of joint names).

Only limits that are set are judged. Residual, CoP and penetration limits depend on the model and the
shot, so they are off until the user sets them. Report `result`: `FAIL` if any judged limit fails, else
`PASS`; `INFO` when no judged metric could be measured: no limits set, or only limits whose metric is
missing in this clip. A flight-only clip still measures the torque ratio and the floating-feet count, so
with the default limits it gives PASS or FAIL; it gives INFO only when those limits are turned off (or no
hinge has an actuator bound and no feet are configured). A limit whose metric was not measured (e.g. no
stance samples) is reported with `"pass": null`.

## Configuration

```json
{
  "feet": {"left": {"body": "foot_l"}, "right": {"body": "foot_r", "geoms": ["sole_r"]}},
  "floor_z": 0.0,
  "contact_dz": 0.012,
  "rate_hz": 600,
  "spline_end": "not-a-knot",
  "torque_skip": ["hip", "knee", "ankle"],
  "cop_min_fz_bw": 0.15,
  "cop_tolerance_m": 0.02,
  "penetration": {
    "min_depth_mm": 10,
    "skip_pairs": [["hand_r_geom", "tool_handle"]],
    "skip_body_groups": [["pelvis", "torso", "thigh_r", "thigh_l"]],
    "skip_visual_geoms": true
  },
  "limits": {"torque_ratio_max": 1.0, "stance_fz_min_bw": 0.0, "flag_floating_count": 0,
             "air_force_resid_bw": 0.05, "cop_outside_mm_max": 20, "penetration_mm_max": 10}
}
```

- `feet.<side>.geoms` defaults to every geom of the foot body; the support polygon and the lowest point are
  taken from their extreme points (exact for spheres, capsules and boxes).
- Pairs of geoms on the same body or on a parent and child body are never checked; `skip_body_groups`
  skips every pair whose two bodies are in one group; `skip_visual_geoms` skips geoms with
  `contype = conaffinity = 0`.
- Set a limit to `null` to turn a default off.

## Not covered

- Friction (slip) and contact-force distribution between the feet: the root wrench is the sum.
- Contacts other than the feet (hands on a wall, sitting).
- Muscle or actuator dynamics; the torque ratio is a peak against a constant limit.

## Planned (not in this module yet)

- **Feasibility optimizer**: adjust a clip to satisfy these metrics as constraints (momentum in flight,
  CoP inside support, torque limits) with a smooth low-dimensional correction, in the line of
  Liu & Popović 2002 and Safonova et al. 2004 (see [REFERENCES.md](REFERENCES.md)).
- **Tracker gate**: run a physics tracker on the clip and accept it only if the tracked motion stays close
  to the clip and the character does not fall.
