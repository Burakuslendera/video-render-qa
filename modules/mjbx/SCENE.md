# Scene document `mjbx-scene/1`

One shape, one owner. The Rust types in `crates/mjbx-io/src/check/scene.rs` define `mjbx-scene/1`; this
page describes them. The Blender scene reader (package D5, `mjbx_blender/scene_probe.py`,
`scene_to_dict`) writes exactly this shape and `mjbx check --scene` reads exactly this shape. There is no
adapter and no second shape under the same schema string. A change to the shape is a change to
`scene.rs` first, then to the writer.

Strict reading: an unknown key is an error, a duplicate key is an error, a wrong type is an error. A field
marked optional may be absent or `null`; the gate that needs it then reports NOTM (not measured), never PASS.

## Fields

`*` = required key (the value may still be an empty list). Everything else is optional.

```
{
  "schema": "mjbx-scene/1",                        *
  "blender": "5.0.0",                              Blender version string
  "scene": {                                       *
    "name": "Scene",
    "fps": 30,                                     *  render.fps (positive integer)
    "fps_base": 1.0,                               *  render.fps_base (positive, finite)
    "frame_start": 1,                              *  first exported frame (integer)
    "frame_end": 250,                              *  last exported frame, inclusive, >= frame_start
    "frame_current": 1,
    "frame_map_old": 100, "frame_map_new": 100,       render.frame_map_old / _new; both or neither
    "flags": {"foot_contact_left": [true, ...],       stance flags per exported frame, equal lengths
              "foot_contact_right": [false, ...],
              "origin": "stored_runs"}                  optional: where the flags come from ("stored_runs" or
                                                       "independent"); see X04 in CHECK.md
  },
  "markers": [{"name": "m", "frame": 1}],          *
  "armatures": [                                   *
    {"name": "rig", "properties": {...},
     "bones": [
       {"name": "knee", "parent": "thigh",
        "rotation_mode": "XYZ",                    QUATERNION, AXIS_ANGLE, XYZ, XZY, YXZ, YZX, ZXY or ZYX
        "use_connect": false,                      bone.use_connect
        "lock_location": [true, true, true], "lock_rotation": [false, true, true],
        "constraints": [{"name": "mujoco_range", "type": "LIMIT_ROTATION", "mute": false,
                         "owner_space": "LOCAL", "use_legacy_behavior": false,
                         "limits": {"x": {"use": true, "min": -1.0, "max": 1.0}, "y": {...}, "z": {...}}}],
        "range_rad": [-1.0, 1.0],                  joint range of the rig, radians (finite, increasing)
        "qpos0": 0.5}                              rest value of the hinge, radians (finite)
     ]}
  ],
  "empties": [{"name": "site", "type": "EMPTY", "properties": {...}}],   *
  "animation_data": [                              *  one entry per object, as Blender has it
    {"object": "rig", "action": "Act", "slot": "OBrig"}      action and slot are null when none
  ],
  "actions": [                                     *
    {"name": "Act", "slots": [{"identifier": "OBrig", "name_display": "rig", "curves": [
      {"data_path": "pose.bones[\"knee\"].rotation_euler", "array_index": 0, "n_keys": 31,
       "interpolation": ["BEZIER"], "extrapolation": "CONSTANT", "mute": false,
       "frame_range": [1.0, 31.0]}]}]}
  ]
}
```

The required fields of an object: `bones[].name`; `armatures[].name`, `.bones`; `empties[].name`, `.type`;
`markers[].name`, `.frame`; `animation_data[].object`; `actions[].name`, `.slots`; `slots[].identifier`,
`.curves`; `curves[].data_path`, `.array_index`, `.n_keys`, `.interpolation`; `constraints[].name`, `.type`;
`limits[axis].use`, `.min`, `.max`. All other fields listed above are optional. `constraints[].influence` is written
only when it is not 1: a scene keyed with `joint_range` `keep` leaves the range limit on the bone with influence 0
(it does not act; `range_rad` still reads its range), and a default scene has no `influence` key.

Consistency rules the reader enforces: bone names are unique over all armatures (one rig per check);
armature names, action names and `animation_data` objects are unique; an `animation_data` entry that names
an action must name one that is listed, and a slot that the action has.

## What the gates take from it

| gate | fields |
|------|--------|
| X01 | `bones[].range_rad` (against the sidecar `joints[].range_rad` and/or `joint_ranges[]`) |
| X04 | `scene.frame_start`, `scene.frame_end`, `scene.flags` (one boolean per scene frame; the clip runs at `scene_density` times the scene rate, see CHECK.md) |
| X05 | `bones[].qpos0` (against the model `ref`) |
| X06 | `bones[].range_rad`, `bones[].qpos0` |
| X07 | `bones[].rotation_mode`, `bones[].use_connect`, and the curves of the action and slot that `animation_data` binds to the armature (`actions[].slots[].curves[].data_path`) |
| X09 | `scene.fps`, `scene.fps_base` (times the sidecar `scene_density` it is the clip rate), `scene.frame_map_old`, `scene.frame_map_new` |
| X10 | `scene.frame_start`, `scene.frame_end`, `scene.fps`, `scene.fps_base` (f32 frame quantisation) |

### X07 and the key paths

A curve is placed by its `data_path`, as Blender writes it: `pose.bones["<name>"].<property>`. The name
escapes `\` and `"` with a backslash.

* The property must be one of `rotation_euler`, `rotation_quaternion`, `rotation_axis_angle`, `location`,
  `scale`. A rotation property must be the one of the bone's `rotation_mode` (Euler for the six Euler modes).
  `location` on a bone with `use_connect: true` is a FAIL; with `use_connect` unknown it is NOTM.
* Any other property of a pose bone (`delta_rotation_euler`, a custom property `["x"]`, a typo) is NOTM, and
  the message names the data path.
* A path that cannot be read at all (a typo, another datablock) is NOTM, and the message names it.
* A path for a bone the armature does not have is a FAIL.
* A transform of the armature object itself (`location`, `rotation_euler`, ... without `pose.bones`) is not a
  bone key; it is counted in `detail.object_curves_ignored_<armature>`.
* A bone the clip animates as a hinge needs a rotation curve (Euler, quaternion or axis-angle) that is not muted
  (`mute` is not true) and has keys (`n_keys` above 0). `scale` or `location` keys, muted curves and empty
  curves do not drive a hinge: NOTM, naming the bone.
* No `animation_data` entry for the armature, an action bound without a slot, or a bone of the clip with no
  curve at all: NOTM. An armature with no action bound has no keys; its hinges are then NOTM too.

## What D5 must emit (changes relative to the current `scene_to_dict`)

Update (A3 part 2): all three fields below are emitted today by `blender/mjbx_blender/scene_probe.py` (`_bones` writes `qpos0` and
`range_rad`, `_flags` writes `scene.flags` with `origin = stored_runs`); `test_bridge.py::test_scene_probe_carries_qpos0_range_rad_and_flags`
checks them against MuJoCo on Blender 5.3.0. The text below is kept as the specification they follow.

The current output of `scene_to_dict` is read as it is (checked on a real Blender 5.3 scene with a 31 hinge
rig: `tests/fixtures/scene_probe_real.json`). To make X01, X04, X05 and X06 measurable the reader needs three
more fields that Blender can provide:

1. `bones[].qpos0` (number, radians). The rest value of the hinge. In the real rig it is in the armature
   property `mujoco_qpos0` (a JSON text, hinge name to value); write the entry of this bone, `null` for a
   bone without one (the free root).
2. `bones[].range_rad` ([min, max], radians). The joint range of the rig. In the real rig it is the enabled
   `LIMIT_ROTATION` constraint (`mujoco_range`) on the one axis that the bone may rotate about (the axis
   whose `lock_rotation` entry is false); `null` when the bone has no such constraint.
3. `scene.flags` (`foot_contact_left`, `foot_contact_right`: one boolean per frame from `frame_start` to
   `frame_end`). The stance flags of the scene; omit it (or `null`) when the rig does not carry them, then X04
   reports the flag comparison as not measured. `scene.flags.origin` (optional) says where they come from:
   `stored_runs` (what `scene_probe` writes: the stance runs the importer stored on the rig, the same data the
   exporter reads) or `independent` (reserved). X04 reports only FAIL (a difference) or NOTM (agreement) today,
   whatever `origin` or `source_sha256` say, because it has no reader of an independent flag source (CHECK.md).

Everything else stays as it is. `data_path` must remain `fcurve.data_path` unmodified, and the writer must not
add keys that are not in this document without a change to `scene.rs` first.
