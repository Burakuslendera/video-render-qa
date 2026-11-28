# Clip format (`physanim-clip`, rev 1)

A clip is one character's motion as joint coordinates of a MuJoCo model, sampled at a fixed frame rate.
It is the hand-off between the animation tool (Blender), the physics checks and any downstream consumer
(a tracker, a renderer). Two files share a base name:

```
<name>.npz    arrays (NumPy savez, no pickles)
<name>.json   metadata (optional for readers; always written by physanim and export_clip.py)
```

## Model layout

The clip addresses a MuJoCo model whose joint 0 is a **free joint** on the root body (for a humanoid, the
pelvis) and whose other joints are **hinges**. Ball and slide joints are not covered by rev 1. Bodies
without joints are allowed.

## Required arrays

N = number of frames.

| key | shape, dtype | meaning |
| --- | --- | --- |
| `fps` | () float64 | frames per second |
| `t` | (N,) float64 | frame times in seconds; `t[i] = t[0] + i / fps` (writers use `t[0] = 0`) |
| `root_pos` | (N, 3) float64 | root body origin, metres (free-joint `qpos[0:3]`) |
| `root_quat` | (N, 4) float64 | root orientation, unit quaternion **w x y z** (free-joint `qpos[3:7]`) |
| `q_<joint>` | (N,) float64 | one array per hinge, radians, named after the MuJoCo joint; the MuJoCo joint value (`qpos`), so a hinge with `ref` rests at its `qpos0`, not at 0 |
| `contact_frame` | () int64 | the clip's key contact frame (e.g. a grab), `-1` for none |
| `site_pos` | (3,) float64 | contact site position at `contact_frame`, in the root frame; all NaN when there is no contact frame or no site |
| `foot_contact_left` | (N,) bool | the left foot is meant to carry load in this frame |
| `foot_contact_right` | (N,) bool | the right foot is meant to carry load in this frame |

Rules:

- `root_quat` may change sign between frames (q and -q are the same rotation); readers make it
  sign-continuous before interpolating.
- Hinge values stay inside the MuJoCo joint range; the Blender exporter clamps and counts violations.
- In Blender the bone angle is `q - qpos0` (the rig is built at `qpos0`); the scripts add and subtract the
  rest value, so clips always hold MuJoCo joint values.
- A clip may leave hinges out; readers then use the model's `qpos0` (or a default pose they are given) and
  report the missing joints. A `q_<joint>` that the model does not have is an error.
- The *contact site* is a MuJoCo site chosen by the producer (a hand, a tool tip, a foot). Its name is
  stored in the metadata as `site`.
- Foot flags are the producer's stance plan. Which bodies are the left and right foot is decided by the
  consumer (see `feet` in [FEASIBILITY.md](FEASIBILITY.md)).

## Optional arrays

| key | shape | meaning |
| --- | --- | --- |
| `qpos` | (N, nq) | the full MuJoCo qpos per frame (must agree with the named arrays) |
| `site_world` | (N, 3) | contact site position per frame in the clip frame, as computed by the producer |
| `joint_names` | (J,) str | hinge names in MuJoCo order |

`site_world` is what makes the Blender round trip checkable: `physanim verify` recomputes the site with
MuJoCo forward kinematics and compares.

## Metadata (`<name>.json`)

Written keys: `format` (`"physanim-clip"`), `rev` (1), `name`, `fps`, `frames`, `duration_s`,
`contact_frame`, `site`, and, from the Blender exporter:

| key | meaning |
| --- | --- |
| `joints` | per hinge: `qposadr`, `range_rad` |
| `markers` | `[{frame, name}]` in clip frames (markers outside the exported range are dropped) |
| `site_pos_root_local` | `site_pos` as a list, or null without a contact frame or site |
| `scene_frame_start` | Blender frame that became clip frame 0 |
| `contact_frame_outside_range` | true if the rig's contact frame lies outside the exported range (then `contact_frame` is -1) |
| `foot_contact_frames` | number of flagged frames per foot |
| `foot_contact_padded` | per flag array, frames the rig had no flag for (written as False) |
| `clamped_samples` | per hinge, samples clamped into the MuJoCo range |
| `rig_source`, `exporter` | where the rig and the file came from |
| `meta` | free-form, carried from the key table |

Readers must ignore keys they do not know.

## Clip frame

The format does not fix a world placement. A convention that works well: the character starts at the
origin facing +x, z up, floor at z = 0, and a consumer places the clip with a yaw about z plus an xy
offset. Record the convention used in the metadata.

## Versioning

Additive changes (new optional arrays or metadata keys) keep `rev` 1. Renaming or changing the meaning of
a required array increases `rev`.
