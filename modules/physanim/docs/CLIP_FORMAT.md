# Clip format (`physanim-clip`, rev 1 and rev 2)

Rev 1 is what the Python tools write today. Rev 2 is what `mjbx` (Rust, `modules/mjbx`) writes and reads;
it is rev 1 plus optional additions and stricter rules, see [Rev 2](#rev-2). Everything below up to
"Versioning" describes rev 1 and stays valid for rev 2 unless the Rev 2 section says otherwise.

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
| `foot_contact_padded` | integer: number of frames the rig had no flag for (written as False). Before the `mjbx-blender` exporter (D5) this was a dict per flag array; readers should accept both |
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
a required array increases `rev`. Rev 2 was introduced because it adds a rule that rev 1 readers do not
enforce (a sign-continuous root quaternion) and a byte-level writer contract; a reader that knows only
rev 1 still reads the arrays of a rev 2 file, because every rev 2 array and key is optional and unknown
ones are ignored.

## Rev 2

Rev 2 is the input and output of the Rust plugin: the same clip, with the 600 Hz timeline the physics
side uses, velocities, contact flags at 600 Hz, events and provenance. Reader and writer: `mjbx-io`
(`modules/mjbx/crates/mjbx-io`); command line: `mjbx` (`modules/mjbx/README.md`).

### Additional optional arrays

| key | shape, dtype | meaning |
| --- | --- | --- |
| `t_tick` | (N,) int64 | frame time on the 600 Hz grid, in ticks; strictly increasing; within half a tick of `t * 600` |
| `qvel` | (N, nv) float64 | MuJoCo `qvel` per frame; `nv = 6 + number of hinges` (free joint 6, one per hinge) |
| `contact_flags` | (M, F) bool | stance flags on the 600 Hz grid, the `Reference600` layout |
| `contact_names` | (F,) str | column names of `contact_flags`, each `[a-z][a-z0-9_]*`, unique |

### Additional sidecar keys

| key | meaning |
| --- | --- |
| `events` | `[{kind, t_sim, frame_sub}]`: `kind` is `[a-z][a-z0-9_]*(:[a-z0-9_]+)?`, `t_sim` finite seconds, `frame_sub = floor((t_sim - t0) * 600 + 1e-6)` as in `Reference600`; in time order |
| `model_digest` | the `physanim-model-digest` object (`hash` is 64 hex characters) |
| `synthetic` | `true` for a generated record that is not a capture or tracker output |
| `sim_time_of_clip_zero_s` | finite offset between the record time axis and clip time 0 |

`format` is `physanim-clip` and `rev` is 2. A rev 1 clip must not carry any of the rev 2 arrays or keys.

### Rules that rev 2 adds

- `root_quat` is **sign-continuous**: `dot(q[i], q[i-1]) >= 0` for every frame. Writers apply the
  `physanim.clip.continuous_quats` rule; when `qpos` is present its columns 3 to 6 follow. Upgrading a
  rev 1 file reports the number of frames it negated.
- `qvel` has `6 + J` columns, `J` the number of `q_<joint>` arrays.
- When a sidecar is present, `fps`, `frames` and `contact_frame` must equal the arrays, `duration_s`
  must equal `(frames - 1) / fps` and `joints` must name exactly the `q_<joint>` arrays. A mismatch is
  an error, not a warning.
- Input is limited (sizes, entry count, header size, rank) so a hostile file cannot exhaust memory; the
  limits are in `mjbx_io::limits` and a violation is an error naming the limit.
- A truncated file, bytes after the zip end record, trailing bytes in an array, duplicate zip entry
  names, an entry name that differs between local and central header, a CRC mismatch, object (pickle)
  arrays and unknown revisions are all errors. Nothing is read partially.
- A clip has at least 2 frames (as `physanim.clip.validate`).
- Where `mjbx` is stricter than `physanim.clip.validate` on rev 1 input, and why: the root quaternion norm
  must be within 1e-6 of 1 (physanim: 1e-3) and `t[i]` within 1e-9 (relative) of `t[0] + i / fps`
  (physanim: 1e-6 absolute). Both are the `Reference600` rules that rev 2 consumers rely on; rev 1
  producers write `arange / fps` and normalised quaternions, so a rev 1 file that only physanim accepts
  is reported by `verify` (V04) with the measured deviation instead of being passed on to rev 2.
- The rev 2 sidecar must have `name`, `frames` and `contact_frame`. `frame_sub` of an event is computed
  with `t0 = t[0]`. `contact_flags` has one row per 600 Hz tick from the first to the last `t_tick`.

### Sidecar canonical form

Writing and every comparison of a sidecar with a rewrite use one canonical form, so semantically equal
sidecars compare equal: `null` (for `site`, `events`, `model_digest`, `synthetic`,
`sim_time_of_clip_zero_s`), an empty `events` list and `synthetic: false` are the same as an absent key;
`fps`, `duration_s` and `sim_time_of_clip_zero_s` are real numbers (`30` is `30.0`); event times are real
numbers. Keys the reader does not interpret are kept verbatim. `mjbx upgrade` lists the keys the canonical
form dropped or rewrote (`sidecar_keys_normalised`), so nothing is lost silently.

`frames` (and `contact_frame`) are the opposite: whole JSON integers, strictly. `"frames": 331.0` is refused
with a message that names the key (`sidecar key 'frames' must be a whole number written without a decimal
point`), it is not accepted and normalised. A count has no unit that could be written two ways, and accepting
`331.0` would let a producer's float formatting bug (`frames` computed as `n / 1`) pass unseen.

### Writer contract (byte-deterministic output)

For one input the writer produces the same bytes on every run and every host of the same platform:

- `.npz`: entries sorted by key and named `<key>.npy`; method *stored*; DOS time 1980-01-01 00:00:00; no
  extra fields, data descriptors, comment or zip64; version needed 20; version made by 20 (MS-DOS);
  attributes 0.
- `.npy`: format version 1.0; the header text and padding NumPy writes (`{'descr': ..., 'fortran_order':
  False, 'shape': (..), }`, padded with spaces to a multiple of 64 bytes, newline last); C order, little
  endian. A `site_pos` without a site is three NaN, written as the one quiet NaN `0x7ff8000000000000`.
- Sidecar: UTF-8 without a BOM, ASCII only (`\uXXXX` escapes), keys sorted, one space of indent per
  level, final newline; numbers in the shortest form that parses back to the same `f64`.
- Nothing depends on the clock, the working directory, the user name or the insertion order.

### Content hash

`content_sha256` identifies the arrays independent of the container: SHA-256 over, for every array in key
order, `u32 len(key) | key | u32 len(descr) | descr | u32 ndim | u64 dims... | u64 len(data) | data`, all
integers little endian, `descr` the NumPy dtype string (`<f8`, `<i8`, `|b1`, `<U5`, ...). The same
arrays give the same hash in a stored, deflated or NumPy-written container.

### `mjbx verify` and `mjbx selftest`

Both print a `gate-result/1` document ([GATE_RESULT.md](../../../docs/GATE_RESULT.md)): gates `V01` to
`V10` for `verify` and `T01` to `T12` for `selftest`. Exit 0 only for PASS or WARN; NOTM (not measured),
FAIL and "nothing measured" give 1. `V10` computes coverage from a per-item record of what the checks
actually compared: an item is *validated* only when a check compared all of its elements. An item that a
check compared only in part (`site_world`: the producer's per-frame site position has a rule only at the
contact frame, so one row of N is compared) or that no check covers (carried arrays and keys) is kept by
the round trip and reported as WARN; an item that was not reached is NOTM. Before the verdict the tool
checks that the validated, carried and unchecked lists partition the items and that no item was compared
beyond its size; a violation is an internal error (exit 4), never a verdict. A clip with a site but no
contact frame has nothing to compare `site_world` with: that part is SKIP and the array is carried.

### `mjbx import-rec`

Converts one player of a studio `match-rec` record (`rec.npz`, 600 Hz, `qpos_<label>`) into a rev 2 clip.
It takes `qpos` (root position, root quaternion made sign-continuous, hinges in the model's joint order),
`qvel_<label>` when present and `t_step`. It decimates by an integer divisor of 600 (frames are samples,
nothing is interpolated) and records `t_tick`. It does not take events, ball or body arrays. The record
has no foot contact flags, so the caller must pass `--foot-flags none` and the sidecar says the flags are
all false. Joint names come from the MJCF (`--model`) or `--joints`; a count that differs from the record
is an error.

### Older studio clips

Clips in the studio asset folder that predate the rev 1 key set (a contact site named `face_site_pos`
instead of `site_pos`, a sidecar without `format`) are not rev 1 and are rejected with the first missing
key in the message. They are not converted silently.
