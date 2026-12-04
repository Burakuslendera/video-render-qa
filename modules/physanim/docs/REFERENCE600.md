# `Reference600` contract (rev 1)

One character's reference motion on a fixed 600 Hz grid. It is the hand-off between the tracker's reference
(studio adapter), the flight solver (`physanim.flight`) and the transfer sampler (R8/D3): all three read and
write exactly these fields. Code: `physanim/reference.py` (numpy only). Where this text and the code
disagree, `Reference600.validate()` is the tie-breaker and the text is a bug.

## Time base

- Rate is exactly **600 Hz**, `dt = 1/600 s`. It is a constant of the format, not a field a producer may vary.
- `t0` (float64, seconds) is the time of sample 0. Sample `k` is at `t_k = t0 + k / 600`. Times are never
  stored per sample; `Reference600.t` computes them. Producers must not resample onto a drifting grid: a
  source whose own times are off this grid is converted by the producer and the deviation is recorded in
  `meta["time_grid_max_dev_s"]`.
- `n` samples cover `[t0, t0 + (n-1)/600]`; the end is inclusive and is itself a sample.

### Two time axes, one offset

- **Contract axis (clip axis).** `t0`, `Reference600.t` and every event `t_sim` are on the source clip's time
  axis: clip time 0 is the clip's first key, so a reference with a pre-roll hold has `t0 < 0` (the tracker
  adapter: `t0 = -0.5`).
- **Tracker record axis (sim axis).** The tracker records its simulation from sample 0 of its reference, so a
  tracked record's own `t_sim` is `k / 600`, zero at the start of the pre-roll. Events in a tracker record
  (`dusme`, `itme`, ...) use that axis and the same field name `t_sim`. **Do not mix them.**
- `meta["sim_time_of_clip_zero_s"]` (required) is the offset between the two axes at the **start** of the
  record: for the tracker adapter the pre-roll length (0.5 s with the usual hold), the value a tracker record
  stores as `t_clip0_s`. `t_clip0_s` is **not** used in a `Reference600` meta (validate rejects it).
- **General mapping (a tracker record's reference clock can hold).** The tracker may stop its reference clock
  (gate waits, rate changes; `metrics.clock_hold_s`: in one measured set of 54 tracker records, 49 hold, up to
  0.58 s). Then record time and contract time are not a constant offset apart. The exact mapping is the record's
  per-step array `ref_clock_<label>` (clip time of the reference at each record step, float32, so about 1e-4 s
  resolution at 10 s): the record step `s` plays contract time `ref_clock_<label>[s]`. To find a
  `Reference600` event `t_sim` in a record, search `ref_clock_<label>` for it; do not add an offset.
- The simple formula `t_sim_record = t_contract + sim_time_of_clip_zero_s` holds **only for a record without
  reference-clock hold** (up to the first hold), and even then it is **one sample (1/600 s) late**: without a hold,
  record step `s` plays reference sample `s + 1`, so `ref_clock_<label>[s]` is `s / 600 - sim_time_of_clip_zero_s
  + 1/600`. Measured on two hold-free records: `(s / 600 - sim_time_of_clip_zero_s) - ref_clock_<label>[s]` is
  exactly -1 sample (-1/600 s). The offset-only formula is therefore good to one sample at best; a consumer that
  needs sample accuracy, or cannot check `clock_hold_s == 0`, must use `ref_clock_<label>` (the exact mapping).

## Arrays

All float64 (flags bool), C-contiguous (validate rejects other layouts), finite. `nq >= 8` (free root + at
least one hinge), `nv = nq - 1`.

| field | shape | unit | meaning |
| --- | --- | --- | --- |
| `q` | (n, nq) | m, rad | MuJoCo `qpos`: `q[:, 0:3]` root position, `q[:, 3:7]` root quaternion, `q[:, 7:]` hinge angles |
| `qvel` | (n, nv) | m/s, rad/s | MuJoCo `qvel`: `[0:3]` linear velocity of the **root body origin** (not the CoM), **world frame**; `[3:6]` root angular velocity, **root body frame**; `[6:]` hinge rates |
| `qacc` | (n, nv) or absent | m/s^2, rad/s^2 | `d qvel / dt` (see accuracy note) |
| `contact_flags` | (n, F) bool | | stance flag per foot per sample: the foot is meant to carry load (the producer's stance plan) |
| `contact_names` | F strings (tuple) | | column names, each `[a-z][a-z0-9_]*`, unique. The tracker adapter writes `foot_right`, `foot_left` in that order |
| `clamped` | (n, nv) bool, optional | | dof held at a joint limit in this sample (required with rule `zero_clamped`) |
| `key_mask` | (n,) bool, optional | | sample lies on a producer key / phase node (see below) |
| `strict_mask` | (n,) bool, optional | | sample lies inside a strict span, where the producer guarantees the source clip exactly |

Naming: `contact_flags` is the name clip format rev 2 uses for the same concept; clip rev 1 stores the two
feet as `foot_contact_right` / `foot_contact_left`, which map to the columns `foot_right` / `foot_left` here.

Layout of `q` / `qvel` follows the model the producer used (joint order = MuJoCo order, root first). The hinge
names are `meta["joint_names"]`. Ball and slide joints are not covered (same limit as the clip format,
`CLIP_FORMAT.md`).

`qvel` and `qacc` are the **producer's analytic derivatives** of the same curve that gave `q`, not finite
differences taken by the consumer.

**Accuracy of `qacc` (root angular part).** The tracker's root `qacc[:, 3:6]` is `2 vec(q* q'')` with the
unit-normalisation derivative dropped, so it is not the exact derivative of the stored `qvel[:, 3:6]`.
Measured on the `serve` clip: largest difference to a finite difference of `qvel` 0.95 rad/s^2, relative
3e-3. Linear and hinge parts are exact to round-off (7.6e-12 and 1.4e-10). Consumers needing an exact root
angular acceleration must differentiate `qvel` themselves. Producers that compute the exact derivative state
`meta["qacc_root_angular"] = "exact"`; the tracker adapter states `"approximate"` (optional key).

### Clamp velocity rule (`meta["clamp_velocity_rule"]`, required)

Producers may clip hinge values into the model's joint range. `qvel` and `qacc` must then agree with the stored
(clipped) `q`, because D3 uses `qvel` as the Hermite tangent and the flight solver builds angular momentum from
`qvel`. The meta key takes exactly one of:

| value | meaning |
| --- | --- |
| `zero_clamped` | `clamped[k, d]` is True where hinge dof `d` is held at its limit in sample `k`; there `qvel[k, d] == 0` **and** `qacc[k, d] == 0` exactly (checked by `validate`). The stored `q` is constant in the sample's neighbourhood only where the clip holds; at the first / last held sample the tangent is a kink, by design: the held value is the truth, the unclipped spline slope is not. The tracker uses the same rule when it builds its centroidal angular momentum (`ensure_L` zeroes the velocity of clamped samples) |
| `source` | no clamping information: `qvel` / `qacc` are the source's, unmodified. The only legal value for a producer that cannot report clamping; consumers must not assume consistency with `q` at limits |

Root dofs (0..5) are never clamped (validate rejects a mask on them). An unclamped producer writes
`zero_clamped` with an all-False mask.

**Overshoot between samples (consumers, R6).** Zeroing the held velocity reduces but does not remove overshoot
of a Hermite curve that uses `qvel` as the tangent. Measured beyond the joint limit: at 600 Hz samples
serve 9.2e-4 rad (165 points), `ref_P2_A` 2.0e-3 rad (363 points); at the 30 fps `key_mask` nodes up to
2.7e-2 rad (serve), because the source spline itself leaves the range. A sampler must therefore clamp
numerically to the joint range **after** interpolation, and expect a small acceleration step at clamp edges.

## Quaternion convention and hemisphere rule

- The root quaternion `q[:, 3:7]` is **w x y z** (scalar first), the MuJoCo order. Unit norm within 1e-6.
- Rotation maps root-body coordinates to world coordinates (MuJoCo `xquat` of the root body).
- Hemisphere rule (checked by `validate`, repaired by `hemisphere_fix`):
  1. sample 0 has `w >= 0` (if `w == 0`, its first non-zero component among x, y, z is positive);
  2. for every `k >= 1`, `dot(q_k, q_{k-1}) >= 0`.

  q and -q are the same rotation; the rule only fixes which one is stored, so a consumer may interpolate
  component-wise between neighbours without a sign test. Producers apply rule 1 as a single global sign,
  so a source whose sample 0 has a negative lead component comes out negated as a whole; rotations are
  unchanged and body-frame angular velocity is unchanged by the sign.

## Events

`events` is a list of dicts with **exactly** the keys `kind`, `t_sim`, `frame_sub`:

| key | type | meaning |
| --- | --- | --- |
| `kind` | str | full match of `[a-z][a-z0-9_]*(:[a-z0-9_]+)?` (a trailing newline is rejected). Optional `:suffix` names the subject (a foot, a contact label) |
| `t_sim` | float (s) | event time on the contract axis; may lie between two samples |
| `frame_sub` | int (Python or numpy integer) | `floor((t_sim - t0) * 600 + 1e-6)`: the last 600 Hz sample at or before the event; `0 <= frame_sub < n` |

- Sorted by `(t_sim, kind)`.
- `frame_sub` is redundant with `t_sim` and `t0` by design: it lets a consumer index the arrays without float
  arithmetic. `validate` rejects any disagreement. The 30 fps video frame of an event is
  `floor(t_sim * 30 + 1e-6)` when the axis is a 30 fps clip's.
- Defined kinds (producers may add more matching the grammar; consumers ignore kinds they do not know):

| kind | emitted by the tracker adapter | meaning |
| --- | --- | --- |
| `touchdown:<foot>` | yes | first sample of a flagged run for that foot. A foot flagged at sample 0 has no touchdown |
| `takeoff:<foot>` | yes | first sample after a flagged run |
| `racket_contact` | yes, for a clip with a single `contact_frame` | the clip's key contact (racket-ball) |
| `racket_contact:<label>` | yes, for full-point references (`contact_t` list) | one event per planned contact; `<label>` is the contact's label lower-cased with every character outside `[a-z0-9_]` turned into `_` (e.g. `P2.S1` -> `p2_s1`); the original labels are in `meta["contacts"]` |

Touchdown and take-off lie on the grid (`t_sim = t0 + frame_sub / 600`). **Origin of their times:** the stance
flags are the 30 fps clip flags sampled to the grid with the nearest key, so a flag change falls half a key
(about 1/60 s) after the key it was authored on. They are the tracker's 600 Hz flag times (what J1 means by the
600 Hz flag), not the authored key times.

## Key / phase node mask

Transfer samplers (D3) interpolate between producer nodes. `key_mask[k]` is True when sample `k` is on a node
the producer authored (for the tracker adapter: a source key time inside the clip's own range, i.e. no hold
padding; 30 fps keys land exactly on every 20th sample of a 30 fps clip). A sampler may use these as Hermite
nodes with `qvel` as the tangent. `strict_mask[k]` marks samples inside a strict span (the span's samples are
the clip's own, to round-off); a producer that does not know its strict spans omits the field. Both optional;
absence means "unknown", not "none".

**`mjbx-sample` and the tracker adapter mark different things.** The two differ on hold padding and on span
edges (D3 audit, keys46 r1: 174 versus 72 marked samples, of which 90 are padding keys and 12 phase ticks):

| producer | marks | does not mark |
|---|---|---|
| tracker adapter (C1) | source keys inside the clip's own range | hold padding, strict-span edges |
| `mjbx-sample` | every request key that lies on the grid (`key_t`, hold-padding keys included; `meta.pad_s` tells how many seconds each side), and every phase tick | strict-span edge knots |

A consumer that needs only authored keys subtracts the first `pad_s.pre` and the last `pad_s.post` seconds; the span
edges are `strict_mask` run boundaries (and `strict_spans` of the request). The SH09 check of `ref_backend`
(`_request_knots`) takes the knots from the REQUEST and requires `key_mask` to contain every on-grid request key and
at most one extra entry per contact change, so marking the span edges in `key_mask` would raise that check to FAIL:
the mask is kept as is and the difference is documented here.

## Metadata

`meta` is a JSON-able dict: string keys only (validate rejects other key types rather than let JSON rename
them), no NaN, values `None`/bool/int/float/str/list/dict. Consumers must ignore keys they do not know.

Required keys (validate checks presence and shape):

| key | value |
| --- | --- |
| `source` | str, producer name (`track.Reference` for the adapter) |
| `joint_names` | list of str, the `nq - 7` hinge names in MuJoCo order |
| `model_profile` | `{legs: str, ranges: str}`; the player build profile the arrays belong to. A consumer whose model profile differs must fail (R7) |
| `model_digest` | `{format, rev, hash[, json]}` or `null`; `format` / `rev` must equal the contract's `DIGEST_FORMAT` / `DIGEST_REV` (validate rejects others). `format` / `rev` are `physanim.model.DIGEST_FORMAT` / `DIGEST_REV` (`physanim-model-digest`, 1), `hash` is `digest_hash(model)` (64-hex sha256; same-build identity only, see `model.py`), optional `json` is `digest_to_json(model_digest(model))` (about 26 kB) for a tolerance compare (`compare_digests`) across builds. The producer builds the digest from the very model it generated the arrays with. `null` only when the producer cannot compute it (an engine without `model_digest`); a consumer treats `null` as "model not verified", never as a match |
| `clip_sha256` | 64-hex sha256 of the source clip file, or `null` when the source has no file |
| `spline` | str, interpolation that produced the 600 Hz samples (`natural_cubic` for the tracker) |
| `pad_s` | `{pre: s, post: s}`, hold padding added before / after the clip's keys |
| `sim_time_of_clip_zero_s` | float, offset between the tracker record axis and the contract axis (above) |
| `clamp_velocity_rule` | `zero_clamped` or `source` (above) |
| `time_grid_max_dev_s` | float >= 0, largest deviation of the producer's own sample times from the grid (0.0 if none) |

Recommended: `clip` (name), `contacts` (list of `{label, t_clip_s, kind}` for racket contacts),
`clamped_counts` (per joint, clamped sample count), `qacc_root_angular`, `quat_global_sign_flipped`.

## Storage

`Reference600.save(path)` writes one `.npz` (no pickles) and returns the path it wrote (`.npz` appended when
the given name lacks it): `format` = `"physanim-reference600"`, `rev` = 1, `rate_hz`, `t0`, `q`, `qvel`,
optional `qacc` / `clamped` / `key_mask` / `strict_mask`, `contact_flags`, `contact_names`, `events_json`,
`meta_json`. Arrays are stored exactly; `load(save(r))` returns arrays equal bit for bit and calls `validate`.
`load` raises `ReferenceError` for anything that is not a rev-1 file, including foreign npz files.

## Producer and consumer duties

- Producer: build, call `validate()`, report grid deviation in `meta`. The studio adapter is
  `physics/ref600_adapter.py` (`track.Reference` -> `Reference600`; acceptance: samples equal the source
  within 1e-12 except the clamped samples, where velocity and acceleration are zeroed by the rule).
- Consumer: call `validate()` (or `load`, which does) before use; never assume more than this document.
- Changing a field meaning or the rate bumps `rev`; adding optional fields or kinds does not.
