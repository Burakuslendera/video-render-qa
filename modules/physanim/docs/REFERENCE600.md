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
  `meta`.
- `t0` is on the **producer's time axis**, which is the source clip's: clip time 0 is the clip's first key,
  so a reference with a pre-roll hold has `t0 < 0`. `t_sim` in events is on the same axis.
- `n` samples cover `[t0, t0 + (n-1)/600]`; the end is inclusive and is itself a sample.

## Arrays

All float64, C-contiguous, finite. `nq >= 8` (free root + at least one hinge), `nv = nq - 1`.

| field | shape | unit | meaning |
| --- | --- | --- | --- |
| `q` | (n, nq) | m, rad | MuJoCo `qpos`: `q[:, 0:3]` root position, `q[:, 3:7]` root quaternion, `q[:, 7:]` hinge angles |
| `qvel` | (n, nv) | m/s, rad/s | MuJoCo `qvel`: `[0:3]` root linear velocity, **world frame**; `[3:6]` root angular velocity, **root body frame**; `[6:]` hinge rates |
| `qacc` | (n, nv) or absent | m/s^2, rad/s^2 | `d qvel / dt` component by component (root angular part: derivative of the body-frame components) |
| `contact` | (n, F) bool | | stance flag per foot per sample: the foot is meant to carry load (the producer's stance plan, as in the clip format) |
| `contact_names` | F strings | | column names, each `[a-z][a-z0-9_]*`, unique. The tracker adapter writes `foot_right`, `foot_left` in that order |

Layout of `q` / `qvel` follows the model the producer used (joint order = MuJoCo order, root first). The
hinge names are not part of the arrays; producers should list them in `meta["joint_names"]`. Ball and slide
joints are not covered (same limit as the clip format, `CLIP_FORMAT.md`).

`qvel` and `qacc` are the **producer's analytic derivatives** of the same curve that gave `q`, not finite
differences of `q` taken by the consumer. Consumers that need consistency must check it themselves. Where a
producer clamped `q` into a joint range, `qvel` is whatever the producer states in `meta`; the tracker adapter
passes the source velocity through unchanged.

## Quaternion convention and hemisphere rule

- The root quaternion `q[:, 3:7]` is **w x y z** (scalar first), the MuJoCo order. Unit norm within 1e-6.
- Rotation maps root-body coordinates to world coordinates (MuJoCo `xquat` of the root body).
- Hemisphere rule (checked by `validate`, repaired by `hemisphere_fix`):
  1. sample 0 has `w >= 0` (if `w == 0`, its first non-zero component among x, y, z is positive);
  2. for every `k >= 1`, `dot(q_k, q_{k-1}) >= 0`.

  q and -q are the same rotation; the rule only fixes which one is stored, so a consumer may interpolate
  component-wise between neighbours without a sign test. Producers apply rule 1 as a single global sign,
  so a source whose sample 0 has `w < 0` comes out negated as a whole; rotations are unchanged.

## Events

`events` is a list of dicts with **exactly** the keys `kind`, `t_sim`, `frame_sub`:

| key | type | meaning |
| --- | --- | --- |
| `kind` | str | `^[a-z][a-z0-9_]*(:[a-z0-9_]+)?$`. Optional `:suffix` names the subject (a foot) |
| `t_sim` | float (s) | event time on the time base above; may lie between two samples |
| `frame_sub` | int | `floor((t_sim - t0) * 600 + 1e-6)`: the last 600 Hz sample at or before the event; `0 <= frame_sub < n` |

- Sorted by `(t_sim, kind)`; duplicates of the same kind at the same time are not allowed to carry
  different meaning, but are not rejected.
- `frame_sub` is redundant with `t_sim` and `t0` by design: it lets a consumer index the arrays without
  float arithmetic. `validate` rejects any disagreement. The 30 fps video frame of an event is
  `floor(t_sim * 30 + 1e-6)` if the axis is a 30 fps clip's, with sub-step `frame_sub mod 20` relative to
  a video frame that starts on the grid.
- Defined kinds (producers may add more matching the grammar; consumers ignore kinds they do not know):

| kind | emitted by the tracker adapter | meaning |
| --- | --- | --- |
| `touchdown:<foot>` | yes | first sample of a flagged run for that foot. A foot flagged at sample 0 has no touchdown |
| `takeoff:<foot>` | yes | first sample after a flagged run |
| `racket_contact` | yes, when the clip has a contact frame | the clip's key contact (racket-ball), clip time of `contact_frame` |

Touchdown and take-off lie on the grid (`t_sim = t0 + frame_sub / 600`).

## Metadata

`meta` is a free-form JSON-able dict (no NaN). Recommended keys: `source`, `joint_names`, `time_grid_max_dev_s`
(largest deviation of the producer's own sample times from the grid, 0.0 if none), `clip`. Consumers must ignore
keys they do not know.

## Storage

`Reference600.save(path)` writes one `.npz` (no pickles): `format` = `"physanim-reference600"`, `rev` = 1,
`rate_hz`, `t0`, `q`, `qvel`, optional `qacc`, `contact`, `contact_names`, `events_json`, `meta_json`. Arrays
are stored exactly; `load(save(r))` returns arrays equal bit for bit and calls `validate`.

## Producer and consumer duties

- Producer: build, call `validate()`, report grid deviation in `meta`. The studio adapter is
  `physics/ref600_adapter.py` (`track.Reference` -> `Reference600`; acceptance: samples equal the source
  within 1e-12).
- Consumer: call `validate()` (or `load`, which does) before use; never assume more than this document.
- Changing a field meaning or the rate bumps `rev`; adding optional fields or kinds does not.
