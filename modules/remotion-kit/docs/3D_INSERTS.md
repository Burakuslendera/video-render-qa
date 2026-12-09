# 3D inserts: Blender clips with alpha in a Remotion scene

A 3D insert is a short clip rendered by Blender with a transparent background and placed in a 2D or 2.5D scene frame by
frame. The kit side is `Insert3D`; the Blender side is `blender/insert_export.py`; the check before a render is
`insert-check`. In 3D clips the notebook style applies to textures only: no cursor and no notebook scene appear in a 3D
insert. Use 3D at the key, animated moments of a video, not everywhere. The covered area of an insert is reported as information and has no limit here: the limit on the share of the frame a 3D canvas may cover applies to 3D inside a 2.5D scene, not to full-frame inserts between scenes.

## Files

| file | role |
|---|---|
| `schema/insert-contract.json` | the pinned contract (single source; the Python tool and the TypeScript pins are tested against it) |
| `blender/insert_export.py` | renders the open scene as PNG RGBA frames plus `insert.json`; sets the whole contract and reads it back |
| `blender/make_fixture.py` | the unit fixture of the tests, built in code (no `.blend`) |
| `src/bridge/Insert3D.tsx`, `src/bridge/manifest.ts` | the component and the manifest checks (`insertProblems`) |
| `python/src/render_qa/insert_check.py` | `insert-check`: manifest and file check, covered-area report |
| `tools/regenerate_segment.py` | the scripted real-physics chain (see below) |

## The carrier: a PNG sequence

8-bit RGBA, straight alpha, shown with `<Img>`, one file per frame. The frame number of the enclosing `<Sequence>` is the
file number, so there is no decoder, no seek and no clock. Measured before it was chosen (Remotion 4.0.547, Blender 5.3.0,
Cycles CPU, three interleaved runs, each carrier from frame 0 and from the middle; ground truth is analytic: a frame code,
a constant sRGB patch (200, 100, 50), exactly zero on pixels whose source alpha is 0):

| carrier | seek / hash determinism | patch error (limit 1) | transparent pixels that are not background | cost over an empty composition at 1080p |
|---|---|---|---|---|
| PNG 8-bit `<Img>` | exact / identical | 0 | 0 | +59 ms per frame |
| PNG 16-bit `<Img>` | exact / identical, decodes bit-identical to 8-bit | 0 | 0 | +49 ms |
| ProRes 4444, `<OffthreadVideo transparent>` | exact / identical | 4 | 0 | +728 ms |
| ProRes 4444, `@remotion/media` `<Video>` (needs `@mediabunny/prores`) | exact / identical | 2 | 0 | +159 ms |
| VP9 alpha, `<OffthreadVideo transparent>` | exact / identical | 7 | 271,566 (up to 11 levels) | +1,145 ms |
| VP9 alpha, `@remotion/media` `<Video>` | exact / identical | 7 | 263,718 | +165 ms |

Both video codecs miss the colour or alpha tolerance with the encode settings tried (one setting per codec; other
settings were not tried). PNG 8 and 16 tie on speed (8-run medians 331.1 and 330.2 ms at 1080p, inside the run-to-run
spread); 8-bit won on size (1,355,564 against 2,299,344 bytes for 24 frames at 1080p) with the same decoded pixels, a
judgement call. Absolute times were measured on a loaded machine and are inflated; use the ordering. The renders used the
software GL path. Leak-guard blocks video files, `.blend` and `.exr` and files over 2 MiB, so a PNG sequence needs no
allow-list entry; long inserts belong in LFS or outside git.

## The contract

`insert_export.py` sets these values itself and reads them back from the live scene; `insert-check` and `Insert3D`
refuse a manifest that deviates:

| area | value |
|---|---|
| engine | Cycles, CPU, 32 samples, seed 7, animated seed off, adaptive sampling off, denoise off |
| output | PNG, RGBA (straight alpha), 8 bit, transparent film, dither 0, output colour management Follow Scene |
| colour | view transform Standard, look None, exposure 0, gamma 1, curve mapping off, display device sRGB |
| time | scene rate equals the composition rate (the render stops otherwise); frame count equals the enclosing duration; the motion-blur switch is `temporalBlurOff = true` |
| names | `f000.png`, `f001.png`, ... counted from 0 |

Why Standard: AgX and Filmic shift designed colours (AgX looked washed out in an earlier test); a tone-mapped look is a
scene decision, not an engine default. On the Remotion side the K1 Stage uses sRGB output and no tone mapping, so a patch
rendered in Blender lands within one level of its sRGB value in the frame.

The manifest also records the Blender version (a different build than the pinned one is a warning on regeneration),
the covered area per frame (share of pixels with alpha above 0 and their bounding box) and a note. The PNG files keep
Blender's colour chunks and lose its text chunks (scene path, date, render times): `insert-check` refuses a frame that
still has them.

## Placement

"Resolution" means the manifest against the real file; the composition may be any size. Place the insert at an integer
pixel offset at scale 1 (Insert3D refuses a fractional offset at scale 1). Any other scale resamples the frame, the
colour and the alpha edge: a documented scene choice that the contract tests never use.

```tsx
<Sequence from={30} durationInFrames={manifest.frames}>
  <Insert3D manifest={manifest} src={staticFile('inserts/jump')} x={100} y={50} />
</Sequence>
```

## Rendering an insert

```sh
blender-run --blend scene.blend -- --python blender/insert_export.py -- --out DIR --width 240 --height 320 \
    --fit front --margin 0.12 --emission --hide racket_face,racket_handle
insert-check DIR --fps 30 --frames 61 --expect-blender 5.3.0
```

`--fit front|side` frames the union of the visible meshes over the whole frame range with a static orthographic camera;
`--emission` gives every visible mesh a flat emission of its base colour (no light, the colour on screen is the colour in
code); `--hide` hides objects from the render. Blender is found by `blender-run` (`--blender`, `RENDER_QA_BLENDER`,
`[blender] exe`, PATH); the tests that need it skip with a reason when it is absent. Do not download a Blender build for
this: one pinned build is chosen outside this tool.

## Real-physics segments

`test/segments/jump` and `test/segments/fall` are cuts of recorded MuJoCo simulations carried through the existing bridge
(`mjbx import-rec`, `physanim dump-rig`, Blender `apply_clip.py`, `mjbx check`, `mjbx-blender export-gltf`) by
`tools/regenerate_segment.py`; each has a `PROVENANCE.md` with the source, hashes, commands and every gate result. The
`jump` segment also holds a rendered insert. Requirements to regenerate: `cargo build -p mjbx-cli -p mjbx-blender`,
`MJBX_BLENDER_BIN` (or `--mjbx-blender`), the physanim environment (`uv sync` in `modules/physanim`) and a Blender build.
`modules/mjbx` and `modules/physanim` are read only for this work.

Known findings recorded with the segments (numbers in each `chain.json` and `PROVENANCE.md`):

- **X06 FAIL is the recording's own excess, not a chain error.** MuJoCo joint limits are soft constraints, so the recorded
  simulation leaves the model's declared ranges (jump: 3 joints, worst 0.149 rad; fall: 14 joints, worst 0.572 rad).
  `clip.npz` holds the recorded values exactly (difference 0), and X06 reports exactly the excess of the raw recording
  (each sample counted once per range source, 3 here, and the worst values equal within 1e-6 rad). `chain.json`
  (`joint_range.x06_parity`) and a test check this, so a violation the chain itself creates still fails. No tolerance is
  applied to the gate.
- **The body and the insert show the range-clamped pose, not the recording.** `mjbx-blender plan` writes every hinge at
  its range edge (gate IP03 WARN: jump 69 samples of 3 joints, fall 9,432 samples of 14 joints). The glTF body, `fk.npz`
  and the Blender insert are that clamped pose; `chain.json` (`body_vs_recording`) holds the gap to the forward kinematics
  of the unclamped recording. `mjbx-blender plan --joint-range keep` (dense mode only; added with #152) can write the
  recorded value instead of the clamp, but these segments are not planned with it yet (they use the default `clamp`), and
  `modules/mjbx` is read only here, so the clamp is documented and not removed. Switching the chain to `keep` is a separate
  change.
- `import-rec` writes every foot flag false, so `physanim check` and the flight metrics are information only; the fall
  segment has foot slip (see its provenance).

`Insert3D` also reads the PNG header of every frame it shows (8-bit colour type 6): a carrier without alpha is refused
even when its manifest says RGBA. The manifest file is written with LF line ends and one line per frame of the covered
area, so its hash does not depend on the platform.

## The glTF body: the fall clip in a Stage

`MjbxBody` puts the glb of a recorded clip (from `mjbx-blender export-gltf`) into a kit `Stage`; `useMjbxRig` loads it
inside a `delayRender`. Render the `Stage` only once `useMjbxRig` returns a rig: a `Stage` that is already mounted
is not redrawn when the rig arrives. The pose at a frame is the track value at sample `frame - from` (a pure function of the frame
number; no `AnimationMixer`, no clock), so a render that starts at any frame shows the same pixels as the full render.
The clip rate (`fps` of `fk.npz` / `fk.json`) is required and is checked against the glb time step; a one-sample glb is
refused.

| what | rule |
|---|---|
| axes | the glb's `mjbx_yup` node does the one Z-up to Y-up conversion, `(x, y, z) -> (x, z, -y)`; no second conversion in the component |
| colour | the Stage canvas has no tone mapping and sRGB output (`STAGE_COLOR`), the default materials set `toneMapped = false`; no change to the Stage was needed |
| scale | glTF is metres; `scale` is world px per metre |
| placement | `anchorPosition(rig, sample, { at, yaw, scale })` gives the `position` that puts the root of that sample on `at` (the recordings sit metres from the origin); `yaw` turns the body about the up axis so a fall happens across the screen |
| root motion | `rootMotion: 'world'` keeps the clip's travel, `'inPlace'` removes the horizontal root travel (`rootHome` is where it is pinned) |
| meshes | leaves (`extras.mjbx_key`) get `meshFor(key)`: neutral flat spheres by default, plus thin cylinders for `limbs`; the racket leaves and `face_site` have no mesh (hidden) |

Neutral by design: a body of flat grey primitives, no cursor and no notebook scene (in 3D the notebook style applies to
textures only, and there are none here). Use `meshFor` for the identity of a video; the engine has none.

**Caveat, kept visible: the body is the range-clamped pose, not the recording.** `mjbx-blender plan` writes every hinge at
its range edge (gate IP03 WARN), and the recorded simulations leave the model's joint ranges (MuJoCo limits are soft). The
fall body therefore deviates from the unclamped recording by up to 49.9 mm per leaf (52 of 61 frames above 1 mm), a foot
capsule is inside the floor on 22 frames (1 frame in the recording), and its foot slip is 25.9 mm per frame at most
(22.3 mm in the recording). The numbers are in `test/segments/fall/chain.json` (`import_clamp`, `body_vs_recording`) and
in its `PROVENANCE.md`; the demo shows this pose. Removing the clamp needs a change in `modules/mjbx`, which is read only
here.

## Bridge2D3D: 2D, 3D, 2D

`test/compositions/Bridge2D3D.tsx` (`Bridge2D3D-jump`, `-fall`, `-both`, 1280x720, 30 fps) runs a flat 2D layer under the
whole timeline: 30 frames of 2D, a 61-frame 3D part, 30 frames of 2D (`both` adds a second 3D part). The 3D part is the jump
as a Blender insert (`Insert3D` at the integer offset (520, 280), scale 1) or the fall as a glTF body in a Stage (rect
(340, 140, 760 x 480), 140 px per metre, eye height 2200 px, no eye offset, yaw 90 degrees). A flat stand-in block
stands where the body appears and is shown in the 2D parts only. `Bridge2D3D-both` is the real-physics demo: `node tools/render-bridge-demo.mjs --out DIR` (the clip bodies are the range-clamped pose, see the caveat above) renders it twice (serially, Normal priority), records the GPU state before and after, compares the runs byte for byte and writes a viewing copy with ffmpeg; keep DIR outside the repository (video files are blocked by leak-guard).


## What the QA checks (each has a negative control that must fail)

| test | file | measure | negative control |
|---|---|---|---|
| (1) seek | `insert.browser.test.ts` | frame code of every insert frame equals `frame - from` | a one-frame shift |
| (2) alpha | `insert.browser.test.ts`, `bridge-qa.browser.test.ts` | transparent mask exactly the background (in the test, and with `mask-diff` against the 2D layer rendered alone) | a carrier without alpha; the insert placed one pixel off or one frame late |
| (3) colour | `insert.browser.test.ts` | the sRGB patch (200, 100, 50) within 1 level | the AgX fixture with the manifest check bypassed |
| (4) refusals | `insert.test.ts`, `insert.browser.test.ts`, `test_insert_check.py` | fps, frame count, sizes, alpha, colour contract | one case per refusal |
| (5) glTF | `mjbx.test.ts`, `bridge.browser.test.ts` | leaf positions equal the forward-kinematics truth (1e-5 m in three.js; within 1 px in the rendered frame) | the glb without the yup node; the truth of the next sample |
| (6) determinism | `bridge-qa.browser.test.ts` | two runs hash identical; a render started inside the 3D part equals the full render | an `AnimationMixer` advanced per render |
| (7) transitions | `bridge-qa.browser.test.ts` | `flicker-scan` finds no flash at either cut; against the 2D layer alone, every frame of the 3D slot differs, no other frame does, every differing area (per frame) is inside the 3D rectangle, and the 2D reference shows the stand-in on the frames just outside the slot and not inside it | a blank first frame, a blank last frame, a stand-in one frame late, a late 3D part, a 2D layer moved by one pixel (each fails the same slot checks); a one-frame blank inside the clip (`flicker-scan` reports a pop) |

`flicker-scan` cannot see a whole scene that starts one frame late at a hard cut: both sides of the cut differ, so there is
no pop. A blank or late frame at one cut is caught by the per-frame comparison against the 2D layer alone (every slot frame must
differ, no other frame may, and the 2D stand-in must be present just outside the slot), for the glTF body as well as the
insert; for the insert `mask-diff` also compares every slot frame with its source frame. Only a blank between two frames
of the same moving body, as in a cut inside a clip, is a pop for `flicker-scan`.

`mask-diff FRAMES REFERENCE INSERT --from N --x X --y Y` (`python/src/render_qa/mask_diff.py`) takes the rendered frames,
the same composition rendered without the insert, and the insert's own frames: the transparent mask and everything outside the
insert (and outside its frames) must equal the reference exactly; opaque pixels equal the insert, edge pixels the
straight-alpha composite, within `--tol` (default 1). It has its own unit test with a control for each part
(`python/tests/test_mask_diff.py`).
