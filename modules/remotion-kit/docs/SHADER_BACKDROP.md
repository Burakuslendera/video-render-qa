# Shader backdrop: render cost, GL backend and encode check

`ShaderBackdrop` (see the kit README) draws a full-frame WebGL 1 fragment shader per frame. This note records what it
costs to render, which Chrome GL backend it needs, and how its frames survive the encode. All numbers are from one
laptop on 2026-12-09; rerun `tools/bench-shader-backdrop.mjs` and `tools/bench-backdrop-compile.mjs` on the render machine
before relying on them.

The generator's shaders changed during the day, and the audit round added compile-time specialisation. Each table below
names the sources it was measured on (S1 to S3, defined in the compile section): the backend comparison and the 120-frame
runs are S1 (before plaster v2, the CRT path, risograph fluid motion and banded drawing), the compile and draw table, the
spot bench and the determinism hashes are S3 (the shipped sources, see `BACKDROP_GLSL_PROVENANCE`).

## Setup

- Machine: Windows 11, Intel i7-12650H (16 threads), NVIDIA GeForce RTX 4060 Laptop GPU. On AC power (BatteryStatus 2),
  power plan Balanced (the high-performance plan was not active and was not changed), render process at Normal priority.
- Remotion 4.0.547 when measured (the kit lockfile is now 4.0.549, with the same headless shell), chrome-headless-shell 158.0.8127.2 (the renderer's tested version), PNG frames,
  concurrency 1.
- Pinned profile: `--gl=angle` with `{"force_high_performance_gpu":true}` (docs/CONFIG.md). Alternatives measured with
  the same flags: `vulkan`, no `--gl` (`default`), `swangle`, `egl`.
- Recipes: the bench recipes of `tools/bench-shader-backdrop.mjs` (one per mode, engine grain, gobo, dust, breath,
  halation and a moving rig light on).
- GPU idle before the runs (nvidia-smi): 7 % utilisation, 470 MiB, 5.7 W, P8.

## Plaster default look and warm-light chroma guard (2026-12-09)

- **Plaster look.** `texture.subStyle` of a plaster recipe defaults to 1 (marmorino); 0 is the original look and is kept by any
  recipe that sets it. The default comes from the render core (`defaultRecipe` / `normalizeRecipe`) and the schema says the same
  (the `allOf` branch for `mode: plaster` defaults `subStyle` to 1; the property default stays 0 for the other modes). Recipe
  compatibility: a plaster recipe that did not set `subStyle` rendered the original look before this change and renders marmorino
  now (new frame hashes for the unpinned plaster rows); a recipe with `subStyle: 0` is unchanged.
- **Warm light.** Below 5400 K the light tint multiplied the wall colour channel by channel, so Mineral Light Blue turned teal and
  then olive at 2700 K. `warmGuard` (contract section 13b) works in OKLab: lightness stays that of the tinted colour, a saturated wall's own chroma is pulled
  toward a warm neutral and the illuminant's shift is added back, while a near-neutral wall keeps the plain golden shift. The guard is a compile-time define (`WARM_GUARD`, added by `backdropShaderDefines` when the tint has red above blue, also with
  `specialize: false`); a program without it is the earlier program, so frames at 5400 K and in cool light are bit-identical to
  before (a first version that compiled the guard into every program changed the 5400 K hashes of five modes by compiler rounding). Measured on
  Mineral Light Blue, 2700 / 5600 / 8500 K (CIEDE2000 range over the frame; mean colour in CIELAB at 2700 K): 32.10 to 26.02 on the
  original look (a* -10.7 to -0.2, b* +10.4 to +5.5) and 19.80 to 25.59 on marmorino (a* -10.0 to -0.2, b* -2.1 to +6.1); 5600 K and
  8500 K are unchanged; Warm Plaster is essentially unchanged (16.87 to 17.06 and 11.81 to 12.08).

## Split clocks: texture time and light time (2026-12-09)

One clock used to drive both the texture motion (pattern flow, risograph fluid) and the light motion (rig drift, gobo
sway, dust). A calm layer behind text needs its texture almost still while its light stays in step with the rest of the
frame; slowing `motion.speed` slowed both, and the light of that layer then drifted out of step with the frame around it.

- Recipe (additive to schema v1, contract section 14 in the generator output): `motion.textureSpeed` and
  `motion.lightSpeed`, optional, 0 to 4, missing = 1. Base clock `frame / fps * speed`; texture time = base *
  `textureSpeed`, light time = base * `lightSpeed`. Breathing and the CRT hum bar stay on frame time `frame / fps`.
  Calm text zone: `textureSpeed: 0` (or a small value) on the layer behind the text, `speed` and `lightSpeed` as in the
  other layers.
- Defaults: without the fields `normalizeRecipe` writes no new keys and both clocks are `base * 1`, which is `base` bit
  for bit, so every uniform of an earlier recipe is unchanged.
- Packing: texture time stays in `u_resTime.z`; light time is a new `uniform float u_lightTime` (`packUniforms` returns it
  as `[value]`, appended to `UNIFORM_NAMES`; both renderers set one-component uniforms with `uniform1f`). This corrects the
  note above that every component of the 16 vectors is taken: under the GLSL ES 1.00 packing rules (Appendix A, section 7)
  a float goes into the free fourth column of a `vec3` row, and the five `vec3` uniforms leave five such columns, so the 17
  uniforms still fit 16 rows. Four float columns remain; a new vector still does not fit. `test/backdrop.test.ts` runs
  that packing algorithm on the declarations (16 rows) with negative controls (one more `vec4` or `vec2`, or a fifth
  float, needs a 17th row).
- Shader change: the declaration and four call sites (`F.t` to `u_lightTime`): the rig anchor in `studioLight` and in the
  plaster sheen, `goboMask` and `bokehDust`. A source test checks that these are the only reads of `u_lightTime` and that
  no light function reads the texture time.
- Tests: uniforms (both clocks equal the old clock without the fields, explicit 1 and 1 equal absent, `textureSpeed: 0`
  changes only `u_resTime.z`, `lightSpeed: 0` only `u_lightTime`, breathing unchanged); in the browser, per mode (plaster,
  glass), at frame 240: `textureSpeed: 0` draws exactly the default recipe with only its texture time held at frame 0, the
  light part changes between frames 0 and 240 exactly as in the default, the frame differs from a frozen-time control, and
  a single clock slowed to 0 (the negative control) equals the frozen control and is told apart from the calm recipe; the
  rerun and start-frame determinism check runs for `textureSpeed: 0.05, lightSpeed: 1.5`.
- Plaster has no texture motion (`plaster.frag` never reads the texture time): every change between its frames is light, so
  `textureSpeed` changes nothing on a plaster wall (measured: 0 differing values at frame 240), and `lightSpeed` scales all
  of its motion. The other five modes move their pattern on the texture time.
- Measured on SwiftShader (no `--gl`), 2026-12-09. With only this change applied to the earlier sources, the rows
  plaster, grid, topo, linen and glass (generator grain) and grid (engine grain) kept all 24 frame hashes; on the merged
  sources every row of the table that round 2 did not change keeps its SwiftShader value (`grid/engine`, `risograph/engine`,
  `topo/crt`, `risograph/fluid`, `topo`, `linen`, `glass` and `risograph` generator grain), and `plaster/original` is the old
  `plaster/generator` value `0b0a6495ff5b9c06`. `plaster/split-clocks` (`textureSpeed 0.05, lightSpeed 1.5`, engine grain):
  `0557333f8979ba97`, 0 differing frames on rerun and from starts 8 and 16, motion 8.87 against a floor of 0. In-page, frame
  240: the light part changes by 2.62 (plaster) and 8.88 (glass) levels on average, the frozen and the stopped-clock controls
  differ by the same amount, every equality case is exact (0 differing values).

## Shader compile and draw time per backend

Source versions. Three sets of sources (S1 to S3) and one renderer option (`specialize: false`, the plain program) appear in this note; each table says which one it was measured on:
- **S1, earlier sources** (plaster v1, no CRT or fluid path, whole frame in one draw): the backend comparison and the
  120-frame runs.
- **S2, sources of the first ShaderBackdrop commit set** (plaster v2, CRT path, risograph fluid motion; every program is the
  plain contract program, switches are uniforms): the first "shipped sources" compile table.
- **S3, sources of this round** (the same shaders with the optional compile-time defines of contract section 13; the
  renderer compiles one program per mode, sub-style and fluid switch): the compile table below, the spot bench and the
  determinism hashes. `BACKDROP_GLSL_PROVENANCE` holds the sha256 of every source file.
- `specialize: false` (renderer option) compiles the plain contract program of S3, which is S2 plus the `STATIC_DITHER`
  switch (off by default); it is the "plain" column.

`BackdropTiming` at 1920x1080 (`tools/bench-backdrop-compile.mjs`, one fresh browser per measurement): the first draw
includes compiling and linking the program of the variant (programs are built lazily, one per mode, sub-style and fluid
switch); the draw time is the mean of the next five draws, each finished with a 1-pixel `readPixels`. S3 sources, 2026-12-09,
same laptop and power settings as below.

| variant | angle, specialised (2 runs) | angle, plain contract program | vulkan, specialised, 1st / 2nd run | draw ms angle / vulkan |
|---|---|---|---|---|
| plaster, venetian (subStyle 0) | 10.5 to 11.4 s | 31.5 s | 1.18 / 0.04 s | 43.5 to 47 / 5.5 to 5.7 |
| plaster, marmorino (subStyle 1) | 3.4 to 3.9 s | 21.7 s | 0.63 / 0.04 s | 44.2 to 48.3 / 7.8 to 8.3 |
| grid | 1.5 to 1.6 s | same program | 0.03 / 0.03 s | 1.9 to 2 / 2.2 |
| topo | 3.8 to 4.4 s | same program | 0.59 / 0.04 s | 28.2 to 31.5 / 4.8 to 5.4 |
| linen | 1.3 to 1.5 s | same program | 0.33 / 0.03 s | 2.2 / 2.5 to 2.6 |
| glass | 1.1 to 1.3 s | same program | 0.02 / 0.02 s | 1.9 to 2.4 / 2.2 to 2.5 |
| risograph, sand flow (subStyle 0) | 19.3 to 20.2 s | 49.0 s | 0.73 / 0.04 s | 36.9 to 39.1 / 10.2 to 10.7 |
| risograph, sand flow with fluid motion | 33.8 to 35.2 s | 55.9 s | 1.09 / 0.05 s | 20.7 to 40.4 / 16.5 to 16.6 |
| risograph, ring (subStyle 1) | 2.3 s | 46.9 s | 0.04 / 0.04 s | 3.4 to 3.8 / 3.2 to 4 |
| risograph, rectangle (subStyle 2) | 1.6 to 1.8 s | 48.2 s | 0.45 / 0.04 s | 2.1 to 2.3 / 2.3 to 2.8 |
| risograph, gradient (subStyle 3) | 2.0 s | 48.0 s | 0.47 / 0.04 s | 2.9 to 3.1 / 2.4 to 3.2 |

- The specialisation turns the risograph sub-style and fluid switch and the plaster sub-style into compile-time constants,
  so the compiler drops the branches the frame never takes. On angle (Direct3D 11) it cuts the three smaller risograph
  sub-styles from 47 to 48 s to 1.6 to 2.3 s, plaster from 31.5 to 10.5 to 11.4 s (marmorino 21.7 to 3.4 to 3.9 s), the sand
  flow from 49 to 19 to 20 s and the sand flow with fluid motion from 56 to 34 to 35 s. S2 (the same plain program as the
  "plain" column, measured at the time) took 39.6 to 55.1 s (plaster) and 65.6 to 69.2 s (risograph).
- What is left is the sand flow: about half of its code is a 12-sample estimate of the field's mean (`fMean`) that is the
  same for every pixel of a frame. Moving it into a uniform was not done: the contract is at 16 uniform vectors, the WebGL 1
  minimum (every component of the 16 is taken), and a CPU copy of the shader's float noise is not bit-identical to the GPU,
  so frames would change and shader code would be re-implemented in the core. See CONTRACT.md section 13 in the generator
  output. The sand flow with fluid motion is therefore still above Remotion's default 30 s timeout under angle: raise it.
- Vulkan: the second run of a program (0.02 to 0.05 s) is served from the NVIDIA driver's on-disk shader cache, and so are
  the first runs of programs whose source text had been compiled before (grid, glass and others: 0.02 to 0.03 s); the cold
  numbers are the first-run values of the plaster and risograph rows (0.6 to 1.2 s), which carry new `#define` lines. A
  render machine's first run of a program is the cold number.
- The compiled programs are not shared between tabs: every parallel tab and every new browser pays the compile again.
- The specialised and the plain program give the same image up to compiler rounding, not bit for bit (see Determinism).

S1 (earlier sources), all backends:

| mode | angle (D3D11) | vulkan (ANGLE Vulkan, NVIDIA) | default (SwiftShader, CPU) | swangle (SwiftShader, CPU) | egl (Microsoft Basic Render Driver) |
|---|---|---|---|---|---|
| plaster | 8.6 s / 13.2 ms | 1.1 s / 6.6 ms | 3.2 s / 2940 ms | 3.2 s / 4839 ms | 8.3 s / 2560 ms |
| grid | 4.1 s / 5.1 ms | 0.6 s / 2.6 ms | 1.9 s / 1594 ms | 1.2 s / 2070 ms | 2.0 s / 518 ms |
| topo | 12.3 s / 13.4 ms | 1.1 s / 6.9 ms | 2.8 s / 2886 ms | 3.9 s / 3601 ms | 8.8 s / 1605 ms |
| linen | 4.2 s / 6.4 ms | 0.5 s / 2.8 ms | 2.7 s / 2233 ms | 1.1 s / 2268 ms | 1.8 s / 462 ms |
| glass | 3.5 s / 6.7 ms | 0.6 s / 5.3 ms | 2.5 s / 2086 ms | 1.6 s / 2242 ms | 1.5 s / 282 ms |
| risograph | 77.5 s / 7.7 ms | 1.8 s / 4.3 ms | 3.9 s / 3219 ms | 1.8 s / 3160 ms | 57.5 s / 546 ms |

- On the GPU backends a frame draws in milliseconds; on the software backends it takes seconds.
- Under ANGLE's Direct3D 11 backend the first frame of a mode pays the HLSL compile of its shader (S1: 1.4 to 12 s for most
  modes, 55 to 78 s for `risograph`; S2 and S3: the table above). Remotion's default timeout (30 s) covers "rendering the
  component initially", so a render whose compile is longer fails with `Timeout (30000ms) exceeded rendering the
  component initially` unless the timeout is raised. The Vulkan backend compiles the same shader in under 2 s.

## Render cost: 120 frames per mode and size

`tools/bench-shader-backdrop.mjs` (renderFrames, PNG, concurrency 1, `--timeout-ms 240000`), angle (pinned) and vulkan,
S1 (earlier sources). The first-frame column is the S1 compile; the shipped sources compile as in the table above. The
steady frame time is capture-bound (see below); the spot bench further down re-measures two modes on S3, where frames above
1.5 Mpx are drawn in bands with a `finish` between them. "s/frame" is the wall time of the whole run (browser start, first frame with compile, capture) divided by
120; "steady" is the mean frame time after the first frame; GPU utilisation is sampled by nvidia-smi once per second
during the run.

| mode | size | angle total (s) | angle s/frame | angle steady s/frame | angle first frame (s) | angle GPU util mean/max (%) | vulkan total (s) | vulkan s/frame | vulkan steady s/frame | vulkan first frame (s) | vulkan GPU util mean/max (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| plaster | 1920x1080 | 53.8 | 0.448 | 0.275 | 18.9 | 21 / 100 | 40.5 | 0.338 | 0.286 | 0.5 | 20 / 100 |
| grid | 1920x1080 | 32.0 | 0.267 | 0.229 | 2.9 | 9 / 21 | 34.5 | 0.288 | 0.254 | 1.6 | 29 / 79 |
| topo | 1920x1080 | 39.4 | 0.329 | 0.255 | 7.2 | 26 / 100 | 42.3 | 0.352 | 0.257 | 3.0 | 23 / 72 |
| linen | 1920x1080 | 38.7 | 0.323 | 0.290 | 2.4 | 21 / 52 | 43.9 | 0.366 | 0.327 | 2.3 | 23 / 64 |
| glass | 1920x1080 | 38.3 | 0.319 | 0.280 | 2.7 | 24 / 53 | 31.1 | 0.260 | 0.235 | 0.8 | 29 / 100 |
| risograph | 1920x1080 | 91.9 | 0.766 | 0.288 | 55.5 | 26 / 100 | 33.7 | 0.281 | 0.262 | 0.7 | 32 / 96 |
| plaster | 2560x1440 | 143.5 | 1.196 | 0.952 | 28.1 | 14 / 100 | 48.4 | 0.403 | 0.361 | 2.8 | 26 / 79 |
| grid | 2560x1440 | 77.3 | 0.644 | 0.554 | 4.1 | 8 / 37 | 45.3 | 0.378 | 0.350 | 1.0 | 26 / 58 |
| topo | 2560x1440 | 80.5 | 0.671 | 0.487 | 12.5 | 21 / 100 | 51.1 | 0.426 | 0.399 | 1.0 | 21 / 69 |
| linen | 2560x1440 | 65.4 | 0.545 | 0.506 | 2.7 | 22 / 93 | 55.6 | 0.464 | 0.433 | 1.1 | 26 / 62 |
| glass | 2560x1440 | 60.6 | 0.505 | 0.472 | 2.4 | 21 / 100 | 40.9 | 0.340 | 0.320 | 0.7 | 30 / 62 |
| risograph | 2560x1440 | 133.7 | 1.114 | 0.493 | 72.6 | 10 / 85 | 41.5 | 0.346 | 0.324 | 1.1 | 30 / 80 |
| plaster | 3840x2160 | 161.8 | 1.348 | 1.167 | 20.6 | 58 / 100 | 82.5 | 0.688 | 0.667 | 1.2 | 36 / 100 |
| grid | 3840x2160 | 154.8 | 1.290 | 1.124 | 6.0 | 19 / 86 | 118.2 | 0.985 | 0.922 | 1.8 | 47 / 100 |
| topo | 3840x2160 | 167.3 | 1.394 | 1.208 | 11.9 | 7 / 100 | 83.4 | 0.695 | 0.670 | 1.4 | 23 / 94 |
| linen | 3840x2160 | 162.3 | 1.352 | 1.301 | 5.3 | 6 / 89 | 93.9 | 0.782 | 0.759 | 1.4 | 22 / 81 |
| glass | 3840x2160 | 127.6 | 1.064 | 0.972 | 3.7 | 9 / 85 | 79.3 | 0.661 | 0.639 | 1.4 | 22 / 100 |
| risograph | 3840x2160 | 193.9 | 1.616 | 1.054 | 62.1 | 11 / 100 | 101.7 | 0.847 | 0.823 | 1.4 | 20 / 100 |

Totals for the six modes: 1080p 294 s (angle) / 226 s (vulkan), 1440p 561 s / 283 s, 2160p 968 s / 559 s. GPU memory
peaked at 845 MiB (angle) and 938 MiB (vulkan), board power at 44 W.

- The steady frame time is capture, not shading: the draw is 3 to 14 ms (table above) while a 1080p frame takes 0.23 to
  0.33 s and the GPU averages 6 to 58 % busy. It grows with the pixel count (PNG screenshot and encode in the browser).
- Run-to-run spread is large on this laptop: a second angle run of `plaster` at 2160p took 0.56 s per steady frame
  (1.17 s in the table) with the same frame hashes. Compare backends on the same day, not across notes.
- Software backends: SwiftShader (`default`, `swangle`) draws a 1080p frame in 1.6 to 4.8 s and `egl` (the Microsoft
  software rasteriser on Windows) in 0.3 to 2.6 s with a 57 s `risograph` compile; none of them is a render setting for
  this component. The headless default (no `--gl`) is SwiftShader, which is what the kit's browser tests use.

## Spot bench on the shipped sources (S3)

`tools/bench-shader-backdrop.mjs --modes plaster,risograph --sizes 1080` (120 frames, PNG, concurrency 1, 240 s timeout),
angle (pinned) then vulkan, 2026-12-09, same machine and settings as above (on AC power, Balanced plan, Normal priority).

| mode (1920x1080, engine grain) | angle total (s) | angle s/frame | angle steady s/frame | angle first frame (s) | vulkan total (s) | vulkan s/frame | vulkan steady s/frame | vulkan first frame (s) |
|---|---|---|---|---|---|---|---|---|
| plaster (venetian) | 30.19 | 0.252 | 0.168 | 8.9 | 21.11 | 0.176 | 0.161 | 0.564 |
| risograph (ring) | 26.46 | 0.22 | 0.194 | 2.239 | 24.3 | 0.203 | 0.187 | 0.62 |

These are single runs. The 1080p steady frame time is 0.16 to 0.19 s here against 0.23 to 0.29 s in the S1 table: the
machine was quieter (the S1 note on run-to-run spread applies), so compare backends within one table only. The first-frame
column is the compile of the first program of the run (venetian plaster 8.9 s and risograph ring 2.2 s under angle, 0.6 s
under vulkan).

## Recommendation (repository setting unchanged)

The pinned `--gl=angle` renders every mode correctly and deterministically. With the specialised programs the first-frame
compile on this laptop is 1.1 to 4.4 s for grid, topo, linen and glass, 1.6 to 2.3 s for the three smaller risograph
sub-styles, 3.4 to 11.4 s for plaster and 19 to 35 s for the risograph sand flow (35 s with fluid motion), against Remotion's
default timeout of 30 s. Raise the render timeout to 120 s (`--timeout=120000` / `timeoutInMilliseconds`; for seek-parity
`--remotion-arg=--timeout=120000`) for scenes that use plaster or risograph: the sand flow with fluid motion fails at the
default here, and a slower machine or a busy GPU moves the others toward it. `--gl=vulkan` on this machine compiles every
variant in under 2 s (cold) and rendered the 18 S1 runs in 1068 s instead of 1823 s (41 % less), with the same determinism
result (see below); for scenes that use `ShaderBackdrop`, either raise the timeout under the pinned profile or render those
scenes with `--gl=vulkan` after checking the adapter line (`GL_ADAPTER ANGLE (NVIDIA, Vulkan ...)`) on the render machine.
The component prints a `console.warn` with this advice when the adapter is Direct3D 11 and the mode is plaster or
risograph. Frames differ between backends (different shader compilers): golden frames and hashes are per backend, so do not
mix backends inside one video. The repository-wide setting (docs/CONFIG.md) is not changed by this component.

## Encode check (4K)

The 120 lossless PNG frames of `plaster` (earlier sources) at 3840x2160 (pinned angle) were encoded with the kit's
encode settings (`libx264 -crf 18 -pix_fmt yuv420p`, as `tools/render-bridge-demo.mjs`) and the color-check RGB-to-YUV
filter of docs/CONFIG.md (`scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int`, bt709 tags),
decoded back to RGB with the matching `in_color_matrix=bt709:in_range=tv` filter, and compared with `frame-diff`:

- Worst frame by largest difference: frame 112, max channel difference 8, PSNR 48.50 dB. Lowest PSNR: frame 100,
  48.30 dB; highest 49.28 dB. Clip size 5.9 MB (4 s).
- Where: everywhere and evenly (mean absolute difference about 1.2 levels in each twelfth of the frame); only 42 pixels
  of frame 112 differ by 6 or more, scattered along the fine trowel streaks. No banding area and no block edge stands
  out in the heatmap. Likely reason (not measured separately): the shader's own 1/255 dither and the texture keep the
  gradients from banding at 8 bits.

## Determinism

`test/backdrop.browser.test.ts` (the pattern of `startframe.browser.test.ts`): per case, frames 0..23 at 480x270 are
rendered twice in two fresh browsers and from start frames 8 and 16 (concurrency 1); every frame's PNG must be
byte-identical, frame 0 must not be black, and time must advance: frames 0 and 23 must differ by more than the noise floor of
a frozen-time control of the same recipe (the mean absolute RGB difference of its frames 0 and 1, plus 0.5 levels or 20 %),
a rule the frozen control itself fails. The in-page checks (specialised against plain program, banded against single-pass
draw, PNG capture against `readPixels`) run on the same backend as the case: the specialised programs stay within one 8-bit
level on at most 0.01 % of the values on all three, the banded draw is exact. All 20 tests pass on each backend (`KIT_BACKDROP_GL=angle|vulkan|` unset,
`KIT_BACKDROP_TIMEOUT_MS=300000`), S3 sources. Combined sha256 of the 24 frame hashes (first 16 hex digits):

| case | angle | vulkan | SwiftShader | differing frames (rerun / start 8 / start 16) | vs S2 hashes |
|---|---|---|---|---|---|
| plaster/generator | `e986e0082f29f71f` | `3967b89bab7eae8c` | `0b0a6495ff5b9c06` | 0 / 0 / 0 | unchanged |
| grid/generator | `945073b3119b60b6` | `5710f8eb390b515c` | `02dcc864ac9ea621` | 0 / 0 / 0 | unchanged |
| topo/generator | `a12602765ba6d836` | `ecf32cc960335d56` | `4ab747a55da2301b` | 0 / 0 / 0 | unchanged |
| linen/generator | `3d2866e468caf808` | `1f80c8df6d63bd41` | `5699b9df105363ba` | 0 / 0 / 0 | unchanged |
| glass/generator | `4c1dceb2df90b7d9` | `a1ee18434552560c` | `23319dcd7e920584` | 0 / 0 / 0 | unchanged |
| risograph/generator | `3dc9cfafc3aaa98c` | `91faece8c458b346` | `563d1d3800198d0b` | 0 / 0 / 0 | changed on vulkan only (specialisation) |
| grid/engine | `cc1cf12bdb56d6e2` | `561a5063bfafdc4b` | `f1da0a8b44bc50d5` | 0 / 0 / 0 | changed on all (static dither) |
| risograph/engine | `422ea1a326591147` | `b075bd80e6197054` | `2901e215e052a4e4` | 0 / 0 / 0 | changed on all (static dither) |
| topo/crt | `479886cd6ef37977` | `e26f8907b79b9ae2` | `de2e36d0d2928741` | 0 / 0 / 0 | unchanged |
| risograph/fluid | `4d72c8d7740c226a` | `0caa76faa4c681b3` | `024fd96a101eb56e` | 0 / 0 / 0 | changed on all (specialisation) |
| plaster/clock | `bb7f4c2bc117b09e` | `c0260d6dbade9127` | `8b9093a48738d732` | 24 / 16 / 8 | changed on all (control, differs every run) |
| glass/accumulated | `f521f809cf032bd2` | `d857e1970cc1f789` | `66a21dbee4ef57e0` | 0 / 16 / 8 | changed on all (static dither) |

Round 2 (2026-12-09) changes to these rows: `plaster/generator` and `plaster/clock` have new frames because an unpinned plaster
recipe now renders marmorino (the old look is covered by the new test case `plaster/original`, `subStyle: 0`, whose hashes are not in this table yet); the other rows draw from programs
without a define changed (the `PLASTER_MARM` guard was rewritten as `#ifdef`, which leaves the pixels as they were on the
Direct3D 11 workbench check) and the warm-light guard is define-gated (`WARM_GUARD`, light below 5400 K only, no row here uses it).
The hash columns above were not regenerated in round 2: the angle, vulkan and SwiftShader values for the plaster rows are stale, and the
first full per-backend regeneration is a follow-up (the full angle run under load passed 16 of its 17 tests; its specialised-program test hit the
240 s delayRender timeout while another GPU job was running).

- The hashes differ between backends (different shader compilers), so golden hashes are per backend. Set
  `KIT_BACKDROP_HASH_LOG` to a file to get the per-frame hashes.
- **Why hashes changed against the previous table (S2 sources).** (1) `static dither`: with `grain.source = 'engine'` the
  shader's 1/255 dither is now seeded by the recipe seed only (contract section 13, `STATIC_DITHER`), so the engine-grain
  cases (`grid/engine`, `risograph/engine`, and the `glass/accumulated` control, which uses engine grain) have a different
  constant dither pattern on every backend; generator-grain cases keep the per-frame dither and did not change. (2)
  `specialisation`: the compile-time constants let the compiler round differently in the sand flow with fluid motion:
  `risograph/fluid` changed on all three backends (on SwiftShader the specialised and the plain program differ by one 8-bit
  level in 1 to 2 of 518 400 values in 4 of 24 frames: frames 6, 9, 16 and 21; the other 20 frames are byte-identical to
  a render of the S2 sources on SwiftShader), and `risograph/generator` (ring sub-style) changed on vulkan only. Every other specialised variant that
  the cases cover (plaster, grid, topo, linen, glass, CRT, and the ring sub-style on angle and SwiftShader) kept its hash.
  `plaster/clock` is the clock-seeded negative control and differs on every run by design.
- **Noise floor of the time check** (mean absolute RGB difference, 0..255, frames 0 and 23 of the real backdrop, against the
  frozen-time control of frames 0 and 1): plaster generator 9.8 / 6.4, grid 14.8 / 4.0, topo 18.2 / 4.3, linen 14.2 / 4.5,
  glass 9.7 / 6.8, risograph 10.2 / 6.6; with engine grain the control is exactly 0 (static dither) against 14.4 (grid) and
  8.6 (risograph); the previous check (more than half of the frame hashes distinct) passed on grain alone.

## Reproduce

```sh
export KIT_BROWSER_EXECUTABLE=/path/to/chrome-headless-shell
node tools/bench-shader-backdrop.mjs --out /tmp/backdrop-bench --gl angle --keep plaster-2160 --tag angle
node tools/bench-shader-backdrop.mjs --out /tmp/backdrop-bench --gl vulkan --tag vulkan
node tools/bench-backdrop-compile.mjs --out /tmp/backdrop-bench/compile-angle.json --gl angle
node tools/bench-backdrop-compile.mjs --out /tmp/backdrop-bench/compile-vulkan.json --gl vulkan
KIT_BACKDROP_GL=angle KIT_BACKDROP_TIMEOUT_MS=300000 node --import tsx --test test/backdrop.browser.test.ts
```
