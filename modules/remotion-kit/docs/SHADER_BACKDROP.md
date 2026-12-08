# Shader backdrop: render cost, GL backend and encode check

`ShaderBackdrop` (see the kit README) draws a full-frame WebGL 1 fragment shader per frame. This note records what it
costs to render, which Chrome GL backend it needs, and how its frames survive the encode. All numbers are from one laptop
on 2026-12-09 (shaders of the background generator render contract v1, see `BACKDROP_GLSL_PROVENANCE`); rerun
`tools/bench-shader-backdrop.mjs` on the render machine before relying on them.

## Setup

- Machine: Windows 11, Intel i7-12650H (16 threads), NVIDIA GeForce RTX 4060 Laptop GPU. On AC power (BatteryStatus 2),
  power plan Balanced (the high-performance plan was not active and was not changed), render process at Normal priority.
- Remotion 4.0.547 (kit lockfile), chrome-headless-shell 158.0.8127.2 (the renderer's tested version), PNG frames,
  concurrency 1.
- Pinned profile: `--gl=angle` with `{"force_high_performance_gpu":true}` (docs/CONFIG.md). Alternatives measured with
  the same flags: `vulkan`, no `--gl` (`default`), `swangle`, `egl`.
- Recipes: the bench recipes of `tools/bench-shader-backdrop.mjs` (one per mode, engine grain, gobo, dust, breath,
  halation and a moving rig light on).
- GPU idle before the runs (nvidia-smi): 7 % utilisation, 470 MiB, 5.7 W, P8.

## Shader compile and draw time per backend

`BackdropTiming` at 1920x1080: the first draw includes compiling and linking the mode's program; the next five draws are
timed with a 1-pixel `readPixels` so they finish on the GPU. First draw / mean of the next five:

| mode | angle (D3D11) | vulkan (ANGLE Vulkan, NVIDIA) | default (SwiftShader, CPU) | swangle (SwiftShader, CPU) | egl (Microsoft Basic Render Driver) |
|---|---|---|---|---|---|
| plaster | 8.6 s / 13.2 ms | 1.1 s / 6.6 ms | 3.2 s / 2940 ms | 3.2 s / 4839 ms | 8.3 s / 2560 ms |
| grid | 4.1 s / 5.1 ms | 0.6 s / 2.6 ms | 1.9 s / 1594 ms | 1.2 s / 2070 ms | 2.0 s / 518 ms |
| topo | 12.3 s / 13.4 ms | 1.1 s / 6.9 ms | 2.8 s / 2886 ms | 3.9 s / 3601 ms | 8.8 s / 1605 ms |
| linen | 4.2 s / 6.4 ms | 0.5 s / 2.8 ms | 2.7 s / 2233 ms | 1.1 s / 2268 ms | 1.8 s / 462 ms |
| glass | 3.5 s / 6.7 ms | 0.6 s / 5.3 ms | 2.5 s / 2086 ms | 1.6 s / 2242 ms | 1.5 s / 282 ms |
| risograph | 77.5 s / 7.7 ms | 1.8 s / 4.3 ms | 3.9 s / 3219 ms | 1.8 s / 3160 ms | 57.5 s / 546 ms |

- On the GPU backends a frame draws in milliseconds; on the software backends it takes seconds.
- Under ANGLE's Direct3D 11 backend the first frame of a mode pays the HLSL compile of its shader: 3.5 to 12 s for most
  modes and 55 to 78 s for `risograph` (four measurements). Remotion's default timeout (30 s) covers "rendering the
  component initially", so a `risograph` render with the pinned profile fails with
  `Timeout (30000ms) exceeded rendering the component initially` unless the timeout is raised. The Vulkan backend
  compiles the same shader in under 2 s.
- The compile happens once per browser tab, so it is paid again by every parallel tab and by every render that opens a
  new browser.

## Render cost: 120 frames per mode and size

`tools/bench-shader-backdrop.mjs` (renderFrames, PNG, concurrency 1, `--timeout-ms 240000`), angle (pinned) and vulkan.
"s/frame" is the wall time of the whole run (browser start, first frame with compile, capture) divided by 120; "steady"
is the mean frame time after the first frame; GPU utilisation is sampled by nvidia-smi once per second during the run.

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

## Recommendation (repository setting unchanged)

The pinned `--gl=angle` renders every mode correctly and deterministically, but needs a render timeout of at least
120 s (`--timeout=120000` / `timeoutInMilliseconds`) for `risograph`, and spends 20 to 70 s per tab on first-frame
compiles. `--gl=vulkan` on this machine compiles every mode in under 2 s and renders the 18 runs in 1068 s instead of
1823 s (41 % less), with the same determinism result (see below). For scenes that use `ShaderBackdrop`, either raise the
timeout under the pinned profile or render those scenes with `--gl=vulkan` after checking the adapter line
(`GL_ADAPTER ANGLE (NVIDIA, Vulkan ...)`) on the render machine. Frames differ between backends (different shader
compilers): golden frames and hashes are per backend, so do not mix backends inside one video. The repository-wide
setting (docs/CONFIG.md) is not changed by this component.

## Encode check (4K)

The 120 lossless PNG frames of `plaster` at 3840x2160 (pinned angle) were encoded with the kit's encode settings
(`libx264 -crf 18 -pix_fmt yuv420p`, as `tools/render-bridge-demo.mjs`) and the color-check RGB-to-YUV filter of
docs/CONFIG.md (`scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int`, bt709 tags), decoded
back to RGB with the matching `in_color_matrix=bt709:in_range=tv` filter, and compared with `frame-diff`:

- Worst frame by largest difference: frame 112, max channel difference 8, PSNR 48.50 dB. Lowest PSNR: frame 100,
  48.30 dB; highest 49.28 dB. Clip size 5.9 MB (4 s).
- Where: everywhere and evenly (mean absolute difference about 1.2 levels in each twelfth of the frame); only 42 pixels
  of frame 112 differ by 6 or more, scattered along the fine trowel streaks. No banding area and no block edge stands
  out in the heatmap. Likely reason (not measured separately): the shader's own 1/255 dither and the texture keep the
  gradients from banding at 8 bits.

## Reproduce

```sh
export KIT_BROWSER_EXECUTABLE=/path/to/chrome-headless-shell
node tools/bench-shader-backdrop.mjs --out /tmp/backdrop-bench --gl angle --keep plaster-2160 --tag angle
node tools/bench-shader-backdrop.mjs --out /tmp/backdrop-bench --gl vulkan --tag vulkan
KIT_BACKDROP_GL=angle KIT_BACKDROP_TIMEOUT_MS=240000 node --import tsx --test test/backdrop.browser.test.ts
```
