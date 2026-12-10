# Remotion render rules

Engineering rules for rendering code-generated video with Remotion (2D, 2.5D and 3D scenes) and checking the result.
Every rule names its symptom, the cause (**M** = measured, **I** = inferred, not measured) and a detection step, so a
rule can be checked and, when a measurement disagrees, retired. Tools named here are the ones in `python/` (see
[../python/README.md](../python/README.md)); the setup of a fresh machine is in [RESTORE.md](RESTORE.md).

Contents: [1 Render profile](#1-render-profile) | [2 Processes and the job marker](#2-processes-and-the-job-marker) |
[3 Speed and the GPU](#3-speed-and-the-gpu) | [4 Determinism](#4-determinism) | [5 Surface, grid and grain](#5-surface-grid-and-grain) |
[6 Text and fonts](#6-text-and-fonts) | [7 Guards and layout](#7-guards-and-layout) | [8 Motion and cursor](#8-motion-and-cursor) |
[9 Data consistency](#9-data-consistency) | [10 Files, tools and encoders](#10-files-tools-and-encoders) |
[11 Measuring](#11-measuring) | [12 Residuals](#12-residuals-what-is-mitigated-not-solved) | [13 3D inserts](#13-3d-inserts)

## 1. Render profile

**Default profile (2D and 2.5D scenes): serial, native 1080p.**

| Setting | Value | Why |
| --- | --- | --- |
| Concurrency | 1 | A render with 4 tabs differed from the serial render in 98 frames (PSNR below 45, largest channel difference 137); a stale-compositing flash appeared at 2 tabs only (see 2.1). |
| Resolution | the delivery size, rendered natively (1920x1080), never a downscaled preview scaled up | A 2x downscale reacts even to pixel-exact motion, so grid and shimmer numbers taken on it mislead (5.1). |
| Browser | one pinned headless browser executable, passed with the explicit browser-executable flag | The API downloads a browser (about 130 MB) when called from a folder without a `package.json`; versions differ in output (RESTORE). |
| `--gl` | one pinned value, recorded with the render | The value decides which hardware draws (3.2) and different hardware gives different pixels. |
| Output | PNG sequence, encoded with a local ffmpeg | The bundled encoder crashed twice near frame 240 (10.3). A video is never the hash source (4.3). |
| Process start | through `gpu-run` | Sets the job marker and ends leftovers (2). |

**Benchmark slot (empty on purpose).** A faster profile is adopted only after it is measured as in section 11 and the
numbers are written here, together with the build, `--gl` value, machine and date. Until then the table above is the profile.

| Profile | Concurrency | `--gl` / GPU flag | Median / min / max (s), 3+ interleaved runs | Frames identical to serial | Flash scan | Measured on |
| --- | --- | --- | --- | --- | --- | --- |
| serial (default) | 1 | pinned | not recorded here | reference | reference | |
| *(slot)* | | | | | | |

**Concurrency, by scene kind.** The concurrency-1 rule is for 2D and 2.5D scenes. 3D renders are exempt from it.
- **Boundary.** "3D" means a full-frame 3D render or 3D insert (a Blender clip, a 3D scene shown full frame). A 2.5D scene
  that only carries a three.js canvas inside a 2D composition (the kit's Stage) is a 2.5D scene and follows the
  measurement rule below, not the exemption.
- **What the exemption means.** It is about throughput: it allows more than one tab for 3D renders. It does not say the
  result is identical to a serial render. Each tab starts at a different frame and frames can depend on the start
  frame (4.1, #137), so a 3D render at concurrency above 1 is never called identical to serial while #137 is open: to see how
  far it differs, render the same frames serially and in parallel, compare with `frame-hash` and `frame-diff`, and run `flicker-scan`.
- **2D/2.5D.** Whether a scene may render with more than one tab is decided by measurement, never assumed: render the same
  frames at concurrency 1 and at the higher value, compare them with `frame-diff` (worst frame, PSNR and where it
  differs), hash them with `frame-hash`, and run `flicker-scan` over the whole clip. The measurement on record for
  tab-parallel renders (4 tabs against serial, section 1 table) found 98 frames that differ; section 4.1 records a second
  one for range-split renders (53 of 470 frames differ). No measurement has yet shown a 2D/2.5D scene
  identical at a concurrency above 1, so serial is the rule.

## 2. Processes and the job marker

### 2.1 Parallel tabs: stale compositing and different frames
- Symptom: a block of the previous frame's content flashed for tens of frames (one case: 87 frames, a 64x60 px block); a CSS transform on a moved element made it worse.
- Cause: **I**. One of two render tabs leaves a stale compositing layer. An eyeball estimate ("2-3 frames") was far below the measured extent.
- Rule: render with concurrency 1 (section 1); position moved elements directly instead of with CSS transforms; run `flicker-scan` again after every render-setting change.
- Detect: `flicker-scan` over the full clip (it reports the extent, not only pass or fail); render again at concurrency 1 and run `frame-diff`.

### 2.2 "The machine is loaded" is a hypothesis
- Symptom: a load-based diagnosis delayed the real fix.
- Cause: **M**. The flicker was deterministic and appeared at concurrency 2 only.
- Rule: do not name load as a cause without a measurement; repeat the render at concurrency 1 and compare.

### 2.3 Browser launch timeouts and orphaned render processes
- Symptom: "Timed out after 25000 ms while trying to connect to the browser"; 8 render processes left after the render finished (low memory, no CPU); a still render taking 1 to 3 minutes per frame with dozens of browser processes open.
- Cause: **I**. Too many parallel renders on one machine and processes that are not reaped. **The cause inside Remotion or the browser is not measured.**
- Rule: start renders through `gpu-run`, which sets `RENDER_QA_JOB=<id>` for the process tree and, on Windows, ends the tree with the job (a detached grandchild included). A render script may refuse to start without the marker. The marker is set by `gpu-run` only, never by hand. Use the pinned browser executable; cap the number of parallel renders; never kill a process you did not start; check for stale processes before a timing measurement.
- Detect: process count before and after a render; the timeout line in the renderer log. The `gpu-run` regression tests do not count processes: they start one detached grandchild and check that this one process (identified by its pid and creation time) is gone after `gpu-run` exits and that it saw the marker.
- Limit: this prevents the harm (leftovers after the job) and does not remove the cause or the connect timeouts, see section 12.

## 3. Speed and the GPU

### 3.1 Render time is bound by software WebGL
- Symptom: slow 3D renders although the GPU is idle (0 to 21 percent) and the render uses about 1.1 of 16 cores.
- Cause: **M**. In one measured render the browser's GPU process (software rasteriser) used 249 CPU-seconds, ffmpeg 88, the browser 78, node 46 and the page 23.5; the graphics card was at 0 percent. The page's own work is small.
- Rule: measure utilisation before buying or changing hardware; profile with a dedicated speed task before changing settings; keep the surface sizes of 10.1.
- Detect: GPU and CPU counters during a render (`resource-sampler`); the browser's own GPU report.

### 3.2 Which hardware draws
- The browser's own report decides. Measured on one hybrid machine: the default draws with the software rasteriser (the CPU); `--gl=angle` draws on the integrated GPU; `--gl=angle` with `{"force_high_performance_gpu":true}` draws on the discrete GPU.
- Forcing the discrete GPU did not make the measured scene faster (217 s against 188 s on the integrated GPU, the card at 2.7 percent on average): time is not a reason to choose it.
- Different hardware draws different pixels (an `angle` render against the software render: PSNR 44.3 on average, 36.5 at worst, largest channel difference 94, no identical frame, no flicker). Two runs that are compared must use the same `--gl` value and the same flags.
- Detect: `GL_ADAPTER` lines of `seek-parity` (the scene prints the renderer string), `nvidia-smi` during the render, the process-tree GPU memory of `resource-sampler`. Record the adapter with every render.

## 4. Determinism

### 4.1 The same frame must not depend on the start frame
- Symptom: a render starting at frame 235 drew frames 235 to 239 differently from renders starting at 190 or 205; in a 4-range parallel render 53 of 470 frames differed (worst difference 83, PSNR 42.5). A single process started at 235 showed the same difference, so parallelism is not the cause. A 60-frame warm-up reduces the difference and does not remove it (largest difference 63).
- Cause: **M** (#137). The world layer was a composited layer (`will-change: transform`, `translate3d`); the browser keeps raster from earlier frames of the same tab for such a layer, so text on a raised surface (a DOM layer scaled about the eye point) and strokes next to a stroke that grows were drawn from an older frame. Most of the 53 frames were x264 spreading the change to neighbouring frames: compared as PNG frames, only the frames after each range start differed. With a 2D `translate()` and no `will-change`, starts 225 and 235 and a 4-range render equal the serial render byte for byte (470 of 470 frames).
- Rule: never put `will-change: transform` or a 3D transform function (`translate3d`, `translateZ`, `perspective`, ...) on anything that moves per frame; the kit lint (`will-change-transform`, `transform-3d`) rejects them and `test/startframe.browser.test.ts` checks any start against the serial render. A range-split render still counts as identical only after its PNG frame hashes match the serial render.
- Detect: `frame-hash` of the same range from two start frames (on PNG frames, not encoded video); `frame-diff` for the worst frame and where it differs.

### 4.2 three.js determinism traps
- `Math.random` in a shader or an effect (ambient occlusion sampling): use a seeded generator.
- An animation clip played with a loop mode and `setTime`, or an `AnimationMixer` advanced by a delta per rendered frame: the pose then depends on what was rendered before. Sample by frame index, never through a clock.
- A post-processing composer rendered without a delta.
- Shared geometry with per-scene instanced attributes drawn by two scenes in one frame (two panels): one scene draws the other's stale pose (in one case about 37 percent of the panel frames disagreed). Use one geometry copy per scene; do not change shared uniforms while rendering; give every scene its own material instance.
- Detect: render the same frames from two start frames and compare hashes; a deliberate violation (a `Math.random` call) must fail the check.

### 4.3 Hash the frames, not the video
- PNG frames are the reference. A video encode depends on the ffmpeg build. A frame hash holds only with the same browser build, `--gl` value, GPU adapter and package versions, all recorded next to the hashes.
- A Blender EEVEE render on the GPU is not bit-exact between runs (210 of 210 frames differed, largest difference 3 of 255, once 59); a Cycles render on the CPU was deterministic. Where exact frames are required, use the CPU path, otherwise state the tolerance.

## 5. Surface, grid and grain

### 5.1 Grid pulse while the camera moves
- Note (2026-12-09): this section was measured on the kit's `NotebookGrid`, which has been removed from the kit (the ground of a scene is now `ShaderBackdrop`). The record stays because the snap and pre-filter findings apply to any thin pixel-aligned line layer.
- Symptom: line contrast oscillates by about 7 percent during a pan; frame-to-frame grid energy jitters.
- Cause: **M**. World snap combined with a push-in zoom (scale step 0.00025 per frame, direction flips); about 9 percent energy oscillation from box coverage (measured 8.97 percent against a theoretical 8.955); temporal aliasing at fast pans (a 60 px move on a 40 px grid is half a cell).
- Rule: pixel-align (snap) only at scale 1 and disable it when the zoom is not 1; use pre-filtered (low-pass) lines; fade the grid with motion speed, with a fade **floor above 0** so the grid never vanishes.
- Failed variants, kept so they are not tried again: a blur of 0.6 with snapping (59.3, 53.1, 52.9), no blur with box lines (57.8), a blur of 0.4 (47.5), a blur of 0.6 without snapping (45.8), a blur of 0.9 (45.6, soft at 4x zoom); a fade floor of 0.3 gave 13.6; a floor of 0 gave 1.96, 1.40 and 1.06 but erased the grid in 5 frames. Refuted: "CSS gradients point-sample", "H.264 amplifies the pulse". A 2 px phase flip appeared at 960x540.
- Detect: `grid-shimmer` per size; `grid-lineprof` on a lossless grid-only sequence. Measure holds and pans separately: a 2x downscale reacts even to pixel-exact motion (1 px per frame gave 911, 2 px per frame gave 0), so judge on native frames.

### 5.2 Grain
- Grain baked into a sheet that moves with the camera raised ground shimmer (1.15, 0.81 and 0.64 on three clips). Use one screen-space grain layer with a soft-light blend (0.37, 0.30, 0.40; the rest comes from the camera push).
- Detect: `grid-shimmer` per clip.

### 5.3 Blend and colour on dark grounds
- A fixed multiply blend is invisible on a dark ground. Make blend and opacity theme parameters (dark: normal blend, opacity 0.30).
- Tone mapping off makes a scene look flat; wash-out from a tone-mapped look is a scene decision, never an engine default. Ink lines must not pass through tone mapping, or a dark ink colour shifts toward black and the palette breaks.
- Detect: a still per theme; `color-check` on a flat patch.

### 5.4 Depth buffer
- Coplanar or near-coplanar surfaces z-fight (they flicker between two surfaces). Separate them in depth or use a polygon offset (**I**: standard practice, not measured here) and check a still at the worst camera angle.

## 6. Text and fonts

- Text measured before the real font loaded gives boxes 3 to 6 percent too narrow. Wait for the font-ready promise before measuring.
- Text inside a zero-width layer breaks into lines; use no-wrap and do not draw at progress 0.
- CSS `text-transform: uppercase` is locale-blind (Turkish dotted and dotless i). It is not checked or banned; if the text is Turkish, upper-case it in code with the locale instead.
- A font subset without the locale's glyphs falls back silently and `document.fonts.check` cannot see it. Check glyph **coverage** for the required code points in a browser, not in jsdom.
- Detect: a still with sample text in the target locale; OCR on stills, tolerating known diacritic drops.

## 7. Guards and layout

### 7.1 Guards must run on every frame
- A guard that reports "no violation" carries information only once it is shown to run on every frame and to catch a deliberate violation (a negative test). A guard that runs in a layout effect without reading the current frame checks only the first frame of each render tab.
- Detect: a fixture that violates the rule on a late frame must fail the full render.

### 7.2 What guards must cover
- Overlap alone is not enough: add a **minimum gap** and a **frame-edge clipping** test (and the part of the frame hidden by a known occluder).
- A collision guard must honour clip paths and ignore labels that have not opened yet (opacity 0); a clip once failed at frame 0 and was never produced while the log said it existed.
- Check label overlap, column ratio, word visibility, minimum text size and pan speed on every frame at the delivery size. A contact sheet hides size and legibility defects: look at full-size frames.
- Scenes are driven by data (width by word, pagination or an overflow rule for side columns) and need a generalisation test on a second data set.

### 7.3 Pointers
- A pointer (caret, arrow) is never drawn before the target it points at exists. Head and stem move together or fade together; a head that slides away while its stem fades in place reads as a broken arrow.

## 8. Motion and cursor

- **The agent decides how the cursor is used** (actions, pointing, marking); there is no fixed choreography and the kit enforces none. A cursor speed above `maxSpeed` is only a warning. As a craft note, a click usually reads best when its result is immediate: avoid clicking an element whose effect already finished; time cursor actions from the result they cause, and size a carried cursor from its content, not from the operating system's scale.
- **Avoid unplanned hard blinks and accidental blank frames.** `screen-gates` S01 still reports static windows and blank runs: a warning by default, a failure only with `--strict-style`. The dead-hold rule is no longer a scene rule, so do not shape a scene around it; `hold` declarations cover both static and blank runs. An unplanned hard blink trips `flicker-scan`. If a blank or static beat, offscreen/cutaway beat, or hard blink is an intentional creative choice, declare and justify it in an `intended-events/1` manifest passed via `screen-gates --intended` (`hold`, `offscreen`, `cutaway`) or `flicker-scan --intended` rather than treating the gates as an aesthetic ban.
- **Avoid accidental single-frame effects.** An unplanned one-frame drop or pop registers as a flash in `flicker-scan` (for accidental drops, a height drop with shadow compression is a safer default). If a single-frame cut, flash, pop, or glitch beat is intentional, declare and justify it in an `intended-events/1` manifest passed via `flicker-scan --intended` (or pass source cut frames via `flicker-scan --cuts`) instead of treating the scanner as a blanket ban on single-frame styling.
- **Easing from measurement.** Fitting a curve to one event of 5 to 15 frames is under-determined and a pixel-difference curve is biased toward ease-out. Estimate with phase correlation over a pooled set of many events and compare candidate curves by their fit error over that set. Neutral engine defaults are standard CSS curves; measured values belong to the project that measured them.
- A counter and an animation that show one value run on one clock (section 9).

## 9. Data consistency

- **One clock for one value.** An on-screen counter that does not match the beam it describes ran on a different clock (a 27-frame tween and a 500 ms timer). Derive every displayed value from one state function; mark values with attributes so a per-frame guard can read them.
- Detect: a guard that compares the displayed value with the state function on every frame fails at the first mismatching frame.

## 10. Files, tools and encoders

### 10.1 Surfaces and layers
- An 8000x7000 layer cost about 4 s per frame. Keep layers at the smallest size that survives the camera zoom. A 3D canvas needs integer pixel dimensions (a width of 505.24 crashed it); round the size.

### 10.2 Atomic writes and output checks
- A half-written file in a shared project broke another render's bundle; a render was scored before it had finished ("moov atom not found").
- Rule: one worktree per agent or job; write a file to a temporary name and rename it; check that the output exists and plays (`ffprobe`) before trusting a log or scoring it. A log that says "terminated" does not prove the file is missing; a file that exists does not prove the render is complete.

### 10.3 Encoder crash
- The bundled ffmpeg exited with 0xC0000142 near frame 240 (twice, **I**: stack exhaustion). Fallback: render a PNG sequence and encode with a local ffmpeg. Record the exact ffmpeg build, because encodes differ between builds.

### 10.4 Tool hygiene
- Use absolute paths in scripts and briefs; one unique output folder per run; declare where each tool writes. Do not use `/tmp` in Windows Python (it resolved differently between shells and PNGs vanished). Force UTF-8 consoles and test tools with locale sample text. Check the tool version before a run (a stale script raised a `NameError`). An old CLI ignored a cache-directory variable and wrote outside the clone.
- Windows: PowerShell 5.1 could not write under a path containing a non-ASCII letter (a dotless i). Keep tools and repositories under ASCII-only paths and use PowerShell 7 (RESTORE).
- Do not run a measurement while a heavy job runs: a render running next to `npm ci` produced an invalid 6-minute measurement.
- The Node version changes behaviour (Node 26 imports a TypeScript timeline file directly). Pin the Node major in `engines` and `.nvmrc` and record the Node, npm and ffmpeg builds (RESTORE).
- Browser and 3D load order: the 3D canvas draws only when the frame changes, so an asset that arrives late can leave a frame drawn without it. Mount the canvas after every asset is loaded; raise the delay-render timeout for heavy assets (a panel image timed out and `--timeout=120000` fixed it). Always give the browser executable explicitly.

## 11. Measuring

1. **Three or more interleaved runs** per setting, reported as median, min and max, with the background load recorded. One run does not order two settings: the same render took 440 s and then 273 s, another took 170 s and then 540 s, with 7 to 10.5 cores of background load.
2. Do not diagnose "the machine is loaded" without a measurement; record the load of every run.
3. Machine state for timing: mains power with the high-performance power plan, normal process priority, `nvidia-smi` state recorded, no other heavy job, and the provenance (`provenance record`) of the run stored with the result.
4. Compare frames by the **worst frame**: PSNR plus where it differs (`frame-diff` bounding box and heatmap), not an average. Look at the heatmap before searching for a cause.
5. Look at **full-size frames**, not contact sheets, and overlay the measurement region and mask on a frame before measuring: a "correct" alpha was once measured on the ground instead of the page.
6. Check that an output exists before trusting a log; check a quality estimate taken from a log against a measurement; an estimate from the first frames of a render was wrong by a factor of 3 to 4.
7. After a render-setting change run `flicker-scan`. A drawtext filter needs an explicit `fontfile` (fonts differ between machines); `python/tests/test_drawtext_fontfile.py` lints every Python source for it, and `glyph-check` verifies that a font maps the Turkish letters and the text you draw. drawtext takes ONE font file and has no fallback, so check that file alone (one `--font`); a union of several fonts can PASS text that drawtext still draws as missing-glyph boxes.
8. A scoring tool is not a gate until it has run on positive, negative and external clips, its bands are frozen and hashed, and its version is in every result; do not tune a metric on the clip it will judge.
9. OCR drops diacritics: tolerate known drops in verifiers and test them with locale sample text.

## 12. Residuals (what is mitigated, not solved)

| Item | State | What remains |
| --- | --- | --- |
| Leftover render processes (#135) | **Mitigated**: `gpu-run` sets `RENDER_QA_JOB`, the Windows job ends the tree, a regression test covers a detached grandchild. | The cause in Remotion or the browser is **not measured**. Processes can still stay behind until the job ends; off Windows or with `--no-job` only linked descendants are ended. |
| Browser connect timeouts under many parallel renders (T45) | **Mitigated, not by this change alone**: the pinned browser executable and the serial profile live in the studio install (ST1), the kit's `applyStyleKitConfig` (K1, concurrency 1) and the studio render profile (ST2). This document only states the rule. | Many concurrent renders across separate processes can still time out; the GPU lock is opt-in and a render semaphore is not planned (no measured need). |
| Frames depending on the start frame (4.1, #137) | **Mitigated** (#137): kit `Layer` uses 2D `translate()` without `will-change: transform` (470/470 byte-exact PNG parity between 4-range parallel and serial renders); kit lint (`will-change-transform`, `transform-3d`) and `test/startframe.browser.test.ts` guard against regressions. | Other stateful components or browser-promoted layers can still introduce start-frame drift; still verify any range-split render with `frame-hash` and `frame-diff` on PNGs before treating it as identical to serial. |
| Hardware-dependent pixels (3.2) | Documented. | Hashes hold only on the same build, `--gl` value and adapter. |

## 13. 3D inserts

<!-- 3D inserts and glTF bodies: the K3 section. -->

A 3D moment between 2D or 2.5D scenes is either a Blender clip with alpha (an insert) or a recorded physics clip exported
as glTF and posed in the Stage. The kit side is `Insert3D`, `MjbxBody` and `anchorPosition`; the details, the measured
carrier table and the QA are in `modules/remotion-kit/docs/3D_INSERTS.md`.

- **Carrier.** A PNG sequence, 8-bit RGBA, straight alpha, shown with `<Img>`: the frame number of the enclosing
  `<Sequence>` is the file number, so there is no decoder, no seek and no clock. ProRes 4444 and VP9 alpha were measured and
  missed the colour or alpha tolerance with the settings tried. Leak-guard blocks video files, `.blend`, `.exr` and files
  over 2 MiB, so long inserts live in LFS or outside git.
- **Colour contract.** Blender renders with view transform Standard, look None, exposure 0, gamma 1, display sRGB,
  transparent film, dither 0, Cycles on the CPU with fixed samples, seed and denoise off. `insert_export.py` sets it,
  `insert-check` and `Insert3D` refuse a manifest that deviates, and a constant sRGB patch must land within one level in the
  frame (an AgX render does not). The Stage has no tone mapping and sRGB output.
- **Refusals.** The render stops on another frame rate, a frame count other than the enclosing duration, a manifest size
  other than the real file, a frame file that is not 8-bit RGBA, or any deviating setting. Place an insert at an integer
  pixel offset at scale 1; any other scale resamples colour and alpha and is a scene choice.
- **Frame-driven body.** The glTF pose is the track value at sample `frame - from`, never a clock-driven mixer: a render
  that starts at another frame must show the same pixels (tested, with a mixer as the control). The one Z-up to Y-up
  conversion is the glb's own node; the clip rate comes from `fk.npz`, the glb time step only cross-checks it.
- **Recorded clips are clamped.** The import writes every hinge inside its range, so a body or insert from a recording
  that leaves the ranges (MuJoCo limits are soft) shows the clamped pose, not the recording; the gap is recorded per
  segment (`chain.json`). Do not call such a body the recording.
- **Concurrency.** 3D renders are exempt from concurrency 1 (section 1); the demo renders serially and compares two runs
  byte for byte.
- **Style.** In 3D the channel style applies to textures only: no cursor and no notebook scene in a 3D part. The engine
  ships neutral grey primitives.
- **Checks.** `mask-diff` (the insert against the 2D layer rendered alone, exact on the transparent mask and outside the
  insert), `frame-hash` (two runs, and a start frame inside the 3D part), `flicker-scan` (no flash at a cut; it cannot see a
  whole scene one frame late at a hard cut) and a per-frame comparison against the 2D layer alone (every frame of the 3D
  part differs, no other frame does, the changed area stays inside the 3D rectangle, and the 2D stand-in is present just
  outside the part: this is what sees a blank frame at one cut).
