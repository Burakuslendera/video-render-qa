# remotion-kit

Neutral Remotion component kit for code-generated video: motion instances and camera paths, a strict theme
schema with a neutral default, the screen grain, type tools, layout guards that run on every frame,
2.5D depth plumbing (eye, stage canvas), a macOS cursor and a shader backdrop. The kit is plumbing only: it ships no ready-made
on-screen objects (see the removal note below). The kit holds components and mechanisms only; identity (themes, measured
motion tokens, words) lives in the consuming project and is passed in as props.

The Blender/mjbx 3D path of this repository is unaffected; this module is an addition.

## Install and test

```sh
npm run test:kit                  # from the repository root: npm ci + lint + typecheck + tests in this module
npm --prefix modules/remotion-kit run build   # dist/ (ESM + d.ts), also run by `prepack`
```

The kit has its own lockfile. Versions are the studio's: remotion 4.0.549, react 19.2, three 0.187,
@react-three/fiber 9.8.2, typescript 5.9.3.

Tests that drive a real Remotion CLI or browser need a Chrome headless shell: set `KIT_BROWSER_EXECUTABLE`
to its path, otherwise those tests are skipped with a stated reason (everything else still runs).

## Core

- **Motion instances.** `createMotion(tokens?)` returns a frozen instance (`ease`, `prog`, `msToFrames`, `camera`,
  `parallax`, `items`). Tokens are merged over neutral defaults (CSS ease-in-out curves, round durations, drift off);
  there is no module level table. `createMotion` accepts bezier control ordinates (y) outside 0..1, so spring-like overshoot, bounce and
  anticipation curves are allowed (x must stay in 0..1 and every number finite); an easing output can leave 0..1, so clamp it
  where the property needs it (opacity). `tokens.curves` holds a scene's own named curves, read with `motion.curve(name)`; the
  `cam` / `sym` / `out` tokens and the move durations are defaults, not a cage. Measured values belong to the
  consuming project. Components read the instance from `MotionProvider`/`useMotion()`.
- **Camera path.** `compilePath(stations, steps, durationInFrames, motion)` builds a track; every segment faster than
  `camera.maxSpeed` px/frame is reported in `track.speedViolations` and as a warning.
  Zoom is free: a move takes `zoom` (push-in above 1, pull-out below 1), `punchZoom` zooms in place, a hold can drift, and the
  camera ease may overshoot (see Motion instances). The camera is designed per beat; nothing forces zoom 1 or pan-only moves.
  `rot` stays reserved (roll is not implemented in the layer maths). Readability stays checked: `TextFloorGuard` measures the
  font size after the zoom scale (layout box), so a zoom that shrinks text under the floor is reported (`TextFloorGuard` is
  report-only by default; it fails the render only with `mode="throw"` / `guardMode="throw"`), and the `maxSpeed` warning stays.
  The speed measure counts zoom too, with the same weight `EdgeGuard` uses (`ZOOM_SPEED_WEIGHT_PX`, 1000 px per unit of zoom per
  frame, exported; the pan part is not scaled by zoom in `compilePath`), so a fast punch zoom reports; the report is a
  warning, not an error. The camera zoom is clamped to a small positive minimum (`MIN_CAMERA_ZOOM`, 0.05, exported) and
  `compilePath` warns once when an overshooting ease or a tiny zoom target needed the clamp. The clamp applies inside
  `compilePath` only: a camera track built by hand is not clamped.
- **World and Layer.** Depth factors come from the instance. One snap rule (`snapTranslate`) rounds layer translation only
  at scale exactly 1; rounding while the scale changes would add a +-0.5 px sawtooth. While the zoom changes the
  translation stays fractional (no sawtooth). The rule does not blend between the two regimes: on the frame where the scale
  leaves or returns to exactly 1 the translation switches between fractional and whole-pixel, so a push-in or pull-out can
  show a jump of up to 0.5 px at its first or its settle frame. That jump is the cost of crisp text at rest.
- **Theme.** `NotebookTheme` has a strict schema (`schema/notebook-theme.schema.json`); top level and colour modes reject
  unknown keys, scene specific values go in `extras`. `grid.fadeFloor` is required. `defaultNotebookTheme` is neutral greys and
  a system monospace stack. Validate a theme file in Node with `@video-render-qa/remotion-kit/validate`
  (`validateNotebookTheme`, `assertNotebookTheme`); it needs no loader and runs under plain `node --test`.
- **Entries.** `.` is browser safe; `./config`, `./lint` and `./validate` are Node only.

## Surface

- There is no scene ground component in this section. `NotebookGrid` and `PaperGround` (the old squared-paper surface and its flat
  paper page) were removed on 2026-12-09: the ground of a scene is `ShaderBackdrop` (below). The theme's `grid.*` and `gridInk` /
  `gridAlpha` / `gridMajorAlpha` tokens stay in the theme schema for now (`grid.fadeFloor` is still required) but no kit component
  reads them; dropping them is a breaking theme change that needs the studio theme changed in the same step.
- `ScreenGrain` is one static screen-space tile (no temporal change); never bake grain into moving layers.
- Seeded generators (`mulberry32`, `hash`, `periodicNoise`); there is no `Math.random` in the kit.

## Shader backdrop

`ShaderBackdrop` draws a full-frame procedural background with a WebGL 1 fragment shader: six modes (`plaster`, `grid`,
`topo`, `linen`, `glass`, `risograph`). It is the scene ground (the old notebook surface components were
removed on 2026-12-09), and the shader's `grid` mode is a backdrop recipe, not a scene layer. Shaders, recipe and
uniform mapping follow the background generator render contract v1 (2026-12-09, with its same-day additions: English
keys, the CRT block, plaster `subStyle`, risograph fluid motion, compile-time defines).

```tsx
import { AbsoluteFill } from 'remotion';
import { ScreenGrain, ShaderBackdrop, type BackdropRecipeInput } from '@video-render-qa/remotion-kit';

const recipe: BackdropRecipeInput = {
  schemaVersion: 1,
  mode: 'plaster',
  seed: 7,
  color: { base: { palette: ['#1a3650', '#3b6688', '#719cbb'], second: '#4a6f8a' }, pigment: {} },
  texture: { p1: 0.56, p2: 0.48, p3: 0.34 },
  light: { rig: 'softbox' },
  film: { stock: '35mm' }, // grain.source left out: 'engine', ScreenGrain below is the grain
  motion: { speed: 0.15 },
};

export const Scene = () => (
  <AbsoluteFill>
    <ShaderBackdrop recipe={recipe} />
    {/* content */}
    <ScreenGrain mode="dark" />
  </AbsoluteFill>
);
```

- **Recipe (schemaVersion 1).** `schema/shader-backdrop-recipe.schema.json` (exported as
  `./shader-backdrop-recipe.schema.json`). Required: `schemaVersion`, `mode`, `seed` (0..2^32-1), `color.base.palette` (three
  `#rrggbb`) and `color.base.second`, and the blocks `color.pigment`, `texture`, `light`, `film`, `motion` (may be empty: every
  key in them has a default). Blocks: `color.pigment` (`hue`, `sat`, `val`, `undertone`, `undertoneAmount`, `mixSeed`),
  `texture` (`scale`, `detail`, `p1`..`p5`, `subStyle`, `frameStyle`, their meaning per mode is in the contract; and the
  optional risograph `fluid` block, contract section 12, off unless enabled),
  `light` (`rig`, `exposure`, `contrast`, `temperatureK`, `haze`, `anchor`, `gobo.{type,strength,size,softness}`, `dust`),
  `film` (`stock`, `grain.{amount,source}`, `halation`, `vignette`), `motion` (`speed`, the optional `textureSpeed` and
  `lightSpeed`, `breath.{enabled,amount,periodSec}`),
  and the optional `crt` block (`enabled`, `enabledBy`, `scanlines`, `lines`, `mask`, `maskStrength`, `curvature`, `edge`,
  `bloom`, `convergence`, `flicker`, `roll`; contract section 11): without the block, or with `enabled: false`, the CRT
  uniforms are zero and the frame is the same as without it. CRT flicker is seeded by the seed and the frame and the hum
  bar moves with time, so it stays frame-deterministic.
  Every key and enum value is a stable English id (`plaster`, `softbox`, `35mm`, `clay`), never a display string. Unknown
  keys are allowed (the contract only grows). Validate a file in Node with `validateShaderBackdropRecipe` /
  `assertShaderBackdropRecipe` from `./validate`; the component runs the same check (`checkBackdropRecipe`, plus the
  per-mode limits: `p2` above 1 only for `risograph`, `p5` at most 90 for it) and fails the render with every error listed.
- **Plaster look and warm light.** Plaster's `subStyle` defaults to 1 (marmorino); a recipe that sets `subStyle: 0` keeps the
  original look, and a plaster recipe without `subStyle` renders marmorino (it rendered the original look before 2026-12-09).
  Every other mode defaults to 0. Light below 5400 K keeps a saturated wall's hue within 20 degrees (contract section 13b: a
  blue wall goes blue-grey at 2700 K, not olive); 5400 K and cool light are unchanged.
- **Grain source.** `film.grain.source: 'engine'` is the kit default (also when the key is missing; the generator's own
  default is `'generator'`): the shader draws no film grain, the kit `ScreenGrain` is the single grain source of the frame;
  the stock's tone curve and halation still apply, and so does the 1/255 dither, seeded by the recipe seed only (the
  contract's `STATIC_DITHER` define, section 13): a fixed pattern, so the backdrop has no temporal noise of its own and
  `ScreenGrain` is the only one. `'generator'`: the shader draws its own grain, seeded by `hashU32(seed, frame)` (the
  dither follows the frame too); do not add `ScreenGrain` on top. Generator grain changes every frame, which the
  screen-grain rule (render rules 5.2) avoids for the engine's own grain: use it only when that look
  is wanted. This is a dated, additive contract change (the generator's CONTRACT.md section 13), opt-in per program;
  the generator's own standalone page, which embeds the earlier GLSL, is unaffected.
- **Determinism.** The image is a pure function of (recipe, frame, fps, width, height): texture time
  `t = frame / fps * speed * textureSpeed`, breathing light `amount * sin(2 pi * seconds / periodSec)`, the rig light path a
  function of the light time `frame / fps * speed * lightSpeed` (or a fixed `light.anchor`), no pointer input, no clock. Uniforms come from the contract's own `packUniforms`
  (`backdropUniforms`), called without the live-preview options. Each frame is drawn synchronously in a layout effect into
  a canvas that keeps its drawing buffer. `test/backdrop.browser.test.ts` renders every mode twice and from two start
  frames and requires byte-identical PNG frames; that time advances is checked against a frozen-time control of the same
  recipe (frames 0 and 23 must differ by more than the grain and dither noise floor, and the frozen control must fail the
  same rule); two more negative controls (clock-seeded noise, time accumulated per drawn frame) must fail the determinism
  check. `test/backdrop.test.ts` bans time APIs, random sources, deferred callbacks (`requestAnimationFrame`,
  `requestIdleCallback`, `queueMicrotask`, timers), `Date`, `crypto.getRandomValues`, `randomUUID` and pointer, touch and
  wheel input in `src/backdrop`.
- **Split clocks (texture time and light time).** `motion.textureSpeed` and `motion.lightSpeed` (optional, 0 to 4, missing
  = 1) multiply the base clock `frame / fps * speed`: the texture motion (pattern flow, risograph fluid) runs on
  `base * textureSpeed`, the light motion (rig drift, gobo sway, dust) on `base * lightSpeed`; breathing stays on frame time. Plaster has no texture motion (all of its motion is light), so
  `textureSpeed` does not change a plaster wall.
  This is how a calm zone behind text keeps its light in step with the rest of the frame: give the layer behind the text
  `textureSpeed: 0` (or a small value) and leave `lightSpeed` and `speed` as in the other layers, and its light drifts
  with theirs while its pattern holds still. Slowing `speed` instead slows the light too, and the light of that zone then
  no longer matches the frame around it. Without the fields both clocks equal the earlier single clock bit for bit (same
  uniforms, same frame hashes). Packing: the texture time stays in `u_resTime.z`; the light time is a new
  `uniform float u_lightTime`. The shaders already used 16 uniform vectors (the WebGL 1 minimum), but the GLSL ES 1.00
  packing rules (Appendix A) put a float into the free fourth column of a `vec3` row, and the five `vec3` uniforms leave
  five such columns: 17 uniforms, still 16 rows (a test runs the packing algorithm and its negative controls). Contract
  section 14 in the generator output; details in docs/SHADER_BACKDROP.md.
- **Capture path.** `preserveDrawingBuffer` and the draw in a layout effect are defensive under Remotion 4.0.547, which
  captures a frame only after the commit; a test checks what they protect: the PNG of the frame capture holds the same bytes
  that `readPixels` returns in the commit. The drawing buffer must be the composition size: if the browser clamps a large
  canvas the render stops with `cancelRender` and a message naming both sizes, instead of stretching a smaller frame.
  Frames above 1.5 Mpx are drawn in bands (the band size is injectable, `createBackdropRenderer(canvas, { bandPixels })`; a
  test draws every mode in tiny bands and compares the `readPixels` of the banded draw with the single pass).
- **WebGL context.** The canvas is created by the layout effect and, when the effect is cleaned up (unmount, StrictMode's
  simulated remount, a hidden subtree), its WebGL context is released with `WEBGL_lose_context`; an effect that runs again
  starts with a new canvas. A video of many scenes stays under the browser's 16 active contexts (a test renders 24
  sequential scenes, with canvases kept alive, and a control that does not release must warn "Too many active WebGL
  contexts").
- **Panel metadata.** `BACKDROP_PARAMS` lists every panel parameter of the schema (dotted key, group, type, range, default,
  options; `modeDefault` where a mode differs: plaster `texture.subStyle` is 1) with an i18n key instead of a label: `backdrop.param.<key>` (`backdrop.param.light.haze`), options
  `backdrop.option.<key>.<value>`, and for the per-mode texture parameters `backdrop.param.<mode>.<key>`
  (`backdropParamI18nKey`). Translations live with the panel, not in this repository.
- **Sources.** `src/backdrop/glsl/` (one TypeScript string module per shader) and `src/backdrop/core/render.ts` (the
  contract's render core, copied byte for byte) are generated by `tools/import-backdrop-glsl.mjs` from a generator output
  folder; it removes GLSL comments, applies the listed identifier renames and refuses non-ASCII text.
  `BACKDROP_GLSL_PROVENANCE` records the source label, contract and sha256 of every input and output; a sync is a re-run
  plus a diff review. The sources carry optional compile-time `#define`s (contract section 13: `RISO_STYLE`, `RISO_FLUID`,
  `PLASTER_MARM`, `STATIC_DITHER`, and section 13b's `WARM_GUARD` for light below 5400 K); the renderer prepends them (`backdropShaderDefines`) and keeps one program per
  (mode, sub-style, fluid on or off); without a define a program is the plain contract one (`specialize: false`).
- **Render cost and settings.** Under the pinned `--gl=angle` (Direct3D 11 on Windows) a frame draws in 2 to 50 ms at
  1080p and the frame time is capture (about 0.17 to 0.25 s at 1080p, 1 to 1.3 s at 2160p on the test laptop), but the
  first frame of a tab compiles the mode's shader inside the browser. The renderer compiles one program per (mode,
  sub-style, fluid on or off), with the branches the frame never takes made compile-time constants (contract section 13),
  which on the test laptop gives (first draw, 1080p): grid, linen, glass 1.1 to 1.6 s, topo 3.8 to 4.4 s, plaster 10.5 to
  11.4 s (marmorino 3.4 to 3.9 s), risograph ring, rectangle and gradient 1.6 to 2.3 s, risograph sand flow 19 to 20 s and
  sand flow with fluid motion 34 to 35 s; the plain contract program took 22 to 56 s for plaster and the risograph variants
  (47 to 48 s for the three risograph sub-styles that now compile in about 2 s). Remotion's default timeout is 30 s, so the
  sand flow with fluid motion still fails at the default under angle, and a slower machine or a busy GPU can push the
  others over it: raise the timeout to 120 s (`--timeout=120000` / `timeoutInMilliseconds`; for seek-parity
  `--remotion-arg=--timeout=120000`) for scenes that use plaster or risograph, or render them with `--gl=vulkan` (every
  variant compiles in 0.02 to 1.2 s there; 41 % less total time in the full bench). The component prints a
  `console.warn` with this advice when the adapter is Direct3D 11 and the mode is plaster or risograph. Frames differ
  between backends, so keep one backend per video. The repository-wide GL setting is unchanged. Measurements per mode,
  variant, backend and size (with the version of the sources each table was measured on), GPU use and the 4K encode check:
  [docs/SHADER_BACKDROP.md](docs/SHADER_BACKDROP.md); `tools/bench-shader-backdrop.mjs` and
  `tools/bench-backdrop-compile.mjs` repeat them.

## Type

- `FitText` shrinks a single line to a box width after fonts are ready and keeps the caller's font size whenever the text fits.
- `useFonts(families, { requiredChars })` loads the faces and then compares `requiredChars` with the `unicode-range` of the loaded
  faces of each family and weight; a gap fails the render (a subset without the locale's glyphs would fall back silently, and
  `document.fonts.check` cannot tell).
- `upper(text, locale)` maps case in code; CSS case transforms ignore the Turkish dotted capital I and are banned by the lint.
- `riseStyle(frame, at, motion)` is the rise entry (opacity linear, translate on the camera ease); durations come from
  the motion instance. Measuring helpers (`textWidth`, `layoutLines`, `wordRects`) use `@remotion/layout-utils`; call them only after
  fonts are ready.

## Guards

Per-frame layout and style asserts. Every guard reads the frame, holds the render with one `delayRender` per frame, and checks the
DOM after that frame's layout settled (the first frame also waits for `document.fonts.ready`), so a violation that starts at
frame 50 fails at frame 50. `mode` is `throw` (`cancelRender` with the guard, frame and element names) or `report`
(one `[GUARD] {json}` console line per violation, the render completes). The mode is resolved in this order, first match wins:
the guard's `mode` prop, the input prop `guardMode` (for a whole render), then the default of the guard's category:

- **Technical guards** (`OverflowGuard`, `CollisionGuard`, `DataGuard`, `EdgeGuard`, `RouteGuard`): default `throw` under every lint preset,
  also under `lintPreset: 'off'`. Clipped text, overlaps and wrong numbers are layout defects.
- **`StyleGuard`** (aesthetic findings): the default follows the lint preset (`getActiveLintPreset()`, or the input prop `lintPreset`).
  Under `strict` it is `throw`; under `technical-only` (also when no preset is known) and `off` it is `report`, so a style finding does not
  abort the render of a user who took the kit as is. A channel build gets strict style guards by running `lintPreset: 'strict'`, which
  the `channel-strict` profile forces (see the config section below).
- **`TextFloorGuard`**: its default is `report` under every preset, because the text floor is a readability style floor and not a layout
  defect. It never follows the preset. Pass `mode="throw"` or the input prop `guardMode="throw"` to make it fail the render.

| Guard | Marks it reads | Fails on |
|---|---|---|
| `OverflowGuard` | `data-card`, `data-fit`, `data-max-lines` | text outside its card, a fitted element wider than its box, more lines than `maxLines` |
| `CollisionGuard` (`minGap`) | `data-label`, zones `data-hl` / `data-lit` / `data-protect`, `data-collision-exempt` | overlap (2 px), crowding under `minGap`, a label over a capture region; invisible, fully clipped, and `data-collision-exempt` labels are ignored; `allow` entries suppress intentional overlaps |
| `TextFloorGuard` | text nodes, `data-capture-text-px` + `data-capture-src-w` | on-screen text below the floor (28 px), a capture whose source text is below it at its display scale; reports (does not fail) by default |
| `DataGuard` | `data-bal-*`, `data-col-*`, `data-sum` | printed numbers that disagree with the drawn geometry |
| `EdgeGuard` | `data-label`, `data-card`, `data-edge` | text cut by the safe-area edge, text under a declared occluder; `holdOnly` skips and lists camera-moving frames; `allow` entries `{id, frameRange, reason}` suppress exactly that range |
| `RouteGuard` | `data-route`, `data-route-drawn`, `data-ends-at` | the drawn part of a route crossing a label other than its target |
| `StyleGuard` | computed styles, `data-style-exempt` | In the default profile it finds nothing (text shadow is free, owner decision). In `channel-strict` it WARNS (never fails a render) about off-palette colours. Text shadow, blur filters, glow, soft or drop shadows, SVG blur, corner radius, shadow offsets and spacing are not checked. Default profile: nothing is left for `data-style-exempt` or `allow` to silence, so they are never needed; a bare kind list or an empty/`"true"`/`"*"` value still warns (`style-escape`) because the reason is missing, and the last three exempt nothing. `profile="channel-strict"`: `data-style-exempt` and `allow` are ignored and reported as `style-escape` warnings (the findings they would hide only warn), a missing or invalid `palette` is a hard `style-config` violation, and only the typed `exceptions` list silences a warning (its removed kinds, e.g. `border-radius`, `spacing-grid` or `text-shadow`, are accepted as no-ops). The deprecated props `shadowOffsets`, `allowRadius`, `chamfer` and `spacingGrid` are accepted and ignored |

Limits: the guards read DOM boxes and text only; WebGL canvas content is invisible to them, and a clip-path other than `inset()`
is not interpreted.

## Depth plumbing and cursor

**Depth plumbing.** The page is the ground plane z = 0. `eyeFrom` / `useEye` build the eye from the world camera with the
same `layerTransform` and `snapTranslate` rule as `<World>` and the composition size from `useVideoConfig()` (no
1920x1080 constant), so 3D anchors and DOM anchors of one world point agree at any size and during a zoom. The kit draws
no 3D objects of its own; a scene that needs one builds it in its own folder on top of `Stage`.

- `Stage` is one canvas for a page rect (or in screen space with `screen`). It is created with `flat` (no tone
  mapping), `outputColorSpace = SRGBColorSpace` and `toneMapping = NoToneMapping` (`STAGE_COLOR`), so a theme colour on
  an unlit or shader surface equals the theme colour in the frame (X6). Canvas sizes are rounded out to integers
  (T20). `onGlContext(gl, renderer)` runs once per canvas. `flatMaterial`, `inkLineMaterial` (both `toneMapped = false`) and `QuadP` (a flat page-rect quad) are the only helpers kept; a scene's own materials should set `toneMapped = false` too.
  A browser test reads the rendered pixels back and checks exact token colours.
- The 3D type exports `PageRect` for the page rectangle (`Rect` is the guards' rectangle).

**Cursor.** Frame-pure pointer with a shape registry (`shapes`, `theme.cursor.shapes`; built-in neutral `arrow`),
optional hand artwork (`hands`, states open / grab / point), colours from the theme (`fill`, `stroke`, `handFill`,
`handStroke`, `handShade`), hand size = pointer size x `theme.cursor.handScale[kind]` (K-S7a), press from
`theme.cursor.press` or the explicit `CURSOR_PRESS` default, and a speed report: a path whose tip moves faster than
`theme.cursor.maxSpeed` px per frame logs one warning with the first and worst frame (K-S7b; `cursorSpeedViolations`
is the pure form). **`handScale` is the ratio of DRAWN heights.** Each hand artwork is normalised by its own height
(`HandArt.h`: 31, 22.57 and 31.54 units for the traced open, grab and point hands), so a hand is drawn `size *
handScale[kind]` tall: with `handScale { open: 1, grab: 0.5 }` the fist is drawn half as tall as the open hand and the
open hand is as tall as `size`. A test measures the rendered bounding boxes. `carrying` (a tile is attached) draws the pointer at
`carrySize` (prop or `theme.cursor.carrySize`) instead of `size`; the hand ratios apply at either size, and
`carrySize` has no effect while nothing is carried (T06).

**Third party pointer artwork.** `assets/third_party/os-pointer/` holds traced OS pointer artwork (hands, arrow outline)
with `PROVENANCE.md`. It is not imported by the kit sources: consumers import it from
`@video-render-qa/remotion-kit/os-pointer` and pass it to `Cursor` (`hands`, `shapes`). The licence is not reviewed;
review it before any public release, or delete the folder (the built-in arrow remains).

**Defect classes and where they are checked.** Edge clip, occluder and hidden word are guard cases
(`test/guards.browser.test.ts`: `edge`, `occluder`, `collision`). Fist ratio: `test/depth.browser.test.ts`
(drawn bounding boxes of `HandSizes`) and `test/cursor.test.ts`. Cursor jump: `test/cursor.test.ts` and the browser
warning test.
`CursorSheet` (`test/compositions/DepthProbes.tsx`) is the synthetic cursor sheet.

## Creative Director & Anti-Slop helpers

Pure, deterministic craft helpers (`src/creative`). None throws on malformed input.

- `auditCreativeBrief(brief, { totalFrames? })`: advisory PASS/WARN. Flags a missing focal hierarchy, vague or empty
  reasons, irreversible items, more than 3 overlapping decisions, and intended events the QA caps would reject.
- `parallaxOffset(camX, camY, depth, factor, zoom)`: whole-pixel layer offset on the kit depth contract
  (`layerTransform`; depth 0 = screen space = no offset; rounded only at scale 1). Use `depthOf` for named layers.
- `staggerDelay(index, count, totalFrames, curve)`: whole-frame entrance delays (`ease-out`, `beat`, `cascade`).
- `contrastSpotlight(isFocused, dimOpacity, dimScale)`: focus/recede values; `1` and `1` switch the dim off.
- `toIntendedEvents(decisions, { totalFrames?, frameOffset? })`: `{ schema, events, rejected, coverageChecked }` for
  `flicker-scan --intended` and `screen-gates --intended`, with the same per-kind and 25% coverage caps as
  `python/src/render_qa/intended.py`; invalid or over-cap decisions land in `rejected`, never dropped silently.

See [docs/CREATIVE_DIRECTOR.md](../../docs/CREATIVE_DIRECTOR.md) for the guide and
[skills/creative-director/SKILL.md](../../skills/creative-director/SKILL.md) for the agent skill (it lives at the repository
root and is not part of the packed kit tarball).

## Packing

Consumers take the kit as a packed tarball (`npm pack`); `prepack` builds `dist/`. The package ships `dist/`,
`tools/`, `schema/`, `assets/` and this README only. The pack smoke test (`test/pack.test.ts`) checks that every export
target is in the tarball and that the packed config entry imports.

## Serial renders and the banned-motion lint on every render path

In `remotion.config.ts`:

```ts
import {Config} from '@remotion/cli/config';
import {applyStyleKitConfig} from '@video-render-qa/remotion-kit/config';

applyStyleKitConfig(Config); // concurrency 1 + technical-only lint during bundling
// Pick a preset, disable specific technical rules, or turn lint off:
// applyStyleKitConfig(Config, { lintPreset: 'strict', disableLintRules: ['math-random'] }); // only technical rules can be disabled
// applyStyleKitConfig(Config, { lintPreset: 'off' });
// A channel with a fixed look: strict preset, no escapes for style rules:
// applyStyleKitConfig(Config, { profile: 'channel-strict' });
```

The lint runs over `src`, `style` and `scenes` (override with `lintDirs`) when the bundle is built, so
`npx remotion render` and `npx remotion still` fail before the first frame when a matching pattern is present.
`lintPreset` controls which rules are active:

- `'technical-only'` (default): runs technical and determinism rules only (`math-random`,
  `asset-without-meta`, `will-change-transform`, `transform-3d`) plus the mascot checks. No aesthetic rule is left to opt into.
- `'strict'`: the same set as `technical-only` today (text shadow is free and no other aesthetic rule exists); it stays as the
  preset a channel profile forces. The mascot / character checks (`mascot`, `banned-asset-name`) run in every preset except
  `off`, including `technical-only`.
- `'off'`: skips the lint entirely, including the mascot checks (`channel-strict` rejects it). No rule id, `lint-allow` or
  `disableLintRules` entry can turn the mascot checks off. They only see the directories in `lintDirs`: `public/` is not in
  the default list, so add it if assets live there, and an empty or missing directory lints nothing.

`disableLintRules` accepts an array of rule ids to suppress on top of the chosen preset (for example
`disableLintRules: ['math-random']`). Only technical rules can be disabled: `mascot` and `banned-asset-name` are fixed owner
decisions (error severity), so naming them in `disableLintRules` / `--disable` is itself an error in every profile, and a
`lint-allow` for them is a `lint-allow-forbidden` error that grants nothing. An unknown rule id (in `disableLintRules`, `--disable` or `lint-allow`) is an error,
never a silent no-op. A `--concurrency` other than 1 on the command line always fails the
bundle, even when `lintPreset: 'off'`.

The effective preset and profile reach the browser bundle as the defines `__REMOTION_KIT_LINT_PRESET__` and
`__REMOTION_KIT_PROFILE__`; read them with `getActiveLintPreset()` and `getActiveProfile()` from the config entry. The guards
read the preset the same way, so the lint and the runtime `StyleGuard` agree.

`profile` selects the kit profile:

- `'default'` (default): the preset, `disableLintRules` and `lint-allow` work as configured for technical rules (the mascot checks accept neither, see above).
- `'channel-strict'`: for a channel with a fixed look. The preset is forced to `strict` (leave `lintPreset` unset or `'strict'`;
  `'technical-only'` or `'off'` is an error). Style rules cannot be disabled (`disableLintRules`, `--disable`) or allowed
  (`lint-allow`); that holds for the mascot checks in every profile (see above). A `lint-allow` for a technical rule is accepted only with a written reason:
  `lint-allow: <rule-id> -- <reason>`. The runtime `StyleGuard` then runs strict (`throw`) and, with `profile="channel-strict"`
  on the guard, enforces the channel style tokens (see Guards).

Standalone CLI: `node tools/kit-lint.mjs [--preset=technical-only|strict|off] [--disable=<rule-id,...>] <dir|file>...`
(exit 1 with error findings; warnings are printed and exit 0). Per-line exception: an inline `lint-allow: <rule-id>` comment on the same line. In the default
profile it is justified in review; under `channel-strict` the rules above apply (style rule: finding
`lint-allow-forbidden`, an error; technical rule without a reason: `lint-allow-needs-reason`; unknown id: `lint-allow-unknown-id`).

## Lint rules

Technical safeguards and the fixed owner decisions are errors and fail the CLI, the bundle and tests. No lint rule is a
warning any more (text shadow, the last one, was removed); the warning machinery (`severityOf`, `errorsOf`, `warningsOf`)
stays for future taste checks.

- **Errors (technical / determinism, default `technical-only` preset):** `Math.random` (`math-random`, breaks
  determinism; use the seeded generator or Remotion `random`), raster images without a sidecar `.json`
  (`asset-without-meta`, source and license), `will-change: transform` (`will-change-transform`) and 3D transform
  functions (`transform-3d`: `translate3d`, `translateZ`, `perspective`, ...) which make a composited layer whose
  raster is reused across frames so a frame depends on the render start frame (#137), and a bad lint configuration.
  Grain and every other animation are allowed as long as they are a pure function of the frame.
- **Errors that are not technical (every preset except `off`, fixed owner decision):** the mascot / character / AI-imagery checks
  (`mascot` in source, `banned-asset-name` for asset file names). Real coverage: source code is checked only for the words
  `mascot` / `maskot` (case-insensitive); `character`, `karakter` and AI-generation tags (`ai-gen`) are checked only in image
  asset file names (`.png`, `.jpg`, `.webp`, `.svg`). The kit does not recognise a mascot by its look, and it does not enforce
  the channel font (JetBrains Mono): that is a channel decision checked elsewhere or by review. No mascot, character or AI imagery is a fixed decision, not a
  taste check, so these findings fail the CLI, the bundle and tests like the technical ones; no profile allows an escape
  (`disableLintRules`, `--disable`, `lint-allow`) for them.
- **Not checked at all (rules deleted 2026-12-09 and later):** text shadow (free, owner decision), spring, elastic/back/bounce easing, overshoot and motion blur;
  trails, CSS blur filters and blur functions, SVG blur primitives, drop shadows and soft or multi-layer box shadows,
  bloom, glow and chromatic aberration, CSS upper/lower case transforms, and animated-grain names.
  The removed ids (`spring`, `easing-elastic-back-bounce`, `overshoot`, `bezier-overshoot`, `motion-blur`, `trail`,
  `filter-blur`, `filter-blur-fn`, `drop-shadow`, `svg-blur`, `box-shadow-glow`, `animated-grain`, `bloom-glow-ca`,
  `text-transform-case`, `text-shadow`; exported as `REMOVED_RULE_IDS`) are still accepted as no-op aliases: a `// lint-allow: spring`
  comment, `disableLintRules: ['spring']` or `--disable=spring` from an older project does not fail and does not report.
  Only an id that never existed is `lint-allow-unknown-id` / an "Unknown lint rule id" error. In the runtime `StyleGuard`,
  the seven removed kinds (`filter`, `box-shadow-glow`, `svg-blur`, `box-shadow-blur`, `shadow-offset`, `border-radius`,
  `spacing-grid`) and `text-shadow` (eight in all; exported as `REMOVED_STYLE_KINDS`) still parse in a bare `data-style-exempt`
  kind list and are accepted as no-op typed exceptions and `allow` kinds.

## Blind spots

| What | Why it is not caught | What covers it |
|---|---|---|
| Styles built at runtime from variables | the lint is static | the runtime style guard (per frame, computed styles); in `channel-strict` it warns about off-palette colours and never fails a render for them (see Guards) |
| `renderMedia()` or `renderStill()` called from your own script | the API does not read `remotion.config.ts` | pass `concurrency: 1` yourself and call the lint first; studio render scripts do |
| A render started with a different config file (`--config`) | the helper only protects configs that call it | review of the command line |
| Pixel effects produced by a shader or an image asset | not visible in source text | visual review of the affected frames |
| A lint-allow comment in the default profile | by design; unknown ids are errors, but a valid id silences that line | review; `channel-strict` forbids it for style rules and requires a reason for technical rules |
| Style values split over several lines (`boxShadow: '0 0 8px red,' + ' 0 0 16px blue'`) | the lint reads one line at a time | the runtime style guard |
| `Math['random']()`, `'blur(' + r + 'px)'` | string or alias tricks are invisible to a line regex | the runtime style guard; review |
| A `@font-face` without `unicode-range` | `useFonts` counts it as covering every code point, so a hand-written subset file without a range passes the glyph coverage check and still falls back | declare `unicode-range` on subset faces; review of the font files |
| Colour format in a theme (`paper: "banana"`), a typo key in motion tokens (`camera.maxspeed`), an unknown ease token | the schema checks structure, not colour syntax or key spelling; `createMotion` checks only easing control points | the first render that uses the value fails or ignores it; review |
| Raster captures (screenshots) | guards see DOM boxes, not pixels in an image | capture metadata and protected regions (guards) |
| A scene whose foreground layer uses a parallax factor other than 1 (`motion.parallax.fg`) | `eyeFrom` takes the foreground layer transform at depth factor 1, so 3D anchors split from the DOM layer | keep `parallax.fg` at 1 (the neutral default and the lab value), or compute the eye from the motion instance |
| A composited layer made another way: a `will-change` or 3D transform built at runtime, a stylesheet class, an element the browser composites by itself (3D canvas, video) next to per-frame changing content | the lint reads source lines; the runtime style guard does not check `will-change` or 3D transforms | `test/startframe.browser.test.ts` covers the kit Layer only; hash a range of the scene from two start frames against the serial render before a range-split render (render rules 4.1) |
| Frame-0 capture at the wrong canvas size | the per-frame hold in `Stage` (released once the canvas has its requested size) could not be shown to be needed (see the decisions below) | `StageBare` byte-identity test of frame 0 |

## Decisions recorded in review

- **Neutral defaults.** The default theme geometry (grid 40/200/2, ink 4, arrow 18/10/12, chamfer 34, shadow steps,
  stack step) and the parallax 0.3/0.65/1/0 are round, plausible values chosen as defaults. They match what one
  studio measured, by choice: a default has to be something, and the consuming project overrides every one of them.
  Colours are neutral greys. Tests do not use any identity colour.
- **`compilePath` and `drift: 'none'`.** After an explicit `{hold, drift: 'none'}`, the filler holds the path
  inserts before a later move stay `none`. The lab turned them back into `push`. Intentional: an explicit choice is
  kept (tested). Paths that rely on the lab behaviour write `drift: 'push'` explicitly.
- **Easing accuracy.** The independent-reference check (`test/motion.test.ts`) allows 5e-5 in y, not `Object.is`:
  the kit solver stops at 1e-6 in x, so bit equality with an exact solver is not attainable. Bit equality is
  asserted between two kit instances (determinism).
- **Paths.** The validator lives in `schema/validate.mjs` (not `src/theme/`) so it runs under plain node; the
  default motion tokens are the TypeScript object `defaultMotionTokens` (not a `motion.default.json`).
- **Slow machines.** The CLI end-to-end tests take their spawn timeout from `KIT_E2E_TIMEOUT_MS` (default 900000).
- **Lab rule restored.** `asset-without-meta` (raster image without a sidecar `.json`) is enforced by the path lint.

- **`Stage` frame hold.** `Stage` holds each frame until its canvas has the requested size and has rendered once. The
  first-frame 300x150 buffer that motivated it could not be reproduced (the `StageBare` composition has no other hold;
  with and without the hold every frame is byte-identical), so the hold is kept as a harmless guard, not as a proven
  fix. The test only pins the outcome: right buffer and the same bytes whether frame 0 is a still or the first frame
  of a sequence.

## 3D inserts

`Insert3D` places a Blender clip with alpha (a PNG sequence) in a scene frame by frame; `insert_export.py` writes the clip and its manifest under a pinned colour and determinism contract, and `insert-check` verifies it. `MjbxBody` puts a recorded physics clip, exported as glTF, into a `Stage` and poses it by frame number (a body or insert made from a recording shows the range-clamped pose of the mjbx import, not the recording: see the caveat in the 3D inserts doc). `test/compositions/Bridge2D3D.tsx` shows both between 2D scenes, and `mask-diff` checks a placed insert against the 2D layer. See [docs/3D_INSERTS.md](docs/3D_INSERTS.md).

## Removed 2026-12-09

The ready-made object components were removed so scenes design their own objects from the video's subject: the `ink/`
folder (`Sheet`, `Slot`, `InkRoute`, `InkArrow`, `buildRoute`, `Caret`, `Underbrace` and the arrow/open-progress helpers),
`Board3D`, `SentenceBoard3D`, `FrameBoard3D`, `CarriedTile3D`, `Lift` and their geometry and material helpers (`chamferShape`,
`slabGeo`, `BoxP`, `holedPlane`, `RecessWalls`, `paperMat`, `shadowMat`, `setCasters`, `occluderMat`, `toonMaterial`), `Highlighter`, `MarkerUnderline`, `HighlightedText`, `roughPolygon`, `revealWidth` and
`chamferPolygon`. Kept on purpose: the macOS cursor, `Stage` / `STAGE_COLOR` / `eyeCamera` / the eye and the three Stage helpers `flatMaterial`, `inkLineMaterial`, `QuadP` (scene canvases; the 3D bridge is independent),
`ScreenGrain` (the shader backdrop's default `grain.source: 'engine'` is documented as relying on it), and the theme schema
(token names are unchanged).
