import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ChromiumOptions } from '@remotion/renderer';
import { browserSkip, closeSharedBrowser, probeJson, renderFrame, renderRange, renderSequence } from './harness/browser.js';
import { decodePng } from './harness/png.js';
import { BACKDROP_PROBE, fnvRgb, probeRecipe, type BackdropControl, type PixelCase, type PixelOutcome } from './compositions/BackdropProbes.js';
import { BACKDROP_MODES, type BackdropMode, type BackdropRecipeInput } from '../src/backdrop/index.js';
import type { ClockCase, ClockOutcome } from './compositions/BackdropClocks.js';

/**
 * ShaderBackdrop determinism, the #137 way: the probe is rendered sequentially twice (0..23, two fresh browsers) and
 * from start frames 8 and 16 (concurrency 1); every frame must have the same PNG bytes in all of them. Two negative
 * controls drive the same shaders the way the source tool did (clock-seeded noise, time accumulated per drawn frame);
 * they must fail the same check, or the check has stopped detecting a non-deterministic backdrop.
 *
 * The GL path follows the harness default (no `--gl`). `KIT_BACKDROP_GL` (for example `angle`) renders with that value
 * and `force_high_performance_gpu` instead: the pinned render profile. `KIT_BACKDROP_TIMEOUT_MS` sets the Remotion
 * timeout for every render here (default 120000, 300000 for the pixel comparisons), which also bounds the shader compile in the first frame (see docs/SHADER_BACKDROP.md).
 */
const sha = (file: string) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const LAST = BACKDROP_PROBE.frames - 1;
const STARTS = [8, 16];
const gl = process.env.KIT_BACKDROP_GL;
const chromium: ChromiumOptions | undefined = gl ? { gl: gl as ChromiumOptions['gl'], flags: { force_high_performance_gpu: true } } : undefined;
// KIT_BACKDROP_TIMEOUT_MS overrides every timeout below. Unset, the Remotion default of 30 s is too short for the slow
// cases on a software GL path (SwiftShader): the first frame of a tab compiles the shader, so the ordinary renders get
// 120 s, and the pixel-comparison renders (13 cases, each drawn twice, in one frame) get 300 s.
const timeoutFromEnv = process.env.KIT_BACKDROP_TIMEOUT_MS ? Number(process.env.KIT_BACKDROP_TIMEOUT_MS) : undefined;
const renderOpts = { chromiumOptions: chromium, timeoutInMilliseconds: timeoutFromEnv ?? 120_000 };
const pixelOpts = { chromiumOptions: chromium, timeoutInMilliseconds: timeoutFromEnv ?? 300_000 };
/** Set KIT_BACKDROP_HASH_LOG to a file to append the frame hashes of every check (the PR records them). */
const hashLog = process.env.KIT_BACKDROP_HASH_LOG;

interface Outcome {
  /** frames of the second sequential render that differ from the first */
  rerun: number[];
  /** per start: frames that differ from the first sequential render */
  starts: { start: number; frames: number[] }[];
  /** sha256 per frame of the first sequential render */
  hashes: string[];
  /** mean of the red channel of frame 0 and how many distinct frames there are */
  meanRed0: number;
  /** mean absolute RGB difference (0..255) between the first and the last frame of the first sequential render */
  motion: number;
  /** the same for a frozen-time control of the same recipe: the film grain and dither noise a still backdrop shows */
  floor: number;
}

/** Mean absolute difference over the RGB channels of two PNG frames. */
function meanAbsDiff(fileA: string, fileB: string): number {
  const a = decodePng(fs.readFileSync(fileA)).data;
  const b = decodePng(fs.readFileSync(fileB)).data;
  assert.equal(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < a.length; i += 4) for (let k = 0; k < 3; k++) sum += Math.abs(a[i + k] - b[i + k]);
  return sum / ((a.length / 4) * 3);
}

/**
 * Time advances when the first and last frame differ by more than the noise floor: the mean difference of a frozen-time
 * control (same recipe, every uniform of frame 0, only the grain seed following the frame) plus a margin of 0.5 levels
 * or 20 %. Grain and dither alone cannot pass it.
 */
const timeAdvances = (motion: number, floor: number) => motion > floor + Math.max(0.5, 0.2 * floor);

async function measure(recipe: BackdropRecipeInput, control: BackdropControl, label: string): Promise<Outcome> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-backdrop-'));
  try {
    const props = { recipe, control };
    const seqFiles = await renderSequence('BackdropProbe', path.join(dir, 'seq'), 0, LAST, props, renderOpts);
    const seq = seqFiles.map(sha);
    assert.equal(seq.length, BACKDROP_PROBE.frames);
    const img = decodePng(fs.readFileSync(seqFiles[0]));
    let red = 0;
    for (let i = 0; i < img.data.length; i += 4) red += img.data[i];
    const again = (await renderSequence('BackdropProbe', path.join(dir, 'again'), 0, LAST, props, renderOpts)).map(sha);
    const starts: Outcome['starts'] = [];
    for (const start of STARTS) {
      const part = (await renderSequence('BackdropProbe', path.join(dir, String(start)), start, LAST, props, renderOpts)).map(sha);
      assert.equal(part.length, LAST - start + 1);
      starts.push({ start, frames: part.flatMap((h, i) => (h === seq[start + i] ? [] : [start + i])) });
    }
    const frozen = await renderSequence('BackdropProbe', path.join(dir, 'frozen'), 0, 1, { recipe, control: 'frozen' }, renderOpts);
    const out = {
      rerun: again.flatMap((h, i) => (h === seq[i] ? [] : [i])),
      starts,
      hashes: seq,
      meanRed0: red / (img.data.length / 4),
      motion: meanAbsDiff(seqFiles[0], seqFiles[LAST]),
      floor: meanAbsDiff(frozen[0], frozen[1]),
    };
    if (hashLog) fs.appendFileSync(hashLog, JSON.stringify({ label, gl: gl ?? 'default', control, ...out }) + '\n');
    return out;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function assertDeterministic(o: Outcome, what: string) {
  assert.deepEqual(o.rerun, [], `${what}: a second sequential render differs in frames ${o.rerun.join(', ')}`);
  for (const s of o.starts) assert.deepEqual(s.frames, [], `${what}: start ${s.start} differs from the sequential render in frames ${s.frames.join(', ')}`);
  // the check must not pass on a blank or frozen canvas
  assert.ok(o.meanRed0 > 2, `${what}: frame 0 is black (mean red ${o.meanRed0})`);
  // time must advance: more than distinct hashes (grain alone gives those), the frames must differ by more than the noise floor
  assert.ok(new Set(o.hashes).size > o.hashes.length / 2, `${what}: the frames barely change (time does not advance?)`);
  assert.ok(timeAdvances(o.motion, o.floor), `${what}: frames 0 and ${LAST} differ by ${o.motion.toFixed(2)} levels, the frozen-time noise floor is ${o.floor.toFixed(2)}: time does not advance`);
}

for (const mode of BACKDROP_MODES) {
  test(`ShaderBackdrop ${mode} (generator grain): every frame byte-identical across reruns and starts ${STARTS.join(', ')}`, { skip: browserSkip }, async () => {
    assertDeterministic(await measure(probeRecipe(mode, 'generator'), 'none', `${mode}/generator`), mode);
  });
}

const engineModes: BackdropMode[] = ['grid', 'risograph'];
for (const mode of engineModes) {
  test(`ShaderBackdrop ${mode} (engine grain): every frame byte-identical across reruns and starts ${STARTS.join(', ')}`, { skip: browserSkip }, async () => {
    assertDeterministic(await measure(probeRecipe(mode, 'engine'), 'none', `${mode}/engine`), `${mode} engine`);
  });
}

// The optional CRT block (contract section 11): flicker is seeded per frame and the hum bar moves with time; both must stay
// frame-deterministic.
test(`ShaderBackdrop topo with CRT on (flicker, roll): every frame byte-identical across reruns and starts ${STARTS.join(', ')}`, { skip: browserSkip }, async () => {
  const recipe = { ...probeRecipe('topo', 'generator'), crt: { enabled: true, enabledBy: 'user', flicker: 1, roll: 1 } } satisfies BackdropRecipeInput;
  assertDeterministic(await measure(recipe, 'none', 'topo/crt'), 'topo crt');
});

// The plaster rows above leave the look unpinned (the default is marmorino); the original look is an explicit `subStyle: 0`.
test(`ShaderBackdrop plaster, original look (subStyle 0): every frame byte-identical across reruns and starts ${STARTS.join(', ')}`, { skip: browserSkip }, async () => {
  const p = probeRecipe('plaster', 'generator');
  const recipe = { ...p, texture: { ...p.texture, subStyle: 0 } } satisfies BackdropRecipeInput;
  assertDeterministic(await measure(recipe, 'none', 'plaster/original'), 'plaster original');
});

// Risograph fluid motion (contract section 12) is stateless: any frame renders on its own.
test(`ShaderBackdrop risograph sand flow with fluid motion: every frame byte-identical across reruns and starts ${STARTS.join(', ')}`, { skip: browserSkip }, async () => {
  const p = probeRecipe('risograph', 'generator');
  const recipe = { ...p, texture: { ...p.texture, subStyle: 0, fluid: { enabled: true, speed: 1 } } } satisfies BackdropRecipeInput;
  assertDeterministic(await measure(recipe, 'none', 'risograph/fluid'), 'risograph fluid');
});

// Split clocks (contract section 14): a calm texture with a faster light is still a function of the frame only.
test(`ShaderBackdrop plaster with split clocks (textureSpeed 0.05, lightSpeed 1.5): every frame byte-identical across reruns and starts ${STARTS.join(', ')}`, { skip: browserSkip }, async () => {
  const p = probeRecipe('plaster', 'engine');
  const recipe = { ...p, motion: { ...p.motion, textureSpeed: 0.05, lightSpeed: 1.5 } } satisfies BackdropRecipeInput;
  assertDeterministic(await measure(recipe, 'none', 'plaster/split-clocks'), 'plaster split clocks');
});

// ---- split clocks in pixels (160 x 90, the kit renderer, uniforms from the core) ---------------------------------------
// With `textureSpeed: 0` the texture time stays 0 while the light time follows the frame. Breathing is off here so that
// every change between frames comes from the light time. N is frame 240 at 30 fps (base clock 12 at speed 1.5).

const N = 240;
async function clockCases(cases: ClockCase[]): Promise<Map<string, ClockOutcome>> {
  const r = await renderFrame('BackdropClocks', 0, { cases }, 1, renderOpts);
  const all = probeJson(r.logs);
  const lines = (all[all.length - 1] ?? []) as ClockOutcome[];
  assert.equal(lines.length, cases.length, `the page reported ${lines.length} of ${cases.length} cases: ${JSON.stringify(r.console.filter((c) => c.type === 'error'))}`);
  if (hashLog) fs.appendFileSync(hashLog, JSON.stringify({ label: 'split-clocks', gl: gl ?? 'default', lines }) + '\n');
  return new Map(lines.map((l) => [l.label, l]));
}

for (const mode of ['plaster', 'glass'] as const) {
  test(`ShaderBackdrop ${mode} split clocks: textureSpeed 0 keeps the light moving as in the default, the texture held; controls detected`, { skip: browserSkip }, async () => {
    const p = probeRecipe(mode, 'engine');
    const single = { ...p, motion: { speed: 1.5, breath: { enabled: false } } } satisfies BackdropRecipeInput;
    const calm = { ...single, motion: { ...single.motion, textureSpeed: 0 } } satisfies BackdropRecipeInput;
    const ones = { ...single, motion: { ...single.motion, textureSpeed: 1, lightSpeed: 1 } } satisfies BackdropRecipeInput;
    const stopped = { ...single, motion: { ...single.motion, speed: 0 } } satisfies BackdropRecipeInput; // one clock slowed to 0
    const o = await clockCases([
      // the fields absent and set to 1 draw the same pixels
      { label: 'ones', a: { recipe: single, frame: N }, b: { recipe: ones, frame: N } },
      // textureSpeed 0 at frame N = the default recipe at frame N with only its texture time held at frame 0
      { label: 'calm=default-texture-held', a: { recipe: calm, frame: N }, b: { recipe: single, frame: N, textureTimeOf: 0 } },
      // the light part moves between frames 0 and N, in the calm recipe and in the default with its texture held
      { label: 'calm 0->N', a: { recipe: calm, frame: 0 }, b: { recipe: calm, frame: N } },
      { label: 'default light 0->N', a: { recipe: single, frame: 0 }, b: { recipe: single, frame: N, textureTimeOf: 0 } },
      // frozen-time control (every uniform of frame 0): the calm recipe at N must not look like it
      { label: 'calm vs frozen', a: { recipe: calm, frame: N }, b: { recipe: single, frame: N, allOf: 0 } },
      // negative control: slowing the single clock (speed 0) also stops the light; it equals the frozen control and
      // differs from the calm recipe, so a light that read the texture time would be caught here
      { label: 'one clock stopped vs frozen', a: { recipe: stopped, frame: N }, b: { recipe: single, frame: N, allOf: 0 } },
      { label: 'one clock stopped vs calm', a: { recipe: stopped, frame: N }, b: { recipe: calm, frame: N } },
      // the texture does move in the default: the held texture is a real difference
      { label: 'default vs calm', a: { recipe: single, frame: N }, b: { recipe: calm, frame: N } },
      // lightSpeed 0 holds the light the same way
      { label: 'still-light=default-light-held', a: { recipe: { ...single, motion: { ...single.motion, lightSpeed: 0 } }, frame: N }, b: { recipe: single, frame: N, lightTimeOf: 0 } },
    ]);
    const at = (label: string) => o.get(label)!;
    const ctx = JSON.stringify([...o.values()].map(({ label, diffValues, maxDiff, meanAbs }) => ({ label, diffValues, maxDiff, meanAbs: +meanAbs.toFixed(3) })));
    assert.equal(at('ones').diffValues, 0, `explicit multipliers of 1 changed pixels: ${ctx}`);
    assert.equal(at('calm=default-texture-held').diffValues, 0, `textureSpeed 0 is not "texture held, light live": ${ctx}`);
    assert.deepEqual(at('calm=default-texture-held').clocks.a, [0, (N / 30) * 1.5]);
    assert.equal(at('still-light=default-light-held').diffValues, 0, `lightSpeed 0 is not "light held, texture live": ${ctx}`);
    // the light part of the frame changes as in the default (same pixels, so the same change), and by a visible amount
    assert.equal(at('calm 0->N').diffValues, at('default light 0->N').diffValues, ctx);
    assert.equal(at('calm 0->N').meanAbs, at('default light 0->N').meanAbs, ctx);
    assert.ok(at('calm 0->N').meanAbs > 0.5, `the light barely moves between frames 0 and ${N}: ${ctx}`);
    assert.ok(at('calm vs frozen').meanAbs > 0.5, `the calm recipe looks frozen: ${ctx}`);
    // controls: one stopped clock is the frozen image, and it is told apart from the calm recipe
    assert.equal(at('one clock stopped vs frozen').diffValues, 0, `speed 0 is not the frozen image: ${ctx}`);
    assert.ok(at('one clock stopped vs calm').meanAbs > 0.5, `the check cannot tell a stopped light from a live one: ${ctx}`);
    if (mode === 'plaster') {
      // the plaster wall has no texture motion (plaster.frag never reads the texture time): all of its motion is light, so
      // textureSpeed changes nothing there, and the calm recipe is the default recipe
      assert.equal(at('default vs calm').diffValues, 0, `plaster changed with textureSpeed although its texture is static: ${ctx}`);
    } else {
      assert.ok(at('default vs calm').meanAbs > 0.5, `the texture does not move in the default, so holding it proves nothing: ${ctx}`);
    }
  });
}

// Negative controls: the source tool's clock-seeded noise and accumulated time must fail the same check.
test('ShaderBackdrop negative control: grain seeded from the page clock differs between reruns and starts', { skip: browserSkip }, async () => {
  const o = await measure(probeRecipe('plaster', 'generator'), 'clock', 'plaster/clock');
  assert.ok(o.rerun.length > 0, `no frame differs between two sequential renders: ${JSON.stringify(o)}`);
  for (const s of o.starts) assert.ok(s.frames.length > 0, `start ${s.start}: no differing frame`);
});

test('ShaderBackdrop negative control: time accumulated per drawn frame differs from the sequential render for every start', { skip: browserSkip }, async () => {
  const o = await measure(probeRecipe('glass', 'engine'), 'accumulated', 'glass/accumulated');
  for (const s of o.starts) assert.ok(s.frames.length > 0, `start ${s.start}: no differing frame (${JSON.stringify(o.starts)})`);
});

// Negative control of the "time advances" check: a backdrop whose time is frozen (grain still follows the frame) must be
// rejected by the same rule, with and without shader grain.
for (const [mode, grain] of [['plaster', 'generator'], ['glass', 'engine']] as const) {
  test(`ShaderBackdrop negative control: a frozen-time ${mode} (${grain} grain) is not "time advances"`, { skip: browserSkip }, async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-backdrop-frozen-'));
    try {
      const recipe = probeRecipe(mode, grain);
      const frozen = await renderSequence('BackdropProbe', path.join(dir, 'frozen'), 0, LAST, { recipe, control: 'frozen' }, renderOpts);
      const real = await renderSequence('BackdropProbe', path.join(dir, 'real'), 0, LAST, { recipe, control: 'none' }, renderOpts);
      const floor = meanAbsDiff(frozen[0], frozen[1]);
      const frozenMotion = meanAbsDiff(frozen[0], frozen[LAST]);
      const realMotion = meanAbsDiff(real[0], real[LAST]);
      assert.ok(!timeAdvances(frozenMotion, floor), `a frozen backdrop passed: motion ${frozenMotion.toFixed(2)}, floor ${floor.toFixed(2)}`);
      assert.ok(timeAdvances(realMotion, floor), `the real backdrop failed against the same floor: motion ${realMotion.toFixed(2)}, floor ${floor.toFixed(2)}`);
      if (grain === 'engine') assert.equal(floor, 0, 'with engine grain the dither is static, so a frozen backdrop is the same image in every frame');
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
}

// ---- pixel comparisons in the page (96 x 54, one draw pair per case) -------------------------------------------------

async function pixelCases(cases: PixelCase[]): Promise<PixelOutcome[]> {
  const r = await renderFrame('BackdropPixels', 0, { cases }, 1, pixelOpts);
  const all = probeJson(r.logs);
  const lines = (all[all.length - 1] ?? []) as PixelOutcome[];
  assert.equal(lines.length, cases.length, `the page reported ${lines.length} of ${cases.length} cases: ${JSON.stringify(r.console.filter((c) => c.type === 'error'))}`);
  return lines;
}

const withTexture = (recipe: BackdropRecipeInput, texture: Record<string, unknown>): BackdropRecipeInput => ({ ...recipe, texture: { ...recipe.texture, ...texture } });

// The banded draw (large frames, the GPU watchdog guard) was never exercised below 1.5 Mpx: the band size is injectable, so
// at 96 x 54 (5184 px) bands of 500 px (5 rows, 11 bands) must give the single-pass pixels, for every mode and for both
// grain sources, and a control that draws another frame must be detected as different.
test('ShaderBackdrop banded draw (tiny bands) reads back the same pixels as the single pass, in every mode', { skip: browserSkip }, async () => {
  const cases: PixelCase[] = [];
  for (const mode of BACKDROP_MODES) {
    cases.push({ label: `${mode}/generator`, kind: 'bands', recipe: probeRecipe(mode, 'generator'), frame: 5, bandPixels: 500 });
    cases.push({ label: `${mode}/engine`, kind: 'bands', recipe: probeRecipe(mode, 'engine'), frame: 5, bandPixels: 500 });
  }
  cases.push({ label: 'risograph/fluid', kind: 'bands', recipe: withTexture(probeRecipe('risograph'), { subStyle: 0, fluid: { enabled: true, speed: 1 } }), frame: 5, bandPixels: 500 });
  cases.push({ label: 'plaster/marmorino', kind: 'bands', recipe: withTexture(probeRecipe('plaster'), { subStyle: 1 }), frame: 5, bandPixels: 500 });
  cases.push({ label: 'one-row bands', kind: 'bands', recipe: probeRecipe('topo'), frame: 5, bandPixels: 1 });
  for (const o of await pixelCases(cases)) {
    assert.equal(o.diffValues, 0, `${o.label}: banded draw differs from the single pass in ${o.diffValues} values (max ${o.maxDiff})`);
    const rows = Math.max(1, Math.floor((o.label === 'one-row bands' ? 1 : 500) / 96));
    assert.equal(o.drawCalls, Math.ceil(54 / rows), `${o.label}: the draw was not banded as asked (${o.drawCalls} draw calls)`);
  }
  // control: the comparator sees a real difference
  const [ctl] = await pixelCases([{ label: 'control', kind: 'bands', recipe: probeRecipe('grid'), frame: 0, frameB: 9, bandPixels: 500 }]);
  assert.ok(ctl.diffValues > 100 && ctl.maxDiff > 3, `the comparison cannot tell two frames apart: ${JSON.stringify(ctl)}`);
});

// Compile-time specialisation (contract section 13) must not change the image: each variant against the plain contract
// program (uniform switches). The two are not always bit-identical (the compiler folds a constant condition and may round
// differently: on SwiftShader the risograph sand flow with fluid motion differs by one level in 1 to 2 values of 518 400 in
// 4 of 24 frames), so the bound is one 8-bit level on at most 0.01 % of the values, and the control must exceed it.
test('ShaderBackdrop specialised programs draw the same image as the plain contract programs, in every variant', { skip: browserSkip }, async () => {
  const cases: PixelCase[] = [];
  for (const sub of [0, 1, 2, 3]) cases.push({ label: `risograph/sub${sub}`, kind: 'specialize', recipe: withTexture(probeRecipe('risograph'), { subStyle: sub }), frame: 7 });
  cases.push({ label: 'risograph/sub0+fluid', kind: 'specialize', recipe: withTexture(probeRecipe('risograph'), { subStyle: 0, fluid: { enabled: true, speed: 1 } }), frame: 7 });
  for (const sub of [0, 1]) cases.push({ label: `plaster/sub${sub}`, kind: 'specialize', recipe: withTexture(probeRecipe('plaster'), { subStyle: sub }), frame: 7 });
  cases.push({ label: 'plaster/layers', kind: 'specialize', recipe: withTexture(probeRecipe('plaster'), { subStyle: 0, p4: 0.6 }), frame: 7 });
  // the probe size and the frames where the sand flow with fluid motion differs on SwiftShader
  for (const f of [0, 6, 9, 16, 21]) cases.push({ label: `risograph/sub0+fluid 480x270 frame ${f}`, kind: 'specialize', recipe: withTexture(probeRecipe('risograph'), { subStyle: 0, fluid: { enabled: true, speed: 1 } }), frame: f, size: [480, 270] });
  for (const o of await pixelCases(cases)) {
    // control: the first renderer is specialised, the second is the plain contract program; a renderer that stops
    // honouring `specialize` would make the comparison meaningless (two identical programs)
    assert.match(o.definesA, /#define (RISO_STYLE|PLASTER_MARM) /, `${o.label}: the specialised renderer used no compile-time define`);
    assert.doesNotMatch(o.definesB, /RISO_STYLE|RISO_FLUID|PLASTER_MARM/, `${o.label}: the plain renderer still specialised its program`);
    assert.ok(o.maxDiff <= 1, `${o.label}: the specialised program differs from the plain one by up to ${o.maxDiff} levels`);
    assert.ok(o.diffValues <= o.pixels * 4 * 1e-4, `${o.label}: ${o.diffValues} values differ between the specialised and the plain program`);
  }
});

// ---- capture path -----------------------------------------------------------------------------------------------------

// preserveDrawingBuffer and the layout-effect draw are defensive under Remotion 4.0.547; this checks what they protect:
// the PNG of Remotion's frame capture holds exactly the bytes readPixels returns in the same commit.
test('ShaderBackdrop frame capture holds the pixels the draw produced (readPixels of the commit equals the PNG)', { skip: browserSkip }, async () => {
  for (const [mode, frame] of [['grid', 4], ['risograph', 11]] as const) {
    const r = await renderFrame('BackdropReadback', frame, { recipe: probeRecipe(mode, 'engine') }, 1, renderOpts);
    const probes = probeJson(r.logs).filter((p) => p.frame === frame);
    assert.ok(probes.length >= 1, `${mode}: no readback line`);
    const img = decodePng(r.png);
    assert.equal(img.data.length, BACKDROP_PROBE.width * BACKDROP_PROBE.height * 4);
    assert.equal(probes[probes.length - 1].fnv, fnvRgb(img.data), `${mode} frame ${frame}: the captured PNG differs from the drawing buffer`);
  }
});

// ---- WebGL context release ---------------------------------------------------------------------------------------------

const TOO_MANY = /Too many active WebGL contexts/i;
const SCENES = 24; // more than the 16 active contexts a browser keeps

// Every scene is its own canvas; the probe keeps every canvas alive (no garbage collection), so only an explicit release
// keeps the active context count under the limit. The pre-fix behaviour (programs freed, context kept) must warn.
test(`ShaderBackdrop releases its WebGL context on unmount: ${SCENES} sequential scenes raise no "Too many active WebGL contexts"`, { skip: browserSkip }, async () => {
  try {
    const leak = await renderRange('BackdropScenes', 0, SCENES - 1, { recipe: probeRecipe('grid', 'engine'), count: SCENES, control: 'leak' }, renderOpts);
    assert.equal(leak.error, null, `leak control failed to render: ${leak.error}`);
    assert.ok(leak.console.some((c) => TOO_MANY.test(c.text)), 'the control that keeps its contexts raised no warning: the test cannot detect a leak');
    for (const control of ['kit', 'strict'] as const) {
      const out = await renderRange('BackdropScenes', 0, SCENES - 1, { recipe: probeRecipe('grid', 'engine'), count: SCENES, control }, renderOpts);
      assert.equal(out.error, null, `${control}: ${out.error}`);
      const warn = out.console.filter((c) => TOO_MANY.test(c.text));
      assert.deepEqual(warn, [], `${control}: the browser warned about too many WebGL contexts`);
      assert.deepEqual(out.console.filter((c) => c.type === 'error'), [], `${control}: console errors`);
    }
  } finally {
    await closeSharedBrowser();
  }
});

// StrictMode's double effect run only happens in a development bundle (the harness bundles for production); the same code
// path (the effects run again after the cleanup released the context) is reached by hiding and re-showing a subtree.
test('ShaderBackdrop in a re-shown subtree (effects re-run after the cleanup) releases the context and draws on a fresh canvas', { skip: browserSkip }, async () => {
  try {
    const out = await renderRange('BackdropReshown', 0, 3, { recipe: probeRecipe('grid', 'engine') }, renderOpts);
    assert.equal(out.error, null, String(out.error));
    assert.deepEqual(out.console.filter((c) => c.type === 'error'), []);
    type Seen = { id: number; absent: boolean; lost: boolean | null; lit: boolean; prevLost: boolean | null };
    const last = new Map<number, Seen>();
    for (const p of probeJson(out.console.filter((c) => c.text.startsWith('probe:')).map((c) => c.text.slice('probe:'.length)))) last.set(p.frame, p);
    assert.deepEqual([last.get(0)!.absent, last.get(0)!.lost, last.get(0)!.lit], [false, false, true], 'frame 0 has no lit canvas');
    assert.equal(last.get(1)!.absent, true, 'hiding the subtree left its canvas in the page');
    assert.equal(last.get(1)!.prevLost, true, 'hiding the subtree did not release the WebGL context');
    assert.deepEqual([last.get(2)!.absent, last.get(2)!.lost, last.get(2)!.lit], [false, false, true], 'the re-shown backdrop has no lit canvas');
    assert.notEqual(last.get(2)!.id, last.get(0)!.id, 'the released canvas was reused instead of replaced');
    assert.equal(last.get(2)!.prevLost, true);
  } finally {
    await closeSharedBrowser();
  }
});

test('ShaderBackdrop inside React.StrictMode still draws', { skip: browserSkip }, async () => {
  const r = await renderFrame('BackdropScenes', 3, { recipe: probeRecipe('grid', 'engine'), count: SCENES, control: 'strict' }, 1, renderOpts);
  const img = decodePng(r.png);
  let red = 0;
  for (let i = 0; i < img.data.length; i += 4) red += img.data[i];
  assert.ok(red / (img.data.length / 4) > 2, 'the StrictMode scene is black');
  assert.deepEqual(r.console.filter((c) => c.type === 'error'), []);
});
