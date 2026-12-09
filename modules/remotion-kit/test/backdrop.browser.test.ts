import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ChromiumOptions } from '@remotion/renderer';
import { browserSkip, renderSequence } from './harness/browser.js';
import { decodePng } from './harness/png.js';
import { BACKDROP_PROBE, probeRecipe, type BackdropControl } from './compositions/BackdropProbes.js';
import { BACKDROP_MODES, type BackdropMode, type BackdropRecipeInput } from '../src/backdrop/index.js';

/**
 * ShaderBackdrop determinism, the #137 way: the probe is rendered sequentially twice (0..23, two fresh browsers) and
 * from start frames 8 and 16 (concurrency 1); every frame must have the same PNG bytes in all of them. Two negative
 * controls drive the same shaders the way the source tool did (clock-seeded noise, time accumulated per drawn frame);
 * they must fail the same check, or the check has stopped detecting a non-deterministic backdrop.
 *
 * The GL path follows the harness default (no `--gl`). `KIT_BACKDROP_GL` (for example `angle`) renders with that value
 * and `force_high_performance_gpu` instead: the pinned render profile. `KIT_BACKDROP_TIMEOUT_MS` raises the Remotion
 * timeout (default 30000), which also bounds the shader compile in the first frame (see docs/SHADER_BACKDROP.md).
 */
const sha = (file: string) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const LAST = BACKDROP_PROBE.frames - 1;
const STARTS = [8, 16];
const gl = process.env.KIT_BACKDROP_GL;
const chromium: ChromiumOptions | undefined = gl ? { gl: gl as ChromiumOptions['gl'], flags: { force_high_performance_gpu: true } } : undefined;
const timeoutInMilliseconds = process.env.KIT_BACKDROP_TIMEOUT_MS ? Number(process.env.KIT_BACKDROP_TIMEOUT_MS) : undefined;
const renderOpts = { chromiumOptions: chromium, timeoutInMilliseconds };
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
}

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
    const out = { rerun: again.flatMap((h, i) => (h === seq[i] ? [] : [i])), starts, hashes: seq, meanRed0: red / (img.data.length / 4) };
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
  assert.ok(new Set(o.hashes).size > o.hashes.length / 2, `${what}: the frames barely change (time does not advance?)`);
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

// Risograph fluid motion (contract section 12) is stateless: any frame renders on its own.
test(`ShaderBackdrop risograph sand flow with fluid motion: every frame byte-identical across reruns and starts ${STARTS.join(', ')}`, { skip: browserSkip }, async () => {
  const p = probeRecipe('risograph', 'generator');
  const recipe = { ...p, texture: { ...p.texture, subStyle: 0, fluid: { enabled: true, speed: 1 } } } satisfies BackdropRecipeInput;
  assertDeterministic(await measure(recipe, 'none', 'risograph/fluid'), 'risograph fluid');
});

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
