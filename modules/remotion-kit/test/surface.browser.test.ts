import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { browserSkip, probeJson, renderFrame, renderSequence } from './harness/browser.js';
import { decodePng } from './harness/png.js';

const sha = (b: Buffer) => crypto.createHash('sha256').update(b).digest('hex');

test('T12: a grain-only composition under a moving camera is identical on every frame', { skip: browserSkip }, async () => {
  for (const mode of ['light', 'dark'] as const) {
    const hashes = new Set<string>();
    for (const f of [0, 15, 30, 59]) hashes.add(sha((await renderFrame('GrainOnly', f, { mode })).png));
    assert.equal(hashes.size, 1, `${mode}: grain changed between frames`);
  }
});

test('T46: an 8000x7000 paper layer logs a warning that names the component', { skip: browserSkip }, async () => {
  const r = await renderFrame('BigSurface', 0, { w: 8000, h: 7000 });
  const warn = r.console.find((c) => c.text.includes('[surface]'));
  assert.ok(warn, JSON.stringify(r.console));
  assert.match(warn!.text, /BigSurface/);
  const ok = await renderFrame('BigSurface', 0, { w: 640, h: 360 });
  assert.equal(ok.console.some((c) => c.text.includes('[surface]')), false);
});

test('X2: rendering with scale 0.5 logs the scale warning; scale 1 does not', { skip: browserSkip }, async () => {
  const half = await renderFrame('ScaleProbe', 0, {}, 0.5);
  assert.ok(half.console.some((c) => c.text.includes('render scale')), JSON.stringify(half.console));
  const one = await renderFrame('ScaleProbe', 0, {}, 1);
  assert.equal(one.console.some((c) => c.text.includes('render scale')), false);
});

test('grid: output is a pure function of the camera (same frame twice is identical, next frame differs)', { skip: browserSkip }, async () => {
  const a = await renderFrame('GridPan', 3, { kind: 'pan1', mode: 'light' });
  const b = await renderFrame('GridPan', 3, { kind: 'pan1', mode: 'light' });
  assert.equal(sha(a.png), sha(b.png));
  const c = await renderFrame('GridPan', 4, { kind: 'pan1', mode: 'light' });
  assert.notEqual(sha(a.png), sha(c.png));
});

test('T52: NotebookGrid fades to the theme grid.fadeFloor at speed (the component reads the theme value)', { skip: browserSkip }, async () => {
  for (const floor of [0.3, 0.8]) {
    const r = await renderFrame('GridPan', 4, { kind: 'pan16', mode: 'light', fadeFloor: floor, probe: true });
    const opacity = probeJson(r.logs).slice(-1)[0].opacity as number;
    assert.ok(Math.abs(opacity - floor) < 0.01, `floor ${floor}: canvas opacity ${opacity}`);
  }
  const still = await renderFrame('GridPan', 4, { kind: 'still', mode: 'light', fadeFloor: 0.3, probe: true });
  assert.equal(probeJson(still.logs).slice(-1)[0].opacity, 1);
});

/** Shimmer of a frame sequence: mean absolute second difference over the frames (a steady drift is smooth; a sawtooth adds jitter). */
function shimmer(files: string[]): number {
  const imgs = files.map((f) => decodePng(fs.readFileSync(f)));
  let sum = 0;
  let n = 0;
  for (let k = 1; k < imgs.length - 1; k++) {
    const a = imgs[k - 1].data;
    const b = imgs[k].data;
    const c = imgs[k + 1].data;
    for (let i = 0; i < b.length; i += 4) {
      sum += Math.abs(c[i] - 2 * b[i] + a[i]);
      n++;
    }
  }
  return sum / n;
}

test('K-E5 grid-shimmer (information): during a drift zoom the grid with snapping is no worse than the grid without it', { skip: browserSkip }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-shimmer-'));
  try {
    const on = await renderSequence('GridPan', path.join(dir, 'on'), 0, 11, { kind: 'push', mode: 'light', snap: true });
    const off = await renderSequence('GridPan', path.join(dir, 'off'), 0, 11, { kind: 'push', mode: 'light', snap: false });
    const sOn = shimmer(on);
    const sOff = shimmer(off);
    console.log(`grid-shimmer, drift zoom 1.25 %/s, 12 frames: snap on ${sOn.toFixed(5)}, snap off ${sOff.toFixed(5)} (mean |second difference|, levels)`);
    assert.ok(sOn <= sOff + 1e-9, `snap on ${sOn} > snap off ${sOff}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
