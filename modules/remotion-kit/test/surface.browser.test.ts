import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { browserSkip, renderFrame } from './harness/browser.js';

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
