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

test('X2: rendering with scale 0.5 logs the scale warning; scale 1 does not', { skip: browserSkip }, async () => {
  const half = await renderFrame('ScaleProbe', 0, {}, 0.5);
  assert.ok(half.console.some((c) => c.text.includes('render scale')), JSON.stringify(half.console));
  const one = await renderFrame('ScaleProbe', 0, {}, 1);
  assert.equal(one.console.some((c) => c.text.includes('render scale')), false);
});
