import { test } from 'node:test';
import assert from 'node:assert/strict';
import { browserSkip, probeJson, renderFrame } from './harness/browser.js';
import { compilePath, createMotion, depthOf, layerTransform } from '../src/index.js';

function matrix(css: string): { a: number; tx: number; ty: number } {
  const m = /^matrix\(([^)]+)\)$/.exec(css);
  assert.ok(m, `not a 2d matrix: ${css}`);
  const v = m![1].split(',').map(Number);
  return { a: v[0], tx: v[4], ty: v[5] };
}

test('injected parallax factors reach Layer: browser transforms equal the instance maths', { skip: browserSkip }, async () => {
  const tokens = { parallax: { far: 0.5, mid: 0.8, fg: 1, hud: 0 } };
  const m = createMotion(tokens);
  const track = compilePath(
    [
      { id: 'a', x: 0, y: 0, w: 1280, h: 720 },
      { id: 'b', x: 2000, y: 400, w: 1280, h: 720 },
    ],
    [{ hold: 10, drift: 'none' }, { to: 'b', at: 10, move: 'pan', ms: 1000 }],
    60,
    m,
    { onWarn: () => {} },
  );
  for (const frame of [0, 20, 40]) {
    const { logs } = await renderFrame('WorldProbe', frame, { tokens });
    const [probe] = probeJson(logs).slice(-1);
    assert.equal(probe.frame, frame);
    const cam = track.at(frame);
    for (const name of ['far', 'mid', 'fg'] as const) {
      const want = layerTransform(cam, depthOf(name, m), 1280, 720, false)!;
      const got = matrix(probe.layers[name]);
      assert.ok(Math.abs(got.a - want.scale) < 1e-6, `${name} scale`);
      assert.ok(Math.abs(got.tx - want.tx) < 1e-3, `${name} tx at frame ${frame}: ${got.tx} vs ${want.tx}`);
      assert.ok(Math.abs(got.ty - want.ty) < 1e-3, `${name} ty`);
    }
  }
});

test('neutral default parallax is used when the provider carries empty tokens', { skip: browserSkip }, async () => {
  const { logs } = await renderFrame('WorldProbe', 30, { tokens: {} });
  const probe = probeJson(logs).slice(-1)[0];
  const m = createMotion();
  const track = compilePath(
    [
      { id: 'a', x: 0, y: 0, w: 1280, h: 720 },
      { id: 'b', x: 2000, y: 400, w: 1280, h: 720 },
    ],
    [{ hold: 10, drift: 'none' }, { to: 'b', at: 10, move: 'pan', ms: 1000 }],
    60,
    m,
    { onWarn: () => {} },
  );
  const want = layerTransform(track.at(30), m.parallax.mid, 1280, 720, false)!;
  assert.ok(Math.abs(matrix(probe.layers.mid).tx - want.tx) < 1e-3);
});
