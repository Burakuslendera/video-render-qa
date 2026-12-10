import { test } from 'node:test';
import assert from 'node:assert/strict';
import { renderScaleWarning, mulberry32, hash, periodicNoise } from '../src/index.js';

test('X2: a render scale other than 1 warns, scale 1 does not', () => {
  assert.equal(renderScaleWarning('ScreenGrain', 1, 1), null);
  assert.match(renderScaleWarning('ScreenGrain', 0.5, 1)!, /ScreenGrain.*0\.5/);
  assert.match(renderScaleWarning('ScreenGrain', 1, 2)!, /ScreenGrain/);
});

test('seeded generators', () => {
  const a = mulberry32(5);
  const b = mulberry32(5);
  for (let i = 0; i < 100; i++) assert.equal(a(), b());
  assert.equal(hash('abc'), hash('abc'));
  assert.notEqual(hash('abc'), hash('abd'));
  const n = periodicNoise(3, 8);
  assert.ok(Math.abs(n(0.25) - n(1.25)) < 1e-12);
  for (let i = 0; i < 50; i++) assert.ok(Math.abs(n(i / 50)) <= 1);
});
