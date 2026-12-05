import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createMotion, gridSpeed, lineProfile, motionFadeFactor, renderScaleWarning, surfaceSizeWarning, chamferPolygon, mulberry32, hash, periodicNoise } from '../src/index.js';

test('lineProfile: area coverage is translation invariant (sub-pixel phase does not change the integral)', () => {
  const total = (p: Float32Array) => p.reduce((a, b) => a + b, 0);
  const base = total(lineProfile(400, 10, 1, 40, 2, 0.6));
  for (let phase = 0; phase < 1; phase += 0.1) {
    const t = total(lineProfile(400, 10 + phase, 1, 40, 2, 0.6));
    assert.ok(Math.abs(t - base) / base < 0.005, `phase ${phase}: ${t} vs ${base}`);
  }
});

test('lineProfile: exact box coverage for sigma 0 and skip excludes majors', () => {
  const p = lineProfile(20, 3, 1, 10, 2, 0);
  assert.equal(p[3], 1);
  assert.equal(p[4], 1);
  assert.equal(p[5], 0);
  assert.equal(p[13], 1);
  const half = lineProfile(20, 3.5, 1, 10, 2, 0);
  assert.equal(half[3], 0.5);
  assert.equal(half[5], 0.5);
  const minorOnly = lineProfile(40, 0, 1, 10, 2, 0, 2);
  assert.equal(minorOnly[0], 0);
  assert.equal(minorOnly[10], 1);
});

test('motionFadeFactor: full below v0, floor above v1, monotone between; floor comes from the caller', () => {
  assert.equal(motionFadeFactor(0, { floor: 0.15 }), 1);
  assert.equal(motionFadeFactor(2, { floor: 0.15 }), 1);
  assert.equal(motionFadeFactor(16, { floor: 0.15 }), 0.15);
  assert.equal(motionFadeFactor(100, { floor: 0.4 }), 0.4);
  let prev = 2;
  for (let v = 0; v <= 20; v += 0.5) {
    const f = motionFadeFactor(v, { floor: 0.15 });
    assert.ok(f <= prev + 1e-12);
    prev = f;
  }
  assert.equal(motionFadeFactor(10, { floor: 0.15, v0: 10, v1: 20 }), 1);
});

test('T46: an 8000x7000 surface warns and names the component; 4096 does not', () => {
  const w = surfaceSizeWarning('BigSurface', 8000, 7000);
  assert.ok(w && w.includes('BigSurface') && w.includes('8000x7000'));
  assert.equal(surfaceSizeWarning('Ok', 4096, 4096), null);
  assert.ok(surfaceSizeWarning('Wide', 4097, 10));
});

test('X2: a render scale other than 1 warns, scale 1 does not', () => {
  assert.equal(renderScaleWarning('NotebookGrid', 1, 1), null);
  assert.match(renderScaleWarning('NotebookGrid', 0.5, 1)!, /NotebookGrid.*0\.5/);
  assert.match(renderScaleWarning('ScreenGrain', 1, 2)!, /ScreenGrain/);
});

test('chamfer polygon and seeded generators', () => {
  assert.equal(chamferPolygon(0), undefined);
  assert.equal(chamferPolygon(34), 'polygon(0 0, calc(100% - 34px) 0, 100% 34px, 100% 100%, 0 100%)');
  const a = mulberry32(5);
  const b = mulberry32(5);
  for (let i = 0; i < 100; i++) assert.equal(a(), b());
  assert.equal(hash('abc'), hash('abc'));
  assert.notEqual(hash('abc'), hash('abd'));
  const n = periodicNoise(3, 8);
  assert.ok(Math.abs(n(0.25) - n(1.25)) < 1e-12);
  for (let i = 0; i < 50; i++) assert.ok(Math.abs(n(i / 50)) <= 1);
});

test('gridSpeed: a 16 px/frame pan reads 16 device px/frame and fades the grid to the floor', () => {
  const track = {
    at: (f: number) => ({ x: 960 + 16 * f, y: 540, zoom: 1, rot: 0 }),
    events: [],
    peakPxPerFrame: 16,
    speedViolations: [],
    durationInFrames: 60,
  };
  const v = gridSpeed(track, 10, 'fg', 1280, 720, createMotion());
  assert.ok(Math.abs(v - 16) < 1e-9, String(v));
  assert.equal(motionFadeFactor(v, { floor: 0.15 }), 0.15);
  assert.equal(gridSpeed({ ...track, at: () => ({ x: 960, y: 540, zoom: 1, rot: 0 }) }, 10, 'fg', 1280, 720, createMotion()), 0);
});
