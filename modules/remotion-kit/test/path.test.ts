import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compilePath, createMotion, type Station } from '../src/index.js';

const stations: Station[] = [
  { id: 'a', x: 0, y: 0, w: 1000, h: 1000 },
  { id: 'b', x: 1000, y: 0, w: 1000, h: 1000 },
];
const m = createMotion();

test('camera starts at the first station centre and ends at the target centre', () => {
  const t = compilePath(stations, [{ to: 'b', at: 10, move: 'pan', ms: 1000 }], 90, m);
  assert.deepEqual(t.at(0), { x: 500, y: 500, zoom: 1, rot: 0 });
  assert.deepEqual(t.at(80), { x: 1500, y: 500, zoom: 1, rot: 0 });
  assert.equal(t.at(-5).x, 500);
});

test('T22: a path with a 90 px/frame peak warns with its segment; at or under the limit it does not', () => {
  const fast = createMotion({ camera: { maxSpeed: 75 } });
  // ease-in-out peak speed is about 1.5x the mean: 1000 px in 15 frames -> mean 66.7, peak ~100
  const warnings: string[] = [];
  const t = compilePath(stations, [{ to: 'b', at: 0, move: 'pan', ms: 500 }], 30, fast, { onWarn: (w) => warnings.push(w) });
  assert.ok(t.peakPxPerFrame > 75, `peak ${t.peakPxPerFrame}`);
  assert.equal(t.speedViolations.length, 1);
  assert.equal(t.speedViolations[0].event.kind, 'move');
  assert.equal(t.speedViolations[0].event.to, 'b');
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /pan to b/);
  assert.match(warnings[0], /frames 0-15/);

  const calm: string[] = [];
  const slow = compilePath(stations, [{ to: 'b', at: 0, move: 'pan', ms: 1500 }], 60, fast, { onWarn: (w) => calm.push(w) });
  assert.ok(slow.peakPxPerFrame <= 75);
  assert.deepEqual(slow.speedViolations, []);
  assert.deepEqual(calm, []);
});

test('exact 90 px/frame peak: linear ease over a 90 px move in one frame crosses a limit of 75', () => {
  const lin = createMotion({ fps: 30, easing: { cam: [0, 0, 1, 1] }, camera: { maxSpeed: 75 } });
  const near = [
    { id: 'a', x: 0, y: 0, w: 100, h: 100 },
    { id: 'b', x: 90, y: 0, w: 100, h: 100 },
  ];
  const w: string[] = [];
  const t = compilePath(near, [{ to: 'b', at: 0, move: 'pan', ms: 34 }], 5, lin, { onWarn: (x) => w.push(x) });
  assert.ok(Math.abs(t.peakPxPerFrame - 90) < 1e-6, String(t.peakPxPerFrame));
  assert.equal(w.length, 1);
});

test('the limit comes from the instance, not from a module table', () => {
  const strict = createMotion({ camera: { maxSpeed: 5 } });
  const t = compilePath(stations, [{ to: 'b', at: 0, move: 'pan', ms: 1500 }], 60, strict, { onWarn: () => {} });
  assert.equal(t.speedViolations.length, 1);
  assert.equal(t.speedViolations[0].limitPxPerFrame, 5);
});

test('drift is off with neutral tokens and on when injected', () => {
  const none = compilePath(stations, [{ hold: 60, drift: 'push' }], 60, m);
  assert.equal(none.at(60).zoom, 1);
  const push = createMotion({ camera: { driftPush: { pctPerSec: 5 } } });
  const t = compilePath(stations, [{ hold: 60, drift: 'push' }], 60, push);
  assert.ok(Math.abs(t.at(60).zoom - 1.1) < 1e-9);
});

test('filler holds keep an explicit drift: none', () => {
  const push = createMotion({ camera: { driftPush: { pctPerSec: 5 } } });
  const t = compilePath(stations, [{ hold: 30, drift: 'none' }], 60, push);
  assert.equal(t.at(60).zoom, 1);
});

test('errors: unknown station, no stations', () => {
  assert.throws(() => compilePath(stations, [{ to: 'zz', at: 0 }], 30, m), /unknown station zz/);
  assert.throws(() => compilePath([], [], 30, m), /at least one station/);
});

test('punchZoom changes zoom and keeps the position', () => {
  const t = compilePath(stations, [{ to: 'a', at: 0, move: 'punchZoom', ms: 500 }], 30, m);
  assert.equal(t.at(30).zoom, 1.1);
  assert.equal(t.at(30).x, 500);
});
