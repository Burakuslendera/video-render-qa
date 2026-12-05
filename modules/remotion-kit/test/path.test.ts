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

test('audit M13: a peak exactly at the limit does not warn', () => {
  const probe = compilePath(stations, [{ to: 'b', at: 0, move: 'pan', ms: 500 }], 30, createMotion({ camera: { maxSpeed: 1e6 } }));
  const exact = createMotion({ camera: { maxSpeed: probe.peakPxPerFrame } });
  const t = compilePath(stations, [{ to: 'b', at: 0, move: 'pan', ms: 500 }], 30, exact, { onWarn: () => assert.fail('warned at the limit') });
  assert.deepEqual(t.speedViolations, []);
});

test('audit M14: hold drift uses the instance fps', () => {
  const m60 = createMotion({ fps: 60, camera: { driftPush: { pctPerSec: 6 } } });
  const t = compilePath(stations, [{ hold: 60, drift: 'push' }], 60, m60);
  assert.ok(Math.abs(t.at(60).zoom - 1.06) < 1e-9, String(t.at(60).zoom));
  const m30 = createMotion({ fps: 30, camera: { driftPush: { pctPerSec: 6 } } });
  assert.ok(Math.abs(compilePath(stations, [{ hold: 30, drift: 'push' }], 30, m30).at(30).zoom - 1.06) < 1e-9);
});

test('audit M15: with two moves, only the one that is too fast is reported, with its own frames', () => {
  const three: Station[] = [...stations, { id: 'c', x: 2000, y: 0, w: 1000, h: 1000 }];
  const warnings: string[] = [];
  const t = compilePath(
    three,
    [
      { to: 'b', at: 0, move: 'pan', ms: 3000 },
      { to: 'c', at: 90, move: 'pan', ms: 500 },
    ],
    120,
    m,
    { onWarn: (w) => warnings.push(w) },
  );
  assert.equal(t.speedViolations.length, 1);
  const v = t.speedViolations[0];
  assert.equal(v.event.kind, 'move');
  assert.equal(v.event.to, 'c');
  assert.equal(v.event.f0, 90);
  assert.equal(v.eventIndex, t.events.indexOf(v.event));
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /pan to c/);
  assert.match(warnings[0], /frames 90-105/);
});

test('audit M16: an explicit drift none hold stays none through the filler hold before a later move', () => {
  const push = createMotion({ camera: { driftPush: { pctPerSec: 5 } } });
  const t = compilePath(stations, [{ hold: 10, drift: 'none' }, { to: 'b', at: 40, move: 'pan', ms: 1000 }], 90, push);
  for (const f of [10, 20, 30, 40]) assert.equal(t.at(f).zoom, 1, `frame ${f}`);
  // the lab turned the filler into push here; the kit keeps the explicit choice (documented in the README)
  const filler = compilePath(stations, [{ hold: 10, drift: 'push' }, { to: 'b', at: 40, move: 'pan', ms: 1000 }], 90, push);
  assert.ok(filler.at(30).zoom > 1);
});

test('audit P15a: the step that ends a move is billed to the move, not to the hold after it', () => {
  // an accelerating ease: the last step of the move is the fastest one
  const accel = createMotion({ easing: { cam: [0.8, 0, 1, 1] } } as never);
  const free = compilePath(stations, [{ to: 'b', at: 0, move: 'pan', ms: 500 }, { hold: 30, drift: 'none' }], 60, accel, { onWarn: () => {} });
  const move = free.events.find((e) => e.kind === 'move')!;
  let last = 0;
  let before = 0;
  for (let f = 1; f <= move.f1; f++) {
    const v = Math.hypot(free.at(f).x - free.at(f - 1).x, free.at(f).y - free.at(f - 1).y);
    if (f === move.f1) last = v;
    else before = Math.max(before, v);
  }
  assert.ok(last > before + 1, `the last step (${last}) must be the fastest (${before})`);
  const limit = (last + before) / 2;
  const strict = createMotion({ easing: { cam: [0.8, 0, 1, 1] }, camera: { maxSpeed: limit } } as never);
  const t = compilePath(stations, [{ to: 'b', at: 0, move: 'pan', ms: 500 }, { hold: 30, drift: 'none' }], 60, strict, { onWarn: () => {} });
  assert.equal(t.speedViolations.length, 1);
  assert.equal(t.speedViolations[0].event.kind, 'move', 'the violation belongs to the move that makes the step');
});
