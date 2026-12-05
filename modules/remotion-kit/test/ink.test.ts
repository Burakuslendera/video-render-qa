import { test } from 'node:test';
import assert from 'node:assert/strict';
import { STEM_INTO_HEAD, arrowGeometry, buildRoute, defaultNotebookTheme, openFramesOf, MIN_OPEN_FRAMES, DEFAULT_OPEN_FRAMES } from '../src/index.js';

const A = defaultNotebookTheme.arrow;

test('route: length, point at arc length, corner indices, rounded corners shorten the path', () => {
  const sharp = buildRoute([{ x: 0, y: 0 }, { x: 100, y: 0 }, { x: 100, y: 100 }]);
  assert.ok(Math.abs(sharp.length - 200) < 1e-6);
  assert.deepEqual(sharp.at(50), { x: 50, y: 0 });
  assert.deepEqual(sharp.at(-5), { x: 0, y: 0 });
  assert.deepEqual(sharp.at(1e9), { x: 100, y: 100 });
  assert.ok(Math.abs(sharp.sAtIndex(1) - 100) < 1e-6);
  const round = buildRoute([{ x: 0, y: 0 }, { x: 100, y: 0 }, { x: 100, y: 100 }], 30);
  assert.ok(round.length < sharp.length && round.length > 170, String(round.length));
  assert.throws(() => buildRoute([{ x: 0, y: 0 }]));
});

// point in triangle by sign of cross products
const inTriangle = (p: { x: number; y: number }, [a, b, c]: { x: number; y: number }[]) => {
  const s = (u: typeof a, v: typeof a, w: typeof a) => (u.x - w.x) * (v.y - w.y) - (v.x - w.x) * (u.y - w.y);
  const d1 = s(p, a, b);
  const d2 = s(p, b, c);
  const d3 = s(p, c, a);
  const neg = d1 < -1e-9 || d2 < -1e-9 || d3 < -1e-9;
  const pos = d1 > 1e-9 || d2 > 1e-9 || d3 > 1e-9;
  return !(neg && pos);
};
const headPoints = (g: NonNullable<ReturnType<typeof arrowGeometry>>) => {
  const n = g.d.match(/-?\d+(?:\.\d+)?/g)!.map(Number);
  return [0, 2, 4].map((i) => ({ x: n[i], y: n[i + 1] }));
};

test('K-E3: stem and head are one computation; the stem end is always inside the head, on straight and rounded routes', () => {
  const route = buildRoute([{ x: 0, y: 0 }, { x: 400, y: 0 }, { x: 400, y: 300 }], 40);
  let tested = 0;
  for (let s = 10; s <= route.length; s += 7.3) {
    const g = arrowGeometry(route, s, A)!;
    assert.ok(g, `arc ${s}`);
    const stemEnd = route.at(g.stemEnd);
    assert.ok(inTriangle(stemEnd, headPoints(g)) || g.stemEnd === 0, `stem end outside the head at arc ${s}`);
    // the head tip is the route tip and the stem reaches STEM_INTO_HEAD * len into the head
    const tip = route.at(s);
    assert.ok(Math.hypot(g.tip.x - tip.x, g.tip.y - tip.y) < 1e-9);
    if (s > A.len) assert.ok(Math.abs(s - g.stemEnd - A.len * (1 - STEM_INTO_HEAD)) < 1e-9);
    tested++;
  }
  assert.ok(tested > 40);
});

test('K-E3 early arrow: no head before the line has a direction, the head never rides beyond the route', () => {
  const route = buildRoute([{ x: 0, y: 0 }, { x: 200, y: 0 }]);
  assert.equal(arrowGeometry(route, 0, A), null);
  assert.equal(arrowGeometry(route, 2, A), null);
  const g = arrowGeometry(route, 1e6, A)!;
  assert.deepEqual(g.tip, { x: 200, y: 0 });
  assert.ok(g.stemEnd <= route.length);
  // a very short draw keeps the stem at zero instead of going negative
  assert.equal(arrowGeometry(route, 5, A)!.stemEnd, 0);
});

test('K-S7c: a caret or arrow never opens in fewer than 6 frames; the theme value is used when it is longer', () => {
  assert.equal(openFramesOf({ arrow: {} }), DEFAULT_OPEN_FRAMES);
  assert.equal(openFramesOf({ arrow: { openFrames: 1 } }), MIN_OPEN_FRAMES);
  assert.equal(openFramesOf({ arrow: { openFrames: 14 } }), 14);
  assert.equal(openFramesOf({ arrow: { openFrames: 14 } }, 8), 8);
  assert.equal(openFramesOf({ arrow: { openFrames: 14 } }, 2), MIN_OPEN_FRAMES);
});
