import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { STEM_INTO_HEAD, arrowGeometry, arrowParts, buildRoute, createMotion, defaultNotebookTheme, headOpen, openFramesOf, openProgress, MIN_OPEN_FRAMES, DEFAULT_OPEN_FRAMES } from '../src/index.js';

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

test('K-E3: one stem and head computation; the stem runs to the tip while there is no head and ends inside the head as it opens', () => {
  const route = buildRoute([{ x: 0, y: 0 }, { x: 400, y: 0 }, { x: 400, y: 300 }], 40);
  const s = 250;
  const none = arrowParts(route, s, A, 0);
  assert.equal(none.head, null);
  assert.equal(none.stemS, s);
  const full = arrowParts(route, s, A, 1);
  assert.ok(full.head);
  assert.equal(full.stemS, full.head!.stemEnd);
  let prevHeadLen = 0;
  for (let open = 0.05; open <= 1.0001; open += 0.05) {
    const p = arrowParts(route, s, A, open);
    const g = p.head!;
    assert.ok(g, `open ${open}`);
    // the stem end is inside this (smaller) head, so the stem and the head never separate
    assert.ok(inTriangle(route.at(p.stemS), headPoints(g)), `stem end outside the head at open ${open}`);
    assert.ok(Math.abs(g.tip.x - route.at(s).x) < 1e-9 && Math.abs(g.tip.y - route.at(s).y) < 1e-9);
    const headLen = Math.hypot(g.tip.x - g.base.x, g.tip.y - g.base.y);
    assert.ok(Math.abs(headLen - A.len * open) < 1e-9, `head length ${headLen} at open ${open}`);
    assert.ok(headLen >= prevHeadLen);
    prevHeadLen = headLen;
  }
  // the stem end moves continuously from the tip (open 0) to its resting place (open 1)
  const a = arrowParts(route, s, A, 0.01).stemS;
  assert.ok(s - a < 0.2);
});

test('K-E3: with targetVisibleFrom there is no head up to the frame the target appears, then an eased opening of at least 6 frames', () => {
  const m = createMotion();
  assert.equal(headOpen(0, undefined, 9, m), 1);
  for (let f = 0; f <= 20; f++) assert.equal(headOpen(f, 20, 9, m), 0, `frame ${f}`);
  let prev = 0;
  for (let f = 20; f <= 40; f++) {
    const o = headOpen(f, 20, 9, m);
    assert.ok(o >= prev - 1e-12 && o >= 0 && o <= 1, `frame ${f}: ${o}`);
    prev = o;
  }
  assert.equal(headOpen(29, 20, 9, m), 1);
  assert.ok(headOpen(22, 20, 9, m) < 0.8, 'two frames in: not open yet');
  // the component raises a short theme value to the minimum before it gets here
  assert.ok(headOpen(21, 20, openFramesOf({ arrow: { openFrames: 1 } }), m) < 0.5);
});

test('K-S7c: mark opening is eased (leads a linear ramp), monotone, and reaches 1 exactly at the end', () => {
  const m = createMotion();
  assert.equal(openProgress(4, 5, 9, m), 0);
  assert.equal(openProgress(14, 5, 9, m), 1);
  let prev = 0;
  for (let f = 5; f <= 14; f++) {
    const v = openProgress(f, 5, 9, m);
    assert.ok(v >= prev);
    prev = v;
  }
  assert.ok(openProgress(9, 5, 9, m) > 4 / 9 + 0.02, 'an out ease is ahead of the linear ramp in the first half');
  assert.notEqual(openProgress(7, 5, 9, m), 2 / 9, 'not the linear ramp');
});

test('T21: no literal colours in the cursor or the ink components (every colour comes from the theme)', () => {
  const colour = /#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(['"`])(white|black|red|green|blue|gray|grey|transparent|currentColor)\1/;
  const root = path.resolve(import.meta.dirname, '..', 'src');
  let scanned = 0;
  for (const dir of ['cursor', 'ink']) {
    for (const f of fs.readdirSync(path.join(root, dir)).filter((n) => n.endsWith('.tsx') || n.endsWith('.ts'))) {
      const src = fs.readFileSync(path.join(root, dir, f), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
      src.split('\n').forEach((line, i) => assert.ok(!colour.test(line), `${dir}/${f}:${i + 1} has a literal colour: ${line.trim()}`));
      scanned++;
    }
  }
  assert.ok(scanned >= 6, `scanned ${scanned} files`);
});
