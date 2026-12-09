import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { CURSOR_PRESS, createMotion, cursorAt, cursorSpeedViolations, defaultNotebookTheme, handArtScale, handSize, pointerSize, pressAt, stateAt, type CursorKey } from '../src/index.js';
import { MAC27 } from '../assets/third_party/os-pointer/index.js';

const m = createMotion();

test('path: hidden before the first key, straight eased segments, holds the last key', () => {
  const path: CursorKey[] = [{ frame: 10, x: 0, y: 0 }, { frame: 40, x: 300, y: 150 }];
  assert.equal(cursorAt(9, path, m), null);
  assert.deepEqual(cursorAt(10, path, m), { x: 0, y: 0 });
  assert.deepEqual(cursorAt(40, path, m), { x: 300, y: 150 });
  assert.deepEqual(cursorAt(99, path, m), { x: 300, y: 150 });
  const mid = cursorAt(25, path, m)!;
  assert.ok(Math.abs(mid.x - 150) < 1e-6 && Math.abs(mid.y - 75) < 1e-6, 'symmetric ease passes the midpoint at the middle frame');
  // the tip stays on the straight line
  for (let f = 11; f < 40; f++) {
    const p = cursorAt(f, path, m)!;
    assert.ok(Math.abs(p.y - p.x / 2) < 1e-6);
  }
});

test('press: a smooth dip that never exceeds 1 and never goes below 1 - depth', () => {
  let min = 1;
  for (let f = 0; f < 20; f++) {
    const s = pressAt(f, [5], CURSOR_PRESS, m);
    assert.ok(s <= 1 && s >= 1 - CURSOR_PRESS.depth - 1e-12, `frame ${f}: ${s}`);
    min = Math.min(min, s);
  }
  assert.ok(Math.abs(min - (1 - CURSOR_PRESS.depth)) < 1e-9);
  assert.equal(pressAt(0, [5], CURSOR_PRESS, m), 1);
  assert.equal(pressAt(5 + CURSOR_PRESS.down + CURSOR_PRESS.hold + CURSOR_PRESS.up + 1, [5], CURSOR_PRESS, m), 1);
  assert.deepEqual(CURSOR_PRESS, { down: 2, hold: 2, up: 4, depth: 0.12 });
});

test('states: the last keyframe at or before the frame wins; arrow before the first', () => {
  const st = [{ frame: 10, kind: 'open' as const }, { frame: 20, kind: 'grab' as const }];
  assert.equal(stateAt(5, st), 'arrow');
  assert.equal(stateAt(10, st), 'open');
  assert.equal(stateAt(25, st), 'grab');
  assert.equal(stateAt(25), 'arrow');
});

test('K-S7a: hand size is the pointer size times the per-kind ratio from the theme (no hidden constant)', () => {
  assert.equal(handSize({ handScale: { open: 1, grab: 0.45, point: 1 } }, 'grab', 40), 18);
  assert.equal(handSize({ handScale: { open: 1.2 } }, 'open', 30), 36);
  assert.equal(handSize({}, 'point', 30), 30);
  assert.deepEqual(defaultNotebookTheme.cursor.handScale, { open: 1, grab: 1, point: 1 });
});

test('K-S7b: a cursor that jumps is reported with its frame; a calm path is not', () => {
  const jump: CursorKey[] = [{ frame: 10, x: 100, y: 100 }, { frame: 11, x: 700, y: 100 }];
  const v = cursorSpeedViolations(jump, 24, m);
  assert.equal(v.length, 1);
  assert.equal(v[0].frame, 11);
  assert.ok(v[0].pxPerFrame > 500);
  const calm: CursorKey[] = [{ frame: 10, x: 100, y: 100 }, { frame: 90, x: 500, y: 300 }];
  assert.deepEqual(cursorSpeedViolations(calm, 24, m), []);
  assert.deepEqual(cursorSpeedViolations([{ frame: 0, x: 0, y: 0 }], 24, m), []);
  // a limit equal to the peak is not a violation; just under it is
  const peak = Math.max(...Array.from({ length: 80 }, (_, i) => {
    const a = cursorAt(10 + i, calm, m)!;
    const b = cursorAt(11 + i, calm, m)!;
    return Math.hypot(b.x - a.x, b.y - a.y);
  }));
  assert.deepEqual(cursorSpeedViolations(calm, peak, m), []);
  assert.ok(cursorSpeedViolations(calm, peak - 0.01, m).length >= 1);
});

test('K-S7a: a hand is scaled by its own artwork height, so the drawn height is size x ratio for every hand (heights 31, 22.57, 31.54)', () => {
  const theme = { handScale: { open: 1, grab: 0.5, point: 0.75 } };
  for (const kind of ['open', 'grab', 'point'] as const) {
    const art = MAC27[kind];
    const ratio = theme.handScale[kind];
    const drawn = art.h * handArtScale(theme, kind, 24, art);
    assert.ok(Math.abs(drawn - 24 * ratio) < 1e-9, `${kind}: drawn ${drawn}`);
  }
  // the artworks really differ in height (a single shared constant cannot give the ratio)
  assert.ok(MAC27.grab.h < MAC27.open.h * 0.8);
  const drawnGrab = MAC27.grab.h * handArtScale(theme, 'grab', 24, MAC27.grab);
  const drawnOpen = MAC27.open.h * handArtScale(theme, 'open', 24, MAC27.open);
  assert.ok(Math.abs(drawnGrab / drawnOpen - 0.5) < 0.005);
});

test('T06: carrySize applies only while carrying; the base size otherwise', () => {
  const c = { size: 24, carrySize: 48 };
  assert.equal(pointerSize(c), 24);
  assert.equal(pointerSize(c, { size: 30 }), 30);
  assert.equal(pointerSize(c, { carrying: true }), 48);
  assert.equal(pointerSize(c, { carrying: true, size: 30 }), 48);
  assert.equal(pointerSize(c, { carrying: true, carrySize: 60 }), 60);
  assert.equal(pointerSize(c, { carrying: false, carrySize: 60 }), 24, 'carrySize has no effect when nothing is carried');
});

test('T21: no literal colours in the cursor component (every colour comes from the theme)', () => {
  const colour = /#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(['"`])(white|black|red|green|blue|gray|grey|transparent|currentColor)\1/;
  const root = path.resolve(import.meta.dirname, '..', 'src');
  let scanned = 0;
  for (const dir of ['cursor']) {
    for (const f of fs.readdirSync(path.join(root, dir)).filter((n) => n.endsWith('.tsx') || n.endsWith('.ts'))) {
      const src = fs.readFileSync(path.join(root, dir, f), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
      src.split('\n').forEach((line, i) => assert.ok(!colour.test(line), `${dir}/${f}:${i + 1} has a literal colour: ${line.trim()}`));
      scanned++;
    }
  }
  assert.ok(scanned >= 1, `scanned ${scanned} files`);
});
