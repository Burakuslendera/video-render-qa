import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  contrastRatio,
  contrastText,
  defaultNotebookTheme,
  hexToRgb,
  parseColor,
  rgbaOf,
  shadowRgba,
} from '../src/index.js';
import { validateNotebookTheme } from '../schema/validate.mjs';

const clone = () => structuredClone(defaultNotebookTheme) as any;

test('the neutral default theme satisfies the strict schema', () => {
  const r = validateNotebookTheme(defaultNotebookTheme);
  assert.deepEqual(r.errors, []);
  assert.ok(r.ok);
});

test('fadeFloor is required (no silent engine default)', () => {
  const t = clone();
  delete t.grid.fadeFloor;
  const r = validateNotebookTheme(t);
  assert.equal(r.ok, false);
  assert.ok(r.errors.some((e) => e.includes('/grid/fadeFloor') && e.includes('required')));
});

test('top level and modes are strict; scene keys go to extras', () => {
  const t = clone();
  t.margin = { w: 330 };
  assert.ok(validateNotebookTheme(t).errors.some((e) => e.includes('/margin') && e.includes('extras')));
  const u = clone();
  u.modes.light.crt = true;
  assert.ok(validateNotebookTheme(u).errors.some((e) => e.includes('/modes/light/crt')));
  const ok = clone();
  ok.extras = { margin: { w: 330 }, crt: true, words: {}, markerSet: {} };
  ok.modes.dark.extras = { anything: 1 };
  assert.deepEqual(validateNotebookTheme(ok).errors, []);
});

test('value errors are located: ranges, enums, patterns, tuple shapes', () => {
  const t = clone();
  t.grid.fadeFloor = 1.5;
  t.modes.light.markerBlend = 'glow';
  t.modes.light.shadowRgb = '20;24;27';
  t.shape.stackStep = [12];
  t.cursor.press = { down: 2, hold: 2, up: 4 };
  t.arrow.openFrames = 2;
  const e = validateNotebookTheme(t).errors.join('\n');
  assert.match(e, /\/grid\/fadeFloor/);
  assert.match(e, /\/modes\/light\/markerBlend/);
  assert.match(e, /\/modes\/light\/shadowRgb/);
  assert.match(e, /\/shape\/stackStep/);
  assert.match(e, /\/cursor\/press\/depth/);
  assert.match(e, /\/arrow\/openFrames/);
});

test('optional cursor fields validate when present', () => {
  const t = clone();
  t.cursor.handScale = { open: 1, grab: 0.45 };
  t.cursor.maxSpeed = 30;
  assert.deepEqual(validateNotebookTheme(t).errors, []);
  t.cursor.handScale = { open: 0 };
  assert.ok(validateNotebookTheme(t).errors.some((e) => e.includes('/cursor/handScale/open')));
});

test('colour helpers', () => {
  assert.deepEqual(parseColor('#fff'), [255, 255, 255]);
  assert.deepEqual(parseColor('#14181B'), [20, 24, 27]);
  assert.deepEqual(parseColor('rgba(10, 20, 30, 0.5)'), [10, 20, 30]);
  assert.equal(parseColor('nope'), null);
  assert.throws(() => hexToRgb('nope'));
  assert.equal(rgbaOf('#102030', 0.5), 'rgba(16,32,48,0.5)');
  assert.equal(shadowRgba(defaultNotebookTheme, 'light', 0.25), 'rgba(32,32,32,0.25)');
  assert.equal(shadowRgba(defaultNotebookTheme, 'dark', 0.5), 'rgba(0,0,0,0.5)');
  assert.ok(Math.abs(contrastRatio('#000000', '#ffffff') - 21) < 1e-9);
});

test('contrastText picks the readable side on both light and dark fills', () => {
  assert.equal(contrastText('#F5F5F5', '#111111', '#FFFFFF'), '#111111');
  assert.equal(contrastText('#202020', '#111111', '#FFFFFF'), '#FFFFFF');
  assert.equal(contrastText('#1F5FBF', '#111111', '#FFFFFF'), '#FFFFFF');
});

test('prototype names cannot slip through additionalProperties:false', () => {
  for (const key of ['constructor', 'toString', 'valueOf', 'hasOwnProperty']) {
    const top = clone();
    Object.defineProperty(top, key, { value: 1, enumerable: true });
    assert.ok(validateNotebookTheme(top).errors.some((e) => e.includes(`/${key}`)), `top ${key}`);
    const grid = clone();
    Object.defineProperty(grid.grid, key, { value: 1, enumerable: true });
    assert.ok(validateNotebookTheme(grid).errors.some((e) => e.includes(`/grid/${key}`)), `grid ${key}`);
  }
});
