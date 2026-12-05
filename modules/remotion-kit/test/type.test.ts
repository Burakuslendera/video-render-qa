import { test } from 'node:test';
import assert from 'node:assert/strict';
import { codePointsOf, createMotion, mergeWordBoxes, missingCodePoints, parseUnicodeRange, revealWidth, riseStyle, roughPolygon, runAfterFontsReady, upper, type FaceInfo } from '../src/index.js';

// Non-ASCII letters are built from code points so the source stays ASCII.
const DOTLESS_I = String.fromCodePoint(0x131);
const DOTTED_CAPITAL_I = String.fromCodePoint(0x130);

test('T30: upper with locale tr maps i to the dotted capital I, en does not', () => {
  assert.equal(upper('i' + DOTLESS_I, 'tr'), DOTTED_CAPITAL_I + 'I');
  assert.equal(upper('i' + DOTLESS_I, 'en'), 'II');
  assert.equal(upper(DOTTED_CAPITAL_I + 'stanbul', 'tr'), DOTTED_CAPITAL_I + 'STANBUL');
});

test('T31: measurement runs only after document.fonts.ready resolves', async () => {
  const order: string[] = [];
  let release!: () => void;
  const doc = { fonts: { ready: new Promise<void>((r) => (release = r)) } };
  const done = runAfterFontsReady(doc, () => {
    order.push('measure');
    return 42;
  });
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(order.length, 0, 'measured before fonts were ready');
  order.push('fonts-ready');
  release();
  assert.equal(await done, 42);
  assert.deepEqual(order, ['fonts-ready', 'measure']);
});

test('mergeWordBoxes: one rect per line, from/to select words', () => {
  const sp = (l: number, t: number, w: number) => ({ offsetLeft: l, offsetTop: t, offsetWidth: w, offsetHeight: 30 });
  const spans = [sp(0, 0, 50), sp(60, 1, 40), sp(0, 40, 70), sp(80, 40, 20)];
  assert.deepEqual(mergeWordBoxes(spans), [
    { x: 0, y: 0, w: 100, h: 30 },
    { x: 0, y: 40, w: 100, h: 30 },
  ]);
  assert.deepEqual(mergeWordBoxes(spans, 1, 2), [
    { x: 60, y: 1, w: 40, h: 30 },
    { x: 0, y: 40, w: 70, h: 30 },
  ]);
});

test('G13: revealWidth puts the band edge exactly at the pointer x', () => {
  const r = { x: 100, y: 0, w: 200, h: 40 };
  assert.equal(revealWidth(r, 4, null), 0);
  assert.equal(revealWidth(r, 4, 90), 0);
  assert.equal(revealWidth(r, 4, 196 + 50), 150); // band left = 96
  assert.equal(revealWidth(r, 4, 9999), 208); // clamped to the band width
});

test('roughPolygon is a pure function of its seed', () => {
  assert.equal(roughPolygon(200, 30, 5), roughPolygon(200, 30, 5));
  assert.notEqual(roughPolygon(200, 30, 5), roughPolygon(200, 30, 6));
});

test('riseStyle: reads the injected motion, opacity 0..1 without overshoot, ends at rest', () => {
  const m = createMotion({ items: { rise: { ms: 1000, dy: 40, ease: 'out' } }, fps: 30 });
  const start = riseStyle(10, 10, m);
  assert.equal(start.opacity, 0);
  assert.equal(start.transform, 'translateY(40px)');
  let last = -1;
  for (let f = 10; f <= 40; f++) {
    const o = riseStyle(f, 10, m).opacity as number;
    assert.ok(o >= 0 && o <= 1 && o >= last, `frame ${f}`);
    last = o;
  }
  const end = riseStyle(40, 10, m);
  assert.equal(end.opacity, 1);
  assert.equal(end.transform, 'translateY(0px)');
  const other = createMotion({ fps: 30 });
  assert.notEqual(riseStyle(20, 10, other).transform, riseStyle(20, 10, m).transform);
});

const face = (family: string, range: string, status = 'loaded', weight = '400'): FaceInfo => ({ family, status, unicodeRange: range, weight });
const TR = codePointsOf(String.fromCodePoint(0x15e, 0x130, 0x11e, 0x131, 0xf6, 0xfc, 0xe7));

test('X9: unicode-range parsing', () => {
  assert.deepEqual(parseUnicodeRange('U+0000-00FF, U+0131, U+01??'), [[0, 255], [0x131, 0x131], [0x100, 0x1ff]]);
  assert.deepEqual(parseUnicodeRange('garbage'), []);
});

test('X9: a latin-only subset misses the Turkish capitals; adding latin-ext covers them', () => {
  const latin = face('"Mono"', 'U+0000-00FF, U+0131, U+0152-0153');
  const miss = missingCodePoints([latin], 'Mono', '400', TR).map((c) => c.toString(16).toUpperCase().padStart(4, '0'));
  // U+0131 is in this particular subset; U+015E, U+0130 and U+011E are not
  assert.deepEqual(miss.sort(), ['011E', '0130', '015E']);
  const latinOnly = face('Mono', 'U+0000-00FF');
  assert.equal(missingCodePoints([latinOnly], 'Mono', '400', TR).length, 4);
  const ext = face('Mono', 'U+0100-024F');
  assert.deepEqual(missingCodePoints([latinOnly, ext], 'Mono', '400', TR), []);
});

test('X9: unloaded faces, other weights and other families do not count; a face without a range covers all', () => {
  const ext = face('Mono', 'U+0000-024F', 'unloaded');
  assert.equal(missingCodePoints([ext], 'Mono', '400', TR).length, TR.length);
  assert.equal(missingCodePoints([face('Mono', 'U+0000-024F', 'loaded', '700')], 'Mono', '400', TR).length, TR.length);
  assert.equal(missingCodePoints([face('Other', 'U+0000-024F')], 'Mono', '400', TR).length, TR.length);
  assert.deepEqual(missingCodePoints([face('Mono', '')], 'Mono', '400', TR), []);
  assert.deepEqual(missingCodePoints([face('Mono', 'U+0000-024F', 'loaded', '100 900')], 'Mono', '500', TR), []);
});
