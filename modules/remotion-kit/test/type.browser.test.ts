import { test } from 'node:test';
import assert from 'node:assert/strict';
import { browserSkip, probeJson, renderFrame } from './harness/browser.js';

test('T31: highlight box width equals the text width within 1 px', { skip: browserSkip }, async () => {
  const r = await renderFrame('HighlightProbe', 0, { text: 'marker lands on glyphs', fontSize: 48 });
  const p = probeJson(r.logs).slice(-1)[0];
  assert.ok(p.hlWidth !== null, 'no highlight drawn');
  assert.ok(Math.abs(p.hlWidth - 2 * p.pad - p.textWidth) <= 1, `box ${p.hlWidth - 2 * p.pad} vs text ${p.textWidth}`);
});

test('T32: FitText keeps the caller font size when the text fits and shrinks it when it does not', { skip: browserSkip }, async () => {
  const fits = probeJson((await renderFrame('FitProbe', 0, { text: 'short', maxW: 600, fontSize: 40 })).logs).slice(-1)[0];
  assert.equal(fits.fontSize, 40);
  const long = probeJson((await renderFrame('FitProbe', 0, { text: 'a considerably longer line of text that cannot fit', maxW: 400, fontSize: 40 })).logs).slice(-1)[0];
  assert.ok(long.fontSize < 40 && long.fontSize >= 24, `fontSize ${long.fontSize}`);
  assert.ok(long.scrollWidth <= 400 + 1, `scrollWidth ${long.scrollWidth}`);
});

test('X9: only a latin subset fails the render; latin plus latin-ext passes', { skip: browserSkip }, async () => {
  await assert.rejects(renderFrame('CoverageProbe', 0, { variant: 'latin' }), /do not cover the required glyphs/);
  const ok = await renderFrame('CoverageProbe', 0, { variant: 'latin-ext' });
  assert.ok(ok.png.length > 1000);
});
