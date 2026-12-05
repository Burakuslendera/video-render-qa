import { test } from 'node:test';
import assert from 'node:assert/strict';
import { browserSkip, probeJson, renderFrame } from './harness/browser.js';
import { decodePng } from './harness/png.js';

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

test('T24: the highlighter band differs from the paper by at least 10 levels on the default light AND dark paper', { skip: browserSkip }, async () => {
  for (const mode of ['light', 'dark'] as const) {
    const r = await renderFrame('HighlightProbe', 4, { text: 'marker lands on glyphs', fontSize: 48, mode });
    const probe = probeJson(r.logs).slice(-1)[0];
    const img = decodePng(r.png);
    const hl = probe.hl as { l: number; t: number; r: number; b: number };
    // inside the left pad of the band (no glyph there), and the bare paper left of the band
    const y = Math.round((hl.t + hl.b) / 2);
    const band = img.at(Math.round(hl.l) + 3, y);
    const paper = img.at(Math.round(hl.l) - 15, y);
    const diff = Math.max(Math.abs(band[0] - paper[0]), Math.abs(band[1] - paper[1]), Math.abs(band[2] - paper[2]));
    assert.ok(diff >= 10, `${mode}: band ${band.slice(0, 3)} vs paper ${paper.slice(0, 3)} differ by ${diff}`);
  }
});
