import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { browserSkip, closeSharedBrowser } from './harness/browser.js';
import { decodePng } from './harness/png.js';
import { fixtureDir, renderInsertFrames } from './harness/insert.js';

const BG = [40, 160, 120];
const FROM = 5;
const X = 100;
const Y = 50;
const N = 48;
const PATCH = [200, 100, 50];
type Img = ReturnType<typeof decodePng>;

after(() => closeSharedBrowser());

/** The 48 insert frames of the checked composition, rendered once and shared by tests (1) to (3). */
let mainRender: ReturnType<typeof renderInsertFrames> | undefined;
const mainFrames = () => (mainRender ??= renderInsertFrames('InsertProbe', FROM, FROM + N - 1, props()));

const source = (k: number): Img => decodePng(fs.readFileSync(path.join(fixtureDir('insert-unit'), `f${String(k).padStart(3, '0')}.png`)));
function props(over: Record<string, unknown> = {}) {
  return { fixture: 'insert-unit', from: FROM, x: X, y: Y, mode: 'checked', ...over };
}

/** bit i of the frame number, read at the centre of block i (black or white) */
const codeOf = (img: Img, x = X, y = Y): number => {
  let v = 0;
  for (let i = 0; i < 8; i++) if (img.at(x + 16 + i * 28 + 12, y + 20)[0] > 128) v |= 1 << i;
  return v;
};

/** Measures one rendered composition frame against the source PNG of insert frame k composited on the background. */
function measure(rendered: Img, src: Img) {
  let maskViolations = 0;
  let outsideViolations = 0;
  let edgeMax = 0;
  let opaqueMax = 0;
  for (let py = 0; py < rendered.h; py++) {
    for (let px = 0; px < rendered.w; px++) {
      const got = rendered.at(px, py);
      const inside = px >= X && px < X + src.w && py >= Y && py < Y + src.h;
      if (!inside) {
        if (got[0] !== BG[0] || got[1] !== BG[1] || got[2] !== BG[2]) outsideViolations++;
        continue;
      }
      const s = src.at(px - X, py - Y);
      if (s[3] === 0) {
        if (got[0] !== BG[0] || got[1] !== BG[1] || got[2] !== BG[2]) maskViolations++;
        continue;
      }
      const a = s[3] / 255;
      for (let c = 0; c < 3; c++) {
        const want = Math.round(s[c] * a + BG[c] * (1 - a));
        const d = Math.abs(got[c] - want);
        if (s[3] === 255) opaqueMax = Math.max(opaqueMax, d);
        else edgeMax = Math.max(edgeMax, d);
      }
    }
  }
  return { maskViolations, outsideViolations, edgeMax, opaqueMax };
}

const patchError = (img: Img): number => {
  let m = 0;
  for (let y = 184; y < 240; y++) for (let x = 20; x < 76; x++) for (let c = 0; c < 3; c++) m = Math.max(m, Math.abs(img.at(X + x, Y + y)[c] - PATCH[c]));
  return m;
};

test('K3 (1) seek: the frame code of every insert frame equals frame - from; a one-frame shift fails', { skip: browserSkip }, async () => {
  const r = await mainFrames();
  assert.equal(r.error, null, String(r.error));
  assert.equal(r.frames.size, N);
  for (const [f, img] of r.frames) assert.equal(codeOf(img), f - FROM, `composition frame ${f}`);
  // negative control: the insert shifted by one frame shows another code at the same composition frame
  const shifted = await renderInsertFrames('InsertProbe', 20, 20, props({ from: FROM + 1 }));
  assert.equal(shifted.error, null);
  assert.notEqual(codeOf(shifted.frames.get(20)!), 20 - FROM);
  assert.equal(codeOf(shifted.frames.get(20)!), 20 - FROM - 1);
});

test('K3 (2) alpha: the transparent mask is exactly the background on every insert frame; a carrier without alpha fails', { skip: browserSkip }, async () => {
  const r = await mainFrames();
  assert.equal(r.error, null, String(r.error));
  let edge = 0;
  for (const [f, img] of r.frames) {
    const m = measure(img, source(f - FROM));
    assert.equal(m.maskViolations, 0, `frame ${f}: pixels with source alpha 0 that differ from the background`);
    assert.equal(m.outsideViolations, 0, `frame ${f}: pixels outside the insert that differ from the background`);
    assert.ok(m.opaqueMax <= 1, `frame ${f}: opaque pixels differ by ${m.opaqueMax}`);
    edge = Math.max(edge, m.edgeMax);
  }
  assert.ok(edge <= 1, `edge pixels differ from the straight-alpha composite by ${edge} levels`);
  // the carrier without alpha has a manifest that says RGBA: the component refuses it by reading the colour type of the file
  const refused = await renderInsertFrames('InsertProbe', 10, 10, props({ fixture: 'insert-unit-noalpha' }));
  assert.match(refused.error ?? '', /Insert3D: frame 5: PNG colour type 2 has no straight alpha channel \(RGBA is 6\)/);
  assert.equal(refused.frames.size, 0, 'no frame is produced from a carrier without alpha');
  // with that check bypassed (picture only) the same carrier breaks the mask test: the measurement above is able to see it
  const control = await renderInsertFrames('InsertProbe', 10, 10, props({ fixture: 'insert-unit-noalpha', mode: 'unchecked' }));
  assert.equal(control.error, null);
  assert.ok(measure(control.frames.get(10)!, source(5)).maskViolations > 1000, 'the control without alpha must break the mask test');
});

test('K3 (3) colour: the sRGB patch (200,100,50) lands within 1 level; an AgX render fails; a clip without manifest is refused', { skip: browserSkip }, async () => {
  const r = await mainFrames();
  for (const [f, img] of r.frames) assert.ok(patchError(img) <= 1, `frame ${f}: patch error ${patchError(img)}`);
  // negative control: the AgX fixture with the manifest check bypassed (picture only) misses the tolerance
  const agx = await renderInsertFrames('InsertProbe', 7, 7, props({ fixture: 'insert-unit-agx', mode: 'unchecked', seqFrames: 2 }));
  assert.equal(agx.error, null, String(agx.error));
  assert.ok(patchError(agx.frames.get(7)!) > 1, 'AgX must land outside the patch tolerance');
  // and with the manifest check on, the same fixture is refused
  const refused = await renderInsertFrames('InsertProbe', 5, 5, props({ fixture: 'insert-unit-agx', seqFrames: 2 }));
  assert.match(refused.error ?? '', /viewTransform is "AgX", the contract pins "Standard"/);
  const none = await renderInsertFrames('InsertProbe', 5, 5, props({ mode: 'nomanifest' }));
  assert.match(none.error ?? '', /no manifest/);
});

test('K3 (4) refusals in the render: fps, frame count, manifest size against the file, fractional placement', { skip: browserSkip }, async () => {
  const fps = await renderInsertFrames('InsertProbe24', 5, 5, props());
  assert.match(fps.error ?? '', /manifest fps 30 differs from the composition fps 24/);
  const count = await renderInsertFrames('InsertProbe', 5, 5, props({ seqFrames: 40 }));
  assert.match(count.error ?? '', /manifest frame count 48 differs from durationInFrames 40/);
  const size = await renderInsertFrames('InsertProbe', 5, 5, props({ fixture: 'insert-unit-badsize' }));
  assert.match(size.error ?? '', /frame 0 is 256x256, the manifest says 255x256/);
  const frac = await renderInsertFrames('InsertProbe', 5, 5, props({ x: 100.5 }));
  assert.match(frac.error ?? '', /not a whole pixel offset at scale 1/);
});
