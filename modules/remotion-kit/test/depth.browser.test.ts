import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { browserSkip, probeJson, renderFrame } from './harness/browser.js';
import { decodePng } from './harness/png.js';

const near = (got: number[], want: number[], tol: number, what: string) => {
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(got[i] - want[i]) <= tol, `${what}: got ${got.slice(0, 3)} want ${want}`);
};
const sha = (b: Buffer) => crypto.createHash('sha256').update(b).digest('hex');

test('X6 / K3: the stage canvas has sRGB output and no tone mapping, and theme colours reach the frame unchanged', { skip: browserSkip }, async () => {
  const cases: [string, number[]][] = [
    ['flat', [51, 102, 153]],
    ['paper', [51, 102, 153]],
    ['tone', [217, 164, 65]],
  ];
  for (const [variant, want] of cases) {
    const r = await renderFrame('StageProbe', 0, { variant });
    const probe = probeJson(r.logs).slice(-1)[0];
    assert.equal(probe.gl.colorSpace, 'srgb', variant);
    assert.equal(probe.gl.toneMapping, 0, `${variant}: tone mapping must be none`);
    const img = decodePng(r.png);
    near(img.at(200, 120), want, 1, `${variant} centre`);
    near(img.at(50, 30), [255, 255, 255], 0, `${variant} outside the quad`);
  }
});

test('T20 / A1: a fractional rect gets an integer canvas; the GL hook runs once per canvas', { skip: browserSkip }, async () => {
  const r = await renderFrame('StageProbe', 0, { variant: 'frac' });
  const probe = probeJson(r.logs).slice(-1)[0];
  assert.deepEqual(probe.canvas, { w: 506, h: 121 });
  assert.equal(probe.gl.calls, 1);
});

test('depth scene: boards, carried tile and printed text render; the DOM label sits on the projected top face', { skip: browserSkip }, async () => {
  const r = await renderFrame('DepthScene', 3);
  const probe = probeJson(r.logs).slice(-1)[0];
  assert.ok(probe.stages.length >= 3, JSON.stringify(probe.stages));
  for (const s of probe.stages) {
    if (s.canvas) for (const v of s.canvas) assert.equal(Number.isInteger(v), true);
    assert.equal(Number.isInteger(parseFloat(s.w)), true);
  }
  assert.equal(probe.tile.text, 'tile');
  assert.equal(probe.tile.color, 'rgb(250, 250, 250)');
  // static camera at the station centre: screen = page, so the label's left edge is the projected x of the board corner
  assert.ok(Math.abs(probe.label.left - probe.projected.x) < 0.51, `${probe.label.left} vs ${probe.projected.x}`);
  assert.ok(Math.abs(probe.label.top - probe.projected.y) < 0.51);
  assert.equal(r.console.filter((c) => c.type === 'error').length, 0, JSON.stringify(r.console.filter((c) => c.type === 'error')));
  const img = decodePng(r.png);
  // the board top face is the exact paper token, the page is the world background
  near(img.at(300, 250), [255, 255, 255], 2, 'board top');
  near(img.at(20, 20), [244, 244, 242], 1, 'page');
  // geometry: the 420 px wide board spans its projected left edge (156) to about 580; a canvas whose aspect was
  // re-derived by R3F squashes it to ~70 % of the width, so these edges pin the view offset
  near(img.at(150, 250), [244, 244, 242], 1, 'left of the board');
  near(img.at(162, 250), [255, 255, 255], 2, 'board near its left edge');
  near(img.at(570, 250), [255, 255, 255], 2, 'board near its right edge');
  near(img.at(600, 250), [244, 244, 242], 12, 'right of the board (soft shadow only)');
});

test('cursor sheet: hand sizes follow the theme ratios, the arrow follows the pointer size, output is stable', { skip: browserSkip }, async () => {
  const scale = (t: string) => parseFloat(/scale\(([\d.]+)\)/.exec(t)![1]);
  const r = await renderFrame('CursorSheet', 0, { handScale: { open: 1, grab: 0.5, point: 0.75 } });
  const t = probeJson(r.logs).slice(-1)[0].svgs as string[];
  assert.equal(t.length, 12);
  const [arrow, open, grab, point] = [t[0], t[3], t[6], t[9]].map(scale);
  assert.ok(Math.abs(arrow - 24 / 25) < 1e-3, String(arrow));
  assert.ok(Math.abs(open - 24 / 27) < 1e-3);
  assert.ok(Math.abs(grab / open - 0.5) < 1e-3);
  assert.ok(Math.abs(point / open - 0.75) < 1e-3);
  const again = await renderFrame('CursorSheet', 0, { handScale: { open: 1, grab: 0.5, point: 0.75 } });
  assert.equal(sha(r.png), sha(again.png));
  const other = await renderFrame('CursorSheet', 0, { handScale: { open: 1, grab: 1, point: 1 } });
  assert.notEqual(sha(r.png), sha(other.png));
});
