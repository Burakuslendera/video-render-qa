import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { browserSkip, closeSharedBrowser, probeJson, renderFrame, renderFrameShared, renderSequence } from './harness/browser.js';
import { edgeEnd, edgePos, hexRgb, inkBox } from './harness/pixels.js';
import { A1_BOARD, A1_COLORS, A1_TILE, BARE_RECT, BARE_SPLIT, HAND_SIZES, a1Camera } from './compositions/constants.js';
import { eyeFrom, proj, toScreen } from '../src/index.js';
import { decodePng } from './harness/png.js';

const near = (got: number[], want: number[], tol: number, what: string) => {
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(got[i] - want[i]) <= tol, `${what}: got ${got.slice(0, 3)} want ${want}`);
};
after(async () => {
  await closeSharedBrowser();
});

const sha = (b: Buffer) => crypto.createHash('sha256').update(b).digest('hex');

test('X6 / K3: the stage canvas has sRGB output and no tone mapping; theme colours reach the frame unchanged on every material kind', { skip: browserSkip }, async () => {
  // basic = a default MeshBasicMaterial that is still tone-mapped (the glTF case), toon = the kit toon material under one light
  const cases: [string, number[]][] = [
    ['flat', [51, 102, 153]],
    ['paper', [51, 102, 153]],
    ['tone', [217, 164, 65]],
    ['basic', [217, 164, 65]],
    ['toon', [217, 164, 65]],
  ];
  for (const [variant, want] of cases) {
    const r = await renderFrameShared('StageProbe', 0, { variant });
    const probe = probeJson(r.logs).slice(-1)[0];
    assert.equal(probe.gl.colorSpace, 'srgb', variant);
    assert.equal(probe.gl.toneMapping, 0, `${variant}: tone mapping must be none`);
    const img = decodePng(r.png);
    near(img.at(200, 120), want, 1, `${variant} centre`);
    near(img.at(102, 62), want, 1, `${variant} corner`);
    // inside the canvas (80..320 x 40..200) but outside the quad: the canvas is transparent, the page shows
    near(img.at(90, 50), [255, 255, 255], 0, `${variant} canvas outside the quad`);
    near(img.at(30, 20), [255, 255, 255], 0, `${variant} page`);
  }
});

test('X6: an ink line keeps its theme colour (some pixel of the line equals it within 1 level)', { skip: browserSkip }, async () => {
  const r = await renderFrameShared('StageProbe', 0, { variant: 'ink' });
  const img = decodePng(r.png);
  let best = 765;
  for (let y = 86; y <= 95; y++) {
    const p = img.at(200, y);
    best = Math.min(best, Math.abs(p[0] - 217) + Math.abs(p[1] - 164) + Math.abs(p[2] - 65));
  }
  assert.ok(best <= 3, `closest line pixel is ${best} levels from the token colour`);
});

test('T20 / A1: a fractional rect gets an integer canvas; the GL hook runs once per canvas', { skip: browserSkip }, async () => {
  const r = await renderFrameShared('StageProbe', 0, { variant: 'frac' });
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

test('cursor sheet: hands are scaled by their artwork height, the arrow follows the pointer size, output is stable', { skip: browserSkip }, async () => {
  const scale = (t: string) => parseFloat(/scale\(([\d.]+)\)/.exec(t)![1]);
  const r = await renderFrame('CursorSheet', 0, { handScale: { open: 1, grab: 0.5, point: 0.75 } });
  const t = probeJson(r.logs).slice(-1)[0].svgs as string[];
  assert.equal(t.length, 12);
  const [arrow, open, grab, point] = [t[0], t[3], t[6], t[9]].map(scale);
  assert.ok(Math.abs(arrow - 24 / 25) < 1e-3, String(arrow));
  // each hand is scaled by its own artwork height: drawn height = 24 x ratio (see the HandSizes test for the rendered bounding boxes)
  assert.ok(Math.abs(open - 24 / 31) < 1e-3, String(open));
  assert.ok(Math.abs(grab - 12 / 22.57) < 1e-3, String(grab));
  assert.ok(Math.abs(point - 18 / 31.54) < 1e-3, String(point));
  const again = await renderFrame('CursorSheet', 0, { handScale: { open: 1, grab: 0.5, point: 0.75 } });
  assert.equal(sha(r.png), sha(again.png));
  const other = await renderFrame('CursorSheet', 0, { handScale: { open: 1, grab: 1, point: 1 } });
  assert.notEqual(sha(r.png), sha(other.png));
});

test('frame 0: a Stage with nothing else holding the render has the requested buffer, and frame 0 is the same bytes as a still and as the first frame of a sequence', { skip: browserSkip }, async () => {
  const check = (png: Buffer, what: string) => {
    const img = decodePng(png);
    const R = BARE_RECT;
    const blue = [51, 102, 153];
    const red = [153, 51, 51];
    const white = [255, 255, 255];
    // seam between the two quads, left / right / top / bottom edge of the canvas content: a buffer of another size (R3F creates 300x150) moves them
    assert.ok(Math.abs(edgePos(img, 'x', 120, 340, 366, blue, red) - BARE_SPLIT) <= 0.5, `${what}: seam at ${edgePos(img, 'x', 120, 340, 366, blue, red)}`);
    assert.ok(Math.abs(edgePos(img, 'x', 120, 90, 112, white, blue) - R.x) <= 0.5, `${what}: left edge`);
    assert.ok(Math.abs(edgeEnd(img, 'x', 120, 595, 620, white, red) - (R.x + R.w)) <= 0.5, `${what}: right edge`);
    assert.ok(Math.abs(edgePos(img, 'y', 200, 50, 72, white, blue) - R.y) <= 0.5, `${what}: top edge`);
    assert.ok(Math.abs(edgeEnd(img, 'y', 200, 170, 195, white, blue) - (R.y + R.h)) <= 0.5, `${what}: bottom edge`);
  };
  const still = await renderFrame('StageBare', 0);
  check(still.png, 'still');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-bare-'));
  try {
    const seqA = await renderSequence('StageBare', path.join(dir, 'a'), 0, 2);
    const seqB = await renderSequence('StageBare', path.join(dir, 'b'), 1, 2);
    assert.equal(seqA.length, 3);
    assert.equal(seqB.length, 2);
    check(fs.readFileSync(seqA[0]), 'sequence frame 0');
    assert.equal(sha(fs.readFileSync(seqA[0])), sha(still.png), 'frame 0: still vs first frame of a sequence');
    // shifting the first frame of the render does not change any frame
    assert.equal(sha(fs.readFileSync(seqA[1])), sha(fs.readFileSync(seqB[0])), 'frame 1');
    assert.equal(sha(fs.readFileSync(seqA[2])), sha(fs.readFileSync(seqB[1])), 'frame 2');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('A1: the 3D top face, the Lift DOM rect and the screen-space tile land on the analytic anchors within 0.5 px at three sizes and during a 1 -> 1.05 zoom', { skip: browserSkip }, async () => {
  const cases: [string, number, number, number][] = [
    ['A1x1920', 1920, 1080, 1],
    ['A1x1280', 1280, 720, 1],
    ['A1x1080', 1080, 1920, 1],
    ['A1x1280', 1280, 720, 1.05],
  ];
  const bg = hexRgb(A1_COLORS.page);
  const B = A1_BOARD;
  const T = A1_TILE;
  const worst = { board3d: 0, boardDom: 0, tile: 0, dom3d: 0, word: 0 };
  for (const [id, W, H, zoomTo] of cases) {
    for (const f of [0, 5, 10]) {
      const what = `${id} zoom->${zoomTo} frame ${f}`;
      const e = eyeFrom(a1Camera(zoomTo, f), W, H, true);
      const screen = (x: number, y: number, z: number) => toScreen(e, proj(e, x, y, z));
      const bA = screen(B.x, B.y, 18);
      const bB = screen(B.x + B.w, B.y + B.h, 18);
      const tA = screen(T.x, T.y, 30);
      const tB = screen(T.x + T.w, T.y + T.h, 30);
      const r3 = decodePng((await renderFrameShared(id, f, { zoomTo, showLabel: false, snap: true })).png);
      const rd = decodePng((await renderFrameShared(id, f, { zoomTo, showLabel: true, snap: true })).png);
      const mid = (a: number, b: number) => Math.round((a + b) / 2);
      const faces = (img: ReturnType<typeof decodePng>, fill: string, a: { x: number; y: number }, b: { x: number; y: number }) => {
        const c = hexRgb(fill);
        const ry = mid(a.y, b.y);
        const cx = mid(a.x, b.x);
        return {
          left: edgePos(img, 'x', ry, Math.floor(a.x) - 12, Math.floor(a.x) + 12, bg, c),
          top: edgePos(img, 'y', cx, Math.floor(a.y) - 12, Math.floor(a.y) + 12, bg, c),
        };
      };
      const d3 = faces(r3, A1_COLORS.board, bA, bB);
      const dom = faces(rd, A1_COLORS.dom, bA, bB);
      const tile = faces(r3, A1_COLORS.tile, tA, tB);
      // left and top edges: the south and east sides of a raised board show its wall and shadow next to the top face
      const dev = (g: { left: number; top: number }, a: { x: number; y: number }) => Math.max(Math.abs(g.left - a.x), Math.abs(g.top - a.y));
      const e3 = dev(d3, bA);
      const eD = dev(dom, bA);
      const eT = dev(tile, tA);
      const e3d = Math.max(Math.abs(d3.left - dom.left), Math.abs(d3.top - dom.top));
      worst.board3d = Math.max(worst.board3d, e3);
      worst.boardDom = Math.max(worst.boardDom, eD);
      worst.tile = Math.max(worst.tile, eT);
      worst.dom3d = Math.max(worst.dom3d, e3d);
      assert.ok(e3 <= 0.5, `${what}: 3D board edges off the analytic anchor by ${e3.toFixed(2)} px`);
      assert.ok(eD <= 0.5, `${what}: DOM rect on the board off the analytic anchor by ${eD.toFixed(2)} px`);
      assert.ok(e3d <= 0.5, `${what}: 3D vs DOM edges differ by ${e3d.toFixed(2)} px`);
      assert.ok(eT <= 0.5, `${what}: screen-space tile off the analytic anchor by ${eT.toFixed(2)} px`);
      // the exact token colours of both top faces (a board that ignores its tone, or a shaded face, fails here)
      near(r3.at(mid(bA.x, bB.x), mid(bA.y, bB.y)), hexRgb(A1_COLORS.board), 1, `${what} board top`);
      near(r3.at(mid(tA.x, tB.x), mid(tA.y, tB.y)), hexRgb(A1_COLORS.tile), 1, `${what} tile top`);
    }
    // the tile's DOM word is positioned in screen coordinates (the page-coordinate mistake only shows under a moving camera)
    const f = 10;
    const e = eyeFrom(a1Camera(zoomTo, f), W, H, true);
    const a = proj(e, T.x, T.y, 30);
    const s = toScreen(e, a);
    const probe = probeJson((await renderFrameShared(id, f, { zoomTo, showLabel: true, snap: true, probe: true })).logs).slice(-1)[0];
    const wd = Math.max(Math.abs(probe.tile.left - s.x), Math.abs(probe.tile.top - s.y), Math.abs(probe.tile.width - T.w * a.k), Math.abs(probe.tile.height - T.h * a.k));
    worst.word = Math.max(worst.word, wd);
    assert.ok(wd <= 0.5, `${id} zoom->${zoomTo}: tile word box off by ${wd.toFixed(2)} px (${JSON.stringify(probe.tile)} vs ${s.x.toFixed(2)},${s.y.toFixed(2)})`);
  }
  console.log('A1 worst deviations (px):', JSON.stringify(worst));
});

test('K-S7a: the DRAWN height of a hand is size x the theme ratio (bounding box of the rendered artwork), whatever the artwork height', { skip: browserSkip }, async () => {
  const ground = hexRgb(HAND_SIZES.ground);
  const black = [0, 0, 0];
  const heights = (png: Buffer) => {
    const img = decodePng(png);
    return [0, 1, 2].map((i) => {
      const b = inkBox(img, ground, black, { x0: i * HAND_SIZES.cell, y0: 0, x1: (i + 1) * HAND_SIZES.cell, y1: 500 });
      assert.ok(b, `hand ${i} drew nothing`);
      return b.y1 - b.y0;
    });
  };
  const S = HAND_SIZES.size;
  const [open, grab, point] = heights((await renderFrameShared('HandSizes', 0, { handScale: { open: 1, grab: 0.5, point: 0.75 } })).png);
  console.log('drawn hand heights (open, grab, point):', open, grab, point, 'at size', S);
  assert.ok(Math.abs(open - S) <= S * 0.01, `open ${open}`);
  assert.ok(Math.abs(grab - S * 0.5) <= S * 0.5 * 0.01, `grab ${grab}`);
  assert.ok(Math.abs(point - S * 0.75) <= S * 0.75 * 0.01, `point ${point}`);
  assert.ok(Math.abs(grab / open - 0.5) <= 0.005, `ratio ${grab / open}`);
  // default theme: every hand is drawn at the pointer size, although the artworks are 31, 22.57 and 31.54 units tall
  const [o1, g1, p1] = heights((await renderFrameShared('HandSizes', 0, { handScale: { open: 1, grab: 1, point: 1 } })).png);
  for (const h of [o1, g1, p1]) assert.ok(Math.abs(h - S) <= S * 0.01, `default scale: ${[o1, g1, p1]}`);
});

test('K-S7c: a caret opens eased over the theme frames (never in one or two hard frames) and draws its whole path', { skip: browserSkip }, async () => {
  const at = async (frame: number, props: Record<string, unknown> = {}) => {
    const r = await renderFrameShared('CaretProbe', frame, props);
    return probeJson(r.logs).slice(-1)[0] as { dash: number; offset: number; total: number } | null;
  };
  assert.equal(await at(5), null, 'nothing before the first frame of the opening');
  const early = (await at(7))!;
  const drawn = (c: { dash: number; offset: number }) => 1 - c.offset / c.dash;
  assert.ok(drawn(early) > 0.05 && drawn(early) < 0.85, `2 frames in: drawn ${drawn(early)}`);
  const mid = (await at(10))!;
  assert.ok(drawn(mid) > drawn(early) && drawn(mid) < 1, `5 frames in: ${drawn(mid)}`);
  const done = (await at(14))!;
  assert.ok(Math.abs(drawn(done) - 1) < 1e-9, `9 frames in: ${drawn(done)}`);
  // the dash covers the whole path: nothing of the right foot stays undrawn
  assert.ok(Math.abs(done.dash - done.total) < 0.01, `dash ${done.dash} vs path ${done.total}`);
  // a theme value below 6 frames is raised to 6
  const fast = (await at(7, { openFrames: 1 }))!;
  assert.ok(drawn(fast) < 0.9, `openFrames 1 is raised to the minimum: ${drawn(fast)}`);
});

test('K-S7b: the Cursor warns once about a jump (theme limit or the prop), and stays quiet on a calm path or a higher limit', { skip: browserSkip }, async () => {
  const run = async (props: Record<string, unknown>) => probeJson((await renderFrameShared('CursorWarnProbe', 0, props)).logs).slice(-1)[0].warnings as string[];
  const jump = await run({ jump: true });
  assert.equal(jump.length, 1, JSON.stringify(jump));
  assert.match(jump[0], /faster than 24 px\/frame \(first at frame 1/);
  assert.deepEqual(await run({ jump: true, limit: 1000 }), []);
  assert.equal((await run({ jump: true, limit: 100 })).length, 1);
  assert.deepEqual(await run({ jump: false }), []);
});

test('T06: while carrying, the hand is drawn at carrySize (x the artwork normalisation); with nothing carried carrySize has no effect', { skip: browserSkip }, async () => {
  const ground = hexRgb(HAND_SIZES.ground);
  const grabHeight = async (props: Record<string, unknown>) => {
    const img = decodePng((await renderFrameShared('HandSizes', 0, props)).png);
    const b = inkBox(img, ground, [0, 0, 0], { x0: HAND_SIZES.cell, y0: 0, x1: 2 * HAND_SIZES.cell, y1: 500 });
    assert.ok(b);
    return b.y1 - b.y0;
  };
  const ones = { open: 1, grab: 1, point: 1 };
  const carried = await grabHeight({ handScale: ones, carrying: true, carrySize: 150 });
  assert.ok(Math.abs(carried - 150) <= 1.5, `carried grab ${carried}`);
  const idle = await grabHeight({ handScale: ones, carrying: false, carrySize: 150 });
  assert.ok(Math.abs(idle - HAND_SIZES.size) <= 3, `not carrying: ${idle}`);
  // the K-S7a ratio at the base size is unchanged; while carrying the ratio is applied to carrySize
  const base = await grabHeight({ handScale: { open: 1, grab: 0.5, point: 1 }, carrying: false, carrySize: 150 });
  assert.ok(Math.abs(base - HAND_SIZES.size * 0.5) <= 1.5, `base ratio ${base}`);
  const carriedRatio = await grabHeight({ handScale: { open: 1, grab: 0.5, point: 1 }, carrying: true, carrySize: 200 });
  assert.ok(Math.abs(carriedRatio - 100) <= 1.5, `carried with ratio ${carriedRatio}`);
});
