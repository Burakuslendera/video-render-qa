import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { browserSkip, closeSharedBrowser } from './harness/browser.js';
import { files, frameNo, hashes, outRoot, render, segDir, windowOf } from './harness/bridge.js';
import { decodePng } from './harness/png.js';
import { runTool, toolsSkip } from './harness/pytools.js';
import { BRIDGE, bridgeDuration, type BridgeVariant } from './compositions/bridgeSpec.js';

/**
 * K3 QA on the 2D -> 3D -> 2D composition (Bridge2D3D) with the two real-physics segments: the jump as a Blender
 * insert and the fall as a glTF body. Tests (6) determinism, (7) transitions and (2) mask-diff, each with a negative
 * control that must fail the same measure. The python tools (frame-hash, flicker-scan, frame-diff, mask-diff) run when a
 * python with render_qa and ffmpeg is found; otherwise those tests skip with a reason.
 */
const VARIANTS: ('jump' | 'fall')[] = ['jump', 'fall'];

after(async () => {
  await closeSharedBrowser();
  fs.rmSync(outRoot, { recursive: true, force: true });
});

/* ------------------------------------------------------------------------------------------------------------- (6) */

for (const variant of VARIANTS) {
  test(`K3 (6) determinism (${variant}): two runs hash identical; a render started inside the 3D part shows the same frames; a clock-driven mixer does not`, { skip: browserSkip }, async () => {
    const end = bridgeDuration(variant) - 1;
    const run1 = await render(variant, 0, end, {}, 'run1');
    const run2 = await render(variant, 0, end, {}, 'run2');
    const h1 = hashes(run1);
    assert.equal(h1.length, end + 1);
    assert.deepEqual(hashes(run2), h1, 'two renders of the same composition differ');
    if (!toolsSkip) {
      const cmp = runTool('frame_hash', ['compare', run1, run2]);
      assert.equal(cmp.code, 0, JSON.stringify(cmp.json?.summary));
    }
    // frames from another start frame inside the 3D part (insert or body) equal the frames of the full render
    const [first, last] = [BRIDGE.lead + 30, BRIDGE.lead + BRIDGE.clip - 1];
    const part = await render(variant, first, last, {}, 'start');
    assert.deepEqual(hashes(part), h1.slice(first, last + 1), 'a render that starts at another frame shows other pixels');
    if (variant === 'fall') {
      // control (only meaningful for a render that starts at another frame): an AnimationMixer advanced per render
      const mixA = hashes(await render(variant, BRIDGE.lead, last, { mixerControl: true }, 'mixA'));
      const mixB = hashes(await render(variant, first, last, { mixerControl: true }, 'mixB'));
      const same = mixB.filter((h, i) => h === mixA[first - BRIDGE.lead + i]).length;
      assert.ok(same < mixB.length, 'the clock-driven control must show other poses when the render starts at another frame');
      assert.notDeepEqual(mixB, h1.slice(first, last + 1), 'the clock control must differ from the frame-driven body');
    }
  });
}

/* ------------------------------------------------------------------------------------------------------------- (7) */

const WIN_IN: [number, number] = [BRIDGE.lead - 10, BRIDGE.lead + 10];
const WIN_OUT: [number, number] = [BRIDGE.lead + BRIDGE.clip - 11, BRIDGE.lead + BRIDGE.clip + 9];
const slot = (): [number, number] => [BRIDGE.lead, BRIDGE.lead + BRIDGE.clip - 1];
/** the rectangle in which a 3D part may change pixels: the insert, or the canvas of the glTF body */
const rectOf = (v: BridgeVariant): [number, number, number, number] =>
  v === 'jump'
    ? [BRIDGE.insertX, BRIDGE.insertY, BRIDGE.insertX + BRIDGE.insertW, BRIDGE.insertY + BRIDGE.insertH]
    : [BRIDGE.stage.x, BRIDGE.stage.y, BRIDGE.stage.x + BRIDGE.stage.w, BRIDGE.stage.y + BRIDGE.stage.h];
const inside = (b: number[] | null, r: number[]): boolean => !!b && b[0] >= r[0] && b[1] >= r[1] && b[2] <= r[2] && b[3] <= r[3];

/** Per-frame comparison of a window against the 2D-only reference of the same frames: differing pixels and their bounding box. */
interface FrameDiff {
  frame: number;
  pixels: number;
  bbox: [number, number, number, number] | null;
  standIn: boolean;
}
const STAND_IN = (() => {
  const h = BRIDGE.blockColor.replace('#', '');
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
})();
/** the stand-in block is on a frame when the pixel at the middle of the block has its colour */
function hasStandIn(img: ReturnType<typeof decodePng>): boolean {
  const c = img.at(BRIDGE.blockCx, BRIDGE.floorY - BRIDGE.blockH / 2);
  return STAND_IN.every((v, i) => c[i] === v);
}
function frameDiffs(win: string, ref: string): FrameDiff[] {
  return files(win).map((f) => {
    const a = decodePng(fs.readFileSync(path.join(win, f)));
    const b = decodePng(fs.readFileSync(path.join(ref, f)));
    let pixels = 0;
    let [x0, y0, x1, y1] = [Infinity, Infinity, -1, -1];
    for (let y = 0; y < a.h; y++) {
      for (let x = 0; x < a.w; x++) {
        const p = a.at(x, y);
        const q = b.at(x, y);
        if (p[0] !== q[0] || p[1] !== q[1] || p[2] !== q[2]) {
          pixels++;
          x0 = Math.min(x0, x);
          y0 = Math.min(y0, y);
          x1 = Math.max(x1, x + 1);
          y1 = Math.max(y1, y + 1);
        }
      }
    }
    return { frame: frameNo(f), pixels, bbox: pixels ? [x0, y0, x1, y1] : null, standIn: hasStandIn(b) };
  });
}

/**
 * What a window must show against the 2D-only reference. Returns the problems (empty = clean):
 * every frame of the 3D slot differs from the reference (no blank frame at either cut), no frame outside the slot does,
 * every differing frame stays inside the rectangle of the 3D part, and the reference shows the 2D stand-in on the frames
 * just outside the slot and not inside it (a stand-in that returns late leaves a blank on the 2D side).
 */
function slotProblems(diffs: FrameDiff[], r: number[], [s0, s1]: [number, number]): string[] {
  const bad: string[] = [];
  for (const d of diffs) {
    const inSlot = d.frame >= s0 && d.frame <= s1;
    if (inSlot && d.pixels === 0) bad.push(`slot frame ${d.frame} equals the 2D layer (the 3D part is blank there)`);
    if (!inSlot && d.pixels > 0) bad.push(`frame ${d.frame} outside the slot differs from the 2D layer`);
    if (d.pixels > 0 && !inside(d.bbox, r)) bad.push(`frame ${d.frame}: the differing area ${d.bbox} is not inside ${r}`);
    if (inSlot && d.standIn) bad.push(`the 2D reference shows the stand-in on slot frame ${d.frame}`);
    if (!inSlot && !d.standIn) bad.push(`the 2D reference lacks the stand-in on frame ${d.frame} outside the slot (a blank on the 2D side)`);
  }
  return bad;
}

const WINDOWS = [
  ['in', WIN_IN],
  ['out', WIN_OUT],
] as const;

for (const variant of VARIANTS) {
  test(`K3 (7) transitions (${variant}): no flash at either cut and no blank frame on either side; only the 3D rectangle changes; the controls fail the same checks`, { skip: browserSkip || toolsSkip }, async () => {
    const end = bridgeDuration(variant) - 1;
    const full = await render(variant, 0, end, {}, 'run1');
    const r = rectOf(variant);
    const [s0, s1] = slot();
    for (const [name, [a, b]] of WINDOWS) {
      const win = windowOf(full, a, b, `${variant}-${name}`);
      const scan = runTool('flicker_scan', [win]);
      assert.equal(scan.code, 0, `${name} cut: ${scan.json?.summary}`);
      const ref = await render(variant, a, b, { withInsert: false }, 'ref');
      assert.deepEqual(slotProblems(frameDiffs(win, ref), r, [s0, s1]), [], `${name} cut`);
      // the python tool agrees on which frames differ
      const d = runTool('frame_diff', [ref, win]).json.data as { differing_frame_list: number[] };
      const want = [...Array(b - a + 1).keys()].map((k) => a + k).filter((f) => f >= s0 && f <= s1);
      assert.deepEqual(d.differing_frame_list, want, `${name}: frame-diff differing frames`);

      // control B: the 2D layer moved one pixel after the cut: frames outside the slot differ, and their area is outside the rectangle
      if (name === 'out') {
        const moved = await render(variant, a, b, { layerShift: 1 }, 'shiftB');
        const dm = frameDiffs(moved, ref);
        const after = dm.filter((x) => x.frame > s1);
        assert.ok(after.length > 0 && after.every((x) => x.pixels > 0), 'control B: the moved 2D layer differs on every frame after the slot');
        assert.ok(after.every((x) => !inside(x.bbox, r)), 'control B: the differing area of the moved 2D layer is outside the rectangle');
        assert.ok(slotProblems(dm, r, [s0, s1]).length > 0, 'control B must fail the slot checks');
      }

      // controls on the checks themselves: a blank first or last frame of the 3D part, a stand-in one frame late
      const blanks: [string, Record<string, unknown>][] = [];
      if (name === 'in') blanks.push(['first', { blank: 'first' }]);
      if (name === 'out') blanks.push(['last', { blank: 'last' }], ['late stand-in', { standInLate: true }]);
      for (const [label, props] of blanks) {
        const bw = await render(variant, a, b, props, `ctl-${label}`);
        const rw = await render(variant, a, b, { withInsert: false, ...(props.standInLate ? { standInLate: true } : {}) }, `ctl-ref-${label}`);
        assert.ok(slotProblems(frameDiffs(bw, rw), r, [s0, s1]).length > 0, `control (${label}) must fail the slot checks`);
      }
    }
    // negative control A1 (frame-diff): the 3D part starts one frame late, so the frame after the slot still shows it
    const late = await render(variant, WIN_OUT[0], WIN_OUT[1], { insertShift: 1 }, 'shiftA');
    const refOut = await render(variant, WIN_OUT[0], WIN_OUT[1], { withInsert: false }, 'ref');
    assert.ok(slotProblems(frameDiffs(late, refOut), r, [s0, s1]).length > 0, 'control A1: a late 3D part must fail the slot checks');
    if (variant === 'fall') {
      // an edit inside the clip: the same pixels as the unsplit render; one frame late leaves a blank between two frames of
      // the moving body, a single-frame pop the scanner must report (control A2)
      const mid = BRIDGE.lead + 30;
      const [wa, wb] = [mid - 10, mid + 10];
      const unsplit = hashes(windowOf(full, wa, wb, 'fall-mid'));
      const cut = await render('fall', wa, wb, { split: 30 }, 'split');
      assert.deepEqual(hashes(cut), unsplit, 'a cut inside the clip must not change a pixel');
      const bad = await render('fall', wa, wb, { split: 30, splitShift: 1 }, 'splitLate');
      const scanA = runTool('flicker_scan', [bad]);
      assert.equal(scanA.code, 1, `control A2: a one-frame blank inside the clip must be reported (${scanA.json?.summary})`);
      assert.equal(runTool('flicker_scan', [cut]).code, 0, 'the unshifted cut is clean');
    }
  });
}

for (const variant of ['jump'] as const) {
  test(`K3 (2) mask-diff (${variant}): the placed insert equals the composite of its source over the 2D layer; a one-pixel or one-frame offset fails`, { skip: browserSkip || toolsSkip }, async () => {
    const end = bridgeDuration(variant) - 1;
    const full = await render(variant, 0, end, {}, 'run1');
    const ref = await render(variant, 0, end, { withInsert: false }, 'refFull');
    const ins = path.join(segDir, 'jump', 'insert');
    const args = (over: string[] = []) => [full, ref, ins, '--from', String(BRIDGE.lead), '--x', String(BRIDGE.insertX), '--y', String(BRIDGE.insertY), ...over];
    const ok = runTool('mask_diff', args());
    assert.equal(ok.code, 0, ok.json?.summary);
    assert.equal(ok.json.data.mask_violations, 0);
    assert.equal(ok.json.data.outside_violations, 0);
    assert.equal(ok.json.data.insert_frames_checked, BRIDGE.clip);
    const moved = runTool('mask_diff', args().map((a, i, all) => (all[i - 1] === '--x' ? String(BRIDGE.insertX + 1) : a)));
    assert.equal(moved.code, 1, 'control: the insert placed one pixel off must fail');
    const late = runTool('mask_diff', args().map((a, i, all) => (all[i - 1] === '--from' ? String(BRIDGE.lead + 1) : a)));
    assert.equal(late.code, 1, 'control: the insert one frame late must fail');
  });
}
