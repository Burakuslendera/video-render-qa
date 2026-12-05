import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { browserSkip, closeSharedBrowser } from './harness/browser.js';
import { hashes, outRoot, render, segDir, windowOf } from './harness/bridge.js';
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

function diffAgainst(a: string, b: string) {
  const r = runTool('frame_diff', [a, b]);
  assert.ok(r.json, r.stderr);
  return r.json.data as { differing_frame_list: number[]; differing_frames: number; worst_frame: { frame: number; bbox_px: number[] | null } | null };
}

for (const variant of VARIANTS) {
  test(`K3 (7) transitions (${variant}): no flash at either cut; only the 3D rectangle changes against the 2D layer; shifted inserts and a moved 2D layer fail`, { skip: browserSkip || toolsSkip }, async () => {
    const end = bridgeDuration(variant) - 1;
    const full = await render(variant, 0, end, {}, 'run1');
    const r = rectOf(variant);
    const [s0, s1] = slot();
    for (const [name, [a, b]] of [['in', WIN_IN], ['out', WIN_OUT]] as const) {
      const win = windowOf(full, a, b, `${variant}-${name}`);
      const scan = runTool('flicker_scan', [win]);
      assert.equal(scan.code, 0, `${name} cut: ${scan.json?.summary}`);
      const ref = await render(variant, a, b, { withInsert: false }, 'ref');
      const d = diffAgainst(ref, win);
      assert.ok(d.differing_frames > 0, `${name}: the 3D part must change some pixels (else the test is blind)`);
      assert.ok(d.differing_frame_list.every((f) => f >= s0 && f <= s1), `${name}: pixels differ outside the 3D frames ${d.differing_frame_list}`);
      assert.ok(inside(d.worst_frame!.bbox_px, r), `${name}: the differing area ${d.worst_frame!.bbox_px} is not inside ${r}`);
      // negative control B: the 2D layer one pixel off after the cut puts the differing area outside the rectangle
      if (name === 'out') {
        const moved = await render(variant, a, b, { layerShift: 1 }, 'shiftB');
        const dm = diffAgainst(await render(variant, a, b, { withInsert: false }, 'ref'), moved);
        assert.ok(!inside(dm.worst_frame!.bbox_px, r) || dm.differing_frame_list.some((f) => f > s1), 'control B must leave the rectangle');
        assert.ok(dm.differing_frame_list.some((f) => f > s1), 'control B: the moved 2D layer differs after the cut');
      }
    }
    // negative control A1 (frame-diff): the 3D part starts one frame late, so the 2D layer at the first frame after the
    // slot still shows it: the differing frames leave the slot (flicker-scan cannot see this: both sides of a hard cut
    // between two scenes differ, so a one-frame shift of a whole scene is not a pop; the measure that sees it is the diff)
    const late = await render(variant, WIN_OUT[0], WIN_OUT[1], { insertShift: 1 }, 'shiftA');
    const dl = diffAgainst(await render(variant, WIN_OUT[0], WIN_OUT[1], { withInsert: false }, 'ref'), late);
    assert.ok(dl.differing_frame_list.some((f) => f > s1), `control A1: a late 3D part must differ from the 2D layer after the slot (${dl.differing_frame_list})`);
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
