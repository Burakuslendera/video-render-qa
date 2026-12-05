import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { browserSkip, closeSharedBrowser } from './harness/browser.js';
import { decodePng } from './harness/png.js';
import { files, outRoot, render, segDir } from './harness/bridge.js';
import { BRIDGE, bridgeDuration, bridgeTimeline, type BridgeVariant } from './compositions/bridgeSpec.js';
import { anchorPosition, eyeFrom, leafWorld, parseMjbxGlb, poseAt, proj } from '../src/index.js';

/**
 * K3 test (5): the glTF body of the fall segment in the Bridge2D3D composition lands in the frame where the stage
 * projection of the forward-kinematics truth puts it, and the same measure sees a one-sample error (negative control).
 * Tests (6) determinism, (7) transitions and (2) mask-diff are in bridge-qa.browser.test.ts.
 */
after(async () => {
  await closeSharedBrowser();
  fs.rmSync(outRoot, { recursive: true, force: true });
});

/* ------------------------------------------------------------------------------------------------------------- (5) */

const MARKS = { head: '#ff0000', foot2_left: '#0000ff', hand_right: '#00ff00' } as const;
const isMark = (c: [number, number, number, number], name: keyof typeof MARKS): boolean =>
  name === 'head' ? c[0] > 215 && c[1] < 60 && c[2] < 60 : name === 'foot2_left' ? c[2] > 215 && c[0] < 60 && c[1] < 60 : c[1] > 215 && c[0] < 60 && c[2] < 60;

/** Centroid (page px) of the pixels of one marker colour in a rendered frame. */
function centroid(img: ReturnType<typeof decodePng>, name: keyof typeof MARKS): { x: number; y: number; n: number } {
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (let y = 0; y < img.h; y++) {
    for (let x = 0; x < img.w; x++) {
      if (isMark(img.at(x, y), name)) {
        sx += x + 0.5;
        sy += y + 0.5;
        n++;
      }
    }
  }
  return { x: sx / Math.max(n, 1), y: sy / Math.max(n, 1), n };
}

test('K3 (5) glTF in the frame: marked leaves of the fall body land where the stage projection of the forward-kinematics truth puts them; one sample off fails', { skip: browserSkip }, async () => {
  const buf = fs.readFileSync(path.join(segDir, 'fall', 'body.glb'));
  const rig = await parseMjbxGlb(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer, { fps: BRIDGE.fps });
  const eye = eyeFrom({ x: BRIDGE.w / 2, y: BRIDGE.h / 2, zoom: 1, rot: 0 }, BRIDGE.w, BRIDGE.h, false, { D: 2200, offset: { x: 0, y: 0 } });
  const { pxPerMetre: scale, yaw, floorY, blockCx } = BRIDGE;
  const position = anchorPosition(rig, 0, { at: [blockCx, -floorY, 0], yaw, scale });
  /** page position of a leaf at a sample, from the glb alone (the same maths the stage uses: group transform, then the eye) */
  const expected = (key: string, sample: number): { x: number; y: number } => {
    poseAt(rig, sample);
    const l = leafWorld(rig, key);
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const x3 = position[0] + (l.x * c + l.z * s) * scale;
    const y3 = position[1] + l.y * scale;
    const z3 = position[2] + (-l.x * s + l.z * c) * scale;
    return proj(eye, x3, -y3, z3);
  };
  let worst = 0;
  let controlMax = 0;
  for (const frame of [BRIDGE.lead + 4, BRIDGE.lead + 16, BRIDGE.lead + 26]) {
    const sample = frame - BRIDGE.lead;
    const dir = await render('fall', frame, frame, { markLeaves: MARKS }, 'marks');
    const img = decodePng(fs.readFileSync(path.join(dir, files(dir)[0])));
    for (const key of Object.keys(MARKS) as (keyof typeof MARKS)[]) {
      const c = centroid(img, key);
      assert.ok(c.n >= 190, `frame ${frame} ${key}: ${c.n} marker pixels of about 210 (covered by another marker or off the canvas)`);
      const e = expected(key, sample);
      worst = Math.max(worst, Math.hypot(c.x - e.x, c.y - e.y));
      // negative control: the truth of the next sample is a different place; the same measure must be able to see that
      const off = expected(key, sample + 1);
      controlMax = Math.max(controlMax, Math.hypot(c.x - off.x, c.y - off.y));
    }
  }
  assert.ok(worst <= 1.0, `a marked leaf is ${worst.toFixed(2)} px from the projected truth`);
  assert.ok(controlMax > 2.0, `the control (one sample off) moved a leaf by only ${controlMax.toFixed(2)} px: the measure cannot see a one-frame error`);
});

test('K3 timeline: the 3D parts sit between 2D parts and have the clip length', () => {
  for (const v of ['jump', 'fall', 'both'] as BridgeVariant[]) {
    const t = bridgeTimeline(v);
    assert.equal(t[0].kind, '2d');
    assert.equal(t[t.length - 1].kind, '2d');
    assert.equal(t.reduce((a, s) => a + s.frames, 0), bridgeDuration(v));
    t.forEach((s, i) => {
      if (i > 0) assert.equal(s.from, t[i - 1].from + t[i - 1].frames);
      if (s.kind !== '2d') assert.equal(s.frames, BRIDGE.clip);
    });
  }
});
