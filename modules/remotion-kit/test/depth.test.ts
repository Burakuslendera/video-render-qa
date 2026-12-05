import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  STAGE_COLOR,
  defaultEyeConfig,
  eyeFrom,
  flatMaterial,
  holdX,
  inkLineMaterial,
  integerRect,
  kOf,
  layerTransform,
  occluderMat,
  paperMat,
  proj,
  setCasters,
  shadowMat,
  toScreen,
  toonMaterial,
  visibleArea,
} from '../src/index.js';

test('A1: the eye uses the shared layer transform at any composition size', () => {
  for (const [W, H] of [[1280, 720], [1920, 1080], [1000, 1000]] as const) {
    const cam = { x: 640.4, y: 361.7, zoom: 1, rot: 0 };
    const e = eyeFrom(cam, W, H, true);
    const t = layerTransform(cam, 1, W, H, true)!;
    assert.equal(e.tx, t.tx);
    assert.equal(e.ty, t.ty);
    assert.equal(e.s, t.scale);
    // the page point under the screen centre is the camera centre whatever the size
    assert.ok(Math.abs(e.cx - 640.4) < 1 && Math.abs(e.cy - 361.7) < 1, `${W}x${H}: ${e.cx},${e.cy}`);
    assert.equal(Number.isInteger(e.tx) && Number.isInteger(e.ty), true, 'rounded at scale 1');
  }
});

test('A1: during a zoom the translation is not rounded (no sawtooth); at scale 1 it is', () => {
  const zoomed = eyeFrom({ x: 640.37, y: 360.11, zoom: 1.0123, rot: 0 }, 1280, 720, true);
  assert.equal(Number.isInteger(zoomed.tx), false);
  const still = eyeFrom({ x: 640.37, y: 360.11, zoom: 1, rot: 0 }, 1280, 720, true);
  assert.equal(Number.isInteger(still.tx), true);
  const unsnapped = eyeFrom({ x: 640.37, y: 360.11, zoom: 1, rot: 0 }, 1280, 720, false);
  assert.equal(Number.isInteger(unsnapped.tx), false);
});

test('projection: the page maps 1:1, raised surfaces scale about the eye, recesses the other way', () => {
  const e = eyeFrom({ x: 640, y: 360, zoom: 1, rot: 0 }, 1280, 720, false);
  assert.equal(kOf(0), 1);
  assert.deepEqual([proj(e, 100, 200, 0).x, proj(e, 100, 200, 0).y], [100, 200]);
  const up = proj(e, 100, 200, 30);
  assert.ok(Math.abs(up.k - defaultEyeConfig.D / (defaultEyeConfig.D - 30)) < 1e-12);
  assert.ok(Math.abs(up.x - (e.ex + (100 - e.ex) * up.k)) < 1e-9);
  assert.ok(kOf(-20) < 1);
  // inverse along x for a fixed eye
  const x = holdX(e.ex, 500, -12);
  assert.ok(Math.abs(e.ex + (x - e.ex) * kOf(-12) - 500) < 1e-9);
  const s = toScreen(e, { x: 640, y: 360 });
  assert.ok(Math.abs(s.x - 640) < 1e-9 && Math.abs(s.y - 360) < 1e-9);
});

test('T20: canvas rects are rounded outwards to integers', () => {
  const r = integerRect({ x: 100.4, y: 60.7, w: 505.24, h: 120.3 });
  for (const v of [r.x, r.y, r.w, r.h]) assert.equal(Number.isInteger(v), true);
  assert.ok(r.x <= 100.4 && r.y <= 60.7 && r.x + r.w >= 100.4 + 505.24 && r.y + r.h >= 60.7 + 120.3);
  assert.deepEqual(integerRect({ x: 3, y: 4, w: 0, h: 0 }), { x: 3, y: 4, w: 1, h: 1 });
});

test('visibleArea is zero for a rect that is off screen', () => {
  const e = eyeFrom({ x: 640, y: 360, zoom: 1, rot: 0 }, 1280, 720, false);
  assert.ok(visibleArea(e, { x: 0, y: 0, w: 100, h: 100 }) > 0);
  assert.equal(visibleArea(e, { x: 5000, y: 5000, w: 100, h: 100 }), 0);
});

test('X6: the stage canvas has sRGB output and no tone mapping; every helper material opts out of tone mapping', () => {
  assert.equal(STAGE_COLOR.outputColorSpace, THREE.SRGBColorSpace);
  assert.equal(STAGE_COLOR.toneMapping, THREE.NoToneMapping);
  const mats: THREE.Material[] = [paperMat('#336699'), shadowMat('10,20,30'), shadowMat('10,20,30', '#ffffff'), occluderMat(), flatMaterial('#336699'), inkLineMaterial('#111111'), toonMaterial('#336699')];
  for (const m of mats) assert.equal(m.toneMapped, false, m.type);
});

test('casters: at most four are used and the opening flag is set', () => {
  const m = shadowMat('0,0,0');
  const c = { x0: 0, y0: 0, x1: 10, y1: 10, z: 5 };
  setCasters(m, 3, [c, c, c, c, c], { opening: true, alpha: 0.3 });
  assert.equal(m.uniforms.uN.value, 4);
  assert.equal(m.uniforms.uOpening.value, 1);
  assert.equal(m.uniforms.uA.value, 0.3);
  assert.equal(m.uniforms.uZ.value, 3);
});
