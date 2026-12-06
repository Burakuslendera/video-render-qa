import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import * as THREE from 'three';
import { parseMjbxGlb, poseAt, leafWorld, timeAxisProblems, defaultMeshFor, anchorPosition, DEFAULT_LIMBS } from '../src/index.js';

const seg = path.resolve(import.meta.dirname, 'segments');
const load = (clip: string, fps = 30) => {
  const b = fs.readFileSync(path.join(seg, clip, 'body.glb'));
  return parseMjbxGlb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, { fps });
};
const fk = (clip: string) => JSON.parse(fs.readFileSync(path.join(seg, clip, 'fk.json'), 'utf8')) as { names: string[]; pos: number[][][] };

for (const clip of ['jump', 'fall']) {
  test(`K3 pose accuracy (${clip}): every leaf at every sample equals the exporter's FK position under (x,y,z)->(x,z,-y)`, async () => {
    const rig = await load(clip);
    const d = fk(clip);
    assert.equal(rig.samples, d.pos.length);
    let worst = 0;
    for (let i = 0; i < rig.samples; i++) {
      poseAt(rig, i);
      d.names.forEach((name, k) => {
        const w = leafWorld(rig, name);
        const [x, y, z] = d.pos[i][k];
        worst = Math.max(worst, Math.abs(w.x - x), Math.abs(w.y - z), Math.abs(w.z + y));
      });
    }
    assert.ok(worst < 1e-5, `worst leaf error ${worst} m`);
  });

  test(`K3 order independence (${clip}): a pose depends on the index only`, async () => {
    const rig = await load(clip);
    const key = fk(clip).names[0];
    const idx = [rig.samples - 1, 3, 0, 17 % rig.samples, 3];
    const seen = new Map<number, number[]>();
    for (const i of idx) {
      poseAt(rig, i);
      const v = leafWorld(rig, key).toArray();
      const prev = seen.get(i);
      if (prev) assert.deepEqual(v, prev);
      else seen.set(i, v);
    }
  });
}

test('K3 refusals: a wrong frame rate, a fractional or out-of-range index', async () => {
  await assert.rejects(() => load('jump', 24), /fps/);
  await assert.rejects(() => load('jump', 0), /required/);
  const rig = await load('jump');
  assert.throws(() => poseAt(rig, 1.5), /outside/);
  assert.throws(() => poseAt(rig, -1), /outside/);
  assert.throws(() => poseAt(rig, rig.samples), /outside/);
  assert.throws(() => leafWorld(rig, 'nope'), /no leaf/);
});

test('K3 time axis: uniform spacing and rate are checked', () => {
  assert.deepEqual(timeAxisProblems([0, 1 / 30, 2 / 30], 30), []);
  assert.ok(timeAxisProblems([0, 1 / 30, 3 / 30], 30).length > 0);
  assert.ok(timeAxisProblems([0, 1 / 24], 30).length > 0);
  assert.deepEqual(timeAxisProblems([0], 30), ['the glb has 1 sample(s); a rate cannot be cross-checked and a single pose is refused']);
  assert.deepEqual(timeAxisProblems([], 30), ['the glb has 0 sample(s); a rate cannot be cross-checked and a single pose is refused']);
});

test('K3 inPlace: the default rootHome is the origin of the clip frame; it removes the horizontal travel and keeps the height', async () => {
  const rig = await load('jump');
  assert.deepEqual(rig.rootHome.toArray(), [0, 0, 0]);
  const last = rig.samples - 1;
  poseAt(rig, last, 'world');
  const travel = Math.hypot(rig.root.position.x, rig.root.position.y);
  const z = rig.root.position.z;
  assert.ok(travel > 0.001, 'the control needs a clip with horizontal root travel');
  poseAt(rig, last, 'inPlace');
  assert.equal(rig.root.position.x, 0);
  assert.equal(rig.root.position.y, 0);
  assert.equal(rig.root.position.z, z);
});

test('K3 inPlace with a chosen rootHome; hidden leaves get no mesh', async () => {
  const rig = await load('jump');
  rig.rootHome.copy(rig.root.position);
  const last = rig.samples - 1;
  poseAt(rig, last, 'world');
  const h = rig.root.position.z;
  poseAt(rig, last, 'inPlace');
  assert.equal(rig.root.position.x, rig.rootHome.x);
  assert.equal(rig.root.position.y, rig.rootHome.y);
  assert.equal(rig.root.position.z, h);
  assert.equal(defaultMeshFor('racket_face'), null);
  assert.ok(defaultMeshFor('torso'));
});

test('K3 control: comparing without the Z-up to Y-up map is rejected by the same measure', async () => {
  const rig = await load('jump');
  const d = fk('jump');
  poseAt(rig, 30);
  const k = d.names.indexOf('head');
  const w = leafWorld(rig, 'head');
  const [x, y, z] = d.pos[30][k];
  assert.ok(Math.abs(w.y - y) > 0.05 || Math.abs(w.z - z) > 0.05, 'the unmapped comparison would not have been detected');
});

test('K3 (5) a glb without the Z-up to Y-up node fails the same pose measure (control); the fk.json rate is the one the loader accepts', async () => {
  const rig = await load('fall');
  const d = fk('fall');
  const worstError = (): number => {
    let worst = 0;
    for (const i of [0, 20, 40, 60]) {
      poseAt(rig, i);
      d.names.forEach((name, k) => {
        const w = leafWorld(rig, name);
        const [x, y, z] = d.pos[i][k];
        worst = Math.max(worst, Math.abs(w.x - x), Math.abs(w.y - z), Math.abs(w.z + y));
      });
    }
    return worst;
  };
  assert.ok(worstError() < 1e-5);
  let yup: THREE.Object3D | undefined;
  rig.scene.traverse((o) => {
    if (o.name === 'mjbx_yup') yup = o;
  });
  assert.ok(yup, 'the glb carries the mjbx_yup node');
  yup!.quaternion.identity();
  assert.ok(worstError() > 0.5, 'the same glb with the yup node removed must fail the measure');
  const rate = (JSON.parse(fs.readFileSync(path.join(seg, 'fall', 'fk.json'), 'utf8')) as { fps: number[] }).fps[0];
  await assert.rejects(() => load('fall', rate * 2), /fps/);
});

for (const clip of ['jump', 'fall']) {
  test(`K3 anchor (${clip}): anchorPosition puts the root of the chosen sample on the target point for any yaw and scale`, async () => {
    const rig = await load(clip);
    for (const yaw of [0, Math.PI / 2, -0.7]) {
      for (const scale of [1, 140]) {
        const at: [number, number, number] = [640, -581, 12];
        const pos = anchorPosition(rig, 7, { at, yaw, scale });
        const g = new THREE.Group();
        g.position.set(...pos);
        g.scale.setScalar(scale);
        g.rotation.set(0, yaw, 0);
        g.add(rig.scene);
        // pose at the chosen sample again: the helper's own pose must not be what is measured
        poseAt(rig, 7);
        g.updateMatrixWorld(true);
        const w = rig.root.getWorldPosition(new THREE.Vector3());
        assert.ok(Math.abs(w.x - at[0]) < 1e-6 && Math.abs(w.z - at[2]) < 1e-6, `yaw ${yaw} scale ${scale}: root at (${w.x}, ${w.z})`);
        assert.equal(pos[1], at[1]);
        // another sample moves the root (control: the anchor is for sample 7 only)
        poseAt(rig, 30);
        g.updateMatrixWorld(true);
        const w30 = rig.root.getWorldPosition(new THREE.Vector3());
        assert.ok(Math.hypot(w30.x - w.x, w30.z - w.z) > 1e-3 * scale || clip === 'jump', 'the clip moves its root between samples');
        // anchoring again with the rig already parented gives the same answer (it works in the rig's own frame)
        anchorPosition(rig, 7, { at, yaw, scale }).forEach((v, i) => assert.ok(Math.abs(v - pos[i]) < 1e-6));
        // in place: the horizontal root is pinned at rootHome (the origin), and the anchor must account for that
        const posIn = anchorPosition(rig, 7, { at, yaw, scale }, 'inPlace');
        g.position.set(...posIn);
        poseAt(rig, 7, 'inPlace');
        g.updateMatrixWorld(true);
        const wi = rig.root.getWorldPosition(new THREE.Vector3());
        assert.ok(Math.abs(wi.x - at[0]) < 1e-6 && Math.abs(wi.z - at[2]) < 1e-6, `inPlace yaw ${yaw} scale ${scale}: root at (${wi.x}, ${wi.z})`);
        g.remove(rig.scene);
      }
    }
  });
}

test('K3 limbs: every default limb joins two leaves of the rig', async () => {
  const rig = await load('jump');
  for (const [a, b] of DEFAULT_LIMBS) {
    assert.ok(rig.leaves.has(a) && rig.leaves.has(b), `limb ${a} - ${b}`);
  }
});

test('K3 time axis: the rate tolerance is tight (a clip rate 0.01 fps off is refused)', () => {
  const t = [0, 1 / 30, 2 / 30, 3 / 30];
  assert.deepEqual(timeAxisProblems(t, 30), []);
  assert.ok(timeAxisProblems(t, 30.01).length > 0);
  assert.ok(timeAxisProblems(t, 29.99).length > 0);
});
