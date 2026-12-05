import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compilePath, createMotion, depthOf, layerTransform, snapTranslate, type Station } from '../src/index.js';

const stations: Station[] = [{ id: 'a', x: 0, y: 0, w: 1920, h: 1080 }];

test('snapTranslate rounds only at scale exactly 1', () => {
  assert.deepEqual(snapTranslate(10.4, -3.6, 1), { tx: 10, ty: -4 });
  assert.deepEqual(snapTranslate(10.4, -3.6, 1.0000001), { tx: 10.4, ty: -3.6 });
  assert.deepEqual(snapTranslate(10.4, -3.6, 0.5), { tx: 10.4, ty: -3.6 });
});

test('K-E5: at zoom 1 the translation is an integer on every frame of a pan', () => {
  const m = createMotion();
  const wide: Station[] = [...stations, { id: 'b', x: 2500, y: 0, w: 1920, h: 1080 }];
  const track = compilePath(wide, [{ to: 'b', at: 0, move: 'pan', ms: 2000 }], 90, m, { onWarn: () => {} });
  for (let f = 0; f <= 90; f++) {
    const t = layerTransform(track.at(f), 1, 1920, 1080, true)!;
    assert.ok(Number.isInteger(t.tx) && Number.isInteger(t.ty), `frame ${f}: ${t.tx},${t.ty}`);
  }
});

test('K-E5: under a 1 -> 1.05 drift zoom over 120 frames the translation keeps the sign of the unrounded one', () => {
  const m = createMotion({ camera: { driftPush: { pctPerSec: 1.25 } } });
  const track = compilePath(stations, [{ hold: 120, drift: 'push', dy: 6 }], 120, m);
  assert.ok(Math.abs(track.at(120).zoom - 1.05) < 1e-9);
  const legacy = (cam: ReturnType<typeof track.at>) => {
    const s = 1 + (cam.zoom - 1);
    return { tx: Math.round(1920 / 2 - cam.x * s), ty: Math.round(1080 / 2 - cam.y * s) };
  };
  let legacyBroken = 0;
  let prevSnap = layerTransform(track.at(0), 1, 1920, 1080, true)!;
  let prevRaw = layerTransform(track.at(0), 1, 1920, 1080, false)!;
  let prevOld = legacy(track.at(0));
  for (let f = 1; f <= 120; f++) {
    const cam = track.at(f);
    const snap = layerTransform(cam, 1, 1920, 1080, true)!;
    const raw = layerTransform(cam, 1, 1920, 1080, false)!;
    const old = legacy(cam);
    for (const [a, b, name] of [
      [snap.tx - prevSnap.tx, raw.tx - prevRaw.tx, 'tx'],
      [snap.ty - prevSnap.ty, raw.ty - prevRaw.ty, 'ty'],
    ] as const) {
      assert.equal(Math.sign(a), Math.sign(b), `frame ${f} ${name}: snapped ${a} vs raw ${b}`);
    }
    // the old rule (always rounded) loses the sign on some frames: that is the sawtooth
    if (Math.sign(old.tx - prevOld.tx) !== Math.sign(raw.tx - prevRaw.tx)) legacyBroken++;
    prevSnap = snap;
    prevRaw = raw;
    prevOld = old;
  }
  assert.ok(legacyBroken > 0, 'the old always-round rule must show the sawtooth on this path');
});

test('layerTransform: hud layers are untransformed, depth factors come from the instance', () => {
  const m = createMotion({ parallax: { far: 0.5 } });
  assert.equal(layerTransform({ x: 0, y: 0, zoom: 1, rot: 0 }, depthOf('hud', m), 100, 100, false), null);
  assert.equal(depthOf('far', m), 0.5);
  const t = layerTransform({ x: 200, y: 100, zoom: 1.2, rot: 0 }, depthOf('far', m), 1000, 600, false)!;
  const s = 1 + 0.2 * 0.5;
  assert.equal(t.scale, s);
  assert.equal(t.tx, 500 - 200 * 0.5 * s);
  assert.equal(t.ty, 300 - 100 * 0.5 * s);
});
