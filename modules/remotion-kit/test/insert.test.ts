import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  INSERT_FRAME_NAME,
  INSERT_PINNED,
  INSERT_SCHEMA,
  insertFrameName,
  insertProblems,
  insertWarnings,
  type InsertManifest,
} from '../src/index.js';

const kit = path.resolve(import.meta.dirname, '..');
const contract = JSON.parse(fs.readFileSync(path.join(kit, 'schema', 'insert-contract.json'), 'utf8'));
const unit: InsertManifest = JSON.parse(fs.readFileSync(path.join(kit, 'test', 'fixtures', 'insert-unit', 'insert.json'), 'utf8'));
const ctx = { fps: 30, durationInFrames: 48 };
const clone = (): Record<string, unknown> => structuredClone(unit) as unknown as Record<string, unknown>;

test('K3 contract: the TypeScript pins equal schema/insert-contract.json', () => {
  assert.equal(INSERT_SCHEMA, contract.schema);
  assert.deepEqual({ ...INSERT_PINNED }, contract.pinned);
  assert.deepEqual({ ...INSERT_FRAME_NAME }, { framePrefix: contract.framePrefix, frameDigits: contract.frameDigits, frameExtension: contract.frameExtension });
});

test('K3 refusals: the unit fixture manifest meets the contract', () => {
  assert.deepEqual(insertProblems(unit, ctx), []);
});

test('K3 refusals: every pinned setting is refused when it deviates (one case per setting)', () => {
  const other: Record<string, unknown> = {
    alpha: 'none', fileFormat: 'OPEN_EXR', colorMode: 'RGB', colorDepth: 16, filmTransparent: false, engine: 'BLENDER_EEVEE',
    device: 'GPU', samples: 64, seed: 8, adaptiveSampling: true, animatedSeed: true, denoise: true, dither: 1,
    temporalBlurOff: false, outputColorManagement: 'OVERRIDE', viewTransform: 'AgX', look: 'AgX - Punchy', exposure: 0.5,
    gamma: 1.1, curveMapping: true, displayDevice: 'Display P3',
  };
  assert.deepEqual(Object.keys(other).sort(), Object.keys(INSERT_PINNED).sort(), 'a refusal case for every pinned key');
  for (const [k, v] of Object.entries(other)) {
    const m = clone();
    m[k] = v;
    const p = insertProblems(m, ctx);
    assert.ok(p.some((x) => x.startsWith(`${k} is`)), `${k}: ${p.join(' | ')}`);
  }
});

test('K3 refusals: fps, frame count, missing manifest, missing field, bad numbers', () => {
  assert.match(insertProblems(unit, { ...ctx, fps: 24 }).join('|'), /manifest fps 30 differs from the composition fps 24/);
  assert.match(insertProblems(unit, { ...ctx, durationInFrames: 47 }).join('|'), /manifest frame count 48 differs from durationInFrames 47/);
  assert.match(insertProblems(undefined, ctx).join('|'), /no manifest/);
  assert.match(insertProblems(null, ctx).join('|'), /no manifest/);
  const noLook = clone();
  delete noLook.look;
  assert.ok(insertProblems(noLook, ctx).includes('missing field look'));
  for (const [k, v] of [['width', 0], ['height', 2.5], ['frames', -1], ['fps', '30']] as const) {
    const m = clone();
    m[k] = v;
    assert.ok(insertProblems(m, ctx).some((x) => x.startsWith(`${k} `)), k);
  }
  const noVer = clone();
  noVer.blender = {};
  assert.ok(insertProblems(noVer, ctx).includes('blender.version is missing'));
  const other = clone();
  other.schema = 'insert3d/2';
  assert.ok(insertProblems(other, ctx)[0].startsWith('schema'));
});

test('K3 refusals: another Blender build is a warning, never a problem', () => {
  assert.deepEqual(insertProblems(unit, { ...ctx, expectBlender: '5.2.4' }), []);
  assert.match(insertWarnings(unit, { ...ctx, expectBlender: '5.2.4' })[0], /5\.3\.0 differs from the pinned build 5\.2\.4/);
  assert.deepEqual(insertWarnings(unit, { ...ctx, expectBlender: unit.blender.version }), []);
});

test('K3 frame names: counted from 0, zero padded, as insert_export.py writes them', () => {
  assert.equal(insertFrameName(unit, 0), 'f000.png');
  assert.equal(insertFrameName(unit, 47), 'f047.png');
  for (let i = 0; i < unit.frames; i++) assert.ok(fs.existsSync(path.join(kit, 'test', 'fixtures', 'insert-unit', insertFrameName(unit, i))), String(i));
  assert.ok(!fs.existsSync(path.join(kit, 'test', 'fixtures', 'insert-unit', insertFrameName(unit, unit.frames))));
});

test('K3 coverage: the manifest reports the covered area per frame (information only, X8)', () => {
  const cov = unit.coverage!;
  assert.equal(cov.perFrame.length, unit.frames);
  assert.ok(cov.maxShare > 0 && cov.maxShare < 1);
  assert.ok(cov.perFrame.every((c) => c.bboxPx !== null));
});
