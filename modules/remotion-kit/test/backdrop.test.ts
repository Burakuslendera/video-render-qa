import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  BACKDROP_GLSL_PROVENANCE,
  BACKDROP_GOBOS,
  BACKDROP_GRAIN_SOURCES,
  BACKDROP_MODES,
  BACKDROP_PARAMS,
  BACKDROP_RECIPE_SCHEMA,
  BACKDROP_RIGS,
  BACKDROP_STOCKS,
  BACKDROP_UNDERTONES,
  BACKDROP_UNIFORM_NAMES,
  assertBackdropBufferSize,
  backdropFragmentShader,
  backdropShaderDefines,
  backdropOptionI18nKey,
  backdropParamI18nKey,
  backdropUniforms,
  checkBackdropRecipe,
  resolveBackdropRecipe,
  type BackdropRecipeInput,
} from '../src/backdrop/index.js';
import { GOBOS, MODES, RIGS, STOCKS, UNDERTONE_KEYS, hashU32 } from '../src/backdrop/core/render.js';
import { COMMON_GLSL } from '../src/backdrop/glsl/common.js';
import { PLASTER_FRAG } from '../src/backdrop/glsl/plaster.js';
import { normalizeRecipe } from '../src/backdrop/core/render.js';
import { VERTEX_GLSL } from '../src/backdrop/glsl/vertex.js';
import { validateShaderBackdropRecipe, assertShaderBackdropRecipe, loadShaderBackdropSchema } from '../schema/validate.mjs';
import { probeRecipe } from './compositions/BackdropProbes.js';

const kitRoot = path.resolve(import.meta.dirname, '..');
/** The smallest valid recipe: required blocks only, every optional key left to its default. */
const base: BackdropRecipeInput = {
  schemaVersion: 1,
  mode: 'plaster',
  seed: 1,
  color: { base: { palette: ['#1a3650', '#3b6688', '#719cbb'], second: '#4a6f8a' }, pigment: {} },
  texture: {},
  light: {},
  film: {},
  motion: {},
};
const at = { frame: 0, fps: 30, width: 1920, height: 1080 };
const drop = (o: unknown) => JSON.parse(JSON.stringify(o)); // removes `undefined` keys the way a JSON file would
const withPath = (o: unknown, p: string, v: unknown): BackdropRecipeInput => {
  const r = drop(o);
  const keys = p.split('.');
  let node = r;
  for (const k of keys.slice(0, -1)) node = node[k] ??= {};
  if (v === undefined) delete node[keys.at(-1)!];
  else node[keys.at(-1)!] = v;
  return r;
};

// ---- recipe: schema (Node) and browser checker agree -------------------------------------------------------------

const full: BackdropRecipeInput = {
  schemaVersion: 1,
  generator: 'generator@1',
  mode: 'risograph',
  name: 'every key',
  presetId: 'cobalt_sand',
  seed: 4294967295,
  color: {
    base: { palette: ['#E8E4D6', '#1c46b4', '#2a3c9a'], second: '#c2405a' },
    pigment: { hue: -180, sat: 1.8, val: 0.4, undertone: 'copper', undertoneAmount: 1, mixSeed: 12 },
    resolved: { palette: ['#e8e4d6', '#1c46b4', '#2a3c9a'], second: '#c2405a' },
  },
  texture: { scale: 3, detail: 1, p1: 0, p2: 2, p3: 1, p4: 0.3, p5: 90, subStyle: 3, frameStyle: 0 },
  light: { rig: 'graze', exposure: 1.6, contrast: 1, temperatureK: 2700, haze: 1, anchor: { x: 0, y: 1 }, gobo: { type: 'prism', strength: 1, size: 2.5, softness: 0 }, dust: true },
  film: { stock: '8mm', grain: { amount: 1, source: 'generator' }, halation: 1, vignette: 0 },
  motion: { speed: 1.5, breath: { enabled: false, amount: 0.15, periodSec: 30 } },
  output: { width: 3840, height: 2160, fps: 30 },
};

const validCases: [string, unknown][] = [
  ['required blocks only', base],
  ['every key at a range edge', full],
  ['plaster trowel angle 180', withPath(base, 'texture.p5', 180)],
  ['null presetId, anchor and mixSeed', withPath(withPath(withPath(base, 'presetId', null), 'light.anchor', null), 'color.pigment.mixSeed', null)],
  ['unknown keys are kept (the contract only grows)', withPath(withPath(base, 'futureKey', { a: 1 }), 'light.futureLight', 2)],
  ['grain source engine', withPath(base, 'film.grain.source', 'engine')],
  ['CRT block, every key', withPath(base, 'crt', { enabled: true, enabledBy: 'preset', scanlines: 1, lines: 1080, mask: 'shadow', maskStrength: 0, curvature: 1, edge: 0, bloom: 1, convergence: 2, flicker: 1, roll: 1 })],
  ['CRT block off with null enabledBy', withPath(base, 'crt', { enabled: false, enabledBy: null })],
  ['plaster subStyle 1', withPath(base, 'texture.subStyle', 1)],
  ['risograph fluid block', withPath(withPath(base, 'mode', 'risograph'), 'texture.fluid', { enabled: true, speed: 1, curlScale: 0, viscosity: 1, mergeSplit: 0 })],
  ['split clocks at the range edges', withPath(withPath(base, 'motion.textureSpeed', 0), 'motion.lightSpeed', 4)],
  // a recipe from a newer contract with additive blocks (for example a display treatment) still validates; v1 ignores them
  ['additive block of a newer contract', withPath(withPath(base, 'display', { crt: { enabled: true, scanlines: 0.4 } }), 'film.futureKnob', 0.2)],
  ...BACKDROP_MODES.flatMap((m): [string, unknown][] => [
    [`probe recipe ${m}`, probeRecipe(m)],
    [`probe recipe ${m}, engine grain`, probeRecipe(m, 'engine')],
  ]),
];

const invalidCases: [string, unknown, RegExp][] = [
  ['missing seed', withPath(base, 'seed', undefined), /\/seed: required/],
  ['missing motion block', withPath(base, 'motion', undefined), /\/motion: required/],
  ['schemaVersion 2', withPath(base, 'schemaVersion', 2), /\/schemaVersion/],
  ['unknown mode', withPath(base, 'mode', 'marble'), /\/mode/],
  ['two palette colours', withPath(base, 'color.base.palette', ['#111111', '#222222']), /\/color\/base\/palette/],
  ['four palette colours', withPath(base, 'color.base.palette', ['#111111', '#222222', '#333333', '#444444']), /\/color\/base\/palette/],
  ['short hex colour', withPath(base, 'color.base.palette', ['#123', '#222222', '#333333']), /\/color\/base\/palette\/0/],
  ['named second colour', withPath(base, 'color.base.second', 'red'), /\/color\/base\/second/],
  ['negative seed', withPath(base, 'seed', -1), /\/seed/],
  ['fractional seed', withPath(base, 'seed', 1.5), /\/seed/],
  ['seed above 2^32-1', withPath(base, 'seed', 4294967296), /\/seed/],
  ['undertone display word instead of id', withPath(base, 'color.pigment.undertone', 'Clay'), /\/color\/pigment\/undertone/],
  ['sat above 1.8', withPath(base, 'color.pigment.sat', 2), /\/color\/pigment\/sat/],
  ['p2 above 1 outside risograph', withPath(base, 'texture.p2', 1.5), /\/texture\/p2/],
  ['p5 above 90 for risograph', withPath(withPath(base, 'mode', 'risograph'), 'texture.p5', 120), /\/texture\/p5/],
  ['fractional subStyle', withPath(base, 'texture.subStyle', 0.5), /\/texture\/subStyle/],
  ['rig as a number', withPath(base, 'light.rig', 2), /\/light\/rig/],
  ['temperature below range', withPath(base, 'light.temperatureK', 1000), /\/light\/temperatureK/],
  ['anchor without y', withPath(base, 'light.anchor', { x: 0.5 }), /\/light\/anchor\/y: required/],
  ['anchor outside 0..1', withPath(base, 'light.anchor', { x: 1.2, y: 0.5 }), /\/light\/anchor\/x/],
  ['gobo type as a number', withPath(base, 'light.gobo.type', 3), /\/light\/gobo\/type/],
  ['dust not boolean', withPath(base, 'light.dust', 1), /\/light\/dust/],
  ['film stock as a number', withPath(base, 'film.stock', 35), /\/film\/stock/],
  ['grain source unknown', withPath(base, 'film.grain.source', 'both'), /\/film\/grain\/source/],
  ['speed above 1.5', withPath(base, 'motion.speed', 2), /\/motion\/speed/],
  ['breath amount above 0.15', withPath(base, 'motion.breath.amount', 0.2), /\/motion\/breath\/amount/],
  ['breath period below 2 s', withPath(base, 'motion.breath.periodSec', 1), /\/motion\/breath\/periodSec/],
  ['textureSpeed above 4', withPath(base, 'motion.textureSpeed', 4.5), /\/motion\/textureSpeed/],
  ['negative lightSpeed', withPath(base, 'motion.lightSpeed', -0.1), /\/motion\/lightSpeed/],
  ['textureSpeed as a string', withPath(base, 'motion.textureSpeed', '0'), /\/motion\/textureSpeed/],
  ['fluid speed above 1', withPath(base, 'texture.fluid', { speed: 2 }), /\/texture\/fluid\/speed/],
  ['CRT lines below 120', withPath(base, 'crt.lines', 60), /\/crt\/lines/],
  ['CRT mask unknown', withPath(base, 'crt.mask', 'trinitron'), /\/crt\/mask/],
  ['CRT enabledBy unknown', withPath(base, 'crt.enabledBy', 'ai'), /\/crt\/enabledBy/],
  ['not an object', [base], /expected object/],
];

for (const [name, r] of validCases) {
  test(`backdrop recipe valid (schema + checker): ${name}`, () => {
    assert.deepEqual(validateShaderBackdropRecipe(drop(r)).errors, []);
    assert.deepEqual(checkBackdropRecipe(drop(r)).errors, []);
  });
}
for (const [name, r, re] of invalidCases) {
  test(`backdrop recipe rejected (schema + checker): ${name}`, () => {
    const s = validateShaderBackdropRecipe(r);
    const c = checkBackdropRecipe(r);
    assert.equal(s.ok, false, 'schema validator accepted it');
    assert.equal(c.ok, false, 'browser checker accepted it');
    assert.ok(s.errors.some((e) => re.test(e)), `schema errors ${JSON.stringify(s.errors)} do not name ${re}`);
    assert.deepEqual(c.errors, s.errors, 'both validators must report the same errors');
  });
}

test('backdrop recipe: assert helpers throw with the error list', () => {
  assert.throws(() => assertShaderBackdropRecipe(withPath(base, 'seed', -1)), /\/seed/);
  assert.throws(() => resolveBackdropRecipe(withPath(base, 'seed', -1) as BackdropRecipeInput), /\/seed/);
  assert.equal(assertShaderBackdropRecipe(base), base);
});

test('backdrop recipe: the bundled schema object equals schema/shader-backdrop-recipe.schema.json', () => {
  assert.deepEqual(BACKDROP_RECIPE_SCHEMA, loadShaderBackdropSchema());
});

test('backdrop recipe: kit enums equal the schema enums and the render core lists', () => {
  const p = loadShaderBackdropSchema() as any;
  assert.deepEqual([...BACKDROP_MODES], p.properties.mode.enum);
  assert.deepEqual([...BACKDROP_MODES], MODES);
  assert.deepEqual([...BACKDROP_RIGS], p.properties.light.properties.rig.enum);
  assert.deepEqual([...BACKDROP_RIGS], RIGS);
  assert.deepEqual([...BACKDROP_GOBOS], p.properties.light.properties.gobo.properties.type.enum);
  assert.deepEqual([...BACKDROP_GOBOS], GOBOS);
  assert.deepEqual([...BACKDROP_STOCKS], p.properties.film.properties.stock.enum);
  assert.deepEqual([...BACKDROP_STOCKS], STOCKS);
  assert.deepEqual([...BACKDROP_UNDERTONES], p.properties.color.properties.pigment.properties.undertone.enum);
  assert.deepEqual([...BACKDROP_UNDERTONES], UNDERTONE_KEYS);
  assert.deepEqual([...BACKDROP_GRAIN_SOURCES].sort(), [...p.properties.film.properties.grain.properties.source.enum].sort());
  assert.equal(p.properties.film.properties.grain.properties.source.default, 'engine');
});

test('backdrop recipe: resolve fills the defaults, grain source defaults to engine, explicit generator is kept', () => {
  const r = resolveBackdropRecipe(base) as any;
  assert.equal(r.film.grain.source, 'engine');
  assert.equal(r.film.grain.amount, 0.22);
  assert.equal(r.texture.scale, 1);
  assert.equal(r.light.rig, 'softbox');
  assert.equal(r.light.anchor, null);
  assert.equal(r.motion.speed, 0.15);
  assert.equal(r.motion.breath.enabled, true);
  assert.equal((resolveBackdropRecipe(withPath(base, 'film.grain.source', 'generator') as BackdropRecipeInput) as any).film.grain.source, 'generator');
  assert.equal(resolveBackdropRecipe(r), r, 'a resolved recipe passes through');
});

test('backdrop recipe: the plaster look defaults to marmorino (subStyle 1), an explicit 0 keeps the original look, other modes default to 0', () => {
  const texture = (r: unknown) => (r as { texture: { subStyle: number } }).texture.subStyle;
  const { subStyle: _drop, ...tex } = (base as { texture: Record<string, unknown> }).texture;
  const unpinned = (mode: string) => ({ ...base, mode, texture: tex }) as unknown as BackdropRecipeInput;
  assert.equal(texture(resolveBackdropRecipe(unpinned('plaster'))), 1, 'plaster without subStyle');
  assert.equal(texture(resolveBackdropRecipe(withPath(unpinned('plaster'), 'texture.subStyle', 0) as BackdropRecipeInput)), 0, 'plaster with an explicit 0');
  assert.equal(texture(resolveBackdropRecipe(withPath(unpinned('plaster'), 'texture.subStyle', 1) as BackdropRecipeInput)), 1);
  for (const mode of ['grid', 'topo', 'linen', 'glass', 'risograph']) assert.equal(texture(resolveBackdropRecipe(unpinned(mode))), 0, `${mode} without subStyle`);
  // the schema says the same: the plaster branch of the schema defaults subStyle to 1, the property default stays 0
  const schema = loadShaderBackdropSchema() as any;
  assert.equal(schema.properties.texture.properties.subStyle.default, 0);
  assert.equal(schema.allOf[0].if.properties.mode.const, 'plaster');
  assert.equal(schema.allOf[0].then.properties.texture.properties.subStyle.default, 1);
});

test('backdrop recipe: English undertone ids reach the core unchanged; other ids are rejected', () => {
  for (const u of BACKDROP_UNDERTONES) {
    const r = resolveBackdropRecipe(withPath(base, 'color.pigment.undertone', u)) as any;
    assert.equal(r.color.pigment.undertone, u);
  }
  assert.equal(checkBackdropRecipe(withPath(base, 'color.pigment.undertone', 'legacy_id')).ok, false);
});

// ---- uniform mapping (contract section 5, computed by the core packUniforms) --------------------------------------

test('backdrop uniforms: time = frame / fps * speed, size and scale in u_resTime, pure', () => {
  const r = resolveBackdropRecipe(withPath(withPath(base, 'motion.speed', 0.4), 'texture.scale', 1.5) as BackdropRecipeInput);
  for (const [frame, fps] of [[0, 30], [45, 30], [45, 60], [1800, 24]]) {
    const u = backdropUniforms(r, { frame, fps, width: 1280, height: 720 });
    assert.deepEqual(u.u_resTime, [1280, 720, (frame / fps) * 0.4, 1.5]);
  }
  assert.deepEqual(backdropUniforms(r, { ...at, frame: 77 }), backdropUniforms(r, { ...at, frame: 77 }));
});

test('backdrop uniforms: every uniform has the component count common.glsl declares', () => {
  const u = backdropUniforms(resolveBackdropRecipe(full), at);
  // contract v1 names; a newer contract may append more (additive), never drop these
  for (const n of ['u_resTime', 'u_col1', 'u_col2', 'u_col3', 'u_col4', 'u_modP', 'u_modP2', 'u_light', 'u_lightP', 'u_lightTint', 'u_goboP', 'u_filmP', 'u_fxP']) {
    assert.ok(BACKDROP_UNIFORM_NAMES.includes(n), `core lacks ${n}`);
  }
  assert.deepEqual(Object.keys(u).sort(), [...BACKDROP_UNIFORM_NAMES].sort(), 'packUniforms packs exactly the listed names');
  for (const n of BACKDROP_UNIFORM_NAMES) {
    const m = new RegExp(`uniform (float|vec[234]) ${n};`).exec(COMMON_GLSL);
    assert.ok(m, `common.glsl does not declare ${n}`);
    assert.equal(u[n].length, m[1] === 'float' ? 1 : Number(m[1].slice(3)), n);
    assert.ok(u[n].every(Number.isFinite), `${n} has a non-finite component`);
  }
});

test('backdrop uniforms: engine grain draws no shader grain; the grain seed is hashU32(seed, frame) either way', () => {
  for (const source of ['engine', 'generator'] as const) {
    const r = resolveBackdropRecipe(withPath(withPath(withPath(base, 'seed', 9), 'film.grain.amount', 0.3), 'film.grain.source', source) as BackdropRecipeInput);
    const seeds = new Set<number>();
    for (let f = 0; f < 200; f++) {
      const u = backdropUniforms(r, { ...at, frame: f });
      assert.equal(u.u_filmP[1], source === 'engine' ? 0 : 0.3);
      assert.equal(u.u_filmP[3], (hashU32(9, f) & 65535) / 65536);
      seeds.add(u.u_filmP[3]);
    }
    assert.ok(seeds.size > 195, 'the grain seed must change from frame to frame');
  }
});

test('backdrop uniforms: texture seed from the recipe seed only, constant over frames', () => {
  const r = resolveBackdropRecipe(withPath(base, 'seed', 1234) as BackdropRecipeInput);
  const want = (hashU32(1234, 0x7e5eed) & 1023) / 1024;
  for (const f of [0, 1, 99, 5000]) assert.equal(backdropUniforms(r, { ...at, frame: f }).u_modP2[3], want);
});

test('backdrop uniforms: breathing light is amount * sin(2 pi * seconds / period), 0 when disabled', () => {
  const on = resolveBackdropRecipe(withPath(base, 'motion.breath', { enabled: true, amount: 0.1, periodSec: 4 }) as BackdropRecipeInput);
  for (const f of [0, 15, 30, 61]) assert.equal(backdropUniforms(on, { ...at, frame: f }).u_fxP[1], 0.1 * Math.sin((2 * Math.PI * (f / 30)) / 4));
  const off = resolveBackdropRecipe(withPath(base, 'motion.breath', { enabled: false, amount: 0.1 }) as BackdropRecipeInput);
  assert.equal(backdropUniforms(off, { ...at, frame: 15 }).u_fxP[1], 0);
});

test('backdrop uniforms: light, gobo, film, mode code and anchor mapping', () => {
  const r = resolveBackdropRecipe(full);
  const u = backdropUniforms(r, at);
  assert.deepEqual(u.u_light, [3, 0, 1, 1]);
  assert.deepEqual(u.u_lightP, [1.6, 1, 1, 0]);
  assert.deepEqual(u.u_goboP, [5, 1, 2.5, 0]);
  assert.deepEqual(u.u_filmP.slice(0, 3), [1, 1, 1]);
  assert.deepEqual(u.u_modP, [0, 2, 1, 3]);
  assert.deepEqual(u.u_modP2.slice(0, 3), [0.3, 90, 1]);
  assert.equal(u.u_fxP[0], 1);
  const grid = resolveBackdropRecipe(withPath(withPath(withPath(base, 'mode', 'grid'), 'texture.subStyle', 4), 'texture.frameStyle', 2) as BackdropRecipeInput);
  assert.equal(backdropUniforms(grid, at).u_modP[3], 42);
  assert.deepEqual(backdropUniforms(resolveBackdropRecipe(base), at).u_light.slice(1), [0.5, 0.5, 0], 'no anchor: the rig path, mix 0');
});

test('backdrop uniforms: neutral pigment keeps the colours, 5400 K is a neutral tint', () => {
  const u = backdropUniforms(resolveBackdropRecipe(withPath(base, 'color.base', { palette: ['#ff0000', '#00ff80', '#0000ff'], second: '#808080' }) as BackdropRecipeInput), at);
  const near = (a: number[], b: number[]) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-6, `${a} != ${b}`));
  near(u.u_col1, [1, 0, 0]);
  near(u.u_col2, [0, 1, 128 / 255]);
  near(u.u_col3, [0, 0, 1]);
  near(u.u_col4, [128 / 255, 128 / 255, 128 / 255]);
  for (const c of u.u_lightTint) assert.ok(Math.abs(c - 1) < 0.02, `5400 K tint ${u.u_lightTint} is not neutral`);
});

test('backdrop uniforms: CRT is off without the block and when disabled (zero CRT uniforms), on only when enabled', () => {
  const crtNames = BACKDROP_UNIFORM_NAMES.filter((n) => n.startsWith('u_crt'));
  assert.deepEqual(crtNames, ['u_crtA', 'u_crtB']);
  const zero = (r: BackdropRecipeInput) => {
    const u = backdropUniforms(resolveBackdropRecipe(r), { ...at, frame: 40 });
    return crtNames.every((n) => u[n].every((v) => v === 0)) && u.u_fxP[3] === 0;
  };
  assert.ok(zero(base), 'no crt block');
  assert.ok(zero(withPath(base, 'crt', { enabled: false, scanlines: 1 })), 'crt disabled');
  assert.ok(!zero(withPath(base, 'crt', { enabled: true })), 'crt enabled must set the CRT uniforms');
  const off = backdropUniforms(resolveBackdropRecipe(base), { ...at, frame: 40 });
  const offExplicit = backdropUniforms(resolveBackdropRecipe(withPath(base, 'crt', { enabled: false })), { ...at, frame: 40 });
  assert.deepEqual(offExplicit, off, 'a disabled CRT block changes nothing');
});

test('backdrop uniforms: risograph fluid motion is off unless enabled, and only for risograph', () => {
  const fluid = (r: BackdropRecipeInput) => backdropUniforms(resolveBackdropRecipe(r), { ...at, frame: 40 }).u_fluidP;
  const riso = withPath(base, 'mode', 'risograph');
  assert.deepEqual(fluid(riso), [0, 0, 0, 0]);
  assert.deepEqual(fluid(withPath(riso, 'texture.fluid', { enabled: false, speed: 1 })), [0, 0, 0, 0]);
  assert.ok(fluid(withPath(riso, 'texture.fluid', { enabled: true })).some((v) => v !== 0));
  assert.deepEqual(fluid(withPath(base, 'texture.fluid', { enabled: true })), [0, 0, 0, 0], 'plaster ignores the fluid block');
});

// ---- split clocks (contract section 14): texture time and light time ------------------------------------------------

test('backdrop uniforms: split clocks, texture time = base * textureSpeed, light time = base * lightSpeed; absent = the single clock', () => {
  const single = withPath(base, 'motion.speed', 0.4);
  const r0 = resolveBackdropRecipe(single);
  // a recipe without the fields normalises to the same object as before (no default keys are written out)
  assert.ok(!('textureSpeed' in r0.motion) && !('lightSpeed' in r0.motion), 'absent fields must stay absent');
  assert.deepEqual(normalizeRecipe(drop(single)).motion, { speed: 0.4, breath: { enabled: true, amount: 0.04, periodSec: 9 } });
  const ones = resolveBackdropRecipe(withPath(withPath(single, 'motion.textureSpeed', 1), 'motion.lightSpeed', 1));
  const calm = resolveBackdropRecipe(withPath(single, 'motion.textureSpeed', 0));
  const still = resolveBackdropRecipe(withPath(withPath(single, 'motion.lightSpeed', 0), 'motion.textureSpeed', 0.25));
  for (const [frame, fps] of [[0, 30], [45, 30], [45, 60], [1800, 24], [7, 29.97]]) {
    const f = { ...at, frame, fps };
    const u0 = backdropUniforms(r0, f);
    const baseClock = (frame / fps) * 0.4;
    // absent fields: both clocks are the old single clock, bit for bit
    assert.equal(u0.u_resTime[2], baseClock);
    assert.deepEqual(u0.u_lightTime, [baseClock]);
    assert.deepEqual(backdropUniforms(ones, f), u0, 'explicit 1 and 1 give the uniforms of a recipe without the fields');
    // textureSpeed 0: the texture clock stops, the light clock and every other uniform are those of the single-clock recipe
    const uc = backdropUniforms(calm, f);
    assert.equal(uc.u_resTime[2], 0);
    assert.deepEqual(uc.u_lightTime, u0.u_lightTime, 'the light keeps the frame clock');
    assert.deepEqual({ ...uc, u_resTime: u0.u_resTime }, u0, 'only the texture time differs');
    // lightSpeed 0 with a slow texture
    const us = backdropUniforms(still, f);
    assert.deepEqual(us.u_lightTime, [0]);
    assert.equal(us.u_resTime[2], baseClock * 0.25);
  }
  // breathing and the CRT hum bar follow frame time, not either clock
  const crt = { enabled: true, roll: 1 };
  const a = backdropUniforms(resolveBackdropRecipe(withPath(single, 'crt', crt)), { ...at, frame: 50 });
  const b = backdropUniforms(resolveBackdropRecipe(withPath(withPath(withPath(single, 'crt', crt), 'motion.textureSpeed', 0), 'motion.lightSpeed', 3)), { ...at, frame: 50 });
  assert.deepEqual(b.u_fxP, a.u_fxP);
  // the clamp of the core matches the schema range
  const clamped = resolveBackdropRecipe(withPath(single, 'motion.lightSpeed', 4)).motion;
  assert.equal(clamped.lightSpeed, 4);
});

test('backdrop shaders: light drift, gobo sway and dust read the light time, nothing else does', () => {
  const sources = { common: COMMON_GLSL, plaster: PLASTER_FRAG };
  assert.match(COMMON_GLSL, /^uniform float u_lightTime;$/m);
  assert.match(COMMON_GLSL, /lightAnchor\(rig, u_lightTime, F\.hw\)/);
  assert.match(COMMON_GLSL, /goboMask\(F\.rawC, u_lightTime\)/);
  assert.match(COMMON_GLSL, /bokehDust\(F\.rawC, u_lightTime\)/);
  assert.match(PLASTER_FRAG, /lightAnchor\(u_light\.x, u_lightTime, F\.hw\)/);
  for (const [name, src] of Object.entries(sources)) {
    assert.doesNotMatch(src, /(lightAnchor|goboMask|goboShape|bokehDust)\([^;]*\bF\.t\b/, `${name}: a light function still reads the texture time`);
    const reads = src.match(/\bu_lightTime\b/g) ?? [];
    assert.equal(reads.length, name === 'common' ? 4 : 1, `${name}: u_lightTime is read outside the light call sites`);
  }
});

/**
 * GLSL ES 1.00 Appendix A (section 7, "Counting of varyings and uniforms"): variables are packed into a 4-column grid,
 * 4-column ones first, then 2-column ones (columns 0-1, then 2-3), then 3-column ones (columns 0-2), then 1-column ones
 * (column 3 first, then the other free cells). The shader fits the WebGL 1 minimum when it needs at most 16 rows.
 */
function packedRows(decls: string[]): number {
  const rows: boolean[][] = [];
  const free = (r: number, c0: number, n: number) => [...Array(n).keys()].every((k) => !rows[r][c0 + k]);
  const mark = (r: number, c0: number, n: number) => {
    for (let k = 0; k < n; k++) rows[r][c0 + k] = true;
  };
  // first free cell range in the rows used so far, trying the column positions in order; otherwise a new row
  const take = (c0s: number[], n: number) => {
    for (const c0 of c0s) {
      for (let r = 0; r < rows.length; r++) {
        if (free(r, c0, n)) return mark(r, c0, n);
      }
    }
    rows.push([false, false, false, false]);
    mark(rows.length - 1, c0s[0], n);
  };
  const size = (t: string) => (t === 'float' ? 1 : Number(t.slice(3)));
  const order = [4, 2, 3, 1];
  for (const want of order) {
    for (const t of decls.filter((d) => size(d) === want)) {
      if (want === 4) take([0], 4);
      else if (want === 2) take([0, 2], 2);
      else if (want === 3) take([0], 3);
      else take([3, 2, 1, 0], 1);
    }
  }
  return rows.length;
}

test('backdrop uniforms: the 17 uniforms pack into 16 rows (the WebGL 1 minimum); the check rejects one vector more', () => {
  const decls = [...COMMON_GLSL.matchAll(/^uniform (float|vec[234]) (\w+);$/gm)].map((m) => m[1]);
  assert.equal(decls.length, BACKDROP_UNIFORM_NAMES.length);
  assert.deepEqual(decls.filter((d) => d === 'float'), ['float'], 'u_lightTime is the one float');
  assert.equal(packedRows(decls), 16);
  // negative controls: the same counter must reject what does not fit
  assert.equal(packedRows([...decls, 'vec4']), 17, 'a vec4 more needs a 17th row');
  assert.equal(packedRows([...decls, 'vec2']), 17, 'a vec2 more needs a 17th row');
  assert.equal(packedRows([...decls, 'float', 'float', 'float', 'float']), 16, 'four float columns are left');
  assert.equal(packedRows([...decls, 'float', 'float', 'float', 'float', 'float']), 17, 'a fifth float does not fit');
});

test('backdrop uniforms: rejects a negative or fractional frame, a zero fps and a zero size', () => {
  const r = resolveBackdropRecipe(base);
  assert.throws(() => backdropUniforms(r, { ...at, frame: -1 }), /frame/);
  assert.throws(() => backdropUniforms(r, { ...at, frame: 1.5 }), /frame/);
  assert.throws(() => backdropUniforms(r, { ...at, fps: 0 }), /fps/);
  assert.throws(() => backdropUniforms(r, { ...at, width: 0 }), /width/);
});

// ---- parameter metadata for a future panel --------------------------------------------------------------------

test('backdrop params: every entry is a schema leaf with a stable English i18n key, no labels', () => {
  const keys = BACKDROP_PARAMS.map((p) => p.key);
  assert.equal(new Set(keys).size, keys.length, 'keys are unique');
  for (const k of ['mode', 'seed', 'color.pigment.undertone', 'texture.p1', 'light.haze', 'light.gobo.type', 'film.grain.source', 'motion.breath.periodSec']) {
    assert.ok(keys.includes(k), `missing ${k}`);
  }
  for (const k of ['schemaVersion', 'name', 'color.base.palette', 'light.anchor', 'output.width']) assert.ok(!keys.includes(k), `${k} is not a panel parameter`);
  const schema = loadShaderBackdropSchema() as any;
  for (const p of BACKDROP_PARAMS) {
    assert.match(p.i18nKey, /^backdrop\.param\.[a-z][A-Za-z0-9.]*$/, p.key);
    assert.equal(p.i18nKey, `backdrop.param.${p.key}`);
    assert.ok(['number', 'integer', 'boolean', 'enum'].includes(p.type), `${p.key} type ${p.type}`);
    assert.ok(!Object.keys(p).some((k) => /label|title|name/i.test(k)), `${p.key} carries a display string`);
    let node = schema;
    for (const part of p.key.split('.')) node = node.properties[part];
    if (node.$ref) node = { ...schema.definitions[node.$ref.split('/').pop()], ...node };
    if (p.options) assert.deepEqual([...p.options], node.enum, p.key);
    if (p.min !== undefined) assert.equal(p.min, node.minimum, p.key);
    if (p.max !== undefined) assert.equal(p.max, node.maximum, p.key);
  }
  assert.equal(backdropParamI18nKey('texture.p1', 'risograph'), 'backdrop.param.risograph.texture.p1');
  assert.equal(backdropParamI18nKey('light.haze', 'risograph'), 'backdrop.param.light.haze');
  assert.equal(backdropOptionI18nKey('light.gobo.type', 'window'), 'backdrop.option.light.gobo.type.window');
  assert.deepEqual(BACKDROP_PARAMS.find((p) => p.key === 'texture.p2')!.modeMax!.risograph, 2);
});

// A panel that resets a parameter to its default must get the same look the renderer uses: plaster is marmorino (1).
test('BACKDROP_PARAMS gives texture.subStyle the per-mode default of the schema (plaster 1, other modes 0)', () => {
  const sub = BACKDROP_PARAMS.find((p) => p.key === 'texture.subStyle')!;
  assert.equal(sub.default, 0);
  assert.deepEqual(sub.modeDefault, { plaster: 1 });
  const schema = JSON.parse(fs.readFileSync(path.join(import.meta.dirname, '..', 'schema', 'shader-backdrop-recipe.schema.json'), 'utf8'));
  const branch = schema.allOf.find((b: { if: { properties: { mode: { const: string } } } }) => b.if.properties.mode.const === 'plaster');
  assert.equal(branch.then.properties.texture.properties.subStyle.default, sub.modeDefault!.plaster);
  // no other parameter carries a per-mode default
  assert.deepEqual(BACKDROP_PARAMS.filter((p) => p.modeDefault).map((p) => p.key), ['texture.subStyle']);
});

// ---- sources ------------------------------------------------------------------------------------------------------

test('backdrop shaders: every mode compiles from the shared prelude plus one main, and the vertex shader is the quad', () => {
  for (const m of BACKDROP_MODES) {
    const src = backdropFragmentShader(m);
    assert.ok(src.startsWith(COMMON_GLSL), `${m} does not start with common.glsl`);
    assert.equal((src.match(/void main\s*\(\s*\)/g) ?? []).length, 1, `${m}: one main`);
    assert.match(src, /gl_FragColor\s*=/, `${m} writes no colour`);
    assert.doesNotMatch(src, /[^\x00-\x7f]/, `${m} has a non-ASCII character`);
  }
  assert.match(VERTEX_GLSL, /attribute vec2 a_position;/);
});

test('backdrop shaders: generated sources match their recorded sha256 (nobody edited them by hand)', () => {
  const sha = (s: string) => crypto.createHash('sha256').update(s).digest('hex');
  const outputs = BACKDROP_GLSL_PROVENANCE.outputs as Record<string, string>;
  assert.equal(outputs['glsl/common'], sha(COMMON_GLSL));
  assert.equal(outputs['glsl/vertex'], sha(VERTEX_GLSL));
  for (const m of BACKDROP_MODES) assert.equal(outputs[`glsl/${m}`], sha(backdropFragmentShader(m).slice(COMMON_GLSL.length + 1)), m);
  const core = fs.readFileSync(path.join(kitRoot, 'src', 'backdrop', 'core', 'render.ts'), 'utf8').split('\n').slice(3).join('\n');
  assert.equal(outputs['core/render'], sha(core), 'core/render.ts');
});

/** Time APIs, random sources, deferred callbacks and pointer, touch and wheel input: none may reach a backdrop pixel. */
const BANNED_BACKDROP_API =
  /\bMath\s*\.\s*random\s*\(|\bDate\s*\.\s*now\s*\(|\bnew\s+Date\b|\bDate\s*\(|\bperformance\s*\.\s*now\s*\(|\brequestAnimationFrame\s*\(|\brequestIdleCallback\s*\(|\bqueueMicrotask\s*\(|\bsetTimeout\s*\(|\bsetInterval\s*\(|\bcrypto\s*\.\s*getRandomValues\b|\brandomUUID\b|['"](mouse|pointer|touch|wheel)(move|down|up|start|end|cancel)?['"]|\bclientX\b|\bonMouse|\bonPointer|\bonTouch|\bonWheel/;

/**
 * The backdrop is a pure function of its inputs. Guard the sources: no clock, random source, animation-frame or idle
 * callback, microtask, timer, or pointer, touch or wheel event anywhere under src/backdrop (the kit lint bans
 * Math.random everywhere; this adds the rest).
 */
test('backdrop sources use no time API, random source or pointer input', () => {
  const dir = path.join(kitRoot, 'src', 'backdrop');
  const banned = BANNED_BACKDROP_API;
  const files: string[] = [];
  const walk = (d: string) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      if (e.isDirectory()) walk(path.join(d, e.name));
      else files.push(path.join(d, e.name));
    }
  };
  walk(dir);
  assert.ok(files.length >= 15);
  for (const bad of [
    'const t = performance.now();',
    'Date.now()',
    'new Date()',
    'Date()',
    "el.addEventListener('pointermove', f)",
    "el.addEventListener('touchstart', f)",
    "el.addEventListener('wheel', f)",
    'onWheel={f}',
    'onTouchMove={f}',
    'queueMicrotask(() => draw())',
    'requestIdleCallback(draw)',
    'crypto.getRandomValues(new Uint8Array(4))',
    'crypto.randomUUID()',
    'requestAnimationFrame(draw)',
    'setTimeout(draw, 0)',
  ]) assert.ok(banned.test(bad), `the ban list does not catch: ${bad}`);
  for (const fine of ['const updated = candidate(x);', 'gl.getExtension("WEBGL_lose_context")', 'validate(frame)']) assert.ok(!banned.test(fine), `the ban list is too wide: ${fine}`);
  for (const f of files) {
    fs.readFileSync(f, 'utf8').split('\n').forEach((line, i) => {
      assert.ok(!banned.test(line), `${path.relative(kitRoot, f)}:${i + 1} uses a banned API: ${line.trim()}`);
    });
  }
});

test('the surface helpers (grain, chamfer, noise) do not use the shader backdrop', () => {
  for (const f of fs.readdirSync(path.join(kitRoot, 'src', 'surface'))) {
    assert.doesNotMatch(fs.readFileSync(path.join(kitRoot, 'src', 'surface', f), 'utf8'), /backdrop/i, `src/surface/${f} references the backdrop`);
  }
});

test('backdrop shader defines: the specialisation reads the uniform it replaces, and the plain shader has no define', () => {
  const frame = { frame: 3, fps: 30, width: 64, height: 36 };
  const defs = (mode: 'plaster' | 'grid' | 'topo' | 'linen' | 'glass' | 'risograph', texture: Record<string, unknown> = {}, grain: 'engine' | 'generator' = 'generator', opts = {}) => {
    const p = probeRecipe(mode, grain);
    const r = resolveBackdropRecipe({ ...p, texture: { ...p.texture, ...texture } } as BackdropRecipeInput);
    return backdropShaderDefines(r.mode, backdropUniforms(r, frame), opts);
  };
  for (const sub of [0, 1, 2, 3]) assert.ok(defs('risograph', { subStyle: sub }).startsWith(`#define RISO_STYLE ${sub}.0\n`), `risograph sub-style ${sub}`);
  assert.equal(defs('risograph', { subStyle: 0 }), '#define RISO_STYLE 0.0\n#define RISO_FLUID 0.0\n');
  assert.equal(defs('risograph', { subStyle: 0, fluid: { enabled: true, speed: 1 } }), '#define RISO_STYLE 0.0\n#define RISO_FLUID 1.0\n');
  assert.equal(defs('risograph', { subStyle: 1, fluid: { enabled: true, speed: 1 } }), '#define RISO_STYLE 1.0\n', 'only sub-style 0 reads the fluid switch');
  assert.equal(defs('plaster', { subStyle: 0 }), '#define PLASTER_MARM 0\n');
  assert.equal(defs('plaster', { subStyle: 1 }), '#define PLASTER_MARM 1\n');
  for (const m of ['grid', 'topo', 'linen', 'glass'] as const) assert.equal(defs(m), '', m);
  assert.equal(defs('grid', {}, 'engine', { staticDither: true }), '#define STATIC_DITHER\n');
  assert.equal(defs('risograph', { subStyle: 1 }, 'engine', { specialize: false, staticDither: true }), '#define STATIC_DITHER\n');
  assert.equal(defs('plaster', {}, 'generator', { specialize: false }), '');
  // warm light (contract section 13b): the hue-guard program exists only for a tint with red above blue
  const warm = (mode: 'plaster' | 'grid' | 'topo' | 'linen' | 'glass' | 'risograph', temperatureK: number, opts = {}) => {
    const p = probeRecipe(mode, 'generator');
    const r = resolveBackdropRecipe({ ...p, light: { ...p.light, temperatureK } } as BackdropRecipeInput);
    return backdropShaderDefines(r.mode, backdropUniforms(r, frame), opts);
  };
  for (const m of ['grid', 'topo', 'linen', 'glass'] as const) {
    assert.equal(warm(m, 2700), '#define WARM_GUARD\n', `${m} at 2700 K`);
    assert.equal(warm(m, 5400), '', `${m} at 5400 K`);
    assert.equal(warm(m, 8500), '', `${m} at 8500 K`);
  }
  assert.equal(warm('plaster', 2700), '#define PLASTER_MARM 1\n#define WARM_GUARD\n');
  assert.equal(warm('plaster', 2700, { specialize: false }), '#define WARM_GUARD\n', 'the guard is not an optimisation: specialize false keeps it');
  assert.equal(warm('plaster', 5400), '#define PLASTER_MARM 1\n');
  assert.match(backdropFragmentShader('grid', '#define WARM_GUARD\n'), /#ifdef WARM_GUARD/);
  // the defines come before common.glsl; without them the source is the plain contract program
  const withDefs = backdropFragmentShader('risograph', '#define RISO_STYLE 1.0\n');
  assert.ok(withDefs.startsWith('#define RISO_STYLE 1.0\n') && withDefs.includes(COMMON_GLSL));
  assert.ok(backdropFragmentShader('risograph').startsWith(COMMON_GLSL));
  // every specialised switch is guarded by #ifdef in the generated sources, with the uniform path as the fallback
  assert.match(backdropFragmentShader('risograph'), /#ifdef RISO_STYLE\n\s*float style = RISO_STYLE;\n#else\n\s*float style = u_modP\.w;\n#endif/);
  assert.match(backdropFragmentShader('risograph'), /#ifdef RISO_FLUID\n\s*float fluidOn = RISO_FLUID;\n#else\n\s*float fluidOn = step\(1e-5, u_fluidP\.x\);\n#endif/);
  assert.match(backdropFragmentShader('plaster'), /#ifndef PLASTER_MARM\n\s*if \(u_modP\.w > 0\.5\)/);
  assert.match(COMMON_GLSL, /#ifdef STATIC_DITHER\n\s*float ditherSeed = u_modP2\.w;\n#else\n\s*float ditherSeed = u_filmP\.w;\n#endif/);
});

test('backdrop drawing buffer: the size must be the composition size (a mocked clamp is refused)', () => {
  assert.doesNotThrow(() => assertBackdropBufferSize({ drawingBufferWidth: 3840, drawingBufferHeight: 2160 }, 3840, 2160));
  // a browser that clamps an 8192 x 4608 canvas to its limit
  assert.throws(
    () => assertBackdropBufferSize({ drawingBufferWidth: 4096, drawingBufferHeight: 2304 }, 8192, 4608),
    /4096x2304 drawing buffer for the 8192x4608 composition.*stretched/,
  );
  assert.throws(() => assertBackdropBufferSize({ drawingBufferWidth: 1920, drawingBufferHeight: 1079 }, 1920, 1080), /1920x1079/);
});
