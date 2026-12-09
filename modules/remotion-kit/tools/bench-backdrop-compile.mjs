#!/usr/bin/env node
// First-draw (shader compile and link) time of ShaderBackdrop per mode and variant, with and without the compile-time
// specialisation (contract section 13). One fresh browser per measurement, so no compiler cache is shared between them.
//
//   node tools/bench-backdrop-compile.mjs --out FILE.json [--gl angle] [--flags '{"force_high_performance_gpu":true}']
//        [--repeat 2] [--timeout-ms 240000] [--only plaster/0,risograph/0+fluid] [--plain-repeat 1]
//
// `--gl default` passes no GL flag. Variants: plaster/0 (venetian), plaster/1 (marmorino), grid, topo, linen, glass,
// risograph/0 (sand flow), risograph/0+fluid, risograph/1 (ring), risograph/2 (rectangle), risograph/3 (gradient).
// "plain" is the contract program with every switch left to the uniforms (`specialize: false`); it is measured for the
// plaster and risograph variants only (the other modes have no specialisation). Needs KIT_BROWSER_EXECUTABLE. Writes the
// JSON record and prints one line per measurement. The timing is `performance.now()` around the first `draw` plus a
// 1-pixel `readPixels` (measurement only; the clock never reaches a pixel).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { bundle } from '@remotion/bundler';
import { renderStill, selectComposition } from '@remotion/renderer';

const kit = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : dflt;
};
const out = arg('out');
const glArg = arg('gl', 'angle');
const gl = glArg === 'default' ? null : glArg;
const flags = JSON.parse(arg('flags', '{"force_high_performance_gpu":true}'));
const repeat = Number(arg('repeat', '2'));
const plainRepeat = Number(arg('plain-repeat', '1'));
const timeoutInMilliseconds = Number(arg('timeout-ms', '240000'));
const only = (arg('only', '') || '').split(',').filter(Boolean);
const browserExecutable = process.env.KIT_BROWSER_EXECUTABLE;
if (!out) {
  console.error('usage: bench-backdrop-compile.mjs --out FILE.json [--gl angle|default|vulkan|...] [--repeat N] [--only variant,...]');
  process.exit(2);
}
if (!browserExecutable) {
  console.error('KIT_BROWSER_EXECUTABLE is not set (path of a chrome-headless-shell for Remotion)');
  process.exit(2);
}

const PALETTE = {
  plaster: ['#1a3650', '#3b6688', '#719cbb', '#4a6f8a'],
  grid: ['#efece4', '#6d8299', '#b85c52', '#6d8299'],
  topo: ['#e7e0d2', '#4a4338', '#d6cbb8', '#4a4338'],
  linen: ['#b5aa9a', '#d6cdc0', '#ebe3d7', '#8f8474'],
  glass: ['#152c42', '#2f5778', '#6d99ba', '#3d6b8c'],
  risograph: ['#e8e4d6', '#1c46b4', '#2a3c9a', '#c2405a'],
};
const SUB = { plaster: [0, 0], grid: [1, 2], topo: [0, 0], linen: [0, 0], glass: [2, 0], risograph: [1, 0] };
const recipe = (mode, texture = {}) => ({
  schemaVersion: 1,
  mode,
  seed: 7,
  color: { base: { palette: PALETTE[mode].slice(0, 3), second: PALETTE[mode][3] }, pigment: { undertone: 'clay', undertoneAmount: 0.3 } },
  texture: { p5: mode === 'risograph' ? 45 : 35, subStyle: SUB[mode][0], frameStyle: SUB[mode][1], ...texture },
  light: { rig: 'dual', anchor: null, gobo: { type: 'leaf', strength: 0.5 }, dust: true },
  film: { stock: '16mm', grain: { amount: 0.4, source: 'engine' }, halation: 0.3 },
  motion: { speed: 0.6, breath: { enabled: true, amount: 0.1, periodSec: 3 } },
});
const VARIANTS = [
  ['plaster/0', recipe('plaster', { subStyle: 0 })],
  ['plaster/1', recipe('plaster', { subStyle: 1 })],
  ['grid', recipe('grid')],
  ['topo', recipe('topo')],
  ['linen', recipe('linen')],
  ['glass', recipe('glass')],
  ['risograph/0', recipe('risograph', { subStyle: 0 })],
  ['risograph/0+fluid', recipe('risograph', { subStyle: 0, fluid: { enabled: true, speed: 1 } })],
  ['risograph/1', recipe('risograph', { subStyle: 1 })],
  ['risograph/2', recipe('risograph', { subStyle: 2 })],
  ['risograph/3', recipe('risograph', { subStyle: 3 })],
].filter(([name]) => only.length === 0 || only.includes(name));

const serveUrl = await bundle({
  entryPoint: path.join(kit, 'test', 'compositions', 'index.ts'),
  webpackOverride: (c) => ({ ...c, resolve: { ...c.resolve, extensionAlias: { '.js': ['.tsx', '.ts', '.js'] } } }),
});
const chromiumOptions = { gl, flags };
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-compile-'));
const runs = [];
for (const [name, rec] of VARIANTS) {
  const hasSwitch = name.startsWith('plaster') || name.startsWith('risograph');
  const plan = [];
  for (let i = 0; i < repeat; i++) plan.push(true);
  if (hasSwitch) for (let i = 0; i < plainRepeat; i++) plan.push(false);
  for (const specialize of plan) {
    const inputProps = { recipe: rec, specialize };
    let result = null;
    let error = null;
    const warnings = [];
    try {
      const composition = await selectComposition({ serveUrl, id: 'BackdropTiming', inputProps, browserExecutable, chromiumOptions, timeoutInMilliseconds });
      await renderStill({
        composition,
        serveUrl,
        output: path.join(tmp, 'still.png'),
        inputProps,
        browserExecutable,
        chromiumOptions,
        timeoutInMilliseconds,
        onBrowserLog: (l) => {
          if (l.text.startsWith('probe:')) result = JSON.parse(l.text.slice('probe:'.length));
          else if (l.type === 'warning' && l.text.startsWith('ShaderBackdrop:')) warnings.push(l.text.slice(0, 80));
        },
      });
    } catch (e) {
      error = String(e?.message ?? e).split('\n')[0];
    }
    const r = {
      variant: name,
      specialize,
      adapter: result?.adapter ?? null,
      firstDrawS: result ? Math.round(result.firstDrawMs) / 1000 : null,
      steadyDrawMs: result ? Math.round((result.drawMs.reduce((a, b) => a + b, 0) / result.drawMs.length) * 10) / 10 : null,
      d3d11Warning: warnings.length > 0,
      error,
    };
    runs.push(r);
    console.log(JSON.stringify(r));
  }
}
fs.rmSync(tmp, { recursive: true, force: true });
fs.writeFileSync(out, JSON.stringify({ gl: glArg, flags, runs }, null, 1) + '\n');
process.exit(runs.some((r) => r.error) ? 1 : 0);
