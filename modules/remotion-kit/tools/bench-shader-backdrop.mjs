#!/usr/bin/env node
// Render cost of ShaderBackdrop: renders the BackdropBench<height> test compositions (120 frames at 30 fps) per mode and
// size, serially (concurrency 1), as PNG sequences, and records the time per frame, the GL adapter the page reports and
// the GPU state from nvidia-smi before and during each run.
//
//   node tools/bench-shader-backdrop.mjs --out DIR [--gl angle] [--flags '{"force_high_performance_gpu":true}']
//        [--modes plaster,grid,topo,linen,glass,risograph] [--sizes 1080,1440,2160] [--frames 120]
//        [--timeout-ms 240000] [--keep risograph-2160] [--tag label]
//
// Defaults are the pinned render profile of this repository (docs/CONFIG.md: `--gl=angle` with
// `{"force_high_performance_gpu":true}`); `--gl default` passes no GL flag. Needs KIT_BROWSER_EXECUTABLE. Frames are written
// to DIR/<tag>/<mode>-<height>/ and deleted after hashing unless named in --keep (for an encode check). DIR must be outside the
// repository. Writes DIR/bench-<tag>.json and prints one line per run. Machine state (power source, power plan, process
// priority) is read and recorded, never changed.
import { spawn, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { bundle } from '@remotion/bundler';
import { renderFrames, selectComposition } from '@remotion/renderer';

const kit = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : dflt;
};
const out = arg('out');
const glArg = arg('gl', 'angle');
const gl = glArg === 'default' ? null : glArg;
const flags = JSON.parse(arg('flags', '{"force_high_performance_gpu":true}'));
const modes = arg('modes', 'plaster,grid,topo,linen,glass,risograph').split(',');
const sizes = arg('sizes', '1080,1440,2160').split(',').map(Number);
const frames = Number(arg('frames', '120'));
const timeoutInMilliseconds = Number(arg('timeout-ms', '240000'));
const keep = new Set((arg('keep', '') || '').split(',').filter(Boolean));
const tag = arg('tag', glArg);
if (!out) {
  console.error('usage: bench-shader-backdrop.mjs --out DIR [--gl angle|default|swangle|vulkan|...] [--modes ...] [--sizes ...]');
  process.exit(2);
}
const browserExecutable = process.env.KIT_BROWSER_EXECUTABLE;
if (!browserExecutable) {
  console.error('KIT_BROWSER_EXECUTABLE is not set (path of a chrome-headless-shell for Remotion)');
  process.exit(2);
}
if (path.resolve(out).startsWith(path.resolve(kit, '..', '..') + path.sep)) {
  console.error('--out must be outside the repository');
  process.exit(2);
}

/**
 * Bench recipes (contract v1): the probe recipes of test/compositions/BackdropProbes.tsx with engine grain (the kit
 * default): gobo, dust, breath, halation and a moving rig light on, so the post process does its full work.
 */
const PALETTE = {
  plaster: ['#1a3650', '#3b6688', '#719cbb', '#4a6f8a'],
  grid: ['#efece4', '#6d8299', '#b85c52', '#6d8299'],
  topo: ['#e7e0d2', '#4a4338', '#d6cbb8', '#4a4338'],
  linen: ['#b5aa9a', '#d6cdc0', '#ebe3d7', '#8f8474'],
  glass: ['#152c42', '#2f5778', '#6d99ba', '#3d6b8c'],
  risograph: ['#e8e4d6', '#1c46b4', '#2a3c9a', '#c2405a'],
};
const SUB = { plaster: [0, 0], grid: [1, 2], topo: [0, 0], linen: [0, 0], glass: [2, 0], risograph: [1, 0] };
const recipe = (mode) => ({
  schemaVersion: 1,
  mode,
  seed: 7,
  color: { base: { palette: PALETTE[mode].slice(0, 3), second: PALETTE[mode][3] }, pigment: { undertone: 'clay', undertoneAmount: 0.3 } },
  texture: { p5: mode === 'risograph' ? 45 : 35, subStyle: SUB[mode][0], frameStyle: SUB[mode][1] },
  light: { rig: 'dual', anchor: null, gobo: { type: 'leaf', strength: 0.5 }, dust: true },
  film: { stock: '16mm', grain: { amount: 0.4, source: 'engine' }, halation: 0.3 },
  motion: { speed: 0.6, breath: { enabled: true, amount: 0.1, periodSec: 3 } },
});

const run = (cmd, args) => {
  const r = spawnSync(cmd, args, { encoding: 'utf8' });
  return r.status === 0 ? r.stdout.trim() : null;
};
const gpuQuery = ['--query-gpu=name,utilization.gpu,memory.used,power.draw,clocks.gr,pstate', '--format=csv,noheader,nounits'];
const gpuNow = () => run('nvidia-smi', gpuQuery);

/** Samples nvidia-smi once per second until stopped; returns the utilisation and memory series. */
function gpuSampler() {
  const samples = [];
  let stopped = false;
  const tick = () => {
    if (stopped) return;
    const p = spawn('nvidia-smi', gpuQuery);
    let s = '';
    p.stdout.on('data', (d) => (s += d));
    p.on('close', () => {
      const f = s.trim().split(',').map((x) => x.trim());
      if (f.length >= 6) samples.push({ util: Number(f[1]), memMb: Number(f[2]), powerW: Number(f[3]), clockMhz: Number(f[4]), pstate: f[5] });
      if (!stopped) setTimeout(tick, 1000);
    });
    p.on('error', () => undefined);
  };
  tick();
  return () => {
    stopped = true;
    return samples;
  };
}

function machine() {
  const m = { platform: process.platform, cpus: os.cpus().length, cpu: os.cpus()[0]?.model, priority: os.getPriority(), priorityNormal: os.getPriority() === os.constants.priority.PRIORITY_NORMAL };
  if (process.platform === 'win32') {
    m.powerPlan = run('powercfg', ['/getactivescheme']);
    const ps = run('powershell', ['-NoProfile', '-Command', '(Get-CimInstance Win32_Battery | Select-Object -First 1 -ExpandProperty BatteryStatus)']);
    m.batteryStatus = ps === null || ps === '' ? 'no battery reported' : Number(ps) === 2 ? 'on AC power (BatteryStatus 2)' : `BatteryStatus ${ps} (not 2: may be on battery)`;
  }
  return m;
}

const git = (a) => run('git', ['-C', kit, ...a]);
const serveUrl = await bundle({
  entryPoint: path.join(kit, 'test', 'compositions', 'index.ts'),
  webpackOverride: (c) => ({ ...c, resolve: { ...c.resolve, extensionAlias: { '.js': ['.tsx', '.ts', '.js'] } } }),
});
const chromiumOptions = { gl, flags };
const record = { tag, gl: glArg, flags, frames, concurrency: 1, imageFormat: 'png', commit: git(['rev-parse', 'HEAD']), dirty: (git(['status', '--porcelain']) ?? '?') !== '', machine: machine(), gpuBefore: gpuNow(), runs: [] };
fs.mkdirSync(out, { recursive: true });

for (const h of sizes) {
  for (const mode of modes) {
    const id = `BackdropBench${h}`;
    const inputProps = { recipe: recipe(mode), control: 'none' };
    const dir = path.join(out, tag, `${mode}-${h}`); // per tag: a later run with another tag never deletes kept frames
    fs.rmSync(dir, { recursive: true, force: true });
    const adapters = new Set();
    const stop = gpuSampler();
    const t0 = performance.now();
    let error = null;
    const perFrameMs = [];
    let startMs = null;
    try {
      const comp = await selectComposition({ serveUrl, id, inputProps, browserExecutable, chromiumOptions, timeoutInMilliseconds });
      const composition = { ...comp, durationInFrames: frames };
      await renderFrames({
        composition,
        serveUrl,
        imageFormat: 'png',
        outputDir: dir,
        concurrency: 1,
        inputProps,
        browserExecutable,
        chromiumOptions,
        timeoutInMilliseconds,
        onBrowserLog: (l) => {
          if (l.text.startsWith('GL_ADAPTER ')) adapters.add(l.text.slice('GL_ADAPTER '.length));
        },
        onStart: () => {
          startMs = performance.now() - t0;
        },
        onFrameUpdate: (_n, _i, ms) => perFrameMs.push(ms),
      });
    } catch (e) {
      error = String(e?.message ?? e).split('\n')[0];
    }
    const totalS = (performance.now() - t0) / 1000;
    const gpu = stop();
    const files = fs.existsSync(dir) ? fs.readdirSync(dir).filter((f) => f.endsWith('.png')).sort() : [];
    const hashes = files.map((f) => crypto.createHash('sha256').update(fs.readFileSync(path.join(dir, f))).digest('hex'));
    if (!keep.has(`${mode}-${h}`)) fs.rmSync(dir, { recursive: true, force: true });
    const steady = perFrameMs.slice(1);
    const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);
    const r = {
      mode,
      size: [Math.round((h * 16) / 9), h],
      frames: files.length,
      error,
      totalS: Math.round(totalS * 100) / 100,
      secondsPerFrame: files.length ? Math.round((totalS / files.length) * 1000) / 1000 : null,
      steadySecondsPerFrame: steady.length ? Math.round(mean(steady)) / 1000 : null,
      firstFrameS: perFrameMs.length ? Math.round(perFrameMs[0]) / 1000 : null,
      startS: startMs === null ? null : Math.round(startMs) / 1000,
      adapters: [...adapters],
      gpu: { samples: gpu.length, utilMean: Math.round(mean(gpu.map((s) => s.util)) ?? 0), utilMax: Math.max(0, ...gpu.map((s) => s.util)), memMaxMb: Math.max(0, ...gpu.map((s) => s.memMb)), powerMaxW: Math.max(0, ...gpu.map((s) => s.powerW)) },
      combinedSha256: crypto.createHash('sha256').update(hashes.join('')).digest('hex'),
      kept: keep.has(`${mode}-${h}`),
    };
    record.runs.push(r);
    console.log(JSON.stringify(r));
  }
}
record.gpuAfter = gpuNow();
fs.writeFileSync(path.join(out, `bench-${tag}.json`), JSON.stringify(record, null, 1) + '\n');
process.exit(record.runs.some((r) => r.error) ? 1 : 0);
