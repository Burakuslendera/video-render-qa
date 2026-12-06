#!/usr/bin/env node
// Renders the real-physics demo: 2D, the jump as a Blender insert, 2D, the fall as a glTF body, 2D.
//
//   node tools/render-bridge-demo.mjs --out DIR [--runs 2]
//
// Needs KIT_BROWSER_EXECUTABLE (a chrome-headless-shell for Remotion) and ffmpeg on PATH for the video; without ffmpeg
// the frames are still written. Frames go to DIR/run<N>/f<NNNN>.png, serially at Normal priority (3D renders are
// exempt from the one-render-at-a-time rule: the work is on the CPU and the software GL path). The script records the
// GPU state before and after (nvidia-smi, when present), the frame hashes of every run and whether the runs are
// byte-identical, and writes DIR/demo.json (with the git head, whether the tree was dirty, and the process priority read
// from the operating system). Both clips are range-clamped by the mjbx import: the bodies show the clamped pose of a
// recording, not the recording (see docs/3D_INSERTS.md and each segment's chain.json). Keep DIR outside the repository: video files are blocked by leak-guard.
import { spawnSync } from 'node:child_process';
import os from 'node:os';
import crypto from 'node:crypto';
import fs from 'node:fs';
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
const runs = Number(arg('runs', '2'));
if (!out) {
  console.error('usage: render-bridge-demo.mjs --out DIR [--runs N]');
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

const gpu = () => {
  const r = spawnSync('nvidia-smi', ['--query-gpu=name,power.draw,clocks.gr,utilization.gpu,temperature.gpu', '--format=csv,noheader'], { encoding: 'utf8' });
  return r.status === 0 ? r.stdout.trim() : null;
};
const git = (a) => {
  const r = spawnSync('git', a, { cwd: kit, encoding: 'utf8' });
  return r.status === 0 ? r.stdout.trim() : null;
};

// the same public dir as the tests: the jump insert and the fall glb
const pub = path.join(out, '.public');
fs.rmSync(pub, { recursive: true, force: true });
fs.cpSync(path.join(kit, 'test', 'segments', 'jump', 'insert'), path.join(pub, 'jump'), { recursive: true });
fs.mkdirSync(path.join(pub, 'fall'), { recursive: true });
fs.copyFileSync(path.join(kit, 'test', 'segments', 'fall', 'body.glb'), path.join(pub, 'fall', 'body.glb'));

const serveUrl = await bundle({
  entryPoint: path.join(kit, 'test', 'compositions', 'index.ts'),
  publicDir: pub,
  webpackOverride: (c) => ({ ...c, resolve: { ...c.resolve, extensionAlias: { '.js': ['.tsx', '.ts', '.js'] } } }),
});
const id = 'Bridge2D3D-both';
const composition = await selectComposition({ serveUrl, id, inputProps: {}, browserExecutable });

const record = { composition: id, frames: composition.durationInFrames, fps: composition.fps, size: [composition.width, composition.height], priority: { value: os.getPriority(), normal: os.getPriority() === os.constants.priority.PRIORITY_NORMAL },
  dirty: (git(['status', '--porcelain']) ?? '?') !== '',
  caveat: 'the glTF body and the Blender insert show the range-clamped pose of the recordings (mjbx import, gate IP03), not the recordings; see each segment chain.json', gpuBefore: gpu(), runs: [], commit: git(['rev-parse', 'HEAD']) };
const t0 = Date.now();
for (let r = 1; r <= runs; r++) {
  const dir = path.join(out, `run${r}`);
  fs.rmSync(dir, { recursive: true, force: true });
  const tmp = `${dir}.tmp`;
  fs.rmSync(tmp, { recursive: true, force: true });
  const s = Date.now();
  await renderFrames({ composition, serveUrl, imageFormat: 'png', outputDir: tmp, concurrency: 1, inputProps: {}, browserExecutable, onStart: () => undefined, onFrameUpdate: () => undefined });
  fs.mkdirSync(dir, { recursive: true });
  const hashes = [];
  for (const f of fs.readdirSync(tmp).filter((n) => n.endsWith('.png')).sort()) {
    const n = Number(/(\d+)\.png$/.exec(f)[1]);
    const to = path.join(dir, `f${String(n).padStart(4, '0')}.png`);
    fs.renameSync(path.join(tmp, f), to);
    hashes.push(crypto.createHash('sha256').update(fs.readFileSync(to)).digest('hex'));
  }
  fs.rmSync(tmp, { recursive: true, force: true });
  record.runs.push({ run: r, seconds: Math.round((Date.now() - s) / 100) / 10, frames: hashes.length, combinedSha256: crypto.createHash('sha256').update(hashes.join('')).digest('hex'), hashes });
  console.log(`run ${r}: ${hashes.length} frames in ${record.runs[r - 1].seconds} s`);
}
record.gpuAfter = gpu();
record.byteIdentical = record.runs.every((x) => x.combinedSha256 === record.runs[0].combinedSha256);
record.totalSeconds = Math.round((Date.now() - t0) / 100) / 10;

const ff = spawnSync('ffmpeg', ['-version'], { encoding: 'utf8' });
if (ff.status === 0) {
  const mp4 = path.join(out, 'bridge-demo.mp4');
  const e = spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(composition.fps), '-i', path.join(out, 'run1', 'f%04d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', mp4], { encoding: 'utf8' });
  record.video = e.status === 0 ? { file: 'bridge-demo.mp4', bytes: fs.statSync(mp4).size, note: 'a viewing copy; the frames are the reference' } : { error: e.stderr };
} else {
  record.video = { skipped: 'ffmpeg not on PATH' };
}
fs.rmSync(pub, { recursive: true, force: true });
fs.writeFileSync(path.join(out, 'demo.json'), JSON.stringify(record, null, 1) + '\n');
console.log(JSON.stringify({ byteIdentical: record.byteIdentical, gpuBefore: record.gpuBefore, gpuAfter: record.gpuAfter, video: record.video }));
process.exit(record.byteIdentical ? 0 : 1);
