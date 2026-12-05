import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const repo = path.resolve(import.meta.dirname, '..', '..', '..', '..');
const pyDir = path.join(repo, 'python');

function findPython(): string | null {
  const env = process.env.RENDER_QA_PYTHON;
  const candidates = [env, path.join(pyDir, '.venv', 'Scripts', 'python.exe'), path.join(pyDir, '.venv', 'bin', 'python')].filter(Boolean) as string[];
  return candidates.find((c) => fs.existsSync(c)) ?? null;
}

const python = findPython();
const ffmpegOk = spawnSync('ffmpeg', ['-version'], { stdio: 'ignore' }).status === 0;

/** Why the render-qa tools cannot run here (a test skips with this reason), or false when they can. */
export const toolsSkip: string | false = !python
  ? 'no python with render_qa: set RENDER_QA_PYTHON or create python/.venv (uv sync in python/)'
  : !ffmpegOk
    ? 'ffmpeg is not on PATH (flicker-scan and frame-diff decode through it)'
    : false;

export interface ToolRun {
  code: number;
  json: any;
  stderr: string;
}

let runs = 0;

/** Runs `python -m render_qa.<module> <args> -o <tmp> --no-machine` and returns the exit code and the parsed JSON envelope. */
export function runTool(module: string, args: string[]): ToolRun {
  if (!python) throw new Error('no python');
  const out = path.join(os.tmpdir(), `kit-tool-${process.pid}-${++runs}.json`);
  const r = spawnSync(python, ['-m', `render_qa.${module}`, ...args, '-o', out, '--no-machine'], {
    cwd: pyDir,
    env: { ...process.env, PYTHONPATH: path.join(pyDir, 'src'), PYTHONIOENCODING: 'utf-8' },
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  let json: any = null;
  if (fs.existsSync(out)) {
    json = JSON.parse(fs.readFileSync(out, 'utf8'));
    fs.rmSync(out, { force: true });
  }
  return { code: r.status ?? -1, json, stderr: r.stderr ?? '' };
}
