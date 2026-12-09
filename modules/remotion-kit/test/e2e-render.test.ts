import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { freePortSync } from './harness/browser.js';

// Real Remotion CLI runs. They need a Chrome headless shell: set KIT_BROWSER_EXECUTABLE to run them.
const browser = process.env.KIT_BROWSER_EXECUTABLE;
const skip = browser ? false : 'KIT_BROWSER_EXECUTABLE is not set (path of a chrome-headless-shell for Remotion)';
// Spawn timeout per CLI run; slow or loaded machines can raise it with KIT_E2E_TIMEOUT_MS.
const e2eTimeout = Number(process.env.KIT_E2E_TIMEOUT_MS) || 900000;
// Chrome sometimes fails to answer within Remotion's fixed 25 s connect window on a loaded machine. That is a
// launch failure, not a behaviour under test, so a run that died this way is repeated (at most twice more).
const spawnCli: typeof spawnSync = ((cmd: string, args: string[], opts: object) => {
  let r = spawnSync(cmd, args, opts as never);
  for (let i = 0; i < 2 && /while trying to connect to the browser/.test(`${r.stdout}${r.stderr}`); i++) r = spawnSync(cmd, args, opts as never);
  return r;
}) as never;
const kitRoot = path.resolve(import.meta.dirname, '..');
const outRoot = path.join(kitRoot, '.kit-test-out');

function render(fixture: string, extra: string[] = []) {
  fs.mkdirSync(outRoot, { recursive: true });
  const out = path.join(outRoot, `${fixture}.png`);
  fs.rmSync(out, { force: true });
  const cli = path.join(kitRoot, 'node_modules', '@remotion', 'cli', 'remotion-cli.js');
  const r = spawnCli(
    process.execPath,
    [cli, 'still', 'src/index.ts', 'Empty', out, `--browser-executable=${browser}`, `--port=${freePortSync()}`, ...extra],
    { cwd: path.join(kitRoot, 'test', 'fixtures', fixture), encoding: 'utf8', timeout: e2eTimeout, env: { ...process.env, FORCE_COLOR: '0' } },
  );
  return { ...r, out, text: `${r.stdout}\n${r.stderr}` };
}

test('a fixture with a technical error (Math.random) exits non-zero before any frame is produced', { skip }, () => {
  const r = render('e2e-bad');
  assert.notEqual(r.status, 0, r.text);
  assert.match(r.text, /math-random/);
  assert.equal(fs.existsSync(r.out), false);
});

test('a clean fixture renders', { skip }, () => {
  const r = render('e2e-clean');
  assert.equal(r.status, 0, r.text);
  assert.equal(fs.existsSync(r.out), true);
});

test('a clean fixture rendered as a frame sequence runs at concurrency 1 (logged)', { skip }, () => {
  const out = path.join(outRoot, 'e2e-clean-seq');
  fs.rmSync(out, { recursive: true, force: true });
  const cli = path.join(kitRoot, 'node_modules', '@remotion', 'cli', 'remotion-cli.js');
  const r = spawnCli(process.execPath, [cli, 'render', 'src/index.ts', 'Empty', out, '--sequence', `--browser-executable=${browser}`, `--port=${freePortSync()}`], {
    cwd: path.join(kitRoot, 'test', 'fixtures', 'e2e-clean'),
    encoding: 'utf8',
    timeout: e2eTimeout,
    env: { ...process.env, FORCE_COLOR: '0' },
  });
  const text = `${r.stdout}
${r.stderr}`;
  assert.equal(r.status, 0, text);
  assert.equal(fs.readdirSync(out).length, 3);
  assert.match(text, /Concurrency[ ]+1x/);
});

test('a command line concurrency other than 1 fails the bundle of a clean fixture', { skip }, () => {
  const r = render('e2e-clean', ['--concurrency=4']);
  assert.notEqual(r.status, 0, r.text);
  assert.match(r.text, /serial/);
});
