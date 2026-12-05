import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { applyStyleKitConfig, collectBundleProblems, concurrencyFromArgv, StyleKitLintPlugin } from '../src/config.js';

const fixtures = path.join(import.meta.dirname, 'fixtures');

function fakeConfig() {
  const calls: { concurrency?: number | null; override?: (c: any) => any } = {};
  return {
    calls,
    config: {
      setConcurrency: (n: number | null) => void (calls.concurrency = n),
      overrideWebpackConfig: (fn: (c: any) => any) => void (calls.override = fn),
    },
  };
}

test('applyStyleKitConfig pins concurrency 1 and installs one lint plugin', () => {
  const { calls, config } = fakeConfig();
  assert.deepEqual(applyStyleKitConfig(config), { concurrency: 1 });
  assert.equal(calls.concurrency, 1);
  const out = calls.override!({ plugins: ['existing'], mode: 'x' });
  assert.equal(out.mode, 'x');
  assert.equal(out.plugins.length, 2);
  assert.equal(out.plugins[0], 'existing');
  assert.ok(out.plugins[1] instanceof StyleKitLintPlugin);
});

test('user webpack override is composed after the kit override', () => {
  const { calls, config } = fakeConfig();
  applyStyleKitConfig(config, { webpack: (c) => ({ ...c, extra: true }) });
  const out = calls.override!({});
  assert.equal(out.extra, true);
  assert.equal(out.plugins.length, 1);
});

test('plugin reports lint findings as compilation errors, and nothing for a clean tree', () => {
  const run = (lintDirs: string[], argv: string[] = []) => {
    const errors: Error[] = [];
    let tapped: ((c: any) => void) | undefined;
    new StyleKitLintPlugin({ lintDirs, root: fixtures, argv }).apply({
      hooks: { thisCompilation: { tap: (_n: string, fn: (c: any) => void) => (tapped = fn) } },
    });
    tapped!({ errors });
    return errors;
  };
  const bad = run(['lint/bad.tsx']);
  assert.equal(bad.length, 1);
  assert.match(bad[0].message, /filter-blur/);
  assert.deepEqual(run(['lint/good.tsx', 'does-not-exist']), []);
});

test('a command line concurrency other than 1 fails the bundle; 1 passes', () => {
  assert.equal(concurrencyFromArgv(['render', '--concurrency=4']), '4');
  assert.equal(concurrencyFromArgv(['render', '--concurrency', '2']), '2');
  assert.equal(concurrencyFromArgv(['render']), undefined);
  assert.equal(collectBundleProblems({ lintDirs: [], root: fixtures, argv: ['--concurrency=4'] }).length, 1);
  assert.equal(collectBundleProblems({ lintDirs: [], root: fixtures, argv: ['--concurrency=1'] }).length, 0);
});
