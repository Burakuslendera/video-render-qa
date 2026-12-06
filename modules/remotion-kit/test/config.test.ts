import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { applyStyleKitConfig, collectBundleProblems, concurrencyFromArgv, StyleKitLintPlugin, type StyleKitConfigOptions } from '../src/config.js';

const fixtures = path.join(import.meta.dirname, 'fixtures');

function withTempDir<T>(fn: (dir: string) => T): T {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'remotion-kit-config-'));
  try {
    return fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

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
  const run = (lintDirs: string[], argv: string[] = [], extra: Partial<StyleKitConfigOptions> = {}) => {
    const errors: Error[] = [];
    let tapped: ((c: any) => void) | undefined;
    new StyleKitLintPlugin({ lintDirs, root: fixtures, argv, ...extra }).apply({
      hooks: { thisCompilation: { tap: (_n: string, fn: (c: any) => void) => (tapped = fn) } },
    });
    tapped!({ errors });
    return errors;
  };
  const badDefault = run(['lint/bad.tsx']);
  assert.equal(badDefault.length, 1);
  assert.match(badDefault[0].message, /math-random/);
  assert.doesNotMatch(badDefault[0].message, /filter-blur/);

  const badStrict = run(['lint/bad.tsx'], [], { lintPreset: 'strict' });
  assert.equal(badStrict.length, 1);
  assert.match(badStrict[0].message, /filter-blur/);

  assert.deepEqual(run(['lint/good.tsx', 'does-not-exist']), []);
});

test('default lintPreset (technical-only) allows aesthetic motion and blur, catches Math.random()', () => {
  withTempDir((dir) => {
    fs.writeFileSync(
      path.join(dir, 'aesthetic.tsx'),
      "export const A = () => <div style={{ filter: 'blur(4px)' }}>{spring({ frame: 0, fps: 30 })}</div>;\n",
    );
    fs.writeFileSync(
      path.join(dir, 'nondet.tsx'),
      'export const N = () => <div>{Math.random()}</div>;\n',
    );
    assert.deepEqual(collectBundleProblems({ lintDirs: ['aesthetic.tsx'], root: dir, argv: [] }), []);
    const tech = collectBundleProblems({ lintDirs: ['nondet.tsx'], root: dir, argv: [] });
    assert.equal(tech.length, 1);
    assert.match(tech[0], /math-random/);
  });
});

test('lintPreset strict catches aesthetic motion and blur rules', () => {
  withTempDir((dir) => {
    fs.writeFileSync(
      path.join(dir, 'aesthetic.tsx'),
      "export const A = () => <div style={{ filter: 'blur(4px)' }}>{spring({ frame: 0, fps: 30 })}</div>;\n",
    );
    const strict = collectBundleProblems({ lintDirs: ['aesthetic.tsx'], root: dir, argv: [], lintPreset: 'strict' });
    assert.equal(strict.length, 1);
    assert.match(strict[0], /filter-blur/);
    assert.match(strict[0], /spring/);
  });
});

test('lintPreset off skips lint findings while keeping serial concurrency enforcement', () => {
  assert.deepEqual(collectBundleProblems({ lintDirs: ['lint/bad.tsx'], root: fixtures, argv: [], lintPreset: 'off' }), []);
  const badConcurrency = collectBundleProblems({
    lintDirs: ['lint/bad.tsx'],
    root: fixtures,
    argv: ['--concurrency=4'],
    lintPreset: 'off',
  });
  assert.equal(badConcurrency.length, 1);
  assert.match(badConcurrency[0], /--concurrency=4/);
  assert.deepEqual(
    collectBundleProblems({ lintDirs: ['lint/bad.tsx'], root: fixtures, argv: ['--concurrency=1'], lintPreset: 'off' }),
    [],
  );
});

test('disableLintRules skips the listed rule ids', () => {
  withTempDir((dir) => {
    fs.writeFileSync(
      path.join(dir, 'nondet.tsx'),
      'export const N = () => <div>{Math.random()}</div>;\n',
    );
    assert.deepEqual(
      collectBundleProblems({ lintDirs: ['nondet.tsx'], root: dir, argv: [], disableLintRules: ['math-random'] }),
      [],
    );
  });
});

test('a command line concurrency other than 1 fails the bundle; 1 passes', () => {
  assert.equal(concurrencyFromArgv(['render', '--concurrency=4']), '4');
  assert.equal(concurrencyFromArgv(['render', '--concurrency', '2']), '2');
  assert.equal(concurrencyFromArgv(['render']), undefined);
  assert.equal(collectBundleProblems({ lintDirs: [], root: fixtures, argv: ['--concurrency=4'] }).length, 1);
  assert.equal(collectBundleProblems({ lintDirs: [], root: fixtures, argv: ['--concurrency=1'] }).length, 0);
});
