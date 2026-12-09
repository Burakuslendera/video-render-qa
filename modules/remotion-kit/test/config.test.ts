import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { applyStyleKitConfig, collectBundleProblems, concurrencyFromArgv, getActiveLintPreset, getActiveProfile, StyleKitLintPlugin, type StyleKitConfigOptions } from '../src/config.js';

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

/** Runs `fn` and returns what it logged through console.warn. */
function captureWarnings(fn: () => void): string[] {
  const seen: string[] = [];
  const orig = console.warn;
  console.warn = (...a: unknown[]) => {
    seen.push(a.map(String).join(' '));
  };
  try {
    fn();
  } finally {
    console.warn = orig;
  }
  return seen;
}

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
  assert.doesNotMatch(badDefault[0].message, /text-shadow/);

  // strict adds the taste checks as WARNINGS: the only compilation error stays the technical one
  const warned = captureWarnings(() => {
    const badStrict = run(['lint/bad.tsx'], [], { lintPreset: 'strict' });
    assert.equal(badStrict.length, 1);
    assert.match(badStrict[0].message, /math-random/);
    assert.doesNotMatch(badStrict[0].message, /text-shadow/);
  });
  assert.match(warned.join(' '), /text-shadow/);

  assert.deepEqual(run(['lint/good.tsx', 'does-not-exist']), []);
});

test('default lintPreset (technical-only) allows aesthetic motion and blur, catches Math.random()', () => {
  withTempDir((dir) => {
    fs.writeFileSync(
      path.join(dir, 'aesthetic.tsx'),
      "export const A = () => <div style={{ textShadow: '0 0 4px red', filter: 'blur(4px)' }} />;\n",
    );
    fs.writeFileSync(path.join(dir, 'mascot.tsx'), 'export const M = () => <Mascot width={2} />;\n');
    fs.writeFileSync(
      path.join(dir, 'nondet.tsx'),
      'export const N = () => <div>{Math.random()}</div>;\n',
    );
    assert.deepEqual(collectBundleProblems({ lintDirs: ['aesthetic.tsx'], root: dir, argv: [] }), []);
    const mascot = collectBundleProblems({ lintDirs: ['mascot.tsx'], root: dir, argv: [] });
    assert.equal(mascot.length, 1, 'fixed owner decision: the mascot check fails the bundle in the default preset too');
    assert.match(mascot[0], /mascot/);
    const tech = collectBundleProblems({ lintDirs: ['nondet.tsx'], root: dir, argv: [] });
    assert.equal(tech.length, 1);
    assert.match(tech[0], /math-random/);
  });
});

test('lintPreset strict reports taste checks (text-shadow) as warnings and the mascot check as an error', () => {
  withTempDir((dir) => {
    fs.writeFileSync(
      path.join(dir, 'aesthetic.tsx'),
      "export const A = () => <div style={{ textShadow: '0 0 4px red' }}><Mascot width={2} /></div>;\n",
    );
    let strict: string[] = [];
    const warned = captureWarnings(() => {
      strict = collectBundleProblems({ lintDirs: ['aesthetic.tsx'], root: dir, argv: [], lintPreset: 'strict' });
    }).join(' ');
    assert.equal(strict.length, 1, 'the mascot check fails the bundle (fixed owner decision); text-shadow does not');
    assert.match(strict[0], /mascot/);
    assert.doesNotMatch(strict[0], /text-shadow/);
    assert.match(warned, /warnings/);
    assert.match(warned, /text-shadow/);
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

test('profile channel-strict lints with the strict preset by default and rejects every way around it', () => {
  let strictProblems: string[] = [];
  const warned = captureWarnings(() => {
    strictProblems = collectBundleProblems({ lintDirs: ['lint/bad.tsx'], root: fixtures, argv: [], profile: 'channel-strict' });
  }).join(' ');
  assert.equal(strictProblems.length, 1);
  assert.match(strictProblems[0], /math-random/);
  assert.doesNotMatch(strictProblems[0], /text-shadow/);
  assert.match(strictProblems[0], /fix: /);
  assert.match(warned, /text-shadow/);
  for (const options of [{ lintPreset: 'off' }, { lintPreset: 'technical-only' }, { disableLintRules: ['mascot'] }] as StyleKitConfigOptions[]) {
    const problems = collectBundleProblems({ lintDirs: ['lint/good.tsx'], root: fixtures, argv: [], profile: 'channel-strict', ...options });
    assert.equal(problems.length, 1, JSON.stringify(options));
    assert.match(problems[0], /lint configuration error: .*channel-strict/);
    assert.throws(() => applyStyleKitConfig(fakeConfig().config, { profile: 'channel-strict', ...options }), /channel-strict/);
  }
  // a technical rule may still be disabled, and strict is accepted explicitly
  assert.deepEqual(collectBundleProblems({ lintDirs: ['lint/good.tsx'], root: fixtures, argv: [], profile: 'channel-strict', lintPreset: 'strict', disableLintRules: ['math-random'] }), []);
});

test('an unknown id in disableLintRules fails the bundle and applyStyleKitConfig', () => {
  const problems = collectBundleProblems({ lintDirs: ['lint/good.tsx'], root: fixtures, argv: [], disableLintRules: ['math-randm'] });
  assert.equal(problems.length, 1);
  assert.match(problems[0], /Unknown lint rule id "math-randm"/);
  assert.throws(() => applyStyleKitConfig(fakeConfig().config, { disableLintRules: ['math-randm'] }), /Unknown lint rule id/);
});

test('getActiveProfile and getActiveLintPreset report what applyStyleKitConfig applied', () => {
  applyStyleKitConfig(fakeConfig().config, { profile: 'channel-strict' });
  assert.equal(getActiveProfile(), 'channel-strict');
  assert.equal(getActiveLintPreset(), 'strict');
  applyStyleKitConfig(fakeConfig().config, { lintPreset: 'off' });
  assert.equal(getActiveProfile(), 'default');
  assert.equal(getActiveLintPreset(), 'off');
  applyStyleKitConfig(fakeConfig().config);
  assert.equal(getActiveProfile(), 'default');
  assert.equal(getActiveLintPreset(), 'technical-only');
});

test('the plugin injects the effective profile and preset into the bundle as webpack defines', () => {
  const defined: Record<string, string>[] = [];
  class FakeDefinePlugin {
    constructor(private readonly defs: Record<string, string>) {}
    apply(): void {
      defined.push(this.defs);
    }
  }
  const compiler = { webpack: { DefinePlugin: FakeDefinePlugin }, hooks: { thisCompilation: { tap: () => undefined } } };
  new StyleKitLintPlugin({ profile: 'channel-strict' }).apply(compiler);
  new StyleKitLintPlugin({}).apply(compiler);
  new StyleKitLintPlugin({ profile: 'channel-strict', lintPreset: 'off' }).apply(compiler); // invalid: no define, reported as a problem
  assert.deepEqual(defined, [
    { __REMOTION_KIT_PROFILE__: '"channel-strict"', __REMOTION_KIT_LINT_PRESET__: '"strict"' },
    { __REMOTION_KIT_PROFILE__: '"default"', __REMOTION_KIT_LINT_PRESET__: '"technical-only"' },
  ]);
});
