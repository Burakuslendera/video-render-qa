import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { RULES, errorsOf, lintSource, lintPaths, severityOf, warningsOf } from '../tools/lint-banned-motion.mjs';
import type { LintPreset } from '../tools/lint-banned-motion.mjs';

const STRICT = { preset: 'strict' as const };

// Each rule has one failing and one passing sample. Samples that contain locale-sensitive text use escapes.
const SAMPLES: Record<string, { bad: string; good: string }> = {
  'text-shadow': { bad: "textShadow: '0 0 4px #fff'", good: "color: '#fff'" },
  'math-random': { bad: 'const r = Math.random();', good: 'const r = mulberry32(seed)();' },
  mascot: { bad: 'const mascot = 1;', good: 'const label = 1;' },
  'will-change-transform': { bad: "style={{willChange: 'transform'}}", good: "style={{willChange: 'opacity'}}" },
  'transform-3d': { bad: 'transform: `translate3d(${x}px, ${y}px, 0)`', good: 'transform: `translate(${x}px, ${y}px)`' },
};

test('every rule has a sample, valid category, and no rule is untested', () => {
  assert.deepEqual(Object.keys(SAMPLES).sort(), RULES.map((r) => r.id).sort());
  const technical = RULES.filter((r) => r.category === 'technical').map((r) => r.id).sort();
  const style = RULES.filter((r) => r.category === 'style').map((r) => r.id);
  assert.deepEqual(technical, ['math-random', 'transform-3d', 'will-change-transform']);
  assert.deepEqual(style.sort(), ['mascot', 'text-shadow']);
  assert.equal(technical.length + style.length, RULES.length);
});

for (const rule of RULES) {
  test(`rule ${rule.id} (strict): failing sample is flagged, passing sample is clean`, () => {
    const s = SAMPLES[rule.id];
    assert.ok(lintSource(s.bad, '<memory>', STRICT).some((f) => f.rule === rule.id), `bad sample must trigger ${rule.id}`);
    assert.equal(
      lintSource(s.good, '<memory>', STRICT).filter((f) => f.rule === rule.id).length,
      0,
      `good sample must not trigger ${rule.id}`,
    );
  });
}

test('box shadows (soft, blurred, multi-layer, variable blur) are not findings; text shadows are warnings', () => {
  assert.equal(lintSource("boxShadow: '0 0 8px red'", '<memory>', STRICT).length, 0);
  assert.equal(lintSource("boxShadow: '1px 1px 0 red, 2px 2px 0 blue'", '<memory>', STRICT).length, 0);
  assert.equal(lintSource("boxShadow: '0 0 8px red, 0 0 16px blue'", '<memory>', STRICT).length, 0);
  assert.equal(lintSource('boxShadow: `0 0 ${b}px red, 0 0 ${c}px blue`', '<memory>', STRICT).length, 0);
  assert.equal(lintSource("filter: 'drop-shadow(0 4px 8px red)'", '<memory>', STRICT).length, 0);
  assert.equal(lintSource('<feGaussianBlur stdDeviation="3" />', '<memory>', STRICT).length, 0);
  const t = lintSource("textShadow: '0 0 4px #fff'", '<memory>', STRICT);
  assert.deepEqual(t.map((f) => [f.rule, f.severity]), [['text-shadow', 'warn']]);
});

test('severity: taste checks warn (style rules and the case transform), technical safeguards are errors', () => {
  for (const rule of ['text-shadow', 'mascot']) {
    assert.equal(severityOf(rule), 'warn', rule);
  }
  for (const rule of ['math-random', 'will-change-transform', 'transform-3d', 'asset-without-meta']) {
    assert.equal(severityOf(rule), 'error', rule);
  }
  const found = lintSource(`${SAMPLES['math-random'].bad}
${SAMPLES['text-shadow'].bad}`, '<memory>', STRICT);
  assert.deepEqual(errorsOf(found).map((f) => f.rule), ['math-random']);
  assert.deepEqual(warningsOf(found).map((f) => f.rule).sort(), ['text-shadow']);
});

test('deleted checks: blur filters, trails, glow / bloom, CSS case mapping and animated-grain names are not findings', () => {
  for (const src of [
    "filter: 'blur(4px)'",
    "backdropFilter: 'blur(8px)'",
    'const f = blur(4);',
    '<Trail width={2} />',
    'import { Bloom } from "x";',
    'const e = <ChromaticAberration />;',
    "textTransform: 'uppercase'",
    'const animatedGrain = 1;',
  ]) assert.deepEqual(lintSource(src, '<memory>', STRICT), [], src);
});

test('comments are skipped and lint-allow suppresses exactly the named rule', () => {
  assert.equal(lintSource('// Math.random()', '<memory>', STRICT).length, 0);
  assert.equal(lintSource('/* Math.random() */', '<memory>', STRICT).length, 0);
  assert.equal(lintSource('/*\n <Mascot />\n*/\nconst x = 1;', '<memory>', STRICT).length, 0);
  assert.equal(lintSource('<Mascot /> // lint-allow: mascot', '<memory>', STRICT).length, 0);
  assert.equal(lintSource('<Mascot /> // lint-allow: text-shadow', '<memory>', STRICT).length, 1);
});

test('fixture directory (strict): bad files fail, good files pass', () => {
  const dir = path.join(import.meta.dirname, 'fixtures', 'lint');
  const bad = lintPaths([path.join(dir, 'bad.tsx')], { root: dir, preset: 'strict' });
  assert.ok(bad.length >= 2);
  assert.deepEqual(lintPaths([path.join(dir, 'good.tsx')], { root: dir, preset: 'strict' }), []);
});

test('#137 fixture: every composited-layer form is flagged, the 2D layer transform is clean', () => {
  const dir = path.join(import.meta.dirname, 'fixtures', 'lint');
  const findings = lintPaths([path.join(dir, 'composited.tsx')], { root: dir });
  const byLine = (rule: string) => findings.filter((f) => f.rule === rule).map((f) => f.line);
  assert.deepEqual(byLine('will-change-transform'), [4, 5, 6]);
  assert.deepEqual(byLine('transform-3d'), [8, 9, 10, 11]);
  assert.equal(findings.length, 7, JSON.stringify(findings));
  assert.equal(lintSource("const css = 'will-change: opacity; transform: translate(4px, 2px) scale(1);';").length, 0);
  assert.equal(lintSource("style={{ willChange: 'opacity', transform: 'translate(4px, 2px)' }}").length, 0);
  assert.equal(lintSource('const cam = new THREE.PerspectiveCamera(30, 1, 1, 100); m.makePerspective(1, 2, 3, 4, 5, 6);').length, 0);
});

test('banned asset names are rejected in strict preset', () => {
  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'mascot_wave.png'), '');
    fs.writeFileSync(path.join(dir, 'paper.png'), '');
    fs.writeFileSync(path.join(dir, 'paper.json'), '{}');
    const findings = lintPaths([dir], { root: dir, preset: 'strict' });
    assert.deepEqual(findings.map((f) => f.rule), ['banned-asset-name']);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('cli: exits 1 on findings, 0 when clean', () => {
  const tool = path.join(import.meta.dirname, '..', 'tools', 'kit-lint.mjs');
  const dir = path.join(import.meta.dirname, 'fixtures', 'lint');
  const bad = spawnSync(process.execPath, [tool, '--preset=strict', path.join(dir, 'bad.tsx')], { encoding: 'utf8' });
  const good = spawnSync(process.execPath, [tool, '--preset=strict', path.join(dir, 'good.tsx')], { encoding: 'utf8' });
  assert.equal(bad.status, 1);
  assert.equal(good.status, 0);
  // a file with taste findings only: reported as warnings, exit 0
  const dirTmp = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dirTmp, 'taste.tsx'), "export const t = { textShadow: '0 0 4px #fff', textShadow: '0 0 4px red' };" + String.fromCharCode(10));
    const warn = spawnSync(process.execPath, [tool, '--preset=strict', path.join(dirTmp, 'taste.tsx')], { encoding: 'utf8' });
    assert.equal(warn.status, 0, warn.stderr);
    assert.match(warn.stderr, /warnings \(\d+/);
    assert.match(warn.stderr, /\[text-shadow\]/);
    assert.doesNotMatch(warn.stderr, /lint failed/);
  } finally {
    fs.rmSync(dirTmp, { recursive: true, force: true });
  }
});

test('audit M1: quoted property keys (JSON, string keys) are flagged for the text-shadow and will-change rules', () => {
  const probes: [string, string][] = [
    ['{ "textShadow": "0 0 6px #fff" }', 'text-shadow'],
    ["{ 'text-shadow': '0 0 6px #fff' }", 'text-shadow'],
    ["{ 'will-change': 'transform' }", 'will-change-transform'],
    ['{ "willChange": "transform" }', 'will-change-transform'],
  ];
  for (const [src, rule] of probes) assert.ok(lintSource(src, '<memory>', STRICT).some((f) => f.rule === rule), `${rule}: ${src}`);
});

test('spring, bounce, overshoot easing and motion blur are allowed in every preset; glow, shadows and non-determinism are still flagged', () => {
  const allowed = [
    'const v = spring({frame, fps});',
    'const e = Easing.bounce;',
    'const e = Easing.elastic(2);',
    'const e = Easing.back(1.7);',
    'const t = { overshoot: 0.3 };',
    'const e = Easing.bezier(0.34, 1.56, 0.64, 1);',
    "const c = 'cubic-bezier(0.2, 0, 0.2, 1.3)';",
    "const c = 'cubic-bezier(0.2, -0.2, 0.2, 1)';",
    'import {CameraMotionBlur} from "x";',
    "boxShadow: '0 0 8px red, 0 0 16px blue'",
    "filter: 'drop-shadow(0 4px 8px red)'",
    '<feGaussianBlur stdDeviation="3" />',
    'const motionBlur = true;',
  ];
  for (const src of allowed) assert.deepEqual(lintSource(src, '<memory>', STRICT), [], src);
  for (const src of [SAMPLES['text-shadow'].bad, SAMPLES['math-random'].bad, SAMPLES['transform-3d'].bad]) {
    assert.ok(lintSource(src, '<memory>', STRICT).length > 0, src);
  }
  const ids = new Set(RULES.map((r: { id: string }) => r.id));
  for (const gone of ['spring', 'easing-elastic-back-bounce', 'overshoot', 'bezier-overshoot', 'motion-blur', 'trail', 'filter-blur', 'filter-blur-fn', 'bloom-glow-ca', 'text-transform-case', 'animated-grain', 'box-shadow-glow', 'drop-shadow', 'svg-blur']) assert.equal(ids.has(gone), false, gone);
});

test('a CSS universal selector line is linted; comment continuation lines are still skipped', () => {
  assert.ok(lintSource('* { text-shadow: 0 0 4px red; }', '<memory>', STRICT).some((f) => f.rule === 'text-shadow'));
  assert.equal(lintSource('/*\n * text-shadow: 0 0 4px red\n */', '<memory>', STRICT).length, 0);
});

test('a raster image without a sidecar json is flagged; svg and images with a sidecar are not', () => {
  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'paper.png'), '');
    fs.writeFileSync(path.join(dir, 'tex.png'), '');
    fs.writeFileSync(path.join(dir, 'tex.json'), '{}');
    fs.writeFileSync(path.join(dir, 'icon.svg'), '');
    const findings = lintPaths([dir], { root: dir, preset: 'strict' });
    assert.deepEqual(findings.map((f) => `${f.file}:${f.rule}`), ['paper.png:asset-without-meta']);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('default preset (technical-only) allows style rules and catches technical rules', () => {
  const styleSamples = [
    SAMPLES.mascot.bad,
  ];
  for (const src of styleSamples) {
    assert.deepEqual(lintSource(src), [], `default preset must allow style sample: ${src}`);
  }

  for (const ruleId of ['math-random', 'will-change-transform', 'transform-3d'] as const) {
    const findings = lintSource(SAMPLES[ruleId].bad);
    assert.deepEqual(findings.map((f) => f.rule), [ruleId], `default preset must catch ${ruleId}`);
  }

  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'mascot_wave.png'), '');
    fs.writeFileSync(path.join(dir, 'mascot_wave.json'), '{}');
    fs.writeFileSync(path.join(dir, 'paper.png'), '');
    fs.writeFileSync(path.join(dir, 'scene.tsx'), 'const v = <Mascot />; const r = Math.random();');
    const findings = lintPaths([dir], { root: dir });
    assert.deepEqual(
      findings.map((f) => `${f.file}:${f.rule}`).sort(),
      ['paper.png:asset-without-meta', 'scene.tsx:math-random'],
    );
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('off preset skips all source and path rules', () => {
  const allBad = Object.values(SAMPLES).map((s) => s.bad).join('\n');
  assert.deepEqual(lintSource(allBad, '<memory>', { preset: 'off' }), []);

  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'mascot_wave.png'), '');
    fs.writeFileSync(path.join(dir, 'paper.png'), '');
    fs.writeFileSync(path.join(dir, 'bad.tsx'), allBad);
    assert.deepEqual(lintPaths([dir], { root: dir, preset: 'off' }), []);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('disableRules suppresses both source and path rules', () => {
  const src = `${SAMPLES['math-random'].bad}\n${SAMPLES['transform-3d'].bad}`;
  assert.deepEqual(
    lintSource(src, '<memory>', { disableRules: ['math-random'] }).map((f) => f.rule),
    ['transform-3d'],
  );
  assert.deepEqual(
    lintSource(SAMPLES.mascot.bad, '<memory>', { preset: 'strict', disableRules: ['mascot'] }),
    [],
  );

  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'mascot_wave.png'), '');
    fs.writeFileSync(path.join(dir, 'paper.png'), '');
    fs.writeFileSync(path.join(dir, 'scene.tsx'), SAMPLES['math-random'].bad);
    assert.deepEqual(
      lintPaths([dir], {
        root: dir,
        preset: 'strict',
        disableRules: ['banned-asset-name', 'asset-without-meta', 'math-random'],
      }),
      [],
    );
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('invalid preset throws a descriptive Error', () => {
  const badPreset = 'unknown' as unknown as LintPreset;
  assert.throws(() => lintSource('const x = 1;', '<memory>', { preset: badPreset }), /Invalid lint preset/);
  assert.throws(() => lintPaths(['.'], { preset: badPreset }), /Invalid lint preset/);
});

test('cli supports --preset and --disable flags', () => {
  const tool = path.join(import.meta.dirname, '..', 'tools', 'kit-lint.mjs');
  const dir = path.join(import.meta.dirname, 'fixtures', 'lint');
  const badFile = path.join(dir, 'bad.tsx');

  const off = spawnSync(process.execPath, [tool, '--preset', 'off', badFile], { encoding: 'utf8' });
  assert.equal(off.status, 0);

  const disabled = spawnSync(
    process.execPath,
    [tool, '--preset=technical-only', '--disable=math-random,text-shadow', badFile],
    { encoding: 'utf8' },
  );
  assert.equal(disabled.status, 0);

  const disabledSpace = spawnSync(
    process.execPath,
    [tool, '--disable', 'math-random,text-shadow', badFile],
    { encoding: 'utf8' },
  );
  assert.equal(disabledSpace.status, 0);

  const invalid = spawnSync(process.execPath, [tool, '--preset=invalid', badFile], { encoding: 'utf8' });
  assert.equal(invalid.status, 1);
  assert.match(invalid.stderr, /Invalid lint preset/);

  const unknown = spawnSync(process.execPath, [tool, '--presets=strict', badFile], { encoding: 'utf8' });
  assert.equal(unknown.status, 1);
  assert.match(unknown.stderr, /unknown option "--presets=strict"/);
});
