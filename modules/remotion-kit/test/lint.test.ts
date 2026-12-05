import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { RULES, lintSource, lintPaths } from '../tools/lint-banned-motion.mjs';

// Each rule has one failing and one passing sample. Samples that contain locale-sensitive text use escapes.
const SAMPLES: Record<string, { bad: string; good: string }> = {
  spring: { bad: 'const v = spring({frame, fps});', good: 'const v = ease(frame);' },
  'easing-elastic-back-bounce': { bad: 'const e = Easing.bounce;', good: 'const e = Easing.out(Easing.cubic);' },
  overshoot: { bad: 'const t = { overshoot: 0.3 };', good: 'const t = { overshoot: 0 };' },
  'bezier-overshoot': {
    bad: "const c = 'cubic-bezier(0.34, 1.56, 0.64, 1)';",
    good: "const c = 'cubic-bezier(0.42, 0, 0.58, 1)';",
  },
  'motion-blur': { bad: 'import {CameraMotionBlur} from "x";', good: 'const camera = 1;' },
  trail: { bad: '<Trail width={2} />', good: '<Line width={2} />' },
  'filter-blur': { bad: "style={{filter: 'blur(4px)'}}", good: "style={{filter: 'none'}}" },
  'filter-blur-fn': { bad: 'const f = `blur(${3}px)`; const g = blur(4);', good: 'const f = blur(0);' },
  'drop-shadow': { bad: "filter: 'drop-shadow(0 0 8px red)'", good: "filter: 'none'" },
  'text-shadow': { bad: "textShadow: '0 0 4px #fff'", good: "color: '#fff'" },
  'svg-blur': { bad: '<feGaussianBlur stdDeviation="3" />', good: '<feOffset dx="1" />' },
  'box-shadow-glow': {
    bad: "boxShadow: '0 0 8px red, 0 0 16px blue'",
    good: "boxShadow: '2px 2px 0 0 rgba(0,0,0,0.2), 4px 4px 0 0 rgba(0,0,0,0.1)'",
  },
  'animated-grain': { bad: 'const animatedGrain = true;', good: 'const staticGrain = true;' },
  'bloom-glow-ca': { bad: 'new UnrealBloom();', good: 'new Light();' },
  'text-transform-case': { bad: "textTransform: 'uppercase'", good: "textTransform: 'none'" },
  'math-random': { bad: 'const r = Math.random();', good: 'const r = mulberry32(seed)();' },
  mascot: { bad: 'const mascot = 1;', good: 'const label = 1;' },
  'will-change-transform': { bad: "style={{willChange: 'transform'}}", good: "style={{willChange: 'opacity'}}" },
  'transform-3d': { bad: 'transform: `translate3d(${x}px, ${y}px, 0)`', good: 'transform: `translate(${x}px, ${y}px)`' },
};

test('every rule has a sample and no rule is untested', () => {
  assert.deepEqual(Object.keys(SAMPLES).sort(), RULES.map((r) => r.id).sort());
});

for (const rule of RULES) {
  test(`rule ${rule.id}: failing sample is flagged, passing sample is clean`, () => {
    const s = SAMPLES[rule.id];
    assert.ok(lintSource(s.bad).some((f) => f.rule === rule.id), `bad sample must trigger ${rule.id}`);
    assert.equal(lintSource(s.good).filter((f) => f.rule === rule.id).length, 0, `good sample must not trigger ${rule.id}`);
  });
}

test('single-layer or unblurred box-shadow is not a glow; variable blur counts as blurred', () => {
  assert.equal(lintSource("boxShadow: '0 0 8px red'").length, 0);
  assert.equal(lintSource("boxShadow: '1px 1px 0 red, 2px 2px 0 blue'").length, 0);
  assert.equal(lintSource('boxShadow: `0 0 ${b}px red, 0 0 ${c}px blue`').length, 1);
});

test('turkish dotted capital: the helper-free CSS route is flagged, written with escapes only', () => {
  const sample = `style={{textTransform: 'uppercase'}} // F\u0130K\u0130R`;
  assert.equal(lintSource(sample).filter((f) => f.rule === 'text-transform-case').length, 1);
});

test('comments are skipped and lint-allow suppresses exactly the named rule', () => {
  assert.equal(lintSource('// spring({frame})').length, 0);
  assert.equal(lintSource('/* spring({frame}) */').length, 0);
  assert.equal(lintSource('/*\n spring({frame})\n*/\nconst x = 1;').length, 0);
  assert.equal(lintSource('spring({}) // lint-allow: spring').length, 0);
  assert.equal(lintSource('spring({}) // lint-allow: trail').length, 1);
});

test('fixture directory: bad files fail, good files pass', () => {
  const dir = path.join(import.meta.dirname, 'fixtures', 'lint');
  const bad = lintPaths([path.join(dir, 'bad.tsx')], { root: dir });
  assert.ok(bad.length >= 3);
  assert.deepEqual(lintPaths([path.join(dir, 'good.tsx')], { root: dir }), []);
});

test('#137 fixture: every composited-layer form is flagged, the 2D layer transform is clean', () => {
  const dir = path.join(import.meta.dirname, 'fixtures', 'lint');
  const findings = lintPaths([path.join(dir, 'composited.tsx')], { root: dir });
  const byLine = (rule: string) => findings.filter((f) => f.rule === rule).map((f) => f.line);
  assert.deepEqual(byLine('will-change-transform'), [4, 5, 6]);
  assert.deepEqual(byLine('transform-3d'), [8, 9, 10, 11]);
  assert.equal(findings.length, 7, JSON.stringify(findings));
  assert.equal(lintSource("const css = 'will-change: opacity; transform: translate(4px, 2px) scale(1);';").length, 0);
  assert.equal(lintSource('const cam = new THREE.PerspectiveCamera(30, 1, 1, 100); m.makePerspective(1, 2, 3, 4, 5, 6);').length, 0);
});

test('banned asset names are rejected', () => {
  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'mascot_wave.png'), '');
    fs.writeFileSync(path.join(dir, 'paper.png'), '');
    fs.writeFileSync(path.join(dir, 'paper.json'), '{}');
    const findings = lintPaths([dir], { root: dir });
    assert.deepEqual(findings.map((f) => f.rule), ['banned-asset-name']);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('cli: exits 1 on findings, 0 when clean', () => {
  const tool = path.join(import.meta.dirname, '..', 'tools', 'kit-lint.mjs');
  const dir = path.join(import.meta.dirname, 'fixtures', 'lint');
  const bad = spawnSync(process.execPath, [tool, path.join(dir, 'bad.tsx')], { encoding: 'utf8' });
  const good = spawnSync(process.execPath, [tool, path.join(dir, 'good.tsx')], { encoding: 'utf8' });
  assert.equal(bad.status, 1);
  assert.equal(good.status, 0);
});

test('audit M1: quoted property keys (JSON, string keys) are flagged for shadow, glow, case and filter rules', () => {
  const probes: [string, string][] = [
    ['{ "textShadow": "0 0 6px #fff" }', 'text-shadow'],
    ["{ 'text-shadow': '0 0 6px #fff' }", 'text-shadow'],
    ['{ "boxShadow": "0 0 8px red, 0 0 16px blue" }', 'box-shadow-glow'],
    ["{ 'text-transform': 'uppercase' }", 'text-transform-case'],
    ['{ "textTransform": "uppercase" }', 'text-transform-case'],
    ['{ "filter": "blur(4px)" }', 'filter-blur'],
    ["{ 'backdropFilter': 'blur(8px)' }", 'filter-blur'],
  ];
  for (const [src, rule] of probes) assert.ok(lintSource(src).some((f) => f.rule === rule), `${rule}: ${src}`);
});

test('audit M2: overshoot written as Easing.bezier or with only y2 outside 0..1 is flagged', () => {
  assert.ok(lintSource('const e = Easing.bezier(0.34, 1.56, 0.64, 1);').some((f) => f.rule === 'bezier-overshoot'));
  assert.ok(lintSource("const c = 'cubic-bezier(0.2, 0, 0.2, 1.3)';").some((f) => f.rule === 'bezier-overshoot'));
  assert.ok(lintSource("const c = 'cubic-bezier(0.2, -0.2, 0.2, 1)';").some((f) => f.rule === 'bezier-overshoot'));
  assert.equal(lintSource('const e = Easing.bezier(0.42, 0, 0.58, 1);').length, 0);
});

test('a CSS universal selector line is linted; comment continuation lines are still skipped', () => {
  assert.ok(lintSource('* { text-shadow: 0 0 4px red; }').some((f) => f.rule === 'text-shadow'));
  assert.equal(lintSource('/*\n * text-shadow: 0 0 4px red\n */').length, 0);
});

test('a raster image without a sidecar json is flagged; svg and images with a sidecar are not', () => {
  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'paper.png'), '');
    fs.writeFileSync(path.join(dir, 'tex.png'), '');
    fs.writeFileSync(path.join(dir, 'tex.json'), '{}');
    fs.writeFileSync(path.join(dir, 'icon.svg'), '');
    const findings = lintPaths([dir], { root: dir });
    assert.deepEqual(findings.map((f) => `${f.file}:${f.rule}`), ['paper.png:asset-without-meta']);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
