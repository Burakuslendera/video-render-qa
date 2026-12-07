import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { META_RULES, PATH_RULES, RULES, RULE_IDS, formatFindings, lintPaths, lintSource } from '../tools/lint-banned-motion.mjs';

// No silent escapes: unknown ids are errors, findings explain themselves, the channel-strict profile has no style
// escape, svg/html are in scope and multi-line values are caught.

const STRICT = { preset: 'strict' as const };
const CHANNEL = { profile: 'channel-strict' as const };
const KIT_LINT = path.join(import.meta.dirname, '..', 'tools', 'kit-lint.mjs');
const GOOD = path.join(import.meta.dirname, 'fixtures', 'lint', 'good.tsx');

const rulesOf = (src: string, options: object) =>
  lintSource(src, '<memory>', options)
    .map((f) => f.rule)
    .sort();

test('an unknown rule id in disableRules is an error that lists the valid ids (source and path entry points)', () => {
  assert.throws(() => lintSource('const x = 1;', '<memory>', { disableRules: ['math-randm'] }), /Unknown lint rule id "math-randm".*math-random/s);
  assert.throws(() => lintPaths(['.'], { disableRules: ['nope'] }), /Unknown lint rule id "nope"/);
  // also when the preset is off: a typo is never ignored
  assert.throws(() => lintSource('const x = 1;', '<memory>', { preset: 'off', disableRules: ['nope'] }), /Unknown lint rule id/);
  for (const id of RULE_IDS) assert.doesNotThrow(() => lintSource('const x = 1;', '<memory>', { ...STRICT, disableRules: [id] }), id);
  assert.ok(RULE_IDS.includes('banned-asset-name') && RULE_IDS.includes('asset-without-meta'));
});

test('mutation: a misspelled --disable fails the CLI with exit 1 and the valid ids', () => {
  const typo = spawnSync(process.execPath, [KIT_LINT, '--disable=math-randm', GOOD], { encoding: 'utf8' });
  assert.equal(typo.status, 1);
  assert.match(typo.stderr, /Unknown lint rule id "math-randm"/);
  assert.match(typo.stderr, /Valid rule ids: .*math-random/);
  const typoOff = spawnSync(process.execPath, [KIT_LINT, '--preset=off', '--disable', 'nope', GOOD], { encoding: 'utf8' });
  assert.equal(typoOff.status, 1);
  const right = spawnSync(process.execPath, [KIT_LINT, '--disable=math-random', GOOD], { encoding: 'utf8' });
  assert.equal(right.status, 0);
});

test('an unknown lint-allow id is a finding, and the line is not silenced', () => {
  const src = 'const v = spring({}); // lint-allow: sprnig';
  for (const options of [STRICT, {}, CHANNEL]) {
    assert.ok(rulesOf(src, options).includes('lint-allow-unknown-id'), JSON.stringify(options));
  }
  assert.ok(rulesOf(src, STRICT).includes('spring'));
  assert.match(formatFindings(lintSource(src, '<memory>', STRICT)), /"sprnig" is not a rule id\. Valid rule ids: spring,/);
  // a lint-allow inside a comment-only line has no effect and is not judged
  assert.deepEqual(lintSource('// lint-allow: sprnig', '<memory>', STRICT), []);
});

test('formatFindings writes why and a fix hint for every rule, so the finding can be fixed unaided', () => {
  for (const r of [...RULES, ...PATH_RULES]) {
    assert.ok(r.hint && r.hint.length > 10, `${r.id} needs a fix hint`);
    const out = formatFindings([{ file: 'a.ts', line: 1, rule: r.id, text: 'x' }]);
    assert.ok(out.startsWith(`a.ts:1 [${r.id}] x`), out);
    assert.ok(out.includes(`    why: ${r.why}`), out);
    assert.ok(out.includes(`    fix: ${r.hint}`), out);
  }
  for (const r of META_RULES) assert.ok(r.why.length > 10);
  assert.equal(formatFindings([{ file: 'a.ts', line: 1, rule: 'custom', text: 'x' }]), 'a.ts:1 [custom] x');
  // a real finding carries them end to end
  assert.match(formatFindings(lintSource('const r = Math.random();', '<memory>')), /why: Math\.random breaks frame determinism[\s\S]*fix: use a seeded generator/);
});

test('profile channel-strict: preset is forced to strict, and technical-only or off is an error', () => {
  assert.ok(rulesOf('spring({frame});', CHANNEL).includes('spring'));
  assert.ok(rulesOf("style={{filter: 'blur(4px)'}}", { ...CHANNEL, preset: 'strict' }).includes('filter-blur'));
  assert.throws(() => lintSource('', '<memory>', { ...CHANNEL, preset: 'technical-only' }), /channel-strict.*"technical-only"/);
  assert.throws(() => lintSource('', '<memory>', { ...CHANNEL, preset: 'off' }), /channel-strict.*"off"/);
  assert.throws(() => lintPaths(['.'], { ...CHANNEL, preset: 'off' }), /channel-strict/);
  assert.throws(() => lintSource('', '<memory>', { profile: 'loose' as never }), /Invalid lint profile/);
  const cli = spawnSync(process.execPath, [KIT_LINT, '--profile=channel-strict', '--preset=off', GOOD], { encoding: 'utf8' });
  assert.equal(cli.status, 1);
  assert.match(cli.stderr, /channel-strict/);
  const cliOk = spawnSync(process.execPath, [KIT_LINT, '--profile', 'channel-strict', GOOD], { encoding: 'utf8' });
  assert.equal(cliOk.status, 0);
});

test('profile channel-strict: style rules cannot be disabled, technical rules can', () => {
  const styleIds = [...RULES.filter((r) => r.category === 'style').map((r) => r.id), ...PATH_RULES.filter((r) => r.category === 'style').map((r) => r.id)];
  assert.ok(styleIds.length >= 15);
  for (const id of styleIds) {
    assert.throws(() => lintSource('', '<memory>', { ...CHANNEL, disableRules: [id] }), /does not allow disabling the style rule/, id);
  }
  assert.deepEqual(rulesOf('const r = Math.random();', { ...CHANNEL, disableRules: ['math-random'] }), []);
  assert.deepEqual(rulesOf('const r = Math.random();', { ...CHANNEL, disableRules: ['asset-without-meta'] }), ['math-random']);
  const cli = spawnSync(process.execPath, [KIT_LINT, '--profile=channel-strict', '--disable=spring', GOOD], { encoding: 'utf8' });
  assert.equal(cli.status, 1);
});

test('profile channel-strict: lint-allow is forbidden for style rules and needs a reason for technical rules', () => {
  // style: forbidden, with or without a reason; the rule itself still fires
  assert.deepEqual(rulesOf('spring({}) // lint-allow: spring', CHANNEL), ['lint-allow-forbidden', 'spring']);
  assert.deepEqual(rulesOf('spring({}) // lint-allow: spring -- the brief wants it', CHANNEL), ['lint-allow-forbidden', 'spring']);
  assert.deepEqual(rulesOf('spring({}) /* lint-allow: spring -- the brief wants it */', CHANNEL), ['lint-allow-forbidden', 'spring']);
  // technical: a reason is required
  assert.deepEqual(rulesOf('const r = Math.random(); // lint-allow: math-random', CHANNEL), ['lint-allow-needs-reason', 'math-random']);
  assert.deepEqual(rulesOf('const r = Math.random(); // lint-allow: math-random --', CHANNEL), ['lint-allow-needs-reason', 'math-random']);
  assert.deepEqual(rulesOf('const r = Math.random(); // lint-allow: math-random -- negative control for the guard test', CHANNEL), []);
  assert.deepEqual(rulesOf('const r = Math.random(); /* lint-allow: math-random -- negative control */', CHANNEL), []);
  // the allowance names exactly one rule
  assert.deepEqual(rulesOf('const r = Math.random(); // lint-allow: transform-3d -- not this one', CHANNEL), ['math-random']);
  // a style allowance on a line with no style hit is still an error
  assert.deepEqual(rulesOf('const a = 1; // lint-allow: trail', CHANNEL), ['lint-allow-forbidden']);
  const out = formatFindings(lintSource('spring({}) // lint-allow: spring', '<memory>', CHANNEL));
  assert.match(out, /why: the channel-strict profile allows no lint-allow escape for a style rule/);
  assert.match(out, /fix: .*underlying rule/);
});

test('profile default: lint-allow keeps working without a reason (only unknown ids are new errors)', () => {
  assert.deepEqual(lintSource('spring({}) // lint-allow: spring', '<memory>', STRICT), []);
  assert.deepEqual(lintSource('const r = Math.random(); // lint-allow: math-random', '<memory>', {}), []);
  assert.deepEqual(lintSource('const r = Math.random(); // lint-allow: math-random (negative control)', '<memory>', { profile: 'default' }), []);
  assert.deepEqual(lintSource('spring({frame});', '<memory>', { profile: 'default' }), []);
});

test('svg and html files are linted (style and technical rules)', () => {
  const dir = fs.mkdtempSync(path.join(import.meta.dirname, '..', '.kit-test-out-lint-'));
  try {
    fs.writeFileSync(path.join(dir, 'glow.svg'), '<svg>\n  <filter id="f">\n    <feGaussianBlur stdDeviation="4" />\n  </filter>\n</svg>\n');
    fs.writeFileSync(
      path.join(dir, 'page.html'),
      '<style>\n  .a { text-shadow: 0 0 4px red; }\n  .b { will-change: transform; }\n</style>\n<div style="filter: blur(3px)"></div>\n',
    );
    fs.writeFileSync(path.join(dir, 'clean.svg'), '<svg><rect width="4" height="4" /></svg>\n');
    const strict = lintPaths([dir], { root: dir, ...STRICT })
      .map((f) => `${f.file}:${f.line}:${f.rule}`)
      .sort();
    assert.deepEqual(strict, ['glow.svg:3:svg-blur', 'page.html:2:text-shadow', 'page.html:3:will-change-transform', 'page.html:5:filter-blur-fn']);
    const channel = lintPaths([dir], { root: dir, ...CHANNEL })
      .map((f) => f.rule)
      .sort();
    assert.deepEqual(channel, ['filter-blur-fn', 'svg-blur', 'text-shadow', 'will-change-transform']);
    // default preset: only the technical rule fires in html
    assert.deepEqual(lintPaths([dir], { root: dir }).map((f) => `${f.file}:${f.rule}`), ['page.html:will-change-transform']);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('multi-line values: a declaration whose value continues on the next lines is caught at its first line', () => {
  const hit = (src: string, rule: string, line = 1) =>
    assert.ok(lintSource(src, '<memory>', STRICT).some((f) => f.rule === rule && f.line === line), `${rule}: ${src}`);
  hit("const s = {\n  boxShadow:\n    '0 0 8px red, 0 0 16px blue',\n};", 'box-shadow-glow', 2);
  hit('const s = {\n  boxShadow: `\n    0 0 8px red,\n    0 0 16px blue\n  `,\n};', 'box-shadow-glow', 2);
  hit('.a {\n  box-shadow:\n    0 0 8px red,\n    0 0 16px blue;\n}', 'box-shadow-glow', 2);
  hit('const t = {\n  overshoot:\n    0.3,\n};', 'overshoot', 2);
  hit("const s = {\n  filter:\n    'blur(4px)',\n};", 'filter-blur', 2);
  hit('const e = Easing.bezier(\n  0.34,\n  1.56,\n  0.64,\n  1,\n);', 'bezier-overshoot');
  hit('const f = blur(\n  4,\n);', 'filter-blur-fn');
  hit("const s = {\n  willChange:\n    'transform',\n};", 'will-change-transform', 2);
  hit("const s = {\n  textTransform:\n    'uppercase',\n};", 'text-transform-case', 2);
  // clean multi-line values stay clean
  const clean = [
    "const s = {\n  boxShadow:\n    '2px 2px 0 0 rgba(0,0,0,0.2), 4px 4px 0 0 rgba(0,0,0,0.1)',\n};",
    'const s = {\n  boxShadow: `\n    2px 2px 0 0 red,\n    4px 4px 0 0 blue\n  `,\n};',
    "const s = {\n  boxShadow: shadow,\n  note: '0 0 8px red, 0 0 16px blue',\n};",
    'const t = {\n  overshoot:\n    0,\n};',
    'const e = Easing.bezier(\n  0.42,\n  0,\n  0.58,\n  1,\n);',
    "const s = {\n  willChange:\n    'opacity',\n  transform: 'translate(1px, 1px)',\n};",
  ];
  for (const src of clean) assert.deepEqual(lintSource(src, '<memory>', STRICT), [], src);
  // a lint-allow on any line of the declaration covers it; channel-strict still rejects that allowance
  const allowed = 'const s = {\n  overshoot:\n    0.3, // lint-allow: overshoot\n};';
  assert.deepEqual(lintSource(allowed, '<memory>', STRICT), []);
  assert.ok(lintSource(allowed, '<memory>', CHANNEL).some((f) => f.rule === 'lint-allow-forbidden'));
  assert.ok(lintSource(allowed, '<memory>', CHANNEL).some((f) => f.rule === 'overshoot'));
});

test('known limit: a token split in the middle across lines, or a value built at runtime, is not seen (StyleGuard covers it)', () => {
  assert.deepEqual(lintSource('const v = spring\n(  {frame});', '<memory>', STRICT), []);
  assert.deepEqual(lintSource('const e = Easing\n  .bounce;', '<memory>', STRICT), []);
  assert.deepEqual(lintSource("const k = 'text' + 'Shadow'; style[k] = '0 0 4px red';", '<memory>', STRICT), []);
});
