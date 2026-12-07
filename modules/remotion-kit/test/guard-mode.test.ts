import { test } from 'node:test';
import assert from 'node:assert/strict';
import { allowProblems, isAllowed } from '../src/guards/EdgeGuard.js';
import { resolveTextFloorMode } from '../src/guards/TextFloorGuard.js';
import { defaultGuardMode, guardCategoryOf, guardMessage, guardReportLine, resolveGuardMode, resolveGuardPreset, type GuardCategory, type GuardMode, type GuardPreset } from '../src/guards/runtime.js';

const PRESETS: GuardPreset[] = ['technical-only', 'strict', 'off'];
const CATEGORIES: GuardCategory[] = ['technical', 'style'];
const props = (p: unknown) => ({ inputProps: () => p, buildPreset: () => undefined });
const EXPECTED: Record<GuardCategory, Record<GuardPreset, GuardMode>> = {
  technical: { 'technical-only': 'throw', strict: 'throw', off: 'throw' },
  style: { 'technical-only': 'report', strict: 'throw', off: 'report' },
};

test('preset x category matrix via the input prop lintPreset', () => {
  for (const category of CATEGORIES) {
    for (const preset of PRESETS) {
      assert.equal(resolveGuardMode(undefined, category, props({ lintPreset: preset })), EXPECTED[category][preset], `${category} under ${preset}`);
      assert.equal(defaultGuardMode(category, preset), EXPECTED[category][preset]);
    }
  }
});

test('preset x category matrix via the build-time constant', () => {
  for (const category of CATEGORIES) {
    for (const preset of PRESETS) {
      const sources = { inputProps: () => ({}), buildPreset: () => preset };
      assert.equal(resolveGuardMode(undefined, category, sources), EXPECTED[category][preset], `${category} under build preset ${preset}`);
    }
  }
});

test('no preset known: technical throws, style reports (technical-only is the config default)', () => {
  assert.equal(resolveGuardMode(undefined, 'technical', props({})), 'throw');
  assert.equal(resolveGuardMode(undefined, 'style', props({})), 'report');
  assert.equal(resolveGuardMode(undefined, 'style', props(null)), 'report');
  assert.equal(resolveGuardMode(undefined, 'style', { inputProps: () => { throw new Error('outside remotion'); } }), 'report');
  assert.equal(resolveGuardMode(), 'throw', 'default category is technical');
  assert.equal(resolveGuardPreset(props({ lintPreset: 'loud' })), 'technical-only', 'invalid preset counts as technical-only');
});

test('input prop lintPreset wins over the build constant', () => {
  assert.equal(resolveGuardPreset({ inputProps: () => ({ lintPreset: 'strict' }), buildPreset: () => 'off' }), 'strict');
  assert.equal(resolveGuardPreset({ inputProps: () => ({}), buildPreset: () => 'strict' }), 'strict');
});

test('explicit mode prop always wins, in every preset and category', () => {
  for (const category of CATEGORIES) {
    for (const preset of PRESETS) {
      for (const mode of ['throw', 'report'] as GuardMode[]) {
        const other: GuardMode = mode === 'throw' ? 'report' : 'throw';
        assert.equal(resolveGuardMode(mode, category, props({ lintPreset: preset, guardMode: other })), mode, `${mode} prop under ${preset}/${category}`);
      }
    }
  }
});

test('input prop guardMode wins over the preset default', () => {
  assert.equal(resolveGuardMode(undefined, 'style', props({ lintPreset: 'strict', guardMode: 'report' })), 'report');
  assert.equal(resolveGuardMode(undefined, 'style', props({ lintPreset: 'off', guardMode: 'throw' })), 'throw');
  assert.equal(resolveGuardMode(undefined, 'technical', props({ guardMode: 'report' })), 'report');
  assert.equal(resolveGuardMode(undefined, 'technical', props({ guardMode: 'bogus' })), 'throw');
});

test('guard names map to categories: only style is a style guard', () => {
  assert.equal(guardCategoryOf('style'), 'style');
  for (const n of ['overflow', 'collision', 'data', 'edge', 'route']) assert.equal(guardCategoryOf(n), 'technical', n);
});

test('TextFloorGuard keeps its report default under every preset (it never follows the preset)', () => {
  for (const preset of PRESETS) {
    assert.equal(resolveTextFloorMode(undefined, () => ({ lintPreset: preset })), 'report', preset);
  }
  assert.equal(resolveTextFloorMode(undefined, () => ({ lintPreset: 'strict', guardMode: 'throw' })), 'throw');
});

test('guardMessage appends each distinct fix once; a violation without fix adds nothing', () => {
  const m = guardMessage('overflow', 50, [{ msg: 'a', fix: 'do X' }, { msg: 'b', fix: 'do X' }, { msg: 'c', fix: 'do Y' }, 'd']);
  assert.equal(m, 'OVERFLOW @frame 50: a | b | c | d. Fix: do X | do Y');
  assert.equal(guardMessage('edge', 30, ['a', { msg: 'b', id: 'x' }]), 'EDGE @frame 30: a | b');
  assert.equal(JSON.parse(guardReportLine('edge', 3, { msg: 'm', fix: 'f' }).slice('[GUARD] '.length)).fix, 'f');
});

test('EdgeGuard: an allow entry with an empty or blank reason is a violation naming the entry and the fix', () => {
  const bad = allowProblems([
    { id: 'title', frameRange: [30, 45], reason: '' },
    { id: 'note', frameRange: [5, 9], reason: '   ' },
    { id: 'ok', frameRange: [0, 1], reason: 'entry slide' },
  ]);
  assert.equal(bad.length, 2);
  const first = bad[0] as { msg: string; id: string; kind: string; fix: string };
  assert.equal(first.kind, 'allow-reason');
  assert.equal(first.id, 'title');
  assert.match(first.msg, /allow entry for "title" \(frames 30-45\) rejected: its reason is empty/);
  assert.match(first.fix, /set a non-empty reason/);
  const message = guardMessage('edge', 0, bad);
  assert.match(message, /^EDGE @frame 0: allow entry for "title".* \| allow entry for "note"/);
  assert.match(message, /Fix: .*non-empty reason/);
  assert.deepEqual(allowProblems([{ id: 'ok', frameRange: [0, 1], reason: 'entry slide' }]), []);
});

test('EdgeGuard: an entry without a valid reason suppresses nothing', () => {
  assert.equal(isAllowed([{ id: 'title', frameRange: [30, 45], reason: '' }], 'title', 40), false);
  assert.equal(isAllowed([{ id: 'title', frameRange: [30, 45], reason: ' ' }], 'title', 40), false);
  assert.equal(isAllowed([{ id: 'title', frameRange: [30, 45], reason: 'entry slide' }], 'title', 40), true);
});

test('integration: the style-kit build define reaches the guard resolver (strict profile => style throws)', () => {
  const globals = globalThis as Record<string, unknown>;
  const none = { inputProps: () => ({}) };
  try {
    globals.__REMOTION_KIT_LINT_PRESET__ = 'strict';
    assert.equal(resolveGuardPreset(none), 'strict');
    assert.equal(resolveGuardMode(undefined, 'style', none), 'throw');
    globals.__REMOTION_KIT_LINT_PRESET__ = 'technical-only';
    assert.equal(resolveGuardMode(undefined, 'style', none), 'report');
    assert.equal(resolveGuardMode(undefined, 'technical', none), 'throw');
  } finally {
    delete globals.__REMOTION_KIT_LINT_PRESET__;
  }
});
