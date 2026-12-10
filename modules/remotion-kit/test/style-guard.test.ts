import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  checkStylesDetailed,
  isStyleAllowed,
  type StyleAllow,
  type StyleException,
  styleExceptionProblem,
  type StyleRuleKind,
} from '../src/guards/StyleGuard.js';
import { MockElement, makeRoot, withMockComputedStyle, type MockStyle } from './harness/style-mock.js';

function kindsOf(findings: { kind: string }[]): StyleRuleKind[] {
  return findings.map((v) => v.kind as StyleRuleKind);
}

// Text shadow is free (owner decision): nothing here is checked in the default profile any more; the palette check is
// strict-only and warns. These helpers read warnings, leaving out the escape-hatch notes (`style-escape`).
type Taste = { kind: string; msg: string; severity?: string };
const notesOf = (r: { warnings: Taste[] }): Taste[] => r.warnings.filter((w) => w.kind === 'style-escape');
const tasteOf = (r: { warnings: Taste[] }): Taste[] => r.warnings.filter((w) => w.kind !== 'style-escape');
function taste(root: Parameters<typeof checkStylesDetailed>[0], opts: Parameters<typeof checkStylesDetailed>[1] = {}): Taste[] {
  return tasteOf(withMockComputedStyle(() => checkStylesDetailed(root, opts)));
}

// Soft and multi-layer box shadows are allowed since 2026-12-09 (kept in the mock to prove no rule fires on them).
const GLOW_SHADOW = 'rgba(0, 0, 0, 0.4) 0px 0px 8px 0px, rgba(0, 0, 0, 0.2) 0px 4px 16px 0px';
const ALL_CSS_VIOLATIONS: MockStyle = {
  filter: 'blur(4px)',
  textShadow: '0px 2px 4px rgba(0, 0, 0, 0.5)',
  boxShadow: GLOW_SHADOW,
};

test('isStyleAllowed: matches id, wildcard, kinds, inclusive frameRange, and requires non-empty reason', () => {
  const allow: StyleAllow[] = [
    { id: 'card', kinds: ['palette', 'text-shadow'], frameRange: [10, 20], reason: 'intentional soft reveal' },
  ];

  assert.equal(isStyleAllowed(allow, 'card', 'palette', 10), true);
  assert.equal(isStyleAllowed(allow, 'card', 'palette', 20), true);
  assert.equal(isStyleAllowed(allow, 'card', 'style-config', 15), false);
  assert.equal(isStyleAllowed(allow, 'card', 'palette', 9), false);
  assert.equal(isStyleAllowed(allow, 'card', 'palette', 21), false);
  assert.equal(isStyleAllowed(allow, 'card', 'palette', undefined), false);
  assert.equal(isStyleAllowed(allow, 'other', 'palette', 15), false);

  // Wildcard matches any id, including empty id, but only together with a frameRange
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [0, 100], reason: 'scene opt-out' }], '', 'palette', 5), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['palette'], frameRange: [0, 10], reason: 'svg only' }], 'any', 'palette', 10), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['palette'], frameRange: [0, 10], reason: 'svg only' }], 'any', 'style-config', 5), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [0, 10], reason: 'range' }], 'any', 'palette', 11), false);
  assert.equal(isStyleAllowed([{ id: '*', reason: 'global opt-out' }], '', 'palette', 5), false, 'blanket wildcard is rejected');
  assert.equal(isStyleAllowed([{ id: '*', reason: 'global opt-out' }], 'any', 'palette'), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [10, 0], reason: 'inverted range' }], 'any', 'palette', 5), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [Number.NaN, 5], reason: 'nan range' }], 'any', 'palette', 1), false);

  // Empty id in entry never matches empty element id
  assert.equal(isStyleAllowed([{ id: '', reason: 'missing id' }], '', 'palette'), false);

  // Empty kinds array matches nothing
  assert.equal(isStyleAllowed([{ id: 'card', kinds: [], reason: 'none' }], 'card', 'palette'), false);

  // Empty or whitespace-only reason is rejected
  assert.equal(isStyleAllowed([{ id: 'card', reason: '' }], 'card', 'palette'), false);
  assert.equal(isStyleAllowed([{ id: 'card', reason: '   \t\n ' }], 'card', 'palette'), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [0, 9], reason: '   ' }], 'card', 'palette', 1), false);

  // Valid later entry still matches even if an earlier entry has an empty reason
  assert.equal(
    isStyleAllowed(
      [
        { id: 'card', reason: '  ' },
        { id: 'card', reason: 'documented exception' },
      ],
      'card',
      'palette',
    ),
    true,
  );
});

test('checkStyles: nothing is a finding in the default profile (text shadow, blur filters, soft box shadows, SVG blur)', () => {
  const root = makeRoot([
    new MockElement('div', { id: 'panel', style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'frosted', style: { backdropFilter: 'blur(6px)' } }),
    new MockElement('feGaussianBlur', { attrs: { stdDeviation: '3' } }),
  ]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(res.violations, []);
  assert.deepEqual(res.warnings, []);
});

test('checkStyles: a data-style-exempt reason text raises no warning', () => {
  const root = makeRoot([new MockElement('div', { id: 'a', attrs: { 'data-style-exempt': 'soft focus pull on the hero card' }, style: ALL_CSS_VIOLATIONS })]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(res.warnings, []);
});

test('checkStyles: empty, "true" and "*" data-style-exempt exempt nothing and warn (default profile)', () => {
  for (const val of ['', 'true', 'TRUE', '*', '  ']) {
    const root = makeRoot([
      new MockElement('div', { id: 'exempt-box', attrs: { 'data-style-exempt': val }, style: ALL_CSS_VIOLATIONS }),
      new MockElement('feGaussianBlur', { attrs: { 'data-style-exempt': val, stdDeviation: '2' } }),
    ]);
    const res = withMockComputedStyle(() => checkStylesDetailed(root));
    assert.deepEqual(tasteOf(res), [], `value "${val}"`);
    assert.equal(notesOf(res).length, 2, `value "${val}" warns once per carrying element`);
    assert.ok(notesOf(res).every((w) => w.kind === 'style-escape' && w.severity === 'warn' && /reason/.test(w.msg)));
  }
});

test('checkStyles: a bare kind list (including the removed text-shadow and filter kinds) stays a kind list and warns about the missing reason', () => {
  const root = makeRoot([
    new MockElement('div', { id: 'one', attrs: { 'data-style-exempt': 'text-shadow' }, style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'two', attrs: { 'data-style-exempt': 'text-shadow,' }, style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'three', attrs: { 'data-style-exempt': ' filter, svg-blur box-shadow-glow ' }, style: ALL_CSS_VIOLATIONS }),
  ]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(tasteOf(res), []);
  assert.equal(notesOf(res).length, 3);
  assert.ok(notesOf(res).every((w) => /without a reason/.test(w.msg)));
});

test('types: removed kinds are accepted by StyleAllow.kinds and StyleException.kind so existing callers compile', () => {
  const allow: StyleAllow[] = [{ id: 'hero', kinds: ['text-shadow', 'filter', 'border-radius'], reason: 'old entry' }];
  const exceptions: StyleException[] = [{ kind: 'text-shadow', frameRange: [0, 5], reason: 'old entry' }];
  assert.equal(isStyleAllowed(allow, 'hero', 'palette'), false, 'a removed kind never matches a live one');
  assert.equal(styleExceptionProblem(exceptions[0]), null, 'a removed kind is a valid no-op exception');
});
