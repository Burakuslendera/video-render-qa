import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  checkStylesDetailed,
  isStyleAllowed,
  type StyleAllow,
  type StyleRuleKind,
} from '../src/guards/StyleGuard.js';
import { MockElement, makeRoot, withMockComputedStyle, type MockStyle } from './harness/style-mock.js';

function kindsOf(findings: { kind: string }[]): StyleRuleKind[] {
  return findings.map((v) => v.kind as StyleRuleKind);
}

// Taste checks (blur filter, text-shadow, palette) are warnings since 2026-12-09: they never become violations. These
// helpers read them from `warnings`, leaving out the escape-hatch notes (`style-escape`).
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
  assert.equal(isStyleAllowed(allow, 'card', 'text-shadow', 20), true);
  assert.equal(isStyleAllowed(allow, 'card', 'style-config', 15), false);
  assert.equal(isStyleAllowed(allow, 'card', 'palette', 9), false);
  assert.equal(isStyleAllowed(allow, 'card', 'palette', 21), false);
  assert.equal(isStyleAllowed(allow, 'card', 'palette', undefined), false);
  assert.equal(isStyleAllowed(allow, 'other', 'palette', 15), false);

  // Wildcard matches any id, including empty id, but only together with a frameRange
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [0, 100], reason: 'scene opt-out' }], '', 'palette', 5), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['palette'], frameRange: [0, 10], reason: 'svg only' }], 'any', 'palette', 10), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['palette'], frameRange: [0, 10], reason: 'svg only' }], 'any', 'text-shadow', 5), false);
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

test('checkStyles: reports only text-shadow (a warning); blur filters, soft box shadows and SVG blur primitives are not findings', () => {
  const root = makeRoot([
    new MockElement('div', { id: 'panel', style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'frosted', style: { backdropFilter: 'blur(6px)' } }),
    new MockElement('feGaussianBlur', { attrs: { stdDeviation: '3' } }),
  ]);

  const violations = taste(root);
  assert.deepEqual(kindsOf(violations), ['text-shadow']);
});

test('checkStyles: data-style-exempt with a reason text exempts every rule kind', () => {
  const root = makeRoot([
    new MockElement('div', {
      id: 'exempt-box',
      attrs: { 'data-style-exempt': 'soft focus pull on the hero card' },
      style: ALL_CSS_VIOLATIONS,
    }),
    new MockElement('feGaussianBlur', {
      attrs: { 'data-style-exempt': 'soft focus pull on the hero card', stdDeviation: '2' },
    }),
  ]);

  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(tasteOf(res), []);
  assert.deepEqual(notesOf(res), [], 'a clean reason text raises no warning');
});

test('checkStyles: empty, "true" and "*" data-style-exempt exempt nothing and warn (default profile)', () => {
  for (const val of ['', 'true', 'TRUE', '*', '  ']) {
    const root = makeRoot([
      new MockElement('div', { id: 'exempt-box', attrs: { 'data-style-exempt': val }, style: ALL_CSS_VIOLATIONS }),
      new MockElement('feGaussianBlur', { attrs: { 'data-style-exempt': val, stdDeviation: '2' } }),
    ]);
    const res = withMockComputedStyle(() => checkStylesDetailed(root));
    assert.deepEqual(kindsOf(tasteOf(res)), ['text-shadow'], `value "${val}" must not exempt`);
    assert.equal(notesOf(res).length, 2, `value "${val}" warns once per carrying element`);
    assert.ok(notesOf(res).every((w) => w.kind === 'style-escape' && w.severity === 'warn' && /reason/.test(w.msg)));
  }
});

test('checkStyles: data-style-exempt-kinds narrows a reason text to the listed kinds', () => {
  const root = makeRoot([
    new MockElement('div', {
      attrs: { 'data-style-exempt': 'frosted title plate', 'data-style-exempt-kinds': 'palette' },
      style: ALL_CSS_VIOLATIONS,
    }),
  ]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(kindsOf(tasteOf(res)), ['text-shadow']);
  assert.deepEqual(notesOf(res), []);
});

test('checkStyles: data-style-exempt bare kind list (whitespace and comma separated) still works but warns about the missing reason', () => {
  const root = makeRoot([
    new MockElement('div', { id: 'one', attrs: { 'data-style-exempt': 'text-shadow' }, style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'two', attrs: { 'data-style-exempt': 'text-shadow,' }, style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'three', attrs: { 'data-style-exempt': ' text-shadow ' }, style: ALL_CSS_VIOLATIONS }),
  ]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(tasteOf(res), []);
  assert.equal(notesOf(res).length, 3);
  assert.ok(notesOf(res).every((w) => /without a reason/.test(w.msg)));
});

test('checkStyles: a legacy bare kind list that names a removed kind stays a kind list (only its live kinds are exempt)', () => {
  const root = makeRoot([
    // "filter" and "svg-blur" no longer exist; the list is still a kind list, not a reason text that exempts everything
    new MockElement('div', { id: 'removed-only', attrs: { 'data-style-exempt': 'filter' }, style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'removed-many', attrs: { 'data-style-exempt': 'filter, svg-blur box-shadow-glow' }, style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'mixed', attrs: { 'data-style-exempt': 'filter, text-shadow' }, style: ALL_CSS_VIOLATIONS }),
  ]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  // only the "mixed" element is exempt from text-shadow; the two removed-only lists exempt nothing live
  assert.equal(tasteOf(res).filter((w) => w.kind === 'text-shadow').length, 2);
  assert.ok(tasteOf(res).every((w) => !/mixed/.test(w.msg)), 'the element that lists text-shadow is exempt');
  assert.equal(notesOf(res).length, 3, 'each bare kind list still warns about the missing reason');
  assert.ok(notesOf(res).every((w) => /without a reason/.test(w.msg)));
});

test('checkStyles: data-style-exempt inherits from ancestor (full and partial)', () => {
  const fullGroup = new MockElement('section', {
    attrs: { 'data-style-exempt': 'intentional blur scene, approved' },
    children: [
      new MockElement('div', { style: ALL_CSS_VIOLATIONS }),
      new MockElement('svg', {
        children: [new MockElement('feGaussianBlur', { attrs: { stdDeviation: '4' } })],
      }),
    ],
  });

  const partialGroup = new MockElement('section', {
    attrs: { 'data-style-exempt': 'intentional blur scene', 'data-style-exempt-kinds': 'palette' },
    children: [
      new MockElement('div', { id: 'child', style: ALL_CSS_VIOLATIONS }),
      new MockElement('svg', {
        children: [new MockElement('feGaussianBlur', { attrs: { stdDeviation: '4' } })],
      }),
    ],
  });

  const root = makeRoot([fullGroup, partialGroup]);
  const violations = taste(root);
  assert.deepEqual(kindsOf(violations), ['text-shadow']);
});

test('checkStyles: allow resolves element id via data-style-id, data-label, id, and wildcard', () => {
  const root = makeRoot([
    new MockElement('div', {
      id: 'fallback-id',
      attrs: { 'data-style-id': 'custom-style-id', 'data-label': 'ignored-label' },
      style: { filter: 'blur(3px)' },
    }),
    new MockElement('div', {
      id: 'ignored-id',
      attrs: { 'data-label': 'card-label' },
      style: { textShadow: '0px 1px 2px black' },
    }),
    new MockElement('div', {
      id: 'plain-id',
      style: { boxShadow: GLOW_SHADOW },
    }),
  ]);

  // Verify data-style-id takes precedence over data-label and id
  const wrongPriority = taste(root, {
      allow: [
        { id: 'ignored-label', reason: 'should not match when data-style-id is set' },
        { id: 'fallback-id', reason: 'should not match when data-style-id is set' },
        { id: 'ignored-id', reason: 'should not match when data-label is set' },
      ],
  });
  assert.deepEqual(kindsOf(wrongPriority), ['text-shadow']);

  // Verify exact matching for all three identity sources
  const exactMatch = taste(root, {
      allow: [
        { id: 'custom-style-id', reason: 'backdrop blur card' },
        { id: 'card-label', reason: 'title contrast shadow' },
        { id: 'plain-id', reason: 'ambient glow panel' },
      ],
  });
  assert.deepEqual(exactMatch, []);

  // Verify wildcard matches unnamed elements including SVG blur primitives
  const unnamedRoot = makeRoot([
    new MockElement('div', { style: { textShadow: '0px 1px 2px black' } }),
    new MockElement('feGaussianBlur', { attrs: { stdDeviation: '2' } }),
  ]);
  assert.deepEqual(kindsOf(taste(unnamedRoot, { frame: 12 })), ['text-shadow'], 'unnamed element: warned without an allow');
  const wildcardMatch = taste(unnamedRoot, {
      frame: 12,
      allow: [{ id: '*', kinds: ['text-shadow', 'palette'], frameRange: [0, 30], reason: 'intentional blur scene' }],
  });
  assert.deepEqual(wildcardMatch, []);
});

test('checkStyles: allow enforces kinds, frameRange, and rejects empty reason', () => {
  const root = makeRoot([
    new MockElement('div', {
      attrs: { 'data-style-id': 'hero' },
      style: ALL_CSS_VIOLATIONS,
    }),
  ]);

  const allow: StyleAllow[] = [
    { id: 'hero', kinds: ['text-shadow'], frameRange: [30, 60], reason: 'hero title plate' },
    { id: 'hero', kinds: ['text-shadow'], frameRange: [70, 80], reason: '   ' },
    { id: 'hero', kinds: ['palette'], frameRange: [0, 99], reason: 'another kind' },
  ];
  const at = (frame?: number) => kindsOf(taste(root, { frame, allow }));
  assert.deepEqual(at(45), [], 'inside the frame range with a reason: silenced');
  assert.deepEqual(at(30), []);
  assert.deepEqual(at(60), []);
  assert.deepEqual(at(29), ['text-shadow'], 'before the range');
  assert.deepEqual(at(61), ['text-shadow'], 'after the range');
  assert.deepEqual(at(75), ['text-shadow'], 'a blank reason silences nothing');
  assert.deepEqual(at(undefined), ['text-shadow'], 'unknown frame never matches');
});

test('taste checks warn and never become violations (default profile)', () => {
  const root = makeRoot([new MockElement('div', { id: 'panel', style: ALL_CSS_VIOLATIONS })]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(res.violations, [], 'no violation: nothing here may fail a render');
  assert.deepEqual(kindsOf(tasteOf(res)), ['text-shadow']);
  assert.ok(tasteOf(res).every((w) => (w as { severity?: string }).severity === 'warn'));
});
