import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  checkStyles,
  checkStylesDetailed,
  isStyleAllowed,
  type StyleAllow,
  type StyleRuleKind,
} from '../src/guards/StyleGuard.js';
import type { Violation } from '../src/guards/runtime.js';
import { MockElement, makeRoot, withMockComputedStyle, type MockStyle } from './harness/style-mock.js';

function kindsOf(violations: Violation[]): StyleRuleKind[] {
  return violations.map((v) => {
    if (typeof v === 'string') assert.fail(`expected structured violation, got "${v}"`);
    return v.kind as StyleRuleKind;
  });
}

const GLOW_SHADOW = 'rgba(0, 0, 0, 0.4) 0px 0px 8px 0px, rgba(0, 0, 0, 0.2) 0px 4px 16px 0px';
const ALL_CSS_VIOLATIONS: MockStyle = {
  filter: 'blur(4px)',
  textShadow: '0px 2px 4px rgba(0, 0, 0, 0.5)',
  boxShadow: GLOW_SHADOW,
};

test('isStyleAllowed: matches id, wildcard, kinds, inclusive frameRange, and requires non-empty reason', () => {
  const allow: StyleAllow[] = [
    { id: 'card', kinds: ['filter', 'text-shadow'], frameRange: [10, 20], reason: 'intentional soft reveal' },
  ];

  assert.equal(isStyleAllowed(allow, 'card', 'filter', 10), true);
  assert.equal(isStyleAllowed(allow, 'card', 'text-shadow', 20), true);
  assert.equal(isStyleAllowed(allow, 'card', 'box-shadow-glow', 15), false);
  assert.equal(isStyleAllowed(allow, 'card', 'filter', 9), false);
  assert.equal(isStyleAllowed(allow, 'card', 'filter', 21), false);
  assert.equal(isStyleAllowed(allow, 'card', 'filter', undefined), false);
  assert.equal(isStyleAllowed(allow, 'other', 'filter', 15), false);

  // Wildcard matches any id, including empty id, but only together with a frameRange
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [0, 100], reason: 'scene opt-out' }], '', 'svg-blur', 5), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['svg-blur'], frameRange: [0, 10], reason: 'svg only' }], 'any', 'svg-blur', 10), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['svg-blur'], frameRange: [0, 10], reason: 'svg only' }], 'any', 'filter', 5), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [0, 10], reason: 'range' }], 'any', 'filter', 11), false);
  assert.equal(isStyleAllowed([{ id: '*', reason: 'global opt-out' }], '', 'svg-blur', 5), false, 'blanket wildcard is rejected');
  assert.equal(isStyleAllowed([{ id: '*', reason: 'global opt-out' }], 'any', 'filter'), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [10, 0], reason: 'inverted range' }], 'any', 'filter', 5), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [Number.NaN, 5], reason: 'nan range' }], 'any', 'filter', 1), false);

  // Empty id in entry never matches empty element id
  assert.equal(isStyleAllowed([{ id: '', reason: 'missing id' }], '', 'filter'), false);

  // Empty kinds array matches nothing
  assert.equal(isStyleAllowed([{ id: 'card', kinds: [], reason: 'none' }], 'card', 'filter'), false);

  // Empty or whitespace-only reason is rejected
  assert.equal(isStyleAllowed([{ id: 'card', reason: '' }], 'card', 'filter'), false);
  assert.equal(isStyleAllowed([{ id: 'card', reason: '   \t\n ' }], 'card', 'filter'), false);
  assert.equal(isStyleAllowed([{ id: '*', frameRange: [0, 9], reason: '   ' }], 'card', 'filter', 1), false);

  // Valid later entry still matches even if an earlier entry has an empty reason
  assert.equal(
    isStyleAllowed(
      [
        { id: 'card', reason: '  ' },
        { id: 'card', reason: 'documented exception' },
      ],
      'card',
      'box-shadow-glow',
    ),
    true,
  );
});

test('checkStyles: reports all four rule kinds without exemptions', () => {
  const root = makeRoot([
    new MockElement('div', { id: 'panel', style: ALL_CSS_VIOLATIONS }),
    new MockElement('div', { id: 'frosted', style: { backdropFilter: 'blur(6px)' } }),
    new MockElement('feGaussianBlur', { attrs: { stdDeviation: '3' } }),
  ]);

  const violations = withMockComputedStyle(() => checkStyles(root));
  assert.deepEqual(kindsOf(violations), ['filter', 'text-shadow', 'box-shadow-glow', 'filter', 'svg-blur']);
});

test('checkStyles: data-style-exempt with a reason text exempts all four rule kinds', () => {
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
  assert.deepEqual(res.violations, []);
  assert.deepEqual(res.warnings, [], 'a clean reason text raises no warning');
});

test('checkStyles: empty, "true" and "*" data-style-exempt exempt nothing and warn (default profile)', () => {
  for (const val of ['', 'true', 'TRUE', '*', '  ']) {
    const root = makeRoot([
      new MockElement('div', { id: 'exempt-box', attrs: { 'data-style-exempt': val }, style: ALL_CSS_VIOLATIONS }),
      new MockElement('feGaussianBlur', { attrs: { 'data-style-exempt': val, stdDeviation: '2' } }),
    ]);
    const res = withMockComputedStyle(() => checkStylesDetailed(root));
    assert.deepEqual(kindsOf(res.violations), ['filter', 'text-shadow', 'box-shadow-glow', 'svg-blur'], `value "${val}" must not exempt`);
    assert.equal(res.warnings.length, 2, `value "${val}" warns once per carrying element`);
    assert.ok(res.warnings.every((w) => w.kind === 'style-escape' && w.severity === 'warn' && /reason/.test(w.msg)));
  }
});

test('checkStyles: data-style-exempt-kinds narrows a reason text to the listed kinds', () => {
  const root = makeRoot([
    new MockElement('div', {
      attrs: { 'data-style-exempt': 'frosted title plate', 'data-style-exempt-kinds': 'filter' },
      style: ALL_CSS_VIOLATIONS,
    }),
  ]);
  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(kindsOf(res.violations), ['text-shadow', 'box-shadow-glow']);
  assert.deepEqual(res.warnings, []);
});

test('checkStyles: data-style-exempt partial kind list (whitespace and comma separated)', () => {
  const root = makeRoot([
    new MockElement('div', {
      id: 'space-list',
      attrs: { 'data-style-exempt': 'filter text-shadow' },
      style: ALL_CSS_VIOLATIONS,
    }),
    new MockElement('div', {
      id: 'comma-list',
      attrs: { 'data-style-exempt': 'filter,box-shadow-glow' },
      style: ALL_CSS_VIOLATIONS,
    }),
    new MockElement('feDropShadow', {
      attrs: { 'data-style-exempt': 'filter, text-shadow', stdDeviation: '2' },
    }),
  ]);

  const res = withMockComputedStyle(() => checkStylesDetailed(root));
  assert.deepEqual(kindsOf(res.violations), ['box-shadow-glow', 'text-shadow', 'svg-blur']);
  assert.equal(res.warnings.length, 3, 'a bare kind list works (legacy) but warns about the missing reason');
  assert.ok(res.warnings.every((w) => /without a reason/.test(w.msg)));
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
    attrs: { 'data-style-exempt': 'filter, svg-blur' },
    children: [
      new MockElement('div', { id: 'child', style: ALL_CSS_VIOLATIONS }),
      new MockElement('svg', {
        children: [new MockElement('feGaussianBlur', { attrs: { stdDeviation: '4' } })],
      }),
    ],
  });

  const root = makeRoot([fullGroup, partialGroup]);
  const violations = withMockComputedStyle(() => checkStyles(root));
  assert.deepEqual(kindsOf(violations), ['text-shadow', 'box-shadow-glow']);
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
  const wrongPriority = withMockComputedStyle(() =>
    checkStyles(root, {
      allow: [
        { id: 'ignored-label', reason: 'should not match when data-style-id is set' },
        { id: 'fallback-id', reason: 'should not match when data-style-id is set' },
        { id: 'ignored-id', reason: 'should not match when data-label is set' },
      ],
    }),
  );
  assert.deepEqual(kindsOf(wrongPriority), ['filter', 'text-shadow', 'box-shadow-glow']);

  // Verify exact matching for all three identity sources
  const exactMatch = withMockComputedStyle(() =>
    checkStyles(root, {
      allow: [
        { id: 'custom-style-id', reason: 'backdrop blur card' },
        { id: 'card-label', reason: 'title contrast shadow' },
        { id: 'plain-id', reason: 'ambient glow panel' },
      ],
    }),
  );
  assert.deepEqual(exactMatch, []);

  // Verify wildcard matches unnamed elements including svg-blur
  const unnamedRoot = makeRoot([
    new MockElement('div', { style: { backdropFilter: 'blur(5px)' } }),
    new MockElement('feGaussianBlur', { attrs: { stdDeviation: '2' } }),
  ]);
  const wildcardMatch = withMockComputedStyle(() =>
    checkStyles(unnamedRoot, {
      frame: 12,
      allow: [{ id: '*', kinds: ['filter', 'svg-blur'], frameRange: [0, 30], reason: 'intentional blur scene' }],
    }),
  );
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
    { id: 'hero', kinds: ['filter', 'text-shadow'], frameRange: [30, 60], reason: 'hero focus transition' },
    { id: 'hero', kinds: ['box-shadow-glow'], frameRange: [30, 60], reason: '   ' },
  ];

  // Inside frameRange: filter and text-shadow allowed; box-shadow-glow rejected due to blank reason
  const inRange = withMockComputedStyle(() => checkStyles(root, { frame: 45, allow }));
  assert.deepEqual(kindsOf(inRange), ['box-shadow-glow']);

  // Inclusive boundary frames
  assert.deepEqual(kindsOf(withMockComputedStyle(() => checkStyles(root, { frame: 30, allow }))), ['box-shadow-glow']);
  assert.deepEqual(kindsOf(withMockComputedStyle(() => checkStyles(root, { frame: 60, allow }))), ['box-shadow-glow']);

  // Outside frameRange or missing frame: all three violations reported
  assert.deepEqual(kindsOf(withMockComputedStyle(() => checkStyles(root, { frame: 29, allow }))), [
    'filter',
    'text-shadow',
    'box-shadow-glow',
  ]);
  assert.deepEqual(kindsOf(withMockComputedStyle(() => checkStyles(root, { frame: 61, allow }))), [
    'filter',
    'text-shadow',
    'box-shadow-glow',
  ]);
  assert.deepEqual(kindsOf(withMockComputedStyle(() => checkStyles(root, { allow }))), [
    'filter',
    'text-shadow',
    'box-shadow-glow',
  ]);
});
