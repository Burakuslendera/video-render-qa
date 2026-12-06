import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  checkStyles,
  isStyleAllowed,
  type StyleAllow,
  type StyleRuleKind,
} from '../src/guards/StyleGuard.js';
import type { Violation } from '../src/guards/runtime.js';

interface MockStyle {
  filter?: string;
  backdropFilter?: string;
  textShadow?: string;
  boxShadow?: string;
}

class MockElement {
  readonly tagName: string;
  readonly id: string;
  readonly attrs: Record<string, string>;
  readonly style: MockStyle;
  parent: MockElement | null = null;
  readonly children: MockElement[] = [];

  constructor(
    tagName: string,
    opts: {
      id?: string;
      attrs?: Record<string, string>;
      style?: MockStyle;
      children?: MockElement[];
    } = {},
  ) {
    this.tagName = tagName;
    this.id = opts.id ?? '';
    this.attrs = { ...(opts.attrs ?? {}) };
    if (this.id && !('id' in this.attrs)) this.attrs.id = this.id;
    this.style = opts.style ?? {};
    for (const child of opts.children ?? []) {
      child.parent = this;
      this.children.push(child);
    }
  }

  getAttribute(name: string): string | null {
    return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null;
  }

  hasAttribute(name: string): boolean {
    return Object.prototype.hasOwnProperty.call(this.attrs, name);
  }

  closest(selector: string): MockElement | null {
    const attrMatch = /^\[([a-zA-Z0-9_-]+)\]$/.exec(selector.trim());
    if (!attrMatch) return null;
    const attrName = attrMatch[1];
    let cur: MockElement | null = this;
    while (cur) {
      if (cur.hasAttribute(attrName)) return cur;
      cur = cur.parent;
    }
    return null;
  }
}

function makeRoot(elements: MockElement[]): ParentNode {
  const flat: MockElement[] = [];
  const walk = (el: MockElement) => {
    flat.push(el);
    for (const child of el.children) walk(child);
  };
  for (const el of elements) walk(el);

  return {
    querySelectorAll(selector: string) {
      if (selector === '*') return flat as unknown as NodeListOf<Element>;
      const tags = new Set(selector.split(',').map((s) => s.trim().toLowerCase()));
      return flat.filter((el) => tags.has(el.tagName.toLowerCase())) as unknown as NodeListOf<Element>;
    },
  } as unknown as ParentNode;
}

function withMockComputedStyle<T>(fn: () => T): T {
  const prev = (globalThis as { getComputedStyle?: typeof getComputedStyle }).getComputedStyle;
  (globalThis as { getComputedStyle?: unknown }).getComputedStyle = (el: MockElement) => ({
    filter: el.style.filter ?? 'none',
    textShadow: el.style.textShadow ?? 'none',
    boxShadow: el.style.boxShadow ?? 'none',
    getPropertyValue(prop: string): string {
      if (prop === 'backdrop-filter') return el.style.backdropFilter ?? 'none';
      return '';
    },
  });
  try {
    return fn();
  } finally {
    if (prev === undefined) {
      delete (globalThis as { getComputedStyle?: typeof getComputedStyle }).getComputedStyle;
    } else {
      (globalThis as { getComputedStyle?: typeof getComputedStyle }).getComputedStyle = prev;
    }
  }
}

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

  // Wildcard matches any id, including empty id
  assert.equal(isStyleAllowed([{ id: '*', reason: 'global opt-out' }], '', 'svg-blur'), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['svg-blur'], reason: 'svg only' }], 'any', 'svg-blur'), true);
  assert.equal(isStyleAllowed([{ id: '*', kinds: ['svg-blur'], reason: 'svg only' }], 'any', 'filter'), false);

  // Empty id in entry never matches empty element id
  assert.equal(isStyleAllowed([{ id: '', reason: 'missing id' }], '', 'filter'), false);

  // Empty kinds array matches nothing
  assert.equal(isStyleAllowed([{ id: 'card', kinds: [], reason: 'none' }], 'card', 'filter'), false);

  // Empty or whitespace-only reason is rejected
  assert.equal(isStyleAllowed([{ id: 'card', reason: '' }], 'card', 'filter'), false);
  assert.equal(isStyleAllowed([{ id: 'card', reason: '   \t\n ' }], 'card', 'filter'), false);
  assert.equal(isStyleAllowed([{ id: '*', reason: '   ' }], 'card', 'filter'), false);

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

test('checkStyles: data-style-exempt full exemption with empty, "true", and "*" values', () => {
  for (const val of ['', 'true', '*']) {
    const root = makeRoot([
      new MockElement('div', {
        id: 'exempt-box',
        attrs: { 'data-style-exempt': val },
        style: ALL_CSS_VIOLATIONS,
      }),
      new MockElement('feGaussianBlur', {
        attrs: { 'data-style-exempt': val, stdDeviation: '2' },
      }),
    ]);

    const violations = withMockComputedStyle(() => checkStyles(root));
    assert.deepEqual(violations, [], `expected full exemption for data-style-exempt="${val}"`);
  }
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

  const violations = withMockComputedStyle(() => checkStyles(root));
  assert.deepEqual(kindsOf(violations), ['box-shadow-glow', 'text-shadow', 'svg-blur']);
});

test('checkStyles: data-style-exempt inherits from ancestor (full and partial)', () => {
  const fullGroup = new MockElement('section', {
    attrs: { 'data-style-exempt': '' },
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
      allow: [{ id: '*', kinds: ['filter', 'svg-blur'], reason: 'intentional blur scene' }],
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
