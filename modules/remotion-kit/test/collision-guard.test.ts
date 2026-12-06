import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  checkCollisions,
  isCollisionAllowed,
  type CollisionAllow,
} from '../src/guards/CollisionGuard.js';

interface Box {
  l: number;
  t: number;
  r: number;
  b: number;
}

class MockElement {
  readonly attrs: Record<string, string>;
  readonly box: Box;
  readonly children: MockElement[] = [];
  parentElement: MockElement | null = null;

  constructor(attrs: Record<string, string>, box: Box) {
    this.attrs = attrs;
    this.box = box;
  }

  append(child: MockElement): this {
    child.parentElement = this;
    this.children.push(child);
    return this;
  }

  getAttribute(name: string): string | null {
    return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null;
  }

  hasAttribute(name: string): boolean {
    return Object.prototype.hasOwnProperty.call(this.attrs, name);
  }

  contains(other: MockElement): boolean {
    let cur: MockElement | null = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  closest(selector: string): MockElement | null {
    const attrName = selector.startsWith('[') && selector.endsWith(']') ? selector.slice(1, -1) : selector;
    let cur: MockElement | null = this;
    while (cur) {
      if (cur.hasAttribute(attrName)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }

  getBoundingClientRect(): DOMRect {
    const { l, t, r, b } = this.box;
    return {
      left: l,
      top: t,
      right: r,
      bottom: b,
      width: r - l,
      height: b - t,
      x: l,
      y: t,
      toJSON: () => ({}),
    };
  }

  querySelectorAll(selector: string): MockElement[] {
    const out: MockElement[] = [];
    const visit = (node: MockElement) => {
      for (const child of node.children) {
        if (matchesSelector(child, selector)) out.push(child);
        visit(child);
      }
    };
    visit(this);
    return out;
  }
}

function matchesSelector(el: MockElement, selector: string): boolean {
  if (selector === '*') return true;
  return selector.split(',').some((part) => {
    const trimmed = part.trim();
    if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
      return el.hasAttribute(trimmed.slice(1, -1));
    }
    return false;
  });
}

function withMockDom<T>(fn: () => T): T {
  const g = globalThis as Record<string, unknown>;
  const prevGetComputedStyle = g.getComputedStyle;
  const prevDocument = g.document;
  g.getComputedStyle = () => ({
    display: 'block',
    visibility: 'visible',
    opacity: '1',
    clipPath: 'none',
    overflowX: 'visible',
    overflowY: 'visible',
  });
  g.document = { body: null, documentElement: null };
  try {
    return fn();
  } finally {
    if (prevGetComputedStyle === undefined) delete g.getComputedStyle;
    else g.getComputedStyle = prevGetComputedStyle;
    if (prevDocument === undefined) delete g.document;
    else g.document = prevDocument;
  }
}

function makeRoot(...nodes: MockElement[]): ParentNode {
  const root = new MockElement({}, { l: 0, t: 0, r: 1920, b: 1080 });
  for (const n of nodes) root.append(n);
  return root as unknown as ParentNode;
}

test('isCollisionAllowed: pair matches independent of argument order', () => {
  const allow: CollisionAllow[] = [{ pair: ['badge', 'title'], reason: 'intentional badge overlap' }];
  assert.equal(isCollisionAllowed(allow, 'badge', 'title'), true);
  assert.equal(isCollisionAllowed(allow, 'title', 'badge'), true);
  assert.equal(isCollisionAllowed(allow, 'badge', 'other'), false);
  assert.equal(isCollisionAllowed(allow, 'other', 'title'), false);
});

test('isCollisionAllowed: single id matches either side and wildcard * matches any pair', () => {
  const single: CollisionAllow[] = [{ id: 'callout', reason: 'callout floats over cards' }];
  assert.equal(isCollisionAllowed(single, 'callout', 'card-1'), true);
  assert.equal(isCollisionAllowed(single, 'card-1', 'callout'), true);
  assert.equal(isCollisionAllowed(single, 'card-1', 'card-2'), false);

  const wildcard: CollisionAllow[] = [{ id: '*', reason: 'collage transition' }];
  assert.equal(isCollisionAllowed(wildcard, 'a', 'b'), true);
  assert.equal(isCollisionAllowed(wildcard, 'x', 'y'), true);
});

test('isCollisionAllowed: frameRange is inclusive and requires a defined frame', () => {
  const allow: CollisionAllow[] = [
    { pair: ['a', 'b'], frameRange: [30, 45], reason: 'crossfade handoff' },
  ];
  assert.equal(isCollisionAllowed(allow, 'a', 'b', 29), false);
  assert.equal(isCollisionAllowed(allow, 'a', 'b', 30), true);
  assert.equal(isCollisionAllowed(allow, 'a', 'b', 38), true);
  assert.equal(isCollisionAllowed(allow, 'a', 'b', 45), true);
  assert.equal(isCollisionAllowed(allow, 'a', 'b', 46), false);
  assert.equal(isCollisionAllowed(allow, 'a', 'b', undefined), false);
});

test('isCollisionAllowed: rejects empty or whitespace-only reason and entries with neither pair nor id', () => {
  const emptyReason: CollisionAllow[] = [
    { pair: ['a', 'b'], reason: '' },
    { id: 'a', reason: '   \t\n  ' },
    { id: '*', reason: '' },
  ];
  assert.equal(isCollisionAllowed(emptyReason, 'a', 'b', 10), false);

  const noTarget: CollisionAllow[] = [{ frameRange: [0, 100], reason: 'missing target' }];
  assert.equal(isCollisionAllowed(noTarget, 'a', 'b', 50), false);
});

test('checkCollisions: data-collision-exempt skips element and descendants of exempt ancestor', () => {
  withMockDom(() => {
    const directExempt = new MockElement(
      { 'data-label': 'stamp', 'data-collision-exempt': '' },
      { l: 10, t: 10, r: 110, b: 60 },
    );
    const normalA = new MockElement({ 'data-label': 'a' }, { l: 10, t: 10, r: 110, b: 60 });
    assert.equal(checkCollisions(makeRoot(directExempt, normalA)).length, 0);

    const exemptWrapper = new MockElement(
      { 'data-collision-exempt': '' },
      { l: 0, t: 0, r: 400, b: 200 },
    );
    const nestedExempt = new MockElement({ 'data-label': 'nested' }, { l: 10, t: 10, r: 110, b: 60 });
    exemptWrapper.append(nestedExempt);
    assert.equal(checkCollisions(makeRoot(exemptWrapper, normalA)).length, 0);

    const normalB = new MockElement({ 'data-label': 'b' }, { l: 20, t: 20, r: 120, b: 70 });
    const violations = checkCollisions(makeRoot(exemptWrapper, normalA, normalB));
    assert.equal(violations.length, 1);
  });
});

test('checkCollisions: label-label allow suppresses overlap and minGap violations', () => {
  withMockDom(() => {
    const a = new MockElement({ 'data-label': 'a' }, { l: 0, t: 0, r: 100, b: 40 });
    const b = new MockElement({ 'data-label': 'b' }, { l: 50, t: 10, r: 150, b: 50 });
    const root = makeRoot(a, b);

    assert.equal(checkCollisions(root).length, 1);
    assert.equal(
      checkCollisions(root, {
        frame: 20,
        allow: [{ pair: ['b', 'a'], frameRange: [15, 25], reason: 'card stack overlap' }],
      }).length,
      0,
    );
    assert.equal(
      checkCollisions(root, {
        frame: 26,
        allow: [{ pair: ['b', 'a'], frameRange: [15, 25], reason: 'card stack overlap' }],
      }).length,
      1,
    );
    assert.equal(
      checkCollisions(root, {
        frame: 20,
        allow: [{ pair: ['a', 'b'], reason: '   ' }],
      }).length,
      1,
    );

    const c = new MockElement({ 'data-label': 'c' }, { l: 0, t: 0, r: 100, b: 40 });
    const d = new MockElement({ 'data-label': 'd' }, { l: 104, t: 0, r: 200, b: 40 });
    const gapRoot = makeRoot(c, d);
    assert.equal(checkCollisions(gapRoot, { minGap: 10 }).length, 1);
    assert.equal(
      checkCollisions(gapRoot, {
        minGap: 10,
        allow: [{ id: 'd', reason: 'tightly paired chips' }],
      }).length,
      0,
    );
  });
});

test('checkCollisions: label-zone allow suppresses overlap with protected zones', () => {
  withMockDom(() => {
    const label = new MockElement({ 'data-label': 'caption' }, { l: 10, t: 10, r: 120, b: 50 });
    const zone = new MockElement({ 'data-protect': 'hero-text' }, { l: 50, t: 20, r: 180, b: 80 });
    const root = makeRoot(label, zone);

    assert.equal(checkCollisions(root).length, 1);
    assert.equal(
      checkCollisions(root, {
        frame: 40,
        allow: [{ pair: ['hero-text', 'caption'], frameRange: [35, 45], reason: 'caption reveal' }],
      }).length,
      0,
    );
    assert.equal(
      checkCollisions(root, {
        frame: 50,
        allow: [{ pair: ['hero-text', 'caption'], frameRange: [35, 45], reason: 'caption reveal' }],
      }).length,
      1,
    );
    assert.equal(
      checkCollisions(root, {
        allow: [{ id: 'caption', reason: 'caption overlays protected area' }],
      }).length,
      0,
    );
  });
});

test('checkCollisions: backward compatibility with numeric minGap argument', () => {
  withMockDom(() => {
    const a = new MockElement({ 'data-label': 'a' }, { l: 0, t: 0, r: 100, b: 40 });
    const b = new MockElement({ 'data-label': 'b' }, { l: 104, t: 0, r: 200, b: 40 });
    const root = makeRoot(a, b);

    assert.equal(checkCollisions(root, 0).length, 0);
    assert.equal(checkCollisions(root, 4).length, 0);
    assert.equal(checkCollisions(root, 8).length, 1);
    assert.equal(checkCollisions(root, { minGap: 8 }).length, 1);
  });
});
