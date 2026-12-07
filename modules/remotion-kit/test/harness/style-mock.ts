/**
 * DOM-free mock of the parts of Element / getComputedStyle that the StyleGuard reads, so the computed-style logic is
 * unit-tested without a browser. Style keys are camelCase CSS property names.
 */
export type MockStyle = Record<string, string>;

export const SVG_NS = 'http://www.w3.org/2000/svg';

export class MockElement {
  readonly tagName: string;
  readonly id: string;
  readonly attrs: Record<string, string>;
  readonly style: MockStyle;
  readonly namespaceURI: string;
  readonly text: string;
  parent: MockElement | null = null;
  readonly children: MockElement[] = [];

  constructor(
    tagName: string,
    opts: { id?: string; attrs?: Record<string, string>; style?: MockStyle; children?: MockElement[]; svg?: boolean; text?: string } = {},
  ) {
    this.tagName = tagName;
    this.id = opts.id ?? '';
    this.attrs = { ...(opts.attrs ?? {}) };
    if (this.id && !('id' in this.attrs)) this.attrs.id = this.id;
    this.style = opts.style ?? {};
    this.namespaceURI = opts.svg ? SVG_NS : 'http://www.w3.org/1999/xhtml';
    this.text = opts.text ?? '';
    for (const child of opts.children ?? []) {
      child.parent = this;
      this.children.push(child);
    }
  }

  get parentElement(): MockElement | null {
    return this.parent;
  }

  get childNodes(): Array<{ nodeType: number; textContent: string }> {
    return this.text ? [{ nodeType: 3, textContent: this.text }] : [];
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
    let cur: MockElement | null = this;
    while (cur) {
      if (cur.hasAttribute(attrMatch[1])) return cur;
      cur = cur.parent;
    }
    return null;
  }
}

export function makeRoot(elements: MockElement[]): ParentNode {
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

const camel = (prop: string) => prop.replace(/-([a-z])/g, (_, c: string) => c.toUpperCase());

export function withMockComputedStyle<T>(fn: () => T): T {
  const g = globalThis as { getComputedStyle?: unknown };
  const prev = g.getComputedStyle;
  g.getComputedStyle = (el: MockElement) => ({
    filter: el.style.filter ?? 'none',
    textShadow: el.style.textShadow ?? 'none',
    boxShadow: el.style.boxShadow ?? 'none',
    color: el.style.color ?? 'rgb(0, 0, 0)',
    display: el.style.display ?? 'block',
    getPropertyValue(prop: string): string {
      return el.style[camel(prop)] ?? '';
    },
  });
  try {
    return fn();
  } finally {
    if (prev === undefined) delete g.getComputedStyle;
    else g.getComputedStyle = prev;
  }
}
