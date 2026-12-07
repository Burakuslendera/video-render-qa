import { intersect, union, type Rect } from './geom.js';

const toRect = (b: DOMRect): Rect => ({ l: b.left, t: b.top, r: b.right, b: b.bottom });
// threshold-source: M (ignore sub-1px degenerate element boxes in unionRect)
const MIN_UNION_BOX_PX = 1;
// threshold-source: M (ignore sub-0.5px collapsed glyph ranges in textBox)
const MIN_TEXT_BOX_PX = 0.5;
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; elements below 5% opacity are ignored as visually absent)
const DEFAULT_LIVE_MIN_OPACITY = 0.05;

/** Product of the opacities from `el` up to the root; 0 for display:none or visibility:hidden. */
export function effOpacity(el: Element): number {
  let o = 1;
  for (let n: Element | null = el; n; n = n.parentElement) {
    const cs = getComputedStyle(n);
    if (cs.display === 'none' || cs.visibility === 'hidden') return 0;
    const v = parseFloat(cs.opacity || '1');
    o *= Number.isNaN(v) ? 1 : v;
  }
  return o;
}

/** Union of the client rects of `el` and all its descendants (boxes narrower than 1 px are ignored). */
export function unionRect(el: Element): Rect | null {
  let u: Rect | null = null;
  for (const e of [el, ...Array.from(el.querySelectorAll('*'))]) {
    const b = e.getBoundingClientRect();
    if (b.width < MIN_UNION_BOX_PX || b.height < MIN_UNION_BOX_PX) continue;
    u = union(u, toRect(b));
  }
  return u;
}

/** Union of the rects of the text nodes under `el` (glyph runs, not the padded box). */
export function textBox(el: Element): Rect | null {
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  let u: Rect | null = null;
  let n: Node | null;
  while ((n = walker.nextNode())) {
    if (!(n.textContent ?? '').trim()) continue;
    const range = document.createRange();
    range.selectNodeContents(n);
    const b = range.getBoundingClientRect();
    if (b.width < MIN_TEXT_BOX_PX || b.height < MIN_TEXT_BOX_PX) continue;
    u = union(u, toRect(b));
  }
  return u;
}

/** Parses the numeric sides of `inset(t r b l)` (px or %) against a box; null for other clip paths. */
export function insetOf(clipPath: string, box: Rect): { t: number; r: number; b: number; l: number } | null {
  const m = /^inset\(([^)]*?)(?:\s+round\s+[^)]*)?\)$/.exec(clipPath.trim());
  if (!m) return null;
  const vals = m[1].trim().split(/\s+/);
  if (vals.length < 1 || vals.length > 4) return null;
  const w = box.r - box.l;
  const h = box.b - box.t;
  const num = (s: string, ref: number) => (s.endsWith('%') ? (parseFloat(s) / 100) * ref : parseFloat(s));
  const [t, r = t, b = t, l = r] = vals;
  const out = { t: num(t, h), r: num(r, w), b: num(b, h), l: num(l, w) };
  return Object.values(out).some(Number.isNaN) ? null : out;
}

/**
 * The part of `rect` that is actually visible: intersected with every ancestor (and `el` itself) that clips through
 * `overflow` (hidden, clip, scroll, auto) or an `inset()` clip-path. Null when nothing is left (invisible, or fully
 * clipped away, like a label whose clip-path has not opened yet).
 */
export function visibleRect(el: Element, rect: Rect): Rect | null {
  let r: Rect | null = rect;
  for (let n: Element | null = el; n && r; n = n.parentElement) {
    const cs = getComputedStyle(n);
    const box = toRect(n.getBoundingClientRect());
    if (cs.clipPath && cs.clipPath !== 'none') {
      const i = insetOf(cs.clipPath, box);
      if (i) r = intersect(r, { l: box.l + i.l, t: box.t + i.t, r: box.r - i.r, b: box.b - i.b });
    }
    if (n !== el && n !== document.body && n !== document.documentElement && /(hidden|clip|scroll|auto)/.test(`${cs.overflowX} ${cs.overflowY}`)) r = r && intersect(r, box);
  }
  return r;
}

/** Visible, effectively opaque union box of an element, or null when it should be ignored. */
export function liveBox(el: Element, minOpacity = DEFAULT_LIVE_MIN_OPACITY): Rect | null {
  if (effOpacity(el) < minOpacity) return null;
  const u = unionRect(el);
  return u ? visibleRect(el, u) : null;
}

export const attr = (el: Element, name: string): string | null => el.getAttribute(name);
