import React from 'react';
import { attr, effOpacity } from './dom.js';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/**
 * Overflow assert, per frame. Rules (screen space, so camera scale cancels):
 *  - every element marked `data-card` is a content box: ALL text inside it must lie within its rect (1.5 px tolerance);
 *  - `data-fit` elements must satisfy scrollWidth <= clientWidth + 1;
 *  - `data-max-lines="N"` elements must not wrap to more than N lines (T27: a label wrapped to 3 lines).
 * Elements that are effectively invisible (opacity < 0.05, hidden) are skipped. A violation fails the render (throw)
 * or is listed (report), see runtime.ts.
 */
// threshold-source: M (1.5px subpixel tolerance for glyph bounding rect vs card box)
const TOL = 1.5;
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; elements below 5% opacity are effectively invisible)
const MIN_VISIBLE_OPACITY = 0.05;
// threshold-source: M (1px integer rounding tolerance between scrollWidth and clientWidth)
const FIT_TOL_PX = 1;
const FIX_CARD = 'text outside its card is clipped or spills onto neighbours; shorten the text, widen the card, or reduce the font size until it fits';
const FIX_FIT = 'a fitted element wider than its box is cut off; shorten the text, widen the box, or reduce the font size';
const FIX_LINES = 'a label wrapping past its line limit changes the layout; shorten the text, widen the box, or raise data-max-lines if the extra line is intended';

/** Number of text lines of an element: distinct line boxes of its text, clustered by vertical centre. */
export function countLines(el: Element): number {
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  const centres: number[] = [];
  let n: Node | null;
  while ((n = walker.nextNode())) {
    if (!(n.textContent ?? '').trim()) continue;
    const range = document.createRange();
    range.selectNodeContents(n);
    for (const r of Array.from(range.getClientRects())) {
      if (r.width < 1 || r.height < 1) continue;
      const c = (r.top + r.bottom) / 2;
      if (!centres.some((x) => Math.abs(x - c) < r.height / 2)) centres.push(c);
    }
  }
  return centres.length;
}

export function checkOverflow(root: ParentNode = document): Violation[] {
  const bad: Violation[] = [];
  root.querySelectorAll<HTMLElement>('[data-card]').forEach((card) => {
    const cr = card.getBoundingClientRect();
    if (cr.width === 0 || effOpacity(card) < MIN_VISIBLE_OPACITY) return;
    const walker = document.createTreeWalker(card, NodeFilter.SHOW_TEXT);
    let n: Node | null;
    while ((n = walker.nextNode())) {
      const txt = (n.textContent ?? '').trim();
      if (!txt) continue;
      const range = document.createRange();
      range.selectNodeContents(n);
      const r = range.getBoundingClientRect();
      if (r.width === 0) continue;
      if (r.left < cr.left - TOL || r.right > cr.right + TOL || r.top < cr.top - TOL || r.bottom > cr.bottom + TOL) {
        const id = attr(card, 'data-card') || '?';
        bad.push({ msg: `text "${txt.slice(0, 40)}" exceeds its card "${id}" (${Math.round(r.right - cr.right)}px right, ${Math.round(cr.left - r.left)}px left)`, id, kind: 'card', text: txt.slice(0, 40), fix: FIX_CARD });
      }
    }
  });
  root.querySelectorAll<HTMLElement>('[data-fit]').forEach((el) => {
    if (effOpacity(el) < MIN_VISIBLE_OPACITY) return;
    if (el.scrollWidth > el.clientWidth + FIT_TOL_PX) {
      const text = (el.textContent ?? '').slice(0, 40);
      bad.push({ msg: `data-fit element "${text}" scrollWidth ${el.scrollWidth} > clientWidth ${el.clientWidth}`, kind: 'fit', text, fix: FIX_FIT });
    }
  });
  root.querySelectorAll<HTMLElement>('[data-max-lines]').forEach((el) => {
    if (effOpacity(el) < MIN_VISIBLE_OPACITY) return;
    const max = parseInt(attr(el, 'data-max-lines') ?? '', 10);
    if (!(max > 0)) return;
    const lines = countLines(el);
    if (lines > max) {
      const text = (el.textContent ?? '').trim().slice(0, 40);
      bad.push({ msg: `"${text}" wraps to ${lines} lines (max ${max})`, kind: 'maxLines', lines, max, text, fix: FIX_LINES });
    }
  });
  return bad;
}

export const OverflowGuard: React.FC<{ mode?: GuardMode }> = ({ mode }) => {
  useFrameGuard('overflow', () => checkOverflow(), mode);
  return null;
};
