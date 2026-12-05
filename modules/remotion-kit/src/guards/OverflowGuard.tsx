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
const TOL = 1.5;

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
    if (cr.width === 0 || effOpacity(card) < 0.05) return;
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
        bad.push({ msg: `text "${txt.slice(0, 40)}" exceeds its card "${id}" (${Math.round(r.right - cr.right)}px right, ${Math.round(cr.left - r.left)}px left)`, id, kind: 'card', text: txt.slice(0, 40) });
      }
    }
  });
  root.querySelectorAll<HTMLElement>('[data-fit]').forEach((el) => {
    if (effOpacity(el) < 0.05) return;
    if (el.scrollWidth > el.clientWidth + 1) {
      const text = (el.textContent ?? '').slice(0, 40);
      bad.push({ msg: `data-fit element "${text}" scrollWidth ${el.scrollWidth} > clientWidth ${el.clientWidth}`, kind: 'fit', text });
    }
  });
  root.querySelectorAll<HTMLElement>('[data-max-lines]').forEach((el) => {
    if (effOpacity(el) < 0.05) return;
    const max = parseInt(attr(el, 'data-max-lines') ?? '', 10);
    if (!(max > 0)) return;
    const lines = countLines(el);
    if (lines > max) {
      const text = (el.textContent ?? '').trim().slice(0, 40);
      bad.push({ msg: `"${text}" wraps to ${lines} lines (max ${max})`, kind: 'maxLines', lines, max, text });
    }
  });
  return bad;
}

export const OverflowGuard: React.FC<{ mode?: GuardMode }> = ({ mode }) => {
  useFrameGuard('overflow', () => checkOverflow(), mode);
  return null;
};
