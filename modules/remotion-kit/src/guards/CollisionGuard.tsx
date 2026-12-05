import React from 'react';
import { attr, effOpacity, liveBox, visibleRect } from './dom.js';
import { fmtRect, gap, overlaps, type Rect } from './geom.js';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/**
 * Collision assert, per frame. Elements marked `data-label="id"` (chips, cards, captions, value labels, stamps) are
 * LABELS; a label's box is the union of the element and its descendants in screen space (camera included), reduced
 * to the part that is actually visible: labels that are effectively invisible (opacity < 0.05, hidden) or fully
 * clipped away (a `clip-path: inset()` that has not opened yet, an `overflow: hidden` parent) are ignored (T07).
 * Rules:
 *  1. two labels must not overlap (>= 2 px on both axes) unless one contains the other in the DOM;
 *  2. with `minGap` > 0, two labels must also be at least `minGap` px apart (crowding, T10);
 *  3. a label must not overlap a protected zone: `data-hl` (highlighted capture text), `data-lit` (lit, readable
 *     region of a capture) or `data-protect` (capture region whose text must stay readable, F5). A label that
 *     contains the zone, or sits inside it, is exempt.
 */
const TOL = 2;

interface Item {
  id: string;
  el: Element;
  r: Rect;
}

export function checkCollisions(root: ParentNode = document, opts: { minGap?: number } = {}): Violation[] {
  const minGap = opts.minGap ?? 0;
  const bad: Violation[] = [];
  const labels: Item[] = [];
  root.querySelectorAll('[data-label]').forEach((el) => {
    const r = liveBox(el);
    if (r) labels.push({ id: attr(el, 'data-label') || '?', el, r });
  });
  for (let i = 0; i < labels.length; i++) {
    for (let j = i + 1; j < labels.length; j++) {
      const a = labels[i];
      const b = labels[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      if (overlaps(a.r, b.r, TOL)) bad.push({ msg: `label "${a.id}" ${fmtRect(a.r)} overlaps label "${b.id}" ${fmtRect(b.r)}`, a: a.id, b: b.id, kind: 'overlap' });
      else if (minGap > 0 && gap(a.r, b.r) < minGap) bad.push({ msg: `label "${a.id}" ${fmtRect(a.r)} is ${gap(a.r, b.r).toFixed(1)}px from label "${b.id}" ${fmtRect(b.r)} (minGap ${minGap})`, a: a.id, b: b.id, kind: 'gap' });
    }
  }
  const zones: Array<Item & { kind: string }> = [];
  root.querySelectorAll('[data-hl],[data-lit],[data-protect]').forEach((el) => {
    // like labels: a zone that is faded out, or clipped (a band that is still revealing), counts only as far as it shows
    if (effOpacity(el) < 0.05) return;
    const b = el.getBoundingClientRect();
    if (b.width < 1 || b.height < 1) return;
    const shown = visibleRect(el, { l: b.left, t: b.top, r: b.right, b: b.bottom });
    if (!shown) return;
    const kind = el.hasAttribute('data-hl') ? 'highlighted capture text' : el.hasAttribute('data-lit') ? 'lit capture text' : 'protected capture region';
    zones.push({ kind, id: attr(el, 'data-hl') || attr(el, 'data-lit') || attr(el, 'data-protect') || '?', el, r: shown });
  });
  for (const a of labels) {
    for (const z of zones) {
      if (a.el.contains(z.el) || z.el.contains(a.el)) continue;
      if (overlaps(a.r, z.r, TOL)) bad.push({ msg: `label "${a.id}" ${fmtRect(a.r)} overlaps ${z.kind} "${z.id}" ${fmtRect(z.r)}`, a: a.id, b: z.id, kind: 'zone' });
    }
  }
  return bad;
}

export const CollisionGuard: React.FC<{ mode?: GuardMode; minGap?: number }> = ({ mode, minGap = 0 }) => {
  useFrameGuard('collision', () => checkCollisions(document, { minGap }), mode, [minGap]);
  return null;
};
