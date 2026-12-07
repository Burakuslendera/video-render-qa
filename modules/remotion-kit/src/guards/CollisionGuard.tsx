import React from 'react';
import { attr, effOpacity, liveBox, visibleRect } from './dom.js';
import { fmtRect, gap, overlaps, type Rect } from './geom.js';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/**
 * Collision assert, per frame. Elements marked `data-label="id"` (chips, cards, captions, value labels, stamps) are
 * LABELS (opt-out: the element or an ancestor carries `data-collision-exempt`); a label's box is the union of the
 * element and its descendants in screen space (camera included), reduced to the part that is actually visible: labels
 * that are effectively invisible (opacity < 0.05, hidden) or fully clipped away (a `clip-path: inset()` that has not
 * opened yet, an `overflow: hidden` parent) are ignored (T07).
 * Rules:
 *  1. two labels must not overlap (>= 2 px on both axes) unless one contains the other in the DOM;
 *  2. with `minGap` > 0, two labels must also be at least `minGap` px apart (crowding, T10);
 *  3. a label must not overlap a protected zone: `data-hl` (highlighted capture text), `data-lit` (lit, readable
 *     region of a capture) or `data-protect` (capture region whose text must stay readable, F5). A label that
 *     contains the zone, or sits inside it, is exempt.
 * `allow` entries `{ pair?, id?, frameRange?, reason }` suppress matching label-label or label-zone violations
 * when `reason` is non-empty and (if given) `frame` lies inside the inclusive `frameRange`.
 */
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; 2px minimum overlap on both axes, a 1px graze is not a collision)
const TOL = 2;
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; faded-out protected zones below 5% opacity are visually absent)
const MIN_ZONE_OPACITY = 0.05;
// threshold-source: M (ignore sub-1px collapsed DOM rects)
const MIN_BOX_PX = 1;
const FIX_OVERLAP = 'overlapping labels hide each other; move one label, shorten the text, or mark an intentional overlap with an allow entry (id, frameRange, reason)';
const FIX_GAP = 'labels closer than minGap look crowded; move them apart or lower minGap if the tight spacing is intended';
const FIX_ZONE = 'a label over a highlight, lit or protected zone hides content; move the label out of the zone or mark the overlap with an allow entry (id, frameRange, reason)';

export interface CollisionAllow {
  pair?: [string, string];
  id?: string;
  frameRange?: [number, number];
  reason: string;
}

export interface CollisionCheckOptions {
  minGap?: number;
  frame?: number;
  allow?: readonly CollisionAllow[];
}

export interface CollisionGuardProps {
  mode?: GuardMode;
  minGap?: number;
  allow?: readonly CollisionAllow[];
}

interface Item {
  id: string;
  el: Element;
  r: Rect;
}

export function isCollisionAllowed(
  allow: readonly CollisionAllow[],
  aId: string,
  bId: string,
  frame?: number,
): boolean {
  return allow.some((entry) => {
    if (!entry.reason || entry.reason.trim().length === 0) return false;
    if (entry.frameRange) {
      if (frame === undefined || frame < entry.frameRange[0] || frame > entry.frameRange[1]) {
        return false;
      }
    }
    if (!entry.pair && !entry.id) return false;
    if (entry.pair) {
      const [p0, p1] = entry.pair;
      if (!((aId === p0 && bId === p1) || (aId === p1 && bId === p0))) return false;
    }
    if (entry.id !== undefined) {
      if (!(entry.id === '*' || entry.id === aId || entry.id === bId)) return false;
    }
    return true;
  });
}

export function checkCollisions(
  root: ParentNode = document,
  optsOrMinGap: CollisionCheckOptions | number = {},
): Violation[] {
  const opts: CollisionCheckOptions =
    typeof optsOrMinGap === 'number' ? { minGap: optsOrMinGap } : optsOrMinGap;
  const minGap = opts.minGap ?? 0;
  const allow = opts.allow ?? [];
  const frame = opts.frame;
  const bad: Violation[] = [];
  const labels: Item[] = [];
  root.querySelectorAll('[data-label]').forEach((el) => {
    if (el.closest('[data-collision-exempt]')) return;
    const r = liveBox(el);
    if (r) labels.push({ id: attr(el, 'data-label') || '?', el, r });
  });
  for (let i = 0; i < labels.length; i++) {
    for (let j = i + 1; j < labels.length; j++) {
      const a = labels[i];
      const b = labels[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      if (allow.length > 0 && isCollisionAllowed(allow, a.id, b.id, frame)) continue;
      if (overlaps(a.r, b.r, TOL)) bad.push({ msg: `label "${a.id}" ${fmtRect(a.r)} overlaps label "${b.id}" ${fmtRect(b.r)}`, a: a.id, b: b.id, kind: 'overlap', fix: FIX_OVERLAP });
      else if (minGap > 0 && gap(a.r, b.r) < minGap) bad.push({ msg: `label "${a.id}" ${fmtRect(a.r)} is ${gap(a.r, b.r).toFixed(1)}px from label "${b.id}" ${fmtRect(b.r)} (minGap ${minGap})`, a: a.id, b: b.id, kind: 'gap', fix: FIX_GAP });
    }
  }
  const zones: Array<Item & { kind: string }> = [];
  root.querySelectorAll('[data-hl],[data-lit],[data-protect]').forEach((el) => {
    // like labels: a zone that is faded out, or clipped (a band that is still revealing), counts only as far as it shows
    if (effOpacity(el) < MIN_ZONE_OPACITY) return;
    const b = el.getBoundingClientRect();
    if (b.width < MIN_BOX_PX || b.height < MIN_BOX_PX) return;
    const shown = visibleRect(el, { l: b.left, t: b.top, r: b.right, b: b.bottom });
    if (!shown) return;
    const kind = el.hasAttribute('data-hl') ? 'highlighted capture text' : el.hasAttribute('data-lit') ? 'lit capture text' : 'protected capture region';
    zones.push({ kind, id: attr(el, 'data-hl') || attr(el, 'data-lit') || attr(el, 'data-protect') || '?', el, r: shown });
  });
  for (const a of labels) {
    for (const z of zones) {
      if (a.el.contains(z.el) || z.el.contains(a.el)) continue;
      if (allow.length > 0 && isCollisionAllowed(allow, a.id, z.id, frame)) continue;
      if (overlaps(a.r, z.r, TOL)) bad.push({ msg: `label "${a.id}" ${fmtRect(a.r)} overlaps ${z.kind} "${z.id}" ${fmtRect(z.r)}`, a: a.id, b: z.id, kind: 'zone', fix: FIX_ZONE });
    }
  }
  return bad;
}

export const CollisionGuard: React.FC<CollisionGuardProps> = ({ mode, minGap = 0, allow }) => {
  useFrameGuard('collision', (frame) => checkCollisions(document, { minGap, frame, allow }), mode, [minGap, JSON.stringify(allow)]);
  return null;
};
