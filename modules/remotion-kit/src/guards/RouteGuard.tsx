import React from 'react';
import { attr, liveBox } from './dom.js';
import { fmtRect, type Rect } from './geom.js';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/**
 * Route-versus-label assert, per frame (F5, T23). An ink route is an SVG path marked `data-route="id"`; the drawn
 * arc length is `data-route-drawn` (the whole path when absent) and the label it is meant to reach is
 * `data-ends-at="<label id>"`. The drawn part of the route must not cross any other `[data-label]` box (screen
 * space, visible part only); the `endsAt` target and the label named by `data-starts-at` are exempt, as is any label
 * that contains the route's svg in the DOM. A route drawn over an unrelated label is the "arrow across a label"
 * defect of the reference scenes.
 */
// threshold-source: M (3px arc-length sampling step along SVG route; finer than smallest label height)
const STEP = 3;

export function checkRoutes(root: ParentNode = document): Violation[] {
  const bad: Violation[] = [];
  const labels: Array<{ id: string; el: Element; r: Rect }> = [];
  root.querySelectorAll('[data-label]').forEach((el) => {
    const r = liveBox(el);
    if (r) labels.push({ id: attr(el, 'data-label') || '?', el, r });
  });
  root.querySelectorAll<SVGGeometryElement>('[data-route]').forEach((path) => {
    if (typeof path.getTotalLength !== 'function') return;
    const id = attr(path, 'data-route') || '?';
    const ends = attr(path, 'data-ends-at');
    const starts = attr(path, 'data-starts-at');
    const total = path.getTotalLength();
    const drawnAttr = parseFloat(attr(path, 'data-route-drawn') ?? '');
    const drawn = Math.min(total, Number.isNaN(drawnAttr) ? total : drawnAttr);
    if (drawn <= 0) return;
    const ctm = path.getScreenCTM();
    if (!ctm) return;
    const hit = new Set<string>();
    for (let s = 0; s <= drawn + 1e-6; s += STEP) {
      const p = path.getPointAtLength(Math.min(s, drawn));
      const x = ctm.a * p.x + ctm.c * p.y + ctm.e;
      const y = ctm.b * p.x + ctm.d * p.y + ctm.f;
      for (const lb of labels) {
        if (lb.id === ends || lb.id === starts || lb.el.contains(path)) continue;
        if (x > lb.r.l && x < lb.r.r && y > lb.r.t && y < lb.r.b) hit.add(lb.id);
      }
    }
    for (const lid of hit) {
      const lb = labels.find((l) => l.id === lid)!;
      bad.push({ msg: `route "${id}" crosses label "${lid}" ${fmtRect(lb.r)}`, route: id, label: lid, kind: 'route', fix: 'an arrow drawn across an unrelated label hides its text; re-route the path around the label, or move the label' });
    }
  });
  return bad;
}

export const RouteGuard: React.FC<{ mode?: GuardMode }> = ({ mode }) => {
  useFrameGuard('route', () => checkRoutes(), mode);
  return null;
};
