/** Axis-aligned rectangle in screen (client) pixels. */
export interface Rect {
  l: number;
  t: number;
  r: number;
  b: number;
}

export const width = (a: Rect) => a.r - a.l;
export const height = (a: Rect) => a.b - a.t;

export const union = (a: Rect | null, b: Rect): Rect => (a ? { l: Math.min(a.l, b.l), t: Math.min(a.t, b.t), r: Math.max(a.r, b.r), b: Math.max(a.b, b.b) } : b);

export function intersect(a: Rect, b: Rect): Rect | null {
  const o = { l: Math.max(a.l, b.l), t: Math.max(a.t, b.t), r: Math.min(a.r, b.r), b: Math.min(a.b, b.b) };
  return o.r > o.l && o.b > o.t ? o : null;
}

/** Signed separation along each axis: negative = overlap depth on that axis. */
export function separation(a: Rect, b: Rect): { dx: number; dy: number } {
  return { dx: Math.max(a.l - b.r, b.l - a.r), dy: Math.max(a.t - b.b, b.t - a.b) };
}

// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; 2px minimum overlap on both axes, a 1px graze is not an overlap)
const DEFAULT_OVERLAP_TOL_PX = 2;

/** True when the rects overlap by at least `tol` px on both axes. */
export function overlaps(a: Rect, b: Rect, tol = DEFAULT_OVERLAP_TOL_PX): boolean {
  const { dx, dy } = separation(a, b);
  return -dx >= tol && -dy >= tol;
}

/** Distance between two rects (0 when they touch or overlap). */
export function gap(a: Rect, b: Rect): number {
  const { dx, dy } = separation(a, b);
  if (dx <= 0 && dy <= 0) return 0;
  if (dx <= 0) return dy;
  if (dy <= 0) return dx;
  return Math.hypot(dx, dy);
}

export const fmtRect = (r: Rect) => `[${Math.round(r.l)},${Math.round(r.t)},${Math.round(r.r)},${Math.round(r.b)}]`;

/** Parses a number printed with a decimal comma or point ("0,93", "0.93", "-1,50"). NaN when none. Thousands separators are not supported. */
export function printedNumber(text: string | null | undefined): number {
  const m = (text ?? '').match(/-?\d+(?:[.,]\d+)?/g);
  return m ? parseFloat(m[m.length - 1].replace(',', '.')) : NaN;
}
