/** Orthogonal ink routes on the grid. Corners are circular arcs of radius r (r = 0 gives sharp corners). Pure geometry. */
export interface Pt {
  x: number;
  y: number;
}

export interface Route {
  pts: Pt[];
  /** total arc length, px */
  length: number;
  /** point at arc length s (clamped to 0..length) */
  at(s: number): Pt;
  /** SVG path data (dense polyline) */
  d: string;
  /** arc length at which the route reaches input point i (corners: where the rounded corner ends) */
  sAtIndex(i: number): number;
}

export function buildRoute(pts: Pt[], r = 0, step = 3): Route {
  if (pts.length < 2) throw new Error('route: needs at least two points');
  const samples: Pt[] = [];
  const push = (p: Pt) => {
    const l = samples[samples.length - 1];
    if (!l || Math.hypot(l.x - p.x, l.y - p.y) > 1e-6) samples.push(p);
  };
  const dir = (a: Pt, b: Pt) => {
    const L = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    return { x: (b.x - a.x) / L, y: (b.y - a.y) / L };
  };
  const line = (a: Pt, b: Pt) => {
    const L = Math.hypot(b.x - a.x, b.y - a.y);
    const n = Math.max(1, Math.ceil(L / step));
    for (let i = 0; i <= n; i++) push({ x: a.x + ((b.x - a.x) * i) / n, y: a.y + ((b.y - a.y) * i) / n });
  };
  const cornerIdx: number[] = [];
  let cur = pts[0];
  for (let i = 1; i < pts.length; i++) {
    const p = pts[i];
    if (i < pts.length - 1 && r > 0) {
      const a = dir(pts[i - 1], p);
      const b = dir(p, pts[i + 1]);
      const rr = Math.min(r, Math.hypot(p.x - pts[i - 1].x, p.y - pts[i - 1].y) / 2, Math.hypot(pts[i + 1].x - p.x, pts[i + 1].y - p.y) / 2);
      const p0 = { x: p.x - a.x * rr, y: p.y - a.y * rr };
      line(cur, p0);
      const c = { x: p0.x + b.x * rr, y: p0.y + b.y * rr };
      const n = Math.max(6, Math.ceil(((Math.PI / 2) * rr) / step));
      for (let k = 1; k <= n; k++) {
        const th = (k / n) * (Math.PI / 2);
        push({ x: c.x - b.x * rr * Math.cos(th) + a.x * rr * Math.sin(th), y: c.y - b.y * rr * Math.cos(th) + a.y * rr * Math.sin(th) });
      }
      cur = { x: p.x + b.x * rr, y: p.y + b.y * rr };
    } else {
      line(cur, p);
      cur = p;
    }
    cornerIdx.push(samples.length - 1);
  }
  const cum = [0];
  for (let i = 1; i < samples.length; i++) cum.push(cum[i - 1] + Math.hypot(samples[i].x - samples[i - 1].x, samples[i].y - samples[i - 1].y));
  const length = cum[cum.length - 1];
  const at = (s: number): Pt => {
    if (s <= 0) return samples[0];
    if (s >= length) return samples[samples.length - 1];
    let lo = 0;
    let hi = cum.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (cum[m] <= s) lo = m;
      else hi = m;
    }
    const t = (s - cum[lo]) / (cum[hi] - cum[lo] || 1);
    return { x: samples[lo].x + (samples[hi].x - samples[lo].x) * t, y: samples[lo].y + (samples[hi].y - samples[lo].y) * t };
  };
  const d = samples.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
  return { pts, length, at, d, sAtIndex: (i: number) => (i <= 0 ? 0 : cum[cornerIdx[i - 1]]) };
}
