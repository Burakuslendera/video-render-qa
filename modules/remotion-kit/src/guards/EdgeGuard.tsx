import React from 'react';
import { useVideoConfig } from 'remotion';
import type { CameraTrack } from '../contracts.js';
import { attr, effOpacity, textBox } from './dom.js';
import { fmtRect, overlaps, type Rect } from './geom.js';
import { GUARD_PREFIX, useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/**
 * Frame-edge and occlusion assert, per frame (K-E2).
 *
 * Content text = every `[data-label]`, `[data-card]` or `[data-edge]` element (opt-out: the element or an ancestor
 * carries `data-edge-exempt`). Its box is the union of the rects of the TEXT it holds (glyph runs, not the padded
 * box), mapped to composition px. Rules:
 *  1. the box must be fully inside the safe area or fully outside it; a partial cut is a violation (`safe` insets
 *     shrink the safe area from the composition edges);
 *  2. the box must not overlap a declared occluder: a screen-space layer that covers content (`occluders`, rects in
 *     composition px or a selector).
 * `holdOnly` (default true when a `track` is given): frames where the camera moves (speed >= `restPx` px/frame on
 * either side of the frame) are skipped and listed as `[GUARD] {... "skipped": "camera-moving"}` lines; pass false
 * to check every frame. Without a track the camera counts as at rest. Texts with opacity < `minOpacity` are skipped.
 * `allow` entries `{id, frameRange, reason}` suppress violations of the label `id` on exactly that inclusive frame
 * range; a violation outside the range still fails. `reason` is mandatory: an entry with an empty or blank
 * `reason` is rejected as a guard violation (`kind: 'allow-reason'`, naming the entry and how to fix it; it fails the
 * render in `throw` mode, is listed in `report` mode) and suppresses nothing.
 * Limits: reads DOM text only; WebGL/canvas content and CSS clip-paths are invisible to it.
 */
export interface EdgeInsets {
  l?: number;
  t?: number;
  r?: number;
  b?: number;
}
export interface Occluder {
  id: string;
  /** composition px */
  rect?: Rect;
  /** CSS selector of an element whose box is the occluder */
  selector?: string;
}
export interface EdgeAllow {
  id: string;
  frameRange: [number, number];
  reason: string;
}

// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; converts unit zoom delta to equivalent px/frame camera speed)
const ZOOM_SPEED_WEIGHT_PX = 1000;
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; text below 10% opacity is visually absent during fades)
const DEFAULT_MIN_OPACITY = 0.1;
// threshold-source: M (1.5px subpixel rounding tolerance for glyph-run rects vs safe area)
const DEFAULT_EDGE_TOL_PX = 1.5;
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; camera speed below 0.5 px/frame counts as at rest for holdOnly)
const DEFAULT_REST_PX = 0.5;
const FIX_CUT = 'text cut by the safe area is unreadable or looks like a mistake; move the text inside the safe area, shrink it, or allow the exact id and frame range with a reason';
const FIX_OCCLUDED = 'text under an overlay layer is hidden; move the text or the overlay, or allow the exact id and frame range with a reason';

/** Camera speed at `frame` in px/frame (max of the steps before and after; zoom changes count as 1000 px per unit). */
export function cameraSpeedAt(track: CameraTrack, frame: number): number {
  const sp = (a: number, b: number) => {
    const p = track.at(a);
    const q = track.at(b);
    return Math.hypot(q.x - p.x, q.y - p.y) * Math.max(p.zoom, q.zoom) + Math.abs(q.zoom - p.zoom) * ZOOM_SPEED_WEIGHT_PX;
  };
  return Math.max(frame > 0 ? sp(frame - 1, frame) : 0, sp(frame, frame + 1));
}

const hasReason = (a: EdgeAllow) => typeof a.reason === 'string' && a.reason.trim().length > 0;

/** True when a VALID allow entry (non-blank `reason`) covers `id` at `frame`; reasonless entries suppress nothing. */
export function isAllowed(allow: EdgeAllow[], id: string, frame: number): boolean {
  return allow.some((a) => hasReason(a) && a.id === id && frame >= a.frameRange[0] && frame <= a.frameRange[1]);
}

/** One violation per allow entry with an empty or blank `reason`: which entry, why rejected, how to fix. */
export function allowProblems(allow: EdgeAllow[]): Violation[] {
  return allow.filter((a) => !hasReason(a)).map((a) => ({
    msg: `allow entry for "${a.id}" (frames ${a.frameRange?.[0]}-${a.frameRange?.[1]}) rejected: its reason is empty`,
    id: a.id,
    kind: 'allow-reason',
    fix: 'an exception without a stated reason cannot be reviewed; set a non-empty reason (why this cut or overlap is intended) on that allow entry, or remove the entry and fix the layout',
  }));
}

export interface EdgeCheckOptions {
  W: number;
  H: number;
  origin: { x: number; y: number; s: number };
  frame: number;
  safe?: EdgeInsets;
  occluders?: Occluder[];
  allow?: EdgeAllow[];
  minOpacity?: number;
  tol?: number;
}

export function checkEdges(o: EdgeCheckOptions): Violation[] {
  const { W, H, origin, frame, safe = {}, occluders = [], allow = [], minOpacity = DEFAULT_MIN_OPACITY, tol = DEFAULT_EDGE_TOL_PX } = o;
  const S: Rect = { l: safe.l ?? 0, t: safe.t ?? 0, r: W - (safe.r ?? 0), b: H - (safe.b ?? 0) };
  const occ: Array<{ id: string; r: Rect }> = [];
  for (const oc of occluders) {
    if (oc.rect) occ.push({ id: oc.id, r: oc.rect });
    else if (oc.selector) {
      const el = document.querySelector(oc.selector);
      if (!el) continue;
      const b = el.getBoundingClientRect();
      occ.push({ id: oc.id, r: { l: (b.left - origin.x) / origin.s, t: (b.top - origin.y) / origin.s, r: (b.right - origin.x) / origin.s, b: (b.bottom - origin.y) / origin.s } });
    }
  }
  const bad: Violation[] = [];
  document.querySelectorAll('[data-label],[data-card],[data-edge]').forEach((el) => {
    if (el.closest('[data-edge-exempt]')) return;
    const raw = textBox(el);
    if (!raw) return;
    const id = attr(el, 'data-label') ?? attr(el, 'data-card') ?? attr(el, 'data-edge') ?? '?';
    const b: Rect = { l: (raw.l - origin.x) / origin.s, t: (raw.t - origin.y) / origin.s, r: (raw.r - origin.x) / origin.s, b: (raw.b - origin.y) / origin.s };
    const op = effOpacity(el);
    if (op < minOpacity) return;
    if (isAllowed(allow, id, frame)) return;
    const text = (el.textContent ?? '').trim().slice(0, 40);
    const r = Math.round;
    const ix = Math.min(b.r, S.r) - Math.max(b.l, S.l);
    const iy = Math.min(b.b, S.b) - Math.max(b.t, S.t);
    if (ix > tol && iy > tol) {
      const cut = { l: Math.max(0, S.l - b.l), r: Math.max(0, b.r - S.r), t: Math.max(0, S.t - b.t), b: Math.max(0, b.b - S.b) };
      if (cut.l > tol || cut.r > tol || cut.t > tol || cut.b > tol) {
        const side = Object.entries(cut).filter(([, v]) => v > tol).map(([k, v]) => `${k}${r(v)}`).join(',');
        bad.push({ msg: `text "${id}" ("${text}") cut at the safe-area edge (${side}px) box ${fmtRect(b)} safe ${fmtRect(S)}`, id, text, kind: 'edge', box: [r(b.l), r(b.t), r(b.r), r(b.b)], cut: side, fix: FIX_CUT });
      }
    }
    for (const oc of occ) {
      if (overlaps(b, oc.r, tol)) bad.push({ msg: `text "${id}" ("${text}") ${fmtRect(b)} is under occluder "${oc.id}" ${fmtRect(oc.r)}`, id, text, kind: 'occluded', occluder: oc.id, fix: FIX_OCCLUDED });
    }
  });
  return bad;
}

export const EdgeGuard: React.FC<{
  mode?: GuardMode;
  /** the camera track; without it the camera counts as always at rest */
  track?: CameraTrack;
  safe?: EdgeInsets;
  occluders?: Occluder[];
  allow?: EdgeAllow[];
  /** skip (and list) frames where the camera moves. Default true. */
  holdOnly?: boolean;
  /** camera speed (px/frame) below which the camera is at rest */
  restPx?: number;
  minOpacity?: number;
}> = ({ mode, track, safe, occluders, allow = [], holdOnly = true, restPx = DEFAULT_REST_PX, minOpacity = DEFAULT_MIN_OPACITY }) => {
  const { width, height } = useVideoConfig();
  const ref = React.useRef<HTMLDivElement>(null);
  const check = (frame: number): Violation[] => {
    const invalid = allowProblems(allow);
    if (holdOnly && track) {
      const v = cameraSpeedAt(track, frame);
      if (v >= restPx) {
        console.info(`${GUARD_PREFIX} ${JSON.stringify({ guard: 'edge', frame, skipped: 'camera-moving', speed: Math.round(v * 100) / 100 })}`);
        return invalid;
      }
    }
    const s = ref.current?.getBoundingClientRect();
    const origin = s && s.width > 0 ? { x: s.left, y: s.top, s: s.width / width } : { x: 0, y: 0, s: 1 };
    return [...invalid, ...checkEdges({ W: width, H: height, origin, frame, safe, occluders, allow, minOpacity })];
  };
  useFrameGuard('edge', check, mode, [width, height, track, holdOnly, restPx, minOpacity, JSON.stringify(safe), JSON.stringify(occluders), JSON.stringify(allow)]);
  // composition-sized sentinel: maps client px to composition px (the Studio scales the canvas; a render does not)
  return <div ref={ref} data-edge-sentinel="" style={{ position: 'absolute', left: 0, top: 0, width, height, visibility: 'hidden', pointerEvents: 'none' }} />;
};
