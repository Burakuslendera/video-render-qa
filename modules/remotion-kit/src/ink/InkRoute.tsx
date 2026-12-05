import React from 'react';
import { useCurrentFrame } from 'remotion';
import { useMotion } from '../motion/MotionProvider.js';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';
import { openFramesOf, openProgress } from './marks.js';
import type { Pt, Route } from './route.js';

/** Fraction of the arrow length that the stem reaches into the head (so the round cap never pokes out of the tip). */
export const STEM_INTO_HEAD = 0.4;

export interface ArrowGeometry {
  /** arc length at which the stem stops: `len * STEM_INTO_HEAD` inside the head */
  stemEnd: number;
  tip: Pt;
  /** centre of the head's base edge */
  base: Pt;
  /** SVG path of the head triangle */
  d: string;
}

/**
 * Head and stem of an ink arrow come from ONE computation, so they cannot drift apart (K-E3: the old code had the stem
 * and the head in two places with different rules). The stem ends `len * (1 - STEM_INTO_HEAD)` behind the tip, which
 * is `len * STEM_INTO_HEAD` past the base of the head: stem and head overlap, so there is never a gap or a poking cap.
 * Returns null while the route has not drawn far enough to show a direction (arc length <= 2).
 */
export function arrowGeometry(route: Route, s: number, arrow: { len: number; halfW: number }): ArrowGeometry | null {
  const sc = Math.min(Math.max(s, 0), route.length);
  if (sc <= 2) return null;
  const tip = route.at(sc);
  const back = route.at(Math.max(0, sc - 4));
  const dx = tip.x - back.x;
  const dy = tip.y - back.y;
  const n = Math.hypot(dx, dy) || 1;
  const ux = dx / n;
  const uy = dy / n;
  const bx = tip.x - ux * arrow.len;
  const by = tip.y - uy * arrow.len;
  const d = `M${tip.x} ${tip.y} L${bx - uy * arrow.halfW} ${by + ux * arrow.halfW} L${bx + uy * arrow.halfW} ${by - ux * arrow.halfW} Z`;
  return { stemEnd: Math.max(0, sc - arrow.len * (1 - STEM_INTO_HEAD)), tip, base: { x: bx, y: by }, d };
}

export interface ArrowParts {
  /** arc length up to which the stem is drawn */
  stemS: number;
  /** head geometry, null while there is no head */
  head: ArrowGeometry | null;
}

/**
 * Stem end and head of an ink arrow at drawn arc length `s`, from ONE computation. `open` (0..1) is how far the head
 * has opened: the head is the full head scaled by `open`, and the stem ends `STEM_INTO_HEAD` inside THAT head, so at
 * `open = 0` the stem runs to the tip (no head, no gap) and at `open = 1` it is the resting arrow; there is no frame in
 * which the head and the stem disagree about where the tip is.
 */
export function arrowParts(route: Route, s: number, arrow: { len: number; halfW: number }, open = 1): ArrowParts {
  const sc = Math.min(Math.max(s, 0), route.length);
  const head = open > 0 ? arrowGeometry(route, sc, { len: arrow.len * open, halfW: arrow.halfW * open }) : null;
  return { stemS: head ? head.stemEnd : sc, head };
}

/**
 * Opening of the arrow head at `frame`: 1 without `targetVisibleFrom` (the head rides the tip from the moment the line
 * has a direction); with it, 0 up to and including the frame the target becomes visible (no head before its target),
 * then an eased opening over `openFrames` (at least 6, K-S7c). Pure.
 */
export function headOpen(frame: number, targetVisibleFrom: number | undefined, openFrames: number, m: Parameters<typeof openProgress>[3]): number {
  if (targetVisibleFrom === undefined) return 1;
  return openProgress(frame, targetVisibleFrom, openFrames, m);
}

export interface InkRouteProps {
  route: Route;
  /** drawn arc length, world px */
  s: number;
  mode?: SceneMode;
  /** ink colour; default the theme mode's `ink` */
  color?: string;
  /** one opacity for the whole element (stem, origin dot, nib, head); default 1 */
  opacity?: number;
  /** filled dot of radius `originR` at the start */
  origin?: boolean;
  originR?: number;
  /** fill of the origin dot when it sits on a surface of another tone; it then keeps a 2.5 px rim in the ink colour */
  originFill?: string;
  /** 'nib': a small dot rides the tip while drawing; 'arrow': the line ends in a filled head; 'none' */
  head?: 'nib' | 'arrow' | 'none';
  /**
   * Frame at which what the arrow points at becomes visible (K-E3). The head is not drawn up to that frame (the stem
   * runs to the tip on its own) and opens after it over `openFrames`. Unset: the head is always full.
   */
  targetVisibleFrom?: number;
  /** head opening time, frames (theme `arrow.openFrames`, at least 6) */
  openFrames?: number;
}

/**
 * Ink line drawn by trim path (stroke-dasharray). Stroke width and arrow proportions come from the theme, colour from
 * the theme mode. With `head="arrow"` the stem and the head are ONE element with ONE opacity (K-E3): the head rides
 * the tip while drawing and rests at the end, the stem ends inside it, and `targetVisibleFrom` keeps the head back
 * until its target exists. Use this instead of a separate line and a separate head.
 */
export const InkRoute: React.FC<InkRouteProps> = ({ route, s, mode = 'light', color, opacity = 1, origin = true, originR = 7, head = 'nib', originFill, targetVisibleFrom, openFrames }) => {
  const theme = useNotebookTheme();
  const m = useMotion();
  const frame = useCurrentFrame();
  const ink = color ?? modeOf(theme, mode).ink;
  if (s <= 0) return null;
  const L = route.length;
  const sc = Math.min(s, L);
  const tip = route.at(sc);
  const drawing = s < L - 0.5;
  const parts = head === 'arrow' ? arrowParts(route, sc, theme.arrow, headOpen(frame, targetVisibleFrom, openFramesOf(theme, openFrames), m)) : null;
  const lineS = parts ? parts.stemS : sc;
  const start = route.at(0);
  return (
    <svg style={{ position: 'absolute', left: 0, top: 0, width: 1, height: 1, overflow: 'visible', pointerEvents: 'none' }}>
      <g opacity={opacity} data-kit-ink="">
        <path d={route.d} fill="none" stroke={ink} strokeWidth={theme.inkStroke} strokeLinecap="round" strokeLinejoin="round" strokeDasharray={`${L} ${L + 10}`} strokeDashoffset={L - lineS} />
        {origin && <circle cx={start.x} cy={start.y} r={originR} fill={originFill ?? ink} stroke={ink} strokeWidth={originFill ? 2.5 : 0} />}
        {head === 'nib' && drawing && <circle cx={tip.x} cy={tip.y} r={5} fill={ink} />}
        {parts?.head && <path d={parts.head.d} fill={ink} stroke={ink} strokeWidth={1.5} strokeLinejoin="round" />}
      </g>
    </svg>
  );
};

/** An arrow: `InkRoute` with `head="arrow"` and no origin dot. The full shaft and the head, one element (K-E3). */
export const InkArrow: React.FC<Omit<InkRouteProps, 'head'>> = ({ origin = false, ...rest }) => <InkRoute {...rest} origin={origin} head="arrow" />;
