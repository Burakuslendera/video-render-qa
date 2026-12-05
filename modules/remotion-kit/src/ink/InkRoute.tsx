import React from 'react';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';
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

/** The filled head of an ink arrow riding the tip of `route` at arc length `s`. `InkRoute` uses it for `head="arrow"`. */
export const InkArrow: React.FC<{ route: Route; s: number; mode?: SceneMode; color?: string }> = ({ route, s, mode = 'light', color }) => {
  const theme = useNotebookTheme();
  const ink = color ?? modeOf(theme, mode).ink;
  const g = arrowGeometry(route, s, theme.arrow);
  if (!g) return null;
  return (
    <svg style={{ position: 'absolute', left: 0, top: 0, width: 1, height: 1, overflow: 'visible', pointerEvents: 'none' }}>
      <path d={g.d} fill={ink} stroke={ink} strokeWidth={1.5} strokeLinejoin="round" />
    </svg>
  );
};

export interface InkRouteProps {
  route: Route;
  /** drawn arc length, world px */
  s: number;
  mode?: SceneMode;
  /** filled dot of radius `originR` at the start */
  origin?: boolean;
  originR?: number;
  /** fill of the origin dot when it sits on a surface of another tone; it then keeps a 2.5 px rim in the ink colour */
  originFill?: string;
  /** 'nib': a small dot rides the tip while drawing; 'arrow': the line ends in a filled head; 'none' */
  head?: 'nib' | 'arrow' | 'none';
}

/**
 * Ink line drawn by trim path (stroke-dasharray). Stroke width and arrow proportions come from the theme, colour from
 * the theme mode. The arrow head is part of the line: it rides the tip while drawing and rests at the end.
 */
export const InkRoute: React.FC<InkRouteProps> = ({ route, s, mode = 'light', origin = true, originR = 7, head = 'nib', originFill }) => {
  const theme = useNotebookTheme();
  const ink = modeOf(theme, mode).ink;
  if (s <= 0) return null;
  const L = route.length;
  const sc = Math.min(s, L);
  const tip = route.at(sc);
  const drawing = s < L - 0.5;
  const g = head === 'arrow' ? arrowGeometry(route, sc, theme.arrow) : null;
  const lineS = head === 'arrow' ? (g ? g.stemEnd : 0) : sc;
  const start = route.at(0);
  return (
    <svg style={{ position: 'absolute', left: 0, top: 0, width: 1, height: 1, overflow: 'visible', pointerEvents: 'none' }}>
      <path d={route.d} fill="none" stroke={ink} strokeWidth={theme.inkStroke} strokeLinecap="round" strokeLinejoin="round" strokeDasharray={`${L} ${L + 10}`} strokeDashoffset={L - lineS} />
      {origin && <circle cx={start.x} cy={start.y} r={originR} fill={originFill ?? ink} stroke={ink} strokeWidth={originFill ? 2.5 : 0} />}
      {head === 'nib' && drawing && <circle cx={tip.x} cy={tip.y} r={5} fill={ink} />}
      {g && <path d={g.d} fill={ink} stroke={ink} strokeWidth={1.5} strokeLinejoin="round" />}
    </svg>
  );
};
