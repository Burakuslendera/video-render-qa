import React, { useEffect } from 'react';
import { useCurrentFrame } from 'remotion';
import type { EaseToken } from '../contracts.js';
import { defaultMotion, prog, type Motion } from '../motion/create.js';
import { useMotion } from '../motion/MotionProvider.js';
import { warnOnce } from '../surface/warnings.js';
import { useNotebookTheme } from '../theme/ThemeProvider.js';
import type { CursorTheme } from '../theme/types.js';

/**
 * Cursor: a frame-pure mouse cursor.
 *  - `path`: tip positions in comp px. Straight segments between keyframes. `ease` on a keyframe is the ease of the
 *    segment that ARRIVES at it (default 'sym'). Hidden before the first keyframe, stays at the last one after it.
 *  - `clicks`: frames of the mouse-down. Press-in is a smooth scale dip (no spring, no overshoot, never above 1).
 *  - `ring`: thin expanding ring at the click (monotone ease, constant 1.5 px stroke, fades out).
 *  - colours come from the theme (`cursor.fill`, `stroke`, `handFill`, `handStroke`, `handShade`); props override them.
 *  - shapes are a registry: built-in neutral `arrow`, plus whatever `shapes` (or `theme.cursor.shapes`) adds. Hand
 *    artwork (point / grab / open) is passed as `hands`; without it a hand state draws the arrow.
 * Layer order: above content, below any screen-space grain.
 */
export type CursorKey = { frame: number; x: number; y: number; ease?: EaseToken };
export type HandKind = 'open' | 'grab' | 'point';
export type CursorKind = 'arrow' | HandKind;
export type CursorState = { frame: number; kind: CursorKind };
/** Outline drawn with the tip at (0,0); `h` = height it was drawn at. */
export interface CursorShapeDef {
  d: string;
  h: number;
  w?: number;
  crease?: string;
}
/**
 * Hand artwork: `outer` and `inner` are SVG paths (even-odd outline), `lines` = [x1, y1, x2, y2, width] finger shades.
 * `h` = the artwork's own outer height in its units. A hand is scaled by `h`, so its DRAWN height is
 * `size * handScale[kind]` whatever the artwork's native size (K-S7a).
 */
export interface HandArt {
  outer: string;
  inner: string;
  lines: [number, number, number, number, number][];
  h: number;
}
export type HandSet = Record<HandKind, HandArt>;

/** A plain pointer, neutral artwork of this kit. */
export const NEUTRAL_ARROW: CursorShapeDef = { d: 'M0 0 L0 22 L5.4 16.8 L9.2 25 L13 23.3 L9.2 15.3 L16.6 15.3 Z', h: 25, w: 16.6 };
export const BUILTIN_SHAPES: Record<string, CursorShapeDef> = { arrow: NEUTRAL_ARROW };

/** Press defaults (explicit, so a scene that omits `press` still gets a defined animation): frames down / hold / up, dip depth. */
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default click press timing and scale dip for 30fps playback)
export const CURSOR_PRESS = { down: 2, hold: 2, up: 4, depth: 0.12 } as const;
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default click ring expansion duration in frames at 30fps)
const RING_FRAMES = 14;
// threshold-source: M (floating-point epsilon for detecting identical consecutive cursor positions)
const REST_EPSILON_PX = 1e-6;

/** Cursor kind at a frame (pure): last state keyframe at or before `frame`; 'arrow' before the first or when none given. */
export function stateAt(frame: number, states?: CursorState[]): CursorKind {
  let k: CursorKind = 'arrow';
  if (states) for (const s of states) if (s.frame <= frame) k = s.kind;
  return k;
}

/** Tip position at a frame (pure). Returns null before the first keyframe. */
export function cursorAt(frame: number, path: CursorKey[], m: Pick<Motion, 'ease'> = defaultMotion): { x: number; y: number } | null {
  if (!path.length || frame < path[0].frame) return null;
  const last = path[path.length - 1];
  if (frame >= last.frame) return { x: last.x, y: last.y };
  let i = 0;
  while (i < path.length - 2 && frame >= path[i + 1].frame) i++;
  const a = path[i];
  const b = path[i + 1];
  const t = m.ease(b.ease ?? 'sym')(prog(frame, a.frame, b.frame - a.frame));
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
}

/** Press scale at a frame: 1 -> 1-depth (sym) -> hold -> 1 (out). Monotone per phase, never above 1. */
export function pressAt(frame: number, clicks: number[], pr: { down: number; hold: number; up: number; depth: number } = CURSOR_PRESS, m: Pick<Motion, 'ease'> = defaultMotion): number {
  let s = 1;
  for (const c of clicks) {
    const d = frame - c;
    if (d < 0 || d > pr.down + pr.hold + pr.up) continue;
    const raw = d < pr.down ? m.ease('sym')(prog(d, 0, pr.down)) : d < pr.down + pr.hold ? 1 : 1 - m.ease('out')(prog(d, pr.down + pr.hold, pr.up));
    const k = Math.min(1, Math.max(0, raw)); // an overshooting ease token must not push the scale above 1
    s = Math.min(s, 1 - pr.depth * k);
  }
  return s;
}

/**
 * DRAWN height of a hand: `size * handScale[kind]` (K-S7a: the fist is not the same size as the open hand). The theme
 * ratio is therefore the ratio of the drawn heights: grab 0.5 and open 1 draw a fist half as tall as the open hand.
 */
export function handSize(cursor: Pick<CursorTheme, 'handScale'>, kind: HandKind, size: number): number {
  return size * (cursor.handScale?.[kind] ?? 1);
}

/**
 * Pointer size in px (T06): the theme `size` (or the `size` prop) normally; while a tile is carried, `carrySize`
 * (theme, or the `carrySize` prop). The K-S7a hand ratios are defined at the base size and apply at either size.
 */
export function pointerSize(cursor: Pick<CursorTheme, 'size' | 'carrySize'>, o: { size?: number; carrying?: boolean; carrySize?: number } = {}): number {
  return o.carrying ? (o.carrySize ?? cursor.carrySize) : (o.size ?? cursor.size);
}

/** Scale applied to a hand artwork: its drawn height is `handSize(...)`, whatever the artwork's own height `art.h`. */
export function handArtScale(cursor: Pick<CursorTheme, 'handScale'>, kind: HandKind, size: number, art: Pick<HandArt, 'h'>): number {
  return handSize(cursor, kind, size) / art.h;
}

export interface CursorSpeedViolation {
  /** frame of the faster step (the step from frame-1 to frame) */
  frame: number;
  pxPerFrame: number;
}

/**
 * Frames at which the tip moves faster than `maxSpeed` px per frame (K-S7b: a cursor that jumps across the screen in
 * a few frames reads as a glitch, not as a hand). Pure; the `Cursor` warns once with the first and worst frame.
 */
export function cursorSpeedViolations(path: CursorKey[], maxSpeed: number, m: Pick<Motion, 'ease'> = defaultMotion): CursorSpeedViolation[] {
  if (path.length < 2) return [];
  const out: CursorSpeedViolation[] = [];
  let prev = cursorAt(path[0].frame, path, m)!;
  for (let f = path[0].frame + 1; f <= path[path.length - 1].frame; f++) {
    const c = cursorAt(f, path, m)!;
    const v = Math.hypot(c.x - prev.x, c.y - prev.y);
    if (v > maxSpeed) out.push({ frame: f, pxPerFrame: v });
    prev = c;
  }
  return out;
}

export interface CursorProps {
  path: CursorKey[];
  clicks?: number[];
  /** hand states for grab-and-carry. The swap is instant. Default: always the arrow. */
  states?: CursorState[];
  /** registry key; built-in `arrow` */
  shape?: string;
  /** shapes added to (or replacing) the registry */
  shapes?: Record<string, CursorShapeDef>;
  /** hand artwork for the open / grab / point states */
  hands?: HandSet;
  /** pointer height in px (incl. outline); default `theme.cursor.size` */
  size?: number;
  /** a tile is attached to the cursor: the pointer is drawn at `carrySize` instead of `size` (T06) */
  carrying?: boolean;
  /** pointer height while carrying; default `theme.cursor.carrySize` */
  carrySize?: number;
  ring?: boolean;
  /** linear opacity ramp (frames) at the first keyframe; 0 = pops in */
  fadeIn?: number;
  /** frames: press down / hold / release; default `theme.cursor.press`, else CURSOR_PRESS */
  press?: { down: number; hold: number; up: number; depth: number };
  fill?: string;
  stroke?: string;
  ringColor?: string;
  /** px per frame above which the path is reported; default `theme.cursor.maxSpeed` (none when unset) */
  maxSpeed?: number;
  /** receives the speed report (default: console.warn once) */
  onWarn?: (message: string) => void;
}

export const Cursor: React.FC<CursorProps> = ({ path, clicks = [], states, shape = 'arrow', shapes, hands, size, carrying = false, carrySize, ring = true, fadeIn = 0, press, fill, stroke, ringColor, maxSpeed, onWarn }) => {
  const f = useCurrentFrame();
  const m = useMotion();
  const theme = useNotebookTheme();
  const c = theme.cursor;
  const limit = maxSpeed ?? c.maxSpeed;
  const pathKey = JSON.stringify(path);
  useEffect(() => {
    if (limit === undefined) return;
    const v = cursorSpeedViolations(path, limit, m);
    if (!v.length) return;
    const worst = v.reduce((a, b) => (b.pxPerFrame > a.pxPerFrame ? b : a));
    warnOnce(`[cursor] ${v.length} frame step(s) faster than ${limit} px/frame (first at frame ${v[0].frame}, worst ${worst.pxPerFrame.toFixed(1)} px/frame at frame ${worst.frame}); use more frames between keyframes`, onWarn);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathKey, limit]);
  const p0 = cursorAt(f, path, m);
  if (!p0) return null;
  // pixel-snap at rest (same position next frame), keep sub-pixel while moving
  const pn = cursorAt(f + 1, path, m);
  const p = pn && Math.abs(pn.x - p0.x) < REST_EPSILON_PX && Math.abs(pn.y - p0.y) < REST_EPSILON_PX ? { x: Math.round(p0.x), y: Math.round(p0.y) } : p0;
  const kind = stateAt(f, states);
  const registry: Record<string, CursorShapeDef> = { ...BUILTIN_SHAPES, ...((c.shapes ?? {}) as Record<string, CursorShapeDef>), ...(shapes ?? {}) };
  const sh = registry[shape];
  if (!sh) throw new Error(`cursor: unknown shape "${shape}" (registered: ${Object.keys(registry).join(', ')})`);
  const px = pointerSize(c, { size, carrying, carrySize });
  const hand = kind !== 'arrow' && hands ? hands[kind] : undefined;
  const k = hand ? handArtScale(c, kind as HandKind, px, hand) : px / sh.h;
  const op = fadeIn > 0 ? prog(f, path[0].frame, fadeIn) : 1;
  const sc = hand ? 1 : pressAt(f, clicks, press ?? c.press ?? CURSOR_PRESS, m); // the fist / hand replaces the press squash
  const fillC = fill ?? c.fill;
  const strokeC = stroke ?? c.stroke;
  return (
    <div data-kit-cursor="" style={{ position: 'absolute', left: 0, top: 0, width: 0, height: 0, pointerEvents: 'none' }}>
      {ring &&
        clicks.map((ck) => {
          const d = f - ck;
          if (d < 0 || d > RING_FRAMES) return null;
          const u = Math.min(1, Math.max(0, m.ease('out')(prog(d, 0, RING_FRAMES)))); // clamped: opacity must stay in 0..1 under overshoot tokens
          const r = (6 + 20 * u) * k;
          return <div key={ck} style={{ position: 'absolute', left: p.x - r, top: p.y - r, width: 2 * r, height: 2 * r, borderRadius: '50%', border: `1.5px solid ${ringColor ?? strokeC}`, opacity: 0.55 * (1 - u) * op, boxSizing: 'border-box' }} />;
        })}
      <svg width={1} height={1} style={{ position: 'absolute', left: p.x, top: p.y, overflow: 'visible', opacity: op, transformOrigin: '0px 0px', transform: `scale(${sc * k})` }}>
        {hand ? (
          <>
            <path d={hand.inner} fill={c.handFill} />
            {hand.lines.map((l, n) => (
              <line key={n} x1={l[0]} y1={l[1]} x2={l[2]} y2={l[3]} stroke={c.handShade} strokeWidth={l[4]} strokeLinecap="round" />
            ))}
            <path d={`${hand.outer} ${hand.inner}`} fill={c.handStroke} fillRule="evenodd" />
          </>
        ) : (
          <>
            <path d={sh.d} fill={fillC} stroke={strokeC} strokeWidth={1.3} strokeLinejoin="round" />
            {sh.crease && <path d={sh.crease} stroke={strokeC} strokeWidth={1.6} strokeLinecap="butt" fill="none" />}
          </>
        )}
      </svg>
    </div>
  );
};
