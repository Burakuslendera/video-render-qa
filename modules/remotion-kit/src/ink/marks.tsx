import React from 'react';
import { useCurrentFrame } from 'remotion';
import { prog, type Motion } from '../motion/create.js';
import { useMotion } from '../motion/MotionProvider.js';
import { useNotebookTheme } from '../theme/ThemeProvider.js';

/** Opening time of caret and arrow marks, frames: the theme's `arrow.openFrames`, 9 when it is unset (K-S7c: never a one-frame pop). */
export const DEFAULT_OPEN_FRAMES = 9;
export const MIN_OPEN_FRAMES = 6;

/** Frames a mark takes to open; values below the minimum are raised to it so a mark cannot appear in one hard frame. */
export function openFramesOf(theme: { arrow: { openFrames?: number } }, override?: number): number {
  const v = override ?? theme.arrow.openFrames ?? DEFAULT_OPEN_FRAMES;
  return Math.max(MIN_OPEN_FRAMES, v);
}

/**
 * Opening progress 0..1 of a mark that starts at frame `at`: the 'out' ease over `openFrames` (K-S7c: eased, monotone,
 * never a hard frame). Pure; used by the caret and by the arrow head.
 */
export function openProgress(frame: number, at: number, openFrames: number, m: Pick<Motion, 'ease'>): number {
  return m.ease('out')(prog(frame, at, openFrames));
}

/** Underbrace annotation, drawn left to right by trim path. */
export const Underbrace: React.FC<{ x: number; y: number; w: number; color: string; at: number; frames?: number; h?: number; sw?: number }> = ({
  x,
  y,
  w,
  color,
  at,
  frames = 12,
  h = 30,
  sw = 4,
}) => {
  const f = useCurrentFrame();
  const t = prog(f, at, frames);
  if (t <= 0) return null;
  const r = Math.min(26, w / 6);
  const m = w / 2;
  const d = `M0,0 Q0,${h / 2} ${r},${h / 2} L${m - r},${h / 2} Q${m},${h / 2} ${m},${h} Q${m},${h / 2} ${m + r},${h / 2} L${w - r},${h / 2} Q${w},${h / 2} ${w},0`;
  const len = w + h * 2;
  return (
    <svg width={w + 20} height={h + 20} style={{ position: 'absolute', left: x - 10, top: y - 10, overflow: 'visible' }}>
      <path d={d} transform="translate(10,10)" fill="none" stroke={color} strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round" strokeDasharray={len} strokeDashoffset={len * (1 - t)} />
    </svg>
  );
};

/**
 * Proofreader insertion caret. (x, y) = apex. It opens over `openFrames` (theme `arrow.openFrames`, at least 6) with an
 * eased progress, drawn by trim path from the left foot over the apex to the right foot, so it never appears as a hard
 * shape in one frame.
 */
export const Caret: React.FC<{ x: number; y: number; color: string; at: number; size?: number; sw?: number; openFrames?: number }> = ({ x, y, color, at, size = 34, sw = 5, openFrames }) => {
  const f = useCurrentFrame();
  const theme = useNotebookTheme();
  const m = useMotion();
  const t = openProgress(f, at, openFramesOf(theme, openFrames), m);
  if (t <= 0) return null;
  // exact path length (two legs of hypot(0.8, 1) * size): a shorter dash would leave the last stretch of the right foot undrawn
  const len = 2 * Math.hypot(0.8, 1) * size;
  return (
    <svg style={{ position: 'absolute', left: 0, top: 0, width: 1, height: 1, overflow: 'visible' }}>
      <path d={`M${x - size * 0.8},${y + size} L${x},${y} L${x + size * 0.8},${y + size}`} fill="none" stroke={color} strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round" strokeDasharray={len} strokeDashoffset={len * (1 - t)} data-kit-caret="" />
    </svg>
  );
};
