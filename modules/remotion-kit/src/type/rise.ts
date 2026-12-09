import type { CSSProperties } from 'react';
import type { Motion } from '../motion/create.js';

/**
 * Rise entry: opacity linear (always 0..1), translateY from `dy` to 0 on the camera ease (an overshooting ease token
 * moves the offset past 0 before it settles; the end state is exact).
 * Durations and the offset come from the motion instance (`items.rise`) unless given.
 */
export function riseStyle(frame: number, at: number, m: Motion, ms: number = m.items.rise.ms, dy: number = m.items.rise.dy): CSSProperties {
  const o = m.prog(frame, at, m.msToFrames(ms));
  return { opacity: o, transform: `translateY(${(1 - m.ease('cam')(o)) * dy}px)` };
}
