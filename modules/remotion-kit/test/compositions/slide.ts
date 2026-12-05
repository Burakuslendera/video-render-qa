/** Numbers of the `ArrowSlide` fixture, shared by the composition and the test (no React here). */
export const SLIDE = {
  w: 800,
  h: 200,
  /** arrow row and start */
  y: 100,
  x0: 60,
  /** the target (a square) slides from `xFrom` to `xTo` between frames `slideAt` and `slideAt + slideFrames` */
  xFrom: 700,
  xTo: 500,
  slideAt: 4,
  slideFrames: 12,
  /** frame at which the target becomes visible */
  visibleFrom: 6,
  /** px of the arrow drawn per frame */
  drawPerFrame: 40,
  /** distance between the arrow tip and the target's left edge */
  gap: 12,
  size: 40,
  frames: 24,
} as const;

const smooth = (t: number) => t * t * (3 - 2 * t);

/** Left edge of the sliding target at a frame. */
export function targetX(f: number): number {
  const t = Math.min(1, Math.max(0, (f - SLIDE.slideAt) / SLIDE.slideFrames));
  return SLIDE.xFrom + (SLIDE.xTo - SLIDE.xFrom) * smooth(t);
}

/** X the arrow tip points at (the target's left edge minus the gap) at a frame. */
export const aimX = (f: number): number => targetX(f) - SLIDE.gap;
