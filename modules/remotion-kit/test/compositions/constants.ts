/** Numbers shared by the stage / cursor probe compositions and their tests (no React, no three.js: importable from a plain node test). */
interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** `StageBare`: a fractional rect and the page x at which its two quads meet. */
export const BARE_RECT: Rect = { x: 100.4, y: 60.7, w: 505.24, h: 120.3 };
export const BARE_SPLIT = 353;

/** `HandSizes`: hand size in px, cell width, hotspot row and the ground colour. */
export const HAND_SIZES = { size: 300, cell: 400, y: 200, ground: '#808080' } as const;
