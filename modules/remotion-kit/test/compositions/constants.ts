import type { CameraState, CameraTrack } from '../../src/contracts.js';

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

/** `A1Probe` (A1): camera pan + optional zoom drift, a test-local board (3D top face at z 18) and a screen-space tile (z 30). */
export const a1Track = (zoomTo: number): CameraTrack => ({
  at: (f: number): CameraState => ({ x: 700 + 3.7 * f, y: 420 + 1.3 * f, zoom: 1 + (zoomTo - 1) * Math.min(1, f / 10), rot: 0 }),
  events: [],
  peakPxPerFrame: 0,
  speedViolations: [],
  durationInFrames: 11,
});
export const a1Camera = (zoomTo: number, f: number): CameraState => a1Track(zoomTo).at(f);
export const A1_BOARD: Rect = { x: 400.3, y: 220.6, w: 260, h: 140 };
export const A1_TILE: Rect = { x: 520.2, y: 470.4, w: 150, h: 64 };
export const A1_COLORS = { board: '#d03020', dom: '#20d030', tile: '#2040d0', page: '#f4f4f2' } as const;

/** `HandSizes`: hand size in px, cell width, hotspot row and the ground colour. */
export const HAND_SIZES = { size: 300, cell: 400, y: 200, ground: '#808080' } as const;
