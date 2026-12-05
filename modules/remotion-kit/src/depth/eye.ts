import { useVideoConfig } from 'remotion';
import type { CameraState } from '../contracts.js';
import { layerTransform } from '../world/layerMath.js';
import { useCamera, useWorldSnap } from '../world/World.js';

/**
 * "Paper depth": the page is the ground plane z = 0 (world px, y down). Raised things are real planes and slabs
 * at their own heights, rendered by small three.js canvases. Projection, shared by 3D and DOM (so text printed on a
 * sheet sits exactly on its 3D top face):
 *   eye E = (page point under the screen centre + offset, height D), image plane parallel to the page.
 *   A world point p at height z lands on the page at q = E + (p - E) * k(z), k(z) = D / (D - z).
 * The page (z = 0) maps 1:1, so the DOM grid and ink stay exact. Raised things drift away from E while the camera
 * pans (parallax), recessed things drift towards it. An eye below the frame (offset.y > 0) shows the south edge of
 * every raised sheet and the far wall of every recess.
 */
export interface EyeConfig {
  /** eye height above the page, world px */
  D: number;
  /** eye offset from the page point under the screen centre, world px */
  offset: { x: number; y: number };
}
export const defaultEyeConfig: EyeConfig = { D: 2200, offset: { x: 0, y: 1500 } };

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Eye {
  /** page point under the screen centre */
  cx: number;
  cy: number;
  /** eye position in page coordinates */
  ex: number;
  ey: number;
  /** the foreground layer's screen transform: screen = t + s * page */
  tx: number;
  ty: number;
  s: number;
  W: number;
  H: number;
  D: number;
}

/**
 * Eye from the world camera at one frame. The screen transform is the foreground layer's, computed by the same
 * `layerTransform` and `snapTranslate` rule as `<World>` (A1): the translation is rounded only at scale 1, so a 3D
 * anchor and a DOM anchor of the same world point agree at any composition size and during a drift zoom.
 */
export function eyeFrom(cam: CameraState, W: number, H: number, snap: boolean, cfg: EyeConfig = defaultEyeConfig): Eye {
  const t = layerTransform(cam, 1, W, H, snap)!;
  const cx = (W / 2 - t.tx) / t.scale;
  const cy = (H / 2 - t.ty) / t.scale;
  return { cx, cy, ex: cx + cfg.offset.x, ey: cy + cfg.offset.y, tx: t.tx, ty: t.ty, s: t.scale, W, H, D: cfg.D };
}

/** Eye of the current frame: world camera, composition size from `useVideoConfig()`, snap flag of the enclosing `<World>`. */
export function useEye(cfg: EyeConfig = defaultEyeConfig): Eye {
  const { width, height } = useVideoConfig();
  return eyeFrom(useCamera(), width, height, useWorldSnap(), cfg);
}

/** Scale factor of a surface at height z. */
export const kOf = (z: number, D: number = defaultEyeConfig.D): number => D / (D - z);

/** Page position of world point (x, y) at height z. */
export function proj(e: Eye, x: number, y: number, z: number): { x: number; y: number; k: number } {
  const k = kOf(z, e.D);
  return { x: e.ex + (x - e.ex) * k, y: e.ey + (y - e.ey) * k, k };
}

/**
 * Inverse projection along x for a FIXED eye: the world x whose projection at height z lands on page x `x` when
 * the eye stands at `eyeX`. For data edges below the page (strip tops at z < 0), so they land exactly on the page
 * ticks and ink tip where the values are read; during pans the ordinary parallax remains.
 */
export const holdX = (eyeX: number, x: number, z: number, D: number = defaultEyeConfig.D): number => eyeX + (x - eyeX) / kOf(z, D);

/** Page position -> screen position (foreground layer transform). */
export const toScreen = (e: Eye, p: { x: number; y: number }): { x: number; y: number } => ({ x: e.tx + e.s * p.x, y: e.ty + e.s * p.y });

/** Visible area (screen px squared, in page units) of a page rect. */
export function visibleArea(e: Eye, r: Rect): number {
  const a = toScreen(e, { x: r.x, y: r.y });
  const b = toScreen(e, { x: r.x + r.w, y: r.y + r.h });
  const x0 = Math.max(a.x, 0);
  const x1 = Math.min(b.x, e.W);
  const y0 = Math.max(a.y, 0);
  const y1 = Math.min(b.y, e.H);
  return Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
}

/** Integer page rect that covers `r` (T20: three.js canvases need integer sizes; 505.24 px crashed the lab canvas). */
export function integerRect(r: Rect): Rect {
  const x = Math.floor(r.x);
  const y = Math.floor(r.y);
  return { x, y, w: Math.max(1, Math.ceil(r.x + r.w) - x), h: Math.max(1, Math.ceil(r.y + r.h) - y) };
}
