import type { CameraState, LayerName } from '../contracts.js';
import type { Motion } from '../motion/create.js';
import { snapTranslate } from './snap.js';

export interface LayerTransform {
  tx: number;
  ty: number;
  scale: number;
}

/** Depth factor of a named or numeric layer, read from the motion instance. */
export function depthOf(depth: LayerName | number, m: Motion): number {
  return typeof depth === 'number' ? depth : m.parallax[depth];
}

/**
 * screen = centre + (p - cam * d) * s with s = 1 + (zoom - 1) * d.
 * Returns null for a screen-space layer (d = 0).
 */
export function layerTransform(cam: CameraState, d: number, width: number, height: number, snap: boolean): LayerTransform | null {
  if (d === 0) return null;
  const scale = 1 + (cam.zoom - 1) * d;
  let tx = width / 2 - cam.x * d * scale;
  let ty = height / 2 - cam.y * d * scale;
  if (snap) ({ tx, ty } = snapTranslate(tx, ty, scale));
  return { tx, ty, scale };
}
