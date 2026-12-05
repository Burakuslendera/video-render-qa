import type { Decoded } from './png.js';

export const hexRgb = (h: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as [number, number, number];

/**
 * Sub-pixel edge where background `bg` turns into `fill` along a line of pixels (axis 'x': row `fixed`, from..to;
 * axis 'y': column `fixed`). Coverage of each pixel on the channel with the largest contrast; the edge is where the
 * summed background coverage ends. Returns the edge position in pixels.
 */
export function edgePos(img: Decoded, axis: 'x' | 'y', fixed: number, from: number, to: number, bg: number[], fill: number[]): number {
  let ch = 0;
  for (let i = 1; i < 3; i++) if (Math.abs(fill[i] - bg[i]) > Math.abs(fill[ch] - bg[ch])) ch = i;
  let sum = 0;
  for (let i = from; i < to; i++) {
    const p = axis === 'x' ? img.at(i, fixed) : img.at(fixed, i);
    const c = Math.min(1, Math.max(0, (p[ch] - bg[ch]) / (fill[ch] - bg[ch])));
    sum += 1 - c;
  }
  return from + sum;
}

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/**
 * Bounding box of the pixels that differ from the ground `bg` by more than half the largest contrast of `ink`
 * (so an anti-aliased edge counts from half coverage), inside `region`. Null when nothing differs.
 */
export function inkBox(img: Decoded, bg: number[], ink: number[], region: Box): Box | null {
  const contrast = Math.max(...[0, 1, 2].map((i) => Math.abs(ink[i] - bg[i])));
  const thr = contrast / 2;
  let box: Box | null = null;
  for (let y = region.y0; y < region.y1; y++) {
    for (let x = region.x0; x < region.x1; x++) {
      const p = img.at(x, y);
      if (Math.max(Math.abs(p[0] - bg[0]), Math.abs(p[1] - bg[1]), Math.abs(p[2] - bg[2])) <= thr) continue;
      box = box ? { x0: Math.min(box.x0, x), y0: Math.min(box.y0, y), x1: Math.max(box.x1, x + 1), y1: Math.max(box.y1, y + 1) } : { x0: x, y0: y, x1: x + 1, y1: y + 1 };
    }
  }
  return box;
}

/** Like `edgePos`, scanning from inside `fill` outwards into `bg`: the position where `fill` ends. */
export function edgeEnd(img: Decoded, axis: 'x' | 'y', fixed: number, from: number, to: number, bg: number[], fill: number[]): number {
  let ch = 0;
  for (let i = 1; i < 3; i++) if (Math.abs(fill[i] - bg[i]) > Math.abs(fill[ch] - bg[ch])) ch = i;
  let sum = 0;
  for (let i = from; i < to; i++) {
    const p = axis === 'x' ? img.at(i, fixed) : img.at(fixed, i);
    sum += Math.min(1, Math.max(0, (p[ch] - bg[ch]) / (fill[ch] - bg[ch])));
  }
  return from + sum;
}
