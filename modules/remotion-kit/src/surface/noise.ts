import { hexToRgb } from '../theme/color.js';
import { mulberry32 } from './seed.js';

/**
 * Static grain tile: a seeded size x size canvas, generated once per (colour, amp, seed, size) and cached.
 * Grain is baked into the opaque colour (no alpha quantisation) and never changes between frames, so the
 * temporal difference is 0 by construction. `amp` = target pixel standard deviation (0-255 scale).
 * Mix: tileable value noise (3 octaves) + white noise, rescaled so the standard deviation equals `amp`.
 */
const cache = new Map<string, { canvas: HTMLCanvasElement; url: string }>();

function lattice(size: number, cell: number, rnd: () => number) {
  const n = size / cell;
  const g = new Float32Array(n * n);
  for (let i = 0; i < g.length; i++) g[i] = rnd() * 2 - 1;
  return (x: number, y: number) => {
    const fx = x / cell;
    const fy = y / cell;
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const tx = fx - x0;
    const ty = fy - y0;
    const sx = tx * tx * (3 - 2 * tx);
    const sy = ty * ty * (3 - 2 * ty);
    const at = (a: number, b: number) => g[(((b % n) + n) % n) * n + (((a % n) + n) % n)];
    const top = at(x0, y0) * (1 - sx) + at(x0 + 1, y0) * sx;
    const bot = at(x0, y0 + 1) * (1 - sx) + at(x0 + 1, y0 + 1) * sx;
    return top * (1 - sy) + bot * sy;
  };
}

export function grainTile(color: string, amp: number, seed = 1, size = 1024) {
  const key = `${color}|${amp}|${seed}|${size}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const [r, g, b] = hexToRgb(color);
  const rnd = mulberry32(seed);
  const o1 = lattice(size, 32, rnd);
  const o2 = lattice(size, 8, rnd);
  const o3 = lattice(size, 4, rnd);
  const raw = new Float32Array(size * size);
  let sum = 0;
  let sum2 = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = 0.12 * o1(x, y) + 0.25 * o2(x, y) + 0.45 * o3(x, y) + 0.6 * (rnd() * 2 - 1);
      raw[y * size + x] = v;
      sum += v;
      sum2 += v * v;
    }
  }
  const mean = sum / raw.length;
  const sd = Math.sqrt(sum2 / raw.length - mean * mean) || 1;
  const k = amp / sd;
  for (let i = 0; i < raw.length; i++) {
    const d = (raw[i] - mean) * k;
    img.data[i * 4] = Math.max(0, Math.min(255, r + d));
    img.data[i * 4 + 1] = Math.max(0, Math.min(255, g + d));
    img.data[i * 4 + 2] = Math.max(0, Math.min(255, b + d));
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  const out = { canvas, url: canvasBlobUrl(canvas) };
  cache.set(key, out);
  return out;
}

/** canvas -> short blob: URL, synchronously (a multi-MB data: URL re-parsed every frame made renders very slow). */
export function canvasBlobUrl(cv: HTMLCanvasElement): string {
  const b64 = cv.toDataURL('image/png').split(',')[1];
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([u8], { type: 'image/png' }));
}
