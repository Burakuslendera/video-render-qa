import type { EaseFn, EaseToken, LayerName } from '../contracts.js';
import { defaultMotionTokens, type Bezier, type DeepPartial, type MotionTokens } from './tokens.js';

/** cubic-bezier(x1,y1,x2,y2) solver (Newton with a bisection fallback). The input is clamped to [0,1]; y1 and y2 may lie outside 0..1 (overshoot), so the output may too, except that it is exactly 0 at 0 and 1 at 1. */
export function bezier(x1: number, y1: number, x2: number, y2: number): EaseFn {
  const cx = 3 * x1;
  const bx = 3 * (x2 - x1) - cx;
  const ax = 1 - cx - bx;
  const cy = 3 * y1;
  const by = 3 * (y2 - y1) - cy;
  const ay = 1 - cy - by;
  const sx = (t: number) => ((ax * t + bx) * t + cx) * t;
  const sy = (t: number) => ((ay * t + by) * t + cy) * t;
  const dx = (t: number) => (3 * ax * t + 2 * bx) * t + cx;
  return (x: number) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let t = x;
    for (let i = 0; i < 8; i++) {
      const e = sx(t) - x;
      if (Math.abs(e) < 1e-6) return sy(t);
      const d = dx(t);
      if (Math.abs(d) < 1e-6) break;
      t -= e / d;
    }
    let lo = 0;
    let hi = 1;
    t = x;
    for (let i = 0; i < 40; i++) {
      const e = sx(t);
      if (Math.abs(e - x) < 1e-6) break;
      if (e < x) lo = t;
      else hi = t;
      t = (lo + hi) / 2;
    }
    return sy(t);
  };
}

/** Frame window -> clamped 0..1. */
export function prog(frame: number, start: number, durFrames: number): number {
  if (durFrames <= 0) return frame >= start ? 1 : 0;
  return Math.min(1, Math.max(0, (frame - start) / durFrames));
}

type Plain = Record<string, unknown>;
const isPlain = (v: unknown): v is Plain => typeof v === 'object' && v !== null && !Array.isArray(v);

function merge<T>(base: T, over: unknown): T {
  if (!isPlain(base) || !isPlain(over)) return (over === undefined ? base : over) as T;
  const out: Plain = { ...base };
  for (const [k, v] of Object.entries(over)) out[k] = k in base ? merge((base as Plain)[k], v) : v;
  return out as T;
}

function deepFreeze<T>(v: T): T {
  if (typeof v === 'object' && v !== null && !Object.isFrozen(v)) {
    Object.freeze(v);
    for (const child of Object.values(v)) deepFreeze(child);
  }
  return v;
}

/** `path` is the token path without the `motion:` prefix, e.g. `easing.cam` or `curves.snap`. */
function checkBezier(path: string, b: Bezier): void {
  if (!Array.isArray(b) || b.length !== 4 || b.some((n) => !Number.isFinite(n))) throw new Error(`motion: ${path} must be four finite numbers`);
  if (b[0] < 0 || b[0] > 1 || b[2] < 0 || b[2] > 1) throw new Error(`motion: ${path} x control points must lie in 0..1`);
}

export interface Motion {
  readonly fps: number;
  readonly width: number;
  readonly height: number;
  /** the merged, frozen token tree */
  readonly tokens: Readonly<MotionTokens>;
  ease(token: EaseToken): EaseFn;
  /** A scene's own named curve from `tokens.curves` (may overshoot). Throws for an unknown name. */
  curve(name: string): EaseFn;
  prog: typeof prog;
  msToFrames(ms: number): number;
  readonly camera: Readonly<MotionTokens['camera']>;
  readonly parallax: Readonly<Record<LayerName, number>>;
  readonly items: Readonly<MotionTokens['items']>;
  readonly transitions: Readonly<MotionTokens['transitions']>;
}

/**
 * Builds a frozen motion instance. Tokens are merged over the neutral defaults; there is no module level
 * table, so instances with different tokens coexist. Control points are validated: x in 0..1 (time must stay monotone)
 * and y finite. A y outside 0..1 is allowed: it is an overshoot / bounce / anticipation curve, so an easing output can leave
 * 0..1 (clamp it yourself where the property needs it, e.g. opacity). Scenes may add named curves in `tokens.curves`.
 */
export function createMotion(tokens: DeepPartial<MotionTokens> = {}): Motion {
  const merged = deepFreeze(merge(structuredClone(defaultMotionTokens), structuredClone(tokens)));
  checkBezier('easing.cam', merged.easing.cam);
  checkBezier('easing.sym', merged.easing.sym);
  checkBezier('easing.out', merged.easing.out);
  // no prototype: `curve('toString')` / `curve('constructor')` must throw like any unknown name
  const curveTable: Record<string, EaseFn> = Object.create(null);
  for (const [name, b] of Object.entries(merged.curves)) {
    checkBezier(`curves.${name}`, b);
    curveTable[name] = bezier(...b);
  }
  const table: Record<EaseToken, EaseFn> = {
    cam: bezier(...merged.easing.cam),
    sym: bezier(...merged.easing.sym),
    out: bezier(...merged.easing.out),
    lin: (t) => Math.min(1, Math.max(0, t)),
  };
  const fps = merged.fps;
  return Object.freeze({
    fps,
    width: merged.width,
    height: merged.height,
    tokens: merged,
    ease: (token: EaseToken) => table[token],
    curve: (name: string) => {
      const fn = Object.hasOwn(curveTable, name) ? curveTable[name] : undefined;
      if (!fn) throw new Error(`motion: unknown curve "${name}" (define it in tokens.curves)`);
      return fn;
    },
    prog,
    msToFrames: (ms: number) => Math.round((ms / 1000) * fps),
    camera: merged.camera,
    parallax: merged.parallax,
    items: merged.items,
    transitions: merged.transitions,
  });
}

/** Shared neutral instance, used when no `MotionProvider` is present. */
export const defaultMotion: Motion = createMotion();
