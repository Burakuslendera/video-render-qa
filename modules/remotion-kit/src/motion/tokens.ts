import type { EaseToken, LayerName } from '../contracts.js';

export type Bezier = readonly [number, number, number, number];

export interface MoveTokens {
  ms: number;
  ease: EaseToken;
}

/**
 * Everything the kit needs to know about motion. Neutral defaults ship with the kit; measured values belong to
 * the consuming project and are injected through `createMotion(tokens)`.
 */
export interface MotionTokens {
  fps: number;
  width: number;
  height: number;
  easing: { cam: Bezier; sym: Bezier; out: Bezier };
  /**
   * Scene-defined named curves (cubic-bezier control points; y may leave 0..1 for overshoot or bounce). Read them with
   * `motion.curve(name)`. The three tokens above are defaults, not a cage.
   */
  curves: Record<string, Bezier>;
  camera: {
    pan: MoveTokens;
    nudge: MoveTokens;
    panSym: MoveTokens;
    punchZoom: MoveTokens & { zoom: number };
    /** hold drift: zoom growth in percent per second (0 = off) */
    driftPush: { pctPerSec: number };
    /** hold drift: sideways slide in percent of the frame width per second (0 = off) */
    driftSlide: { pctWidthPerSec: number };
    /** camera speed (foreground px per frame) above which `compilePath` reports a violation */
    maxSpeed: number;
  };
  parallax: Record<LayerName, number>;
  items: {
    rise: { ms: number; dy: number; ease: EaseToken };
    fadeIn: { ms: number; ease: EaseToken };
    slideIn: { ms: number; ease: EaseToken };
  };
  /** free-form transition timings for consumers; the kit does not interpret them */
  transitions: Record<string, { ms: number; ease?: EaseToken }>;
}

export type DeepPartial<T> = { [K in keyof T]?: T[K] extends readonly unknown[] ? T[K] : T[K] extends object ? DeepPartial<T[K]> : T[K] };

/** Neutral defaults: CSS-standard curves, round durations, drift off. */
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; neutral kit motion defaults; projects inject measured tokens via createMotion)
export const defaultMotionTokens: MotionTokens = {
  fps: 30,
  width: 1920,
  height: 1080,
  easing: {
    cam: [0.42, 0, 0.58, 1],
    sym: [0.42, 0, 0.58, 1],
    out: [0, 0, 0.58, 1],
  },
  curves: {},
  camera: {
    pan: { ms: 1000, ease: 'cam' },
    nudge: { ms: 400, ease: 'cam' },
    panSym: { ms: 800, ease: 'sym' },
    punchZoom: { ms: 600, ease: 'cam', zoom: 1.1 },
    driftPush: { pctPerSec: 0 },
    driftSlide: { pctWidthPerSec: 0 },
    // threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; neutral default camera speed limit before motion blur/strobing at 30fps)
    maxSpeed: 75,
  },
  parallax: { far: 0.3, mid: 0.65, fg: 1, hud: 0 },
  items: {
    rise: { ms: 400, dy: 24, ease: 'out' },
    fadeIn: { ms: 300, ease: 'out' },
    slideIn: { ms: 400, ease: 'out' },
  },
  transitions: {},
};
