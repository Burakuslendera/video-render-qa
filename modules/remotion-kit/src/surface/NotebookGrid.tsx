import React, { useLayoutEffect, useMemo, useRef } from 'react';
import { useCurrentFrame, useVideoConfig } from 'remotion';
import type { CameraState, CameraTrack, LayerName } from '../contracts.js';
import { useMotion } from '../motion/MotionProvider.js';
import type { Motion } from '../motion/create.js';
import { hexToRgb } from '../theme/color.js';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';
import { depthOf, layerTransform as sharedLayerTransform } from '../world/layerMath.js';
import { useCamera } from '../world/World.js';
import { surfaceSizeWarning, useScaleWarning, warnOnce } from './warnings.js';

/**
 * <NotebookGrid>: squared-notebook ground lines that stay calm under sub-pixel camera motion.
 *
 * Three sources of ground "boil" under a moving camera (measured on the lab grid):
 *  1. rounding only the translation while a drift zoom changes the scale every frame: lines step back and
 *     forth by about half a pixel (sawtooth). The dominant source in holds.
 *  2. box-coverage gradient lines keep their integral but their sampled energy swings ~9 % with sub-pixel
 *     phase (a visible pulse, worse on small players).
 *  3. fast pans (> ~pitch/(2k) px/frame) alias a periodic grid in time (wagon-wheel strobing).
 *
 * How: (1) the grid is rasterised in SCREEN space on one canvas from the unsnapped camera transform;
 * (2) each line is an area-sampled prefiltered line (Gupta and Sproull 1981 idea): coverage = pixel-box
 * integral of (box(lineWidth*s) convolved with a Gaussian of std `soft` device px), so the integral is
 * translation invariant (energy swing ~0.1 % at soft 0.6); (3) `motionFade` lowers grid contrast with screen
 * speed (temporal prefilter by attenuation, Korein and Badler 1983; motion blur is banned).
 *
 * Usage (frame pure; inside <World>, OUTSIDE any <Layer> so the canvas is never resampled):
 *   <World track={track}>
 *     <Layer depth="fg">{paper}</Layer>
 *     <NotebookGrid mode="light" track={track} />
 *     <Layer depth="fg">{content}</Layer>
 *   </World>
 * Geometry, colours and the fade floor come from the theme (`grid.*`, `modes[mode].*`); every prop overrides one value.
 * Assumes render scale 1 (a warning is logged otherwise) and camera zoom 1 in holds.
 */
export interface NotebookGridProps {
  mode: SceneMode;
  /** minor cell size, world px. Default theme.grid.minor. */
  pitch?: number;
  /** line width, world px. Default theme.grid.line. */
  lineWidth?: number;
  /** ink colour (any alpha in it is ignored). Default theme mode gridInk. */
  color?: string;
  /** opacity of minor lines. Default theme mode gridAlpha. */
  alpha?: number;
  /** every Nth line is a major line. Default theme.grid.major / theme.grid.minor. 0 = none. */
  majorEvery?: number;
  /** extra opacity composited on major lines. Default theme mode gridMajorAlpha. */
  majorAlpha?: number;
  majorColor?: string;
  /** prefilter Gaussian std in device px. 0 = exact box area coverage. Default 0.6. */
  soft?: number;
  /** parallax depth of the grid (same factors as <Layer>). Default 'fg'. */
  depth?: LayerName | number;
  /** round the grid translation like <World snap> (only at scale 1). Default false (recommended). */
  snap?: boolean;
  /** explicit camera (else the World camera). */
  camera?: CameraState;
  /** world position of line 0. Default 0,0. */
  origin?: { x: number; y: number };
  /**
   * Fade the grid contrast with its own screen speed v (device px/frame): full below v0, theme.grid.fadeFloor
   * above v1, smoothstep between. false = off. Needs `track` or an explicit `speed`.
   */
  motionFade?: false | { v0?: number; v1?: number; floor?: number };
  track?: CameraTrack;
  /** explicit screen speed in device px/frame (overrides track). */
  speed?: number;
  opacity?: number;
  style?: React.CSSProperties;
}

// erf, Abramowitz and Stegun 7.1.26 (|err| < 1.5e-7)
function erf(x: number): number {
  const sgn = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sgn * y;
}
// antiderivative of the Gaussian CDF Phi(u/sigma): G(u) = u*Phi + sigma*phi
function gInt(u: number, sigma: number): number {
  return u * 0.5 * (1 + erf(u / (sigma * Math.SQRT2))) + (sigma / Math.sqrt(2 * Math.PI)) * Math.exp((-u * u) / (2 * sigma * sigma));
}

/**
 * 1-D coverage profile: for pixels [i, i+1), i = 0..n-1, the area coverage by lines that start at
 * t + s*(origin + k*period) with width w*s, prefiltered by N(0, sigma). Pure, exported for tests.
 */
export function lineProfile(n: number, t: number, s: number, period: number, width: number, sigma: number, skip = 0): Float32Array {
  const out = new Float32Array(n);
  const P = period * s;
  const w = width * s;
  if (P <= 0) return out;
  const reach = w + 4 * sigma + 2;
  const k0 = Math.floor((-t - reach) / P);
  const k1 = Math.ceil((n - t + reach) / P);
  for (let k = k0; k <= k1; k++) {
    if (skip > 0 && ((k % skip) + skip) % skip === 0) continue;
    const a = t + k * P;
    const i0 = Math.max(0, Math.floor(a - 4 * sigma - 1));
    const i1 = Math.min(n - 1, Math.ceil(a + w + 4 * sigma + 1));
    for (let i = i0; i <= i1; i++) {
      let c: number;
      if (sigma <= 1e-3) {
        c = Math.min(i + 1, a + w) - Math.max(i, a);
        if (c <= 0) continue;
      } else {
        c = gInt(i + 1 - a, sigma) - gInt(i - a, sigma) - (gInt(i + 1 - a - w, sigma) - gInt(i - a - w, sigma));
        if (c <= 1e-5) continue;
      }
      out[i] = Math.min(1, out[i] + c);
    }
  }
  return out;
}

/** Max screen displacement (device px) of the four frame corners between two camera states (unsnapped). */
function cornerShift(a: CameraState, b: CameraState, d: number, width: number, height: number): number {
  const A = sharedLayerTransform(a, d, width, height, false);
  const B = sharedLayerTransform(b, d, width, height, false);
  if (!A || !B) return 0;
  let m = 0;
  for (const [px, py] of [[0, 0], [width, 0], [0, height], [width, height]]) {
    const X = (px - A.tx) / A.scale;
    const Y = (py - A.ty) / A.scale;
    m = Math.max(m, Math.hypot(B.tx + B.scale * X - px, B.ty + B.scale * Y - py));
  }
  return m;
}

/** Central screen speed of a layer at `frame` (device px/frame), from the track (frame pure). */
export function gridSpeed(track: CameraTrack, frame: number, depth: LayerName | number, width: number, height: number, m: Motion): number {
  const d = depthOf(depth, m);
  const c = track.at(frame);
  const p = track.at(Math.max(0, frame - 1));
  const n = track.at(Math.min(track.durationInFrames, frame + 1));
  return 0.5 * (cornerShift(p, c, d, width, height) + cornerShift(c, n, d, width, height));
}

/** Contrast multiplier for screen speed v: 1 below v0, `floor` above v1, smoothstep between. Defaults v0 = 2, v1 = 16 px/frame (measured on the lab grid). */
export function motionFadeFactor(v: number, o: { v0?: number; v1?: number; floor: number }): number {
  const v0 = o.v0 ?? 2;
  const v1 = o.v1 ?? 16;
  const t = Math.min(1, Math.max(0, (v - v0) / Math.max(1e-6, v1 - v0)));
  return o.floor + (1 - o.floor) * (1 - t * t * (3 - 2 * t));
}

export const NotebookGrid: React.FC<NotebookGridProps> = ({
  mode,
  pitch,
  lineWidth,
  color,
  alpha,
  majorEvery,
  majorAlpha,
  majorColor,
  soft = 0.6,
  depth = 'fg',
  snap = false,
  camera,
  origin = { x: 0, y: 0 },
  opacity = 1,
  style,
  motionFade = {},
  track,
  speed,
}) => {
  const theme = useNotebookTheme();
  const m = useMotion();
  const md = modeOf(theme, mode);
  const gPitch = pitch ?? theme.grid.minor;
  const gLine = lineWidth ?? theme.grid.line;
  const gColor = color ?? md.gridInk;
  const gAlpha = alpha ?? md.gridAlpha;
  const gMajorEvery = majorEvery ?? Math.round(theme.grid.major / theme.grid.minor);
  const gMajorAlpha = majorAlpha ?? md.gridMajorAlpha;
  const { width, height } = useVideoConfig();
  const frame = useCurrentFrame();
  const worldCam = useCamera();
  const cam = camera ?? worldCam;
  const ref = useRef<HTMLCanvasElement>(null);
  useScaleWarning('NotebookGrid');
  const t = sharedLayerTransform(cam, depthOf(depth, m), width, height, snap) ?? { tx: 0, ty: 0, scale: 1 };
  const { tx, ty, scale: s } = t;
  const ox = tx + origin.x * s;
  const oy = ty + origin.y * s;
  const v = speed ?? (track ? gridSpeed(track, frame, depth, width, height, m) : 0);
  const fade = motionFade === false ? 1 : motionFadeFactor(v, { floor: theme.grid.fadeFloor, ...motionFade });
  const ink = useMemo(() => hexToRgb(gColor), [gColor]);
  const inkM = useMemo(() => hexToRgb(majorColor ?? gColor), [majorColor, gColor]);

  useLayoutEffect(() => {
    const warning = surfaceSizeWarning('NotebookGrid', width, height);
    if (warning) warnOnce(warning);
    const cv = ref.current;
    const ctx = cv?.getContext('2d');
    if (!cv || !ctx) return;
    const cx = lineProfile(width, ox, s, gPitch, gLine, soft);
    const cy = lineProfile(height, oy, s, gPitch, gLine, soft);
    const hasMajor = gMajorEvery > 0 && gMajorAlpha > 0;
    const mx = hasMajor ? lineProfile(width, ox, s, gPitch * gMajorEvery, gLine, soft) : null;
    const my = hasMajor ? lineProfile(height, oy, s, gPitch * gMajorEvery, gLine, soft) : null;
    const img = ctx.createImageData(width, height);
    const d = img.data;
    const sameInk = ink[0] === inkM[0] && ink[1] === inkM[1] && ink[2] === inkM[2];
    const fx = new Float32Array(width);
    const fmx = new Float32Array(width);
    for (let x = 0; x < width; x++) {
      fx[x] = 1 - gAlpha * cx[x];
      fmx[x] = mx ? 1 - gMajorAlpha * mx[x] : 1;
    }
    let p = 0;
    for (let y = 0; y < height; y++) {
      const fy = 1 - gAlpha * cy[y];
      const fmy = my ? 1 - gMajorAlpha * my[y] : 1;
      for (let x = 0; x < width; x++, p += 4) {
        const aMin = 1 - fx[x] * fy;
        const aMaj = 1 - fmx[x] * fmy;
        const A = 1 - (1 - aMin) * (1 - aMaj);
        if (A <= 0) continue;
        if (sameInk) {
          d[p] = ink[0];
          d[p + 1] = ink[1];
          d[p + 2] = ink[2];
        } else {
          const wM = aMaj / (aMin + aMaj);
          d[p] = ink[0] + (inkM[0] - ink[0]) * wM;
          d[p + 1] = ink[1] + (inkM[1] - ink[1]) * wM;
          d[p + 2] = ink[2] + (inkM[2] - ink[2]) * wM;
        }
        d[p + 3] = Math.round(A * 255);
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [width, height, ox, oy, s, gPitch, gLine, soft, gAlpha, gMajorEvery, gMajorAlpha, ink, inkM]);

  return (
    <canvas
      ref={ref}
      data-kit-grid=""
      width={width}
      height={height}
      style={{ position: 'absolute', left: 0, top: 0, width, height, pointerEvents: 'none', opacity: opacity * fade, ...style }}
    />
  );
};
