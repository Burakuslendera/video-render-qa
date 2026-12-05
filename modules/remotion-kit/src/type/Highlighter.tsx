import React, { useMemo } from 'react';
import { continueRender, delayRender, useCurrentFrame } from 'remotion';
import { useMotion } from '../motion/MotionProvider.js';
import { mulberry32 } from '../surface/seed.js';
import { rgbaOf } from '../theme/color.js';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { BlendMode, SceneMode } from '../theme/types.js';
import { mergeWordBoxes, runAfterFontsReady, type Box } from './measure.js';

/** Rough-edged marker polygon (clip-path), seeded. Pure function of (w, h, seed). */
export function roughPolygon(w: number, h: number, seed: number, jitter = 2.2, step = 14): string {
  const r = mulberry32(seed);
  const pts: string[] = [];
  const j = () => (r() * 2 - 1) * jitter;
  const nx = Math.max(2, Math.round(w / step));
  for (let i = 0; i <= nx; i++) pts.push(`${((i / nx) * w + (i > 0 && i < nx ? j() : 0)).toFixed(1)}px ${(j() * 0.8 + (i % 3 === 0 ? 0.6 : 0)).toFixed(1)}px`);
  const ny = Math.max(2, Math.round(h / 10));
  for (let i = 1; i < ny; i++) pts.push(`${(w + j() * 1.4).toFixed(1)}px ${((i / ny) * h).toFixed(1)}px`);
  for (let i = nx; i >= 0; i--) pts.push(`${((i / nx) * w + (i > 0 && i < nx ? j() : 0)).toFixed(1)}px ${(h + j() * 0.8).toFixed(1)}px`);
  for (let i = ny - 1; i > 0; i--) pts.push(`${(j() * 1.4).toFixed(1)}px ${((i / ny) * h).toFixed(1)}px`);
  return `polygon(${pts.join(',')})`;
}

/** Width (px) of a marker band that a pointer has painted up to `edgeX` (same coordinates as the rect): 0..bandWidth. */
export function revealWidth(r: Box, pad: number, edgeX: number | null): number {
  if (edgeX === null) return 0;
  const width = r.w + pad * 2;
  return Math.min(width, Math.max(0, edgeX - (r.x - pad)));
}

export interface HighlighterProps {
  /** one rectangle per text line (see wordRects / HighlightedText), in the parent's coordinates */
  rects: Box[];
  mode?: SceneMode;
  at?: number;
  ms?: number;
  color?: string;
  opacity?: number;
  /** Default: the theme mode's `markerBlend` (multiply cannot lighten, so dark paper needs another blend; T24). */
  blend?: BlendMode;
  seed?: number;
  pad?: number;
  band?: { top: number; height: number };
  /**
   * Pointer-driven reveal (G13): the band's right edge sits exactly at this x (parent coordinates), so a cursor
   * drag paints the band under its tip. `null` = nothing painted yet. An array gives one edge per rect. When set,
   * the timer (`at`, `ms`) is ignored.
   */
  revealEdgeX?: number | null | Array<number | null>;
}

/**
 * Marker highlight. One rough, slightly tilted (+-1 deg) rectangle per text line, drawn left to right linearly
 * over `ms`; lines are revealed one after the other in proportion to their width. Colour, opacity and blend
 * come from the theme mode unless given.
 */
export const Highlighter: React.FC<HighlighterProps> = ({ rects, mode = 'light', at = 0, ms = 350, color, opacity, blend, seed = 3, pad = 6, band = { top: 0.4, height: 0.58 }, revealEdgeX }) => {
  const md = modeOf(useNotebookTheme(), mode);
  const m = useMotion();
  const f = useCurrentFrame();
  const polys = useMemo(() => rects.map((r, i) => roughPolygon(r.w + pad * 2, r.h * band.height, seed * 13 + i, 2.0)), [rects, seed, pad, band.height]);
  const tilts = useMemo(() => {
    const r = mulberry32(seed);
    return rects.map(() => (r() * 2 - 1) * 0.9);
  }, [rects, seed]);
  const p = m.prog(f, at, m.msToFrames(ms));
  const driven = revealEdgeX !== undefined;
  if (!driven && p <= 0) return null;
  const total = rects.reduce((a, r) => a + r.w, 0);
  let cum = 0;
  return (
    <>
      {rects.map((r, i) => {
        const width = r.w + pad * 2;
        let shownPx: number;
        if (driven) {
          const edge = Array.isArray(revealEdgeX) ? (revealEdgeX[i] ?? null) : revealEdgeX;
          shownPx = revealWidth(r, pad, edge);
        } else {
          const start = cum / total;
          cum += r.w;
          shownPx = width * Math.min(1, Math.max(0, (p - start) / (r.w / total)));
        }
        if (shownPx <= 0) return null;
        return (
          <div
            key={i}
            data-hl={`hl${i}`}
            style={{
              position: 'absolute',
              left: r.x - pad,
              top: r.y + r.h * band.top,
              width,
              height: r.h * band.height,
              mixBlendMode: blend ?? md.markerBlend,
              transform: `rotate(${tilts[i]}deg)`,
              clipPath: `inset(0 ${width - shownPx}px 0 0)`,
              pointerEvents: 'none',
            }}
          >
            <div style={{ width: '100%', height: '100%', background: rgbaOf(color ?? md.marker, opacity ?? md.markerOpacity), clipPath: polys[i] }} />
          </div>
        );
      })}
    </>
  );
};

/** Thick rough band under a word or number, drawn left to right linearly. `box` = the word box. */
export const MarkerUnderline: React.FC<{
  box: Box;
  mode?: SceneMode;
  at?: number;
  ms?: number;
  thickness?: number;
  color?: string;
  opacity?: number;
  seed?: number;
  tilt?: number;
  lift?: number;
}> = ({ box, mode = 'light', at = 0, ms = 400, thickness = 25, color, opacity = 1, seed = 9, tilt = -1.2, lift = 0.4 }) => {
  const md = modeOf(useNotebookTheme(), mode);
  const m = useMotion();
  const f = useCurrentFrame();
  const p = m.prog(f, at, m.msToFrames(ms));
  const poly = useMemo(() => roughPolygon(box.w + 16, thickness, seed, 3, 12), [box.w, thickness, seed]);
  if (p <= 0) return null;
  return (
    <div
      style={{
        position: 'absolute',
        left: box.x - 8,
        top: box.y + box.h - thickness * lift,
        width: box.w + 16,
        height: thickness,
        transform: `rotate(${tilt}deg)`,
        clipPath: `inset(0 ${(1 - p) * 100}% 0 0)`,
        pointerEvents: 'none',
      }}
    >
      <div style={{ width: '100%', height: '100%', background: rgbaOf(color ?? md.signal, opacity), clipPath: poly }} />
    </div>
  );
};

/**
 * Text plus Highlighter with word boxes taken from the REAL layout (offset boxes of the word spans; camera
 * transforms do not affect them), so the marker lands on the glyphs. The boxes are read after
 * `document.fonts.ready` (T31: a measurement taken with the fallback font was 3-6 % narrow) and the render is
 * held (`delayRender`) until then.
 */
export const HighlightedText: React.FC<{
  text: string;
  x: number;
  y: number;
  maxW?: number;
  /** first and last highlighted word index (inclusive) */
  from?: number;
  to?: number;
  mode?: SceneMode;
  at?: number;
  ms?: number;
  blend?: BlendMode;
  seed?: number;
  color?: string;
  opacity?: number;
  markedColor?: string;
  revealEdgeX?: number | null | Array<number | null>;
  style?: React.CSSProperties;
}> = ({ text, x, y, maxW = 1400, from = 0, to = 999, mode = 'light', at = 0, ms = 350, blend, seed = 3, color, opacity, markedColor, revealEdgeX, style }) => {
  const ref = React.useRef<HTMLDivElement>(null);
  const started = React.useRef(false);
  const [rects, setRects] = React.useState<Box[] | null>(null);
  const [handle] = React.useState(() => delayRender('highlight word boxes'));
  const measure = React.useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const out = mergeWordBoxes(Array.from(el.querySelectorAll<HTMLElement>('[data-w]')), from, to);
    setRects((prev) => (prev && JSON.stringify(prev) === JSON.stringify(out) ? prev : out));
  }, [from, to]);
  React.useLayoutEffect(() => {
    measure();
    if (!started.current) {
      started.current = true;
      void runAfterFontsReady(document, measure).finally(() => continueRender(handle));
    }
  });
  const words = text.split(/\s+/).filter(Boolean);
  return (
    <div ref={ref} style={{ position: 'absolute', left: x, top: y, width: maxW, ...style }}>
      {rects && <Highlighter rects={rects} mode={mode} at={at} ms={ms} blend={blend} seed={seed} color={color} opacity={opacity} {...(revealEdgeX !== undefined ? { revealEdgeX } : {})} />}
      {words.map((w, i) => (
        <React.Fragment key={i}>
          <span data-w="1" style={{ display: 'inline-block', whiteSpace: 'pre', position: 'relative', zIndex: 1, ...(markedColor && i >= from && i <= to ? { color: markedColor } : {}) }}>
            {w}
          </span>
          {i < words.length - 1 ? ' ' : ''}
        </React.Fragment>
      ))}
    </div>
  );
};
