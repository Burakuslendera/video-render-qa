import React from 'react';
import { chamferPolygon } from '../surface/chamfer.js';
import { modeOf, shadowRgba, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';

export interface SheetProps {
  x: number;
  y: number;
  w: number;
  h: number;
  mode?: SceneMode;
  tone?: string;
  chamfer?: number;
  /** number of proof sheets under it */
  stack?: number;
  style?: React.CSSProperties;
  children?: React.ReactNode;
}

/**
 * Flat paper sheet in the DOM: sharp corners, one chamfered top-right corner, a stepped hard contact shadow (two
 * offsets, no blur) and an optional stack of proof sheets under it. The soft, height-aware version is `Board3D`.
 */
export const Sheet: React.FC<SheetProps> = ({ x, y, w, h, mode = 'light', tone, chamfer, stack = 0, style, children }) => {
  const theme = useNotebookTheme();
  const md = modeOf(theme, mode);
  const ch = chamfer ?? theme.shape.chamfer;
  const gain = mode === 'dark' ? theme.shape.darkShadowGain : 1;
  const clip = chamferPolygon(ch);
  const [sx, sy] = theme.shape.stackStep;
  const steps = theme.shape.shadowSteps.slice().reverse();
  const shadow = (ox: number, oy: number, key: string) =>
    steps.map(([o, a], i) => <div key={`${key}${i}`} style={{ position: 'absolute', left: ox + o * 0.35, top: oy + o, width: w, height: h, background: shadowRgba(theme, mode, Math.min(1, a * gain)), clipPath: clip }} />);
  return (
    <div style={{ position: 'absolute', left: x, top: y, width: w, height: h, ...style }}>
      {Array.from({ length: stack }, (_, k) => stack - k).map((k) => (
        <React.Fragment key={'st' + k}>
          {shadow(sx * k, sy * k, 'sh' + k)}
          <div style={{ position: 'absolute', left: sx * k, top: sy * k, width: w, height: h, background: md.stackTone, clipPath: clip }} />
        </React.Fragment>
      ))}
      {shadow(0, 0, 'sh')}
      <div style={{ position: 'absolute', inset: 0, backgroundColor: tone ?? md.card, clipPath: clip, overflow: 'hidden' }}>{children}</div>
    </div>
  );
};

/** Recessed cell: the blank is a place an item will sit in (an inset, not an underline). */
export const Slot: React.FC<{ x: number; y: number; w: number; h: number; mode?: SceneMode; style?: React.CSSProperties; children?: React.ReactNode }> = ({ x, y, w, h, mode = 'light', style, children }) => {
  const theme = useNotebookTheme();
  const md = modeOf(theme, mode);
  const dark = mode === 'dark';
  return (
    <div
      style={{
        position: 'absolute',
        left: x,
        top: y,
        width: w,
        height: h,
        background: md.recess,
        boxShadow: `inset 0 4px 0 ${shadowRgba(theme, mode, dark ? 0.2 : 0.13)}, inset 0 -1px 0 ${dark ? 'rgba(255,255,255,0.06)' : 'rgba(255,255,255,0.55)'}`,
        ...style,
      }}
    >
      {children}
    </div>
  );
};
