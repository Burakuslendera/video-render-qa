import React from 'react';
import * as THREE from 'three';
import { AbsoluteFill } from 'remotion';
import {
  Cursor,
  NotebookThemeProvider,
  defaultNotebookTheme,
  QuadP,
  Stage,
  eyeFrom,
  flatMaterial,
  inkLineMaterial,
  type CursorKind,
  type HandSet,
  type PageRect as Rect,
} from '../../src/index.js';
import { MAC27 } from '../../assets/third_party/os-pointer/index.js';
import { BARE_RECT, BARE_SPLIT } from './constants.js';
import { useProbe } from './probe.js';

const CAM = { x: 320, y: 180, zoom: 1, rot: 0 };

declare global {
  interface Window {
    __kitGl?: { calls: number; colorSpace: string; toneMapping: number };
  }
}

/**
 * Stage canvas checks (K3 relies on it): what colour reaches the frame, whether the canvas size is an integer, and
 * how often the GL context hook runs. `variant`: flat (MeshBasicMaterial, opted out of tone mapping), basic (a default
 * MeshBasicMaterial that is still tone-mapped: the glTF case), ink (a line), frac (a fractional rect), tone (a colour
 * that a tone-mapping curve would change).
 * The canvas is 20 px larger than the 200x120 quad on every side (except `frac`), so the page and the transparent
 * canvas can be told apart.
 */
export const StageProbe: React.FC<{ variant: 'flat' | 'frac' | 'tone' | 'basic' | 'ink' }> = ({ variant }) => {
  const eye = eyeFrom(CAM, 640, 360, false);
  const quad: Rect = { x: 100, y: 60, w: 200, h: 120 };
  const r: Rect = variant === 'frac' ? { x: 100.4, y: 60.7, w: 505.24, h: 120.3 } : { x: 80, y: 40, w: 240, h: 160 };
  const colour = variant === 'tone' || variant === 'basic' || variant === 'ink' ? '#d9a441' : '#336699';
  const mat = React.useMemo(() => {
    if (variant === 'basic') return new THREE.MeshBasicMaterial({ color: colour }); // toneMapped left at its default (true)
    return flatMaterial(colour);
  }, [variant, colour]);
  const line = React.useMemo(() => {
    if (variant !== 'ink') return null;
    // one horizontal line through the pixel row 90 (world y = -90.5 is the centre of that row)
    const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(quad.x, -90.5, 0), new THREE.Vector3(quad.x + quad.w, -90.5, 0)]);
    return new THREE.Line(g, inkLineMaterial(colour));
  }, [variant, colour]); // eslint-disable-line react-hooks/exhaustive-deps
  useProbe(() => {
    const el = document.querySelector<HTMLCanvasElement>('[data-kit-stage] canvas');
    return { canvas: el ? { w: el.width, h: el.height } : null, gl: window.__kitGl ?? null };
  }, [], () => !!window.__kitGl && (document.querySelector<HTMLCanvasElement>('[data-kit-stage] canvas')?.width ?? 0) !== 300);
  return (
    <AbsoluteFill style={{ background: '#ffffff' }}>
      <Stage
        r={r}
        eye={eye}
        onGlContext={(_gl, renderer) => {
          const g = (window.__kitGl ??= { calls: 0, colorSpace: '', toneMapping: -1 });
          g.calls++;
          g.colorSpace = renderer.outputColorSpace;
          g.toneMapping = renderer.toneMapping;
        }}
      >
        {line ? <primitive object={line} /> : <QuadP r={variant === 'frac' ? r : quad} z={0} mat={mat} />}
      </Stage>
    </AbsoluteFill>
  );
};

/**
 * A Stage with NOTHING else holding the render (no probe hold, no ready predicate): what the frame capture sees is what
 * the Stage released. A fractional rect (505.24 x 120.3) whose quad fills it, so a stale or wrongly sized buffer
 * (R3F creates it at 300x150) shows as a cut-off or stretched quad.
 */
export const StageBare: React.FC = () => {
  const eye = eyeFrom(CAM, 640, 360, false);
  const r = BARE_RECT;
  const left = React.useMemo(() => flatMaterial('#336699'), []);
  const right = React.useMemo(() => flatMaterial('#993333'), []);
  // two quads meeting at page x = BARE_SPLIT: a canvas buffer of the wrong size moves or cuts that seam
  return (
    <AbsoluteFill style={{ background: '#ffffff' }}>
      <Stage r={r} eye={eye}>
        <QuadP r={{ ...r, w: BARE_SPLIT - r.x }} z={0} mat={left} />
        <QuadP r={{ ...r, x: BARE_SPLIT, w: r.x + r.w - BARE_SPLIT }} z={0} mat={right} />
      </Stage>
    </AbsoluteFill>
  );
};

const HAND_KINDS: CursorKind[] = ['arrow', 'open', 'grab', 'point'];

/** Static swatches: neutral arrow and the three hands on three grounds, with per-kind hand ratios. */
export const CursorSheet: React.FC<{ handScale?: Record<string, number> }> = ({ handScale = { open: 1, grab: 1, point: 1 } }) => {
  const theme = React.useMemo(() => ({ ...defaultNotebookTheme, cursor: { ...defaultNotebookTheme.cursor, handScale } }), [handScale]);
  const grounds = ['#f4f4f2', '#1b1b1b', '#4e81e4'];
  useProbe(() => {
    const svgs = [...document.querySelectorAll<HTMLElement>('[data-kit-cursor] svg')].map((s) => s.style.transform);
    return { svgs };
  });
  return (
    <NotebookThemeProvider theme={theme}>
    <AbsoluteFill style={{ background: '#888' }}>
      {HAND_KINDS.map((k, r) =>
        grounds.map((bg, c) => (
          <div key={k + c} style={{ position: 'absolute', left: c * 100, top: r * 80, width: 100, height: 80, background: bg }}>
            <Cursor states={[{ frame: 0, kind: k }]} hands={MAC27 as unknown as HandSet} path={[{ frame: 0, x: k === 'arrow' ? 40 : 50, y: k === 'arrow' ? 22 : 40 }]} ring={false} fill={c === 1 ? '#f2f2f2' : '#111111'} stroke={c === 1 ? '#1b1b1b' : '#ffffff'} />
          </div>
        )),
      )}
    </AbsoluteFill>
    </NotebookThemeProvider>
  );
};
