import React from 'react';
import { AbsoluteFill } from 'remotion';
import {
  Board3D,
  CarriedTile3D,
  Cursor,
  Lift,
  MotionProvider,
  NotebookThemeProvider,
  defaultNotebookTheme,
  QuadP,
  SentenceBoard3D,
  Stage,
  World,
  compilePath,
  createMotion,
  eyeFrom,
  flatMaterial,
  paperMat,
  proj,
  useEye,
  type CursorKind,
  type HandSet,
  type PageRect as Rect,
} from '../../src/index.js';
import { MAC27 } from '../../assets/third_party/os-pointer/index.js';
import { useProbe } from './probe.js';

const CAM = { x: 320, y: 180, zoom: 1, rot: 0 };

declare global {
  interface Window {
    __kitGl?: { calls: number; colorSpace: string; toneMapping: number };
  }
}

/**
 * Stage canvas checks (K3 relies on it): what colour reaches the frame, whether the canvas size is an integer, and
 * how often the GL context hook runs. `variant`: flat (MeshBasicMaterial), paper (the kit's raw shader), frac (a
 * fractional rect), tone (a lit-looking colour that a tone-mapping curve would change).
 */
export const StageProbe: React.FC<{ variant: 'flat' | 'paper' | 'frac' | 'tone' }> = ({ variant }) => {
  const eye = eyeFrom(CAM, 640, 360, false);
  const r: Rect = variant === 'frac' ? { x: 100.4, y: 60.7, w: 505.24, h: 120.3 } : { x: 100, y: 60, w: 200, h: 120 };
  const colour = variant === 'tone' ? '#d9a441' : '#336699';
  const mat = React.useMemo(() => (variant === 'paper' ? paperMat(colour) : flatMaterial(colour)), [variant, colour]);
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
        <QuadP r={r} z={0} mat={mat} />
      </Stage>
    </AbsoluteFill>
  );
};

/** Boards, tile and printed DOM text under a static camera; logs where the DOM text sits against the 3D top face. */
export const DepthScene: React.FC = () => {
  const m = React.useMemo(() => createMotion(), []);
  const track = React.useMemo(() => compilePath([{ id: 'a', x: 0, y: 0, w: 1280, h: 720 }], [{ hold: 10, drift: 'none' }], 10, m), [m]);
  return (
    <MotionProvider motion={m}>
      <World track={track} background="#f4f4f2">
        <SceneInner />
      </World>
    </MotionProvider>
  );
};

const SceneInner: React.FC = () => {
  const e = useEye();
  const board: Rect = { x: 160, y: 120, w: 420, h: 260 };
  const sentence: Rect = { x: 700, y: 120, w: 440, h: 300 };
  const slots: Rect[] = [
    { x: 740, y: 200, w: 160, h: 60 },
    { x: 940, y: 200, w: 160, h: 60 },
  ];
  const tileR: Rect = { x: 300, y: 460, w: 150, h: 64 };
  const env = {
    hole: { x: 100, y: 420, w: 560, h: 180 },
    fillZ: -10,
    card: { r: sentence, ch: 34, z: 30, slots, floorZ: 10 },
  };
  useProbe(() => {
    const stages = [...document.querySelectorAll<HTMLElement>('[data-kit-stage]')].map((s) => {
      const c = s.querySelector<HTMLCanvasElement>('canvas');
      return { w: s.style.width, h: s.style.height, canvas: c ? [c.width, c.height] : null };
    });
    const tile = document.querySelector<HTMLElement>('[data-kit-tile]');
    const label = document.querySelector<HTMLElement>('[data-label-on-board]');
    return {
      eye: { ex: e.ex, ey: e.ey, s: e.s },
      projected: proj(e, board.x, board.y, 18),
      stages,
      tile: tile ? { text: tile.textContent, color: tile.style.color, left: tile.style.left, top: tile.style.top } : null,
      label: label ? label.getBoundingClientRect().toJSON() : null,
    };
  }, [], () => document.querySelectorAll('[data-kit-stage] canvas').length >= 3 && [...document.querySelectorAll<HTMLCanvasElement>('[data-kit-stage] canvas')].every((c) => c.width !== 300));
  return (
    <>
      <Board3D e={e} r={board} z0={14} z={18} tone="#ffffff" />
      <Lift z={18}>
        <div data-label-on-board="" style={{ position: 'absolute', left: board.x, top: board.y, width: 80, height: 30, background: '#c33' }} />
      </Lift>
      <SentenceBoard3D e={e} r={sentence} slots={slots} slot2Open={0.5} />
      <CarriedTile3D e={e} t={{ r: tileR, z0: 20, z1: 30, color: '#2f67a8', word: 'tile', fs: 40, text: '#fafafa' }} env={env} />
    </>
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
