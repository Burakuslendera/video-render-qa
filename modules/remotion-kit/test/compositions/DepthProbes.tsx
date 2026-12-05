import React from 'react';
import * as THREE from 'three';
import { AbsoluteFill } from 'remotion';
import {
  Board3D,
  CarriedTile3D,
  Cursor,
  Layer,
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
  inkLineMaterial,
  paperMat,
  toonMaterial,
  proj,
  useEye,
  type CursorKind,
  type HandSet,
  type PageRect as Rect,
} from '../../src/index.js';
import { MAC27 } from '../../assets/third_party/os-pointer/index.js';
import { A1_BOARD, A1_COLORS, A1_TILE, BARE_RECT, BARE_SPLIT, a1Track } from './constants.js';
import { useProbe } from './probe.js';

const CAM = { x: 320, y: 180, zoom: 1, rot: 0 };

declare global {
  interface Window {
    __kitGl?: { calls: number; colorSpace: string; toneMapping: number };
  }
}

/**
 * Stage canvas checks (K3 relies on it): what colour reaches the frame, whether the canvas size is an integer, and
 * how often the GL context hook runs. `variant`: flat (MeshBasicMaterial, opted out of tone mapping), paper (the kit's
 * raw shader), basic (a default MeshBasicMaterial that is still tone-mapped: the glTF case), toon (kit toon material
 * under one light), ink (a line), frac (a fractional rect), tone (a colour that a tone-mapping curve would change).
 * The canvas is 20 px larger than the 200x120 quad on every side (except `frac`), so the page and the transparent
 * canvas can be told apart.
 */
export const StageProbe: React.FC<{ variant: 'flat' | 'paper' | 'frac' | 'tone' | 'basic' | 'toon' | 'ink' }> = ({ variant }) => {
  const eye = eyeFrom(CAM, 640, 360, false);
  const quad: Rect = { x: 100, y: 60, w: 200, h: 120 };
  const r: Rect = variant === 'frac' ? { x: 100.4, y: 60.7, w: 505.24, h: 120.3 } : { x: 80, y: 40, w: 240, h: 160 };
  const colour = variant === 'tone' || variant === 'basic' || variant === 'toon' || variant === 'ink' ? '#d9a441' : '#336699';
  const mat = React.useMemo(() => {
    if (variant === 'paper') return paperMat(colour);
    if (variant === 'basic') return new THREE.MeshBasicMaterial({ color: colour }); // toneMapped left at its default (true)
    if (variant === 'toon') return toonMaterial(colour);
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
        {variant === 'toon' && <directionalLight position={[0, 0, 1000]} intensity={Math.PI} />}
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

/**
 * A1: a board in the foreground layer (3D, z 18) with a DOM rect on its top face (`Lift`, `showLabel`), and a carried
 * tile in screen space, under a camera that pans and zooms (`zoomTo`), with `snap` on. `probe` reports the DOM word of
 * the tile. Composition size is the only thing that changes between the registered ids.
 */
export const A1Probe: React.FC<{ zoomTo: number; showLabel: boolean; snap: boolean; probe?: boolean }> = ({ zoomTo, showLabel, snap, probe }) => {
  const m = React.useMemo(() => createMotion(), []);
  const t = React.useMemo(() => a1Track(zoomTo), [zoomTo]);
  return (
    <MotionProvider motion={m}>
      <World track={t} background={A1_COLORS.page} snap={snap}>
        <A1Inner showLabel={showLabel} probe={!!probe} />
      </World>
    </MotionProvider>
  );
};

const A1Inner: React.FC<{ showLabel: boolean; probe: boolean }> = ({ showLabel, probe }) => {
  const e = useEye();
  const tile = { r: A1_TILE, z0: 20, z1: 30, color: A1_COLORS.tile, word: probe ? 'tile' : '', fs: 40, text: '#ffffff' };
  const env = { hole: { x: 5000, y: 5000, w: 10, h: 10 }, fillZ: -10, card: { r: { x: 6000, y: 6000, w: 10, h: 10 }, ch: 2, z: 30, slots: [{ x: 6001, y: 6001, w: 2, h: 2 }], floorZ: 10 } };
  return (
    <>
      <Layer depth="fg">
        <Board3D e={e} r={A1_BOARD} z0={14} z={18} tone={A1_COLORS.board} />
        <Lift z={18}>
          <div style={{ position: 'absolute', left: A1_BOARD.x, top: A1_BOARD.y, width: A1_BOARD.w, height: A1_BOARD.h, background: A1_COLORS.dom, opacity: showLabel ? 1 : 0 }} />
        </Lift>
      </Layer>
      <CarriedTile3D e={e} t={tile} env={env} />
      {probe && <A1TileProbe />}
    </>
  );
};

/** Reports where the tile's DOM word sits (screen px) once every canvas has its size. */
const A1TileProbe: React.FC = () => {
  useProbe(
    () => {
      const el = document.querySelector<HTMLElement>('[data-kit-tile]');
      const b = el?.getBoundingClientRect();
      return { tile: b ? { left: b.left, top: b.top, width: b.width, height: b.height } : null };
    },
    [],
    () => document.querySelectorAll('[data-kit-stage] canvas').length >= 2 && [...document.querySelectorAll<HTMLCanvasElement>('[data-kit-stage] canvas')].every((c) => c.width !== 300),
  );
  return null;
};
