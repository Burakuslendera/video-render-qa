import React, { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';
import type { Eye, Rect } from './eye.js';
import { chamferShape, slabGeo, QuadP } from './geometry.js';
import { Stage } from './Stage.js';
import { paperMat, shadowMat, setCasters, type Caster } from './materials.js';

/**
 * Real paper boards: a chamfered sheet silhouette with the soft analytic shadow of the board's real height. Content
 * (image, text) is DOM printed on the top face through `<Lift z>`.
 */

/** capture print: a 4 px sheet floating at 14..18 (the soft shadow tells the height) */
export const CAP_Z = { z0: 14, z1: 18 };

const box = (r: Rect, z: number): Caster => ({ x0: r.x, y0: r.y, x1: r.x + r.w, y1: r.y + r.h, z });

/** single board standing on the page (for example a capture print on a mount board) */
export const Board3D: React.FC<{ e: Eye; r: Rect; z0: number; z: number; tone: string; mode?: SceneMode; chamfer?: number }> = ({ e, r, z0, z, tone, mode = 'light', chamfer }) => {
  const theme = useNotebookTheme();
  const shadowRgb = modeOf(theme, mode).shadowRgb;
  const ch = chamfer ?? theme.shape.chamfer;
  const geo = useMemo(() => slabGeo(chamferShape(r.x, r.y, r.w, r.h, ch), z0, z), [r.x, r.y, r.w, r.h, z0, z, ch]);
  useEffect(() => () => geo.dispose(), [geo]);
  const mat = useMemo(() => paperMat(tone), [tone]);
  const ground = useMemo(() => shadowMat(shadowRgb), [shadowRgb]);
  setCasters(ground, 0, [{ ...box(r, z), ch }]);
  const stage: Rect = { x: r.x - 24, y: r.y - 40, w: r.w + 72, h: r.h + 84 };
  return (
    <Stage r={stage} eye={e}>
      <QuadP r={stage} z={0} mat={ground} />
      <mesh geometry={geo} material={mat} />
    </Stage>
  );
};

/** proof sheet 6..10, top sheet 22..30 (12 px of air between them, seen through the pockets) */
export const CARD_Z = { stack0: 6, stack: 10, top0: 22, top: 30 };

/**
 * Sentence board: a proof sheet (stack) under the top board; the top board has two pockets cut through it. Pocket
 * floors = the proof sheet's top in the recess tone; pocket 2 sinks from flush to the floor when it opens
 * (`slot2Open` 0..1). `tile`: the carried tile once it is seated (drawn here so the pocket walls hide its edges).
 */
export const SentenceBoard3D: React.FC<{
  e: Eye;
  r: Rect;
  slots: Rect[];
  slot2Open: number;
  mode?: SceneMode;
  tile?: { r: Rect; color: string; z0: number; z1: number };
  extraCasters?: Caster[];
}> = ({ e, r, slots, slot2Open, mode = 'light', tile, extraCasters = [] }) => {
  const theme = useNotebookTheme();
  const md = modeOf(theme, mode);
  const [sx, sy] = theme.shape.stackStep;
  const ch = theme.shape.chamfer;
  const geo = useMemo(
    () => ({
      stack: slabGeo(chamferShape(r.x + sx, r.y + sy, r.w, r.h, ch), CARD_Z.stack0, CARD_Z.stack),
      top: slabGeo(chamferShape(r.x, r.y, r.w, r.h, ch, slots), CARD_Z.top0, CARD_Z.top),
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [r.x, r.y, r.w, r.h, sx, sy, ch, slots.map((s) => `${s.x},${s.y},${s.w},${s.h}`).join(';')],
  );
  useEffect(() => () => {
    geo.stack.dispose();
    geo.top.dispose();
  }, [geo]);
  const m = useMemo(
    () => ({
      stack: paperMat(md.stackTone),
      top: paperMat(md.card),
      tile: tile ? paperMat(tile.color) : null,
      ground: shadowMat(md.shadowRgb),
      stackTop: shadowMat(md.shadowRgb),
      floor1: shadowMat(md.shadowRgb, md.recess),
      floor2: shadowMat(md.shadowRgb, md.recess),
      plug2: paperMat(md.card),
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [md, tile?.color],
  );
  const topC: Caster = { ...box(r, CARD_Z.top), ch };
  const stackC: Caster = { ...box({ ...r, x: r.x + sx, y: r.y + sy }, CARD_Z.stack), ch };
  setCasters(m.ground, 0, [topC, stackC, ...extraCasters]);
  setCasters(m.stackTop, CARD_Z.stack, [topC, ...extraCasters]);
  setCasters(m.floor1, CARD_Z.stack, [box(slots[0], CARD_Z.top), ...extraCasters], { opening: true, alpha: 0.24 });
  // pocket 2: a plug that sinks from flush to the floor; its top blends card -> recess while it sinks
  const z2 = CARD_Z.top - (CARD_Z.top - CARD_Z.stack) * slot2Open;
  setCasters(m.floor2, z2, [box(slots[1], CARD_Z.top)], { opening: true, alpha: 0.24 * slot2Open });
  const hx = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
  const [c0, c1] = [hx(md.card), hx(md.recess)];
  (m.floor2.uniforms.uBase.value as THREE.Vector3).set(...(c0.map((v, i) => v + (c1[i] - v) * slot2Open) as [number, number, number]));
  const stage: Rect = { x: r.x - 24, y: r.y - 44, w: r.w + sx + 72, h: r.h + sy + 88 };
  return (
    <Stage r={stage} eye={e}>
      {/* shadow on the page (hidden under the stack by depth) and on the proof sheet's top */}
      <QuadP r={stage} z={0} mat={m.ground} />
      <mesh geometry={geo.stack} material={m.stack} />
      <QuadP r={{ x: r.x + sx, y: r.y + sy, w: r.w - ch, h: r.h }} z={CARD_Z.stack + 0.05} mat={m.stackTop} />
      <mesh geometry={geo.top} material={m.top} />
      <QuadP r={slots[0]} z={CARD_Z.stack + 0.05} mat={m.floor1} />
      {slot2Open < 1 && (
        <mesh position={[slots[1].x + slots[1].w / 2, -(slots[1].y + slots[1].h / 2), (CARD_Z.stack + z2) / 2]} scale={[slots[1].w, slots[1].h, Math.max(0.01, z2 - CARD_Z.stack)]} material={m.plug2}>
          <boxGeometry args={[1, 1, 1]} />
        </mesh>
      )}
      <QuadP r={slots[1]} z={z2 + 0.05} mat={m.floor2} />
      {tile && m.tile && (
        <mesh position={[tile.r.x + tile.r.w / 2, -(tile.r.y + tile.r.h / 2), (tile.z0 + tile.z1) / 2]} scale={[tile.r.w, tile.r.h, tile.z1 - tile.z0]} material={m.tile}>
          <boxGeometry args={[1, 1, 1]} />
        </mesh>
      )}
    </Stage>
  );
};

export interface SeatedTile {
  r: Rect;
  color: string;
  z0: number;
  z1: number;
}

/**
 * A board WITH an opening (a context window's frame). A solid board casts one rectangle shadow and has no holes; a
 * frame's shadow is four bars (the shadow shader takes up to 4 casters). Static geometry: moving content passes UNDER
 * it in the DOM. `tiles` = tiles seated on the page inside the opening (drawn here so their shadow and the frame's
 * share one canvas); their soft shadows go on a second overlay. The opening may change size during a slide: the
 * geometry is rebuilt on a size change and the old one is freed.
 */
export const FrameBoard3D: React.FC<{ e: Eye; outer: Rect; opening: Rect; z0: number; z: number; tone: string; mode?: SceneMode; chamfer?: number; tiles?: SeatedTile[] }> = ({
  e,
  outer,
  opening,
  z0,
  z,
  tone,
  mode = 'light',
  chamfer,
  tiles = [],
}) => {
  const theme = useNotebookTheme();
  const shadowRgb = modeOf(theme, mode).shadowRgb;
  const ch = chamfer ?? theme.shape.chamfer;
  const geo = useMemo(
    () => slabGeo(chamferShape(outer.x, outer.y, outer.w, outer.h, ch, [opening]), z0, z),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [outer.x, outer.y, outer.w, outer.h, opening.x, opening.y, opening.w, opening.h, ch, z0, z],
  );
  useEffect(() => () => geo.dispose(), [geo]);
  const mat = useMemo(() => paperMat(tone), [tone]);
  const ground = useMemo(() => shadowMat(shadowRgb), [shadowRgb]);
  const tileShadow = useMemo(() => shadowMat(shadowRgb), [shadowRgb]);
  const tileMats = useMemo(() => new Map<string, ReturnType<typeof paperMat>>(), []);
  const o = opening;
  const R = outer;
  const bars: Caster[] = [
    { x0: R.x, y0: R.y, x1: R.x + R.w, y1: o.y, z, ch },
    { x0: R.x, y0: o.y + o.h, x1: R.x + R.w, y1: R.y + R.h, z },
    { x0: R.x, y0: o.y, x1: o.x, y1: o.y + o.h, z },
    { x0: o.x + o.w, y0: o.y, x1: R.x + R.w, y1: o.y + o.h, z },
  ];
  setCasters(ground, 0, bars);
  setCasters(tileShadow, 0, tiles.slice(0, 4).map((t) => box(t.r, t.z1)));
  const matOf = (c: string) => {
    let m = tileMats.get(c);
    if (!m) {
      m = paperMat(c);
      tileMats.set(c, m);
    }
    return m;
  };
  const stage: Rect = { x: R.x - 24, y: R.y - 40, w: R.w + 72, h: R.h + 84 };
  return (
    <Stage r={stage} eye={e}>
      <QuadP r={stage} z={0} mat={ground} />
      {tiles.length > 0 && <QuadP r={stage} z={0.03} mat={tileShadow} />}
      <mesh geometry={geo} material={mat} />
      {tiles.map((t, i) => (
        <mesh key={i} position={[t.r.x + t.r.w / 2, -(t.r.y + t.r.h / 2), (t.z0 + t.z1) / 2]} scale={[t.r.w, t.r.h, t.z1 - t.z0]} material={matOf(t.color)}>
          <boxGeometry args={[1, 1, 1]} />
        </mesh>
      ))}
    </Stage>
  );
};
