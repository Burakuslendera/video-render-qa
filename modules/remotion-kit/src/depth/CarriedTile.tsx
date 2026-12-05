import React, { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';
import { proj, toScreen, type Eye, type Rect } from './eye.js';
import { chamferShape, holedPlane } from './geometry.js';
import { Stage } from './Stage.js';
import { occluderMat, paperMat, shadowMat, setCasters } from './materials.js';

export interface TileWorld {
  /** page rect of the tile footprint */
  r: Rect;
  z0: number;
  z1: number;
  color: string;
  word: string;
  fs: number;
  /** Text colour on the tile. Required: the kit never guesses a colour from the word (the caller picks it, for
   *  example with `contrastText(color, dark, light)`), so no word can hit a lookup that is missing. */
  text: string;
}

export interface TileEnv {
  /** track recess opening (page) and the strip top height inside it */
  hole: Rect;
  fillZ: number;
  /** sentence board top (page rect, chamfer, height) with its pockets, and the pocket floor height */
  card: { r: Rect; ch: number; z: number; slots: Rect[]; floorZ: number };
}

const CANVAS = { w: 600, h: 420 };

/**
 * A carried tile as a real slab, drawn in SCREEN space from the lift until it is seated. Its soft shadow falls on what
 * is under it: the strips in the recess, the page, the sentence board top or the pocket floor; depth-only occluders (the
 * page around the recess, the board top around the pockets) hide what the real surfaces hide. The word is DOM text at
 * the projected top face (no CSS transform on the moving tile).
 */
export const CarriedTile3D: React.FC<{ e: Eye; t: TileWorld; env: TileEnv; mode?: SceneMode }> = ({ e, t, env, mode = 'light' }) => {
  const theme = useNotebookTheme();
  const shadowRgb = modeOf(theme, mode).shadowRgb;
  const geo = useMemo(() => {
    const world: Rect = { x: -2000, y: -2000, w: 9000, h: 7000 };
    const page = holedPlane(world, env.hole);
    const card = new THREE.ShapeGeometry(chamferShape(env.card.r.x, env.card.r.y, env.card.r.w, env.card.r.h, env.card.ch, env.card.slots));
    return { page, card };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [env.hole.x, env.hole.y, env.hole.w, env.hole.h, env.card.r.x, env.card.r.y, env.card.r.w, env.card.r.h, env.card.ch, env.card.slots.map((s) => `${s.x},${s.y},${s.w},${s.h}`).join(';')]);
  useEffect(() => () => {
    geo.page.dispose();
    geo.card.dispose();
  }, [geo]);
  const m = useMemo(
    () => ({
      occ: occluderMat(),
      tile: paperMat(t.color),
      page: shadowMat(shadowRgb),
      strips: shadowMat(shadowRgb),
      card: shadowMat(shadowRgb),
      floor: shadowMat(shadowRgb),
    }),
    [shadowRgb, t.color],
  );
  const c = { x0: t.r.x, y0: t.r.y, x1: t.r.x + t.r.w, y1: t.r.y + t.r.h, z: t.z1 };
  setCasters(m.page, 0, [c]);
  setCasters(m.strips, env.fillZ, [c]);
  setCasters(m.card, env.card.z, [c]);
  setCasters(m.floor, env.card.floorZ, [c]);
  // canvas centred on the projected tile, integer page origin (no resampled canvas)
  const ctr = proj(e, t.r.x + t.r.w / 2, t.r.y + t.r.h / 2, (t.z0 + t.z1) / 2);
  const stage: Rect = { x: Math.round(ctr.x - CANVAS.w / 2 + 30), y: Math.round(ctr.y - CANVAS.h / 2 + 40), w: CANVAS.w, h: CANVAS.h };
  // DOM word on the projected top face
  const a = proj(e, t.r.x, t.r.y, t.z1);
  const s = toScreen(e, a);
  const k = a.k;
  return (
    <>
      <Stage r={stage} eye={e} screen>
        <mesh geometry={geo.page} material={m.occ} position={[0, 0, 0]} renderOrder={-2} />
        <mesh geometry={geo.card} material={m.occ} position={[0, 0, env.card.z]} renderOrder={-2} />
        <mesh position={[t.r.x + t.r.w / 2, -(t.r.y + t.r.h / 2), (t.z0 + t.z1) / 2]} scale={[t.r.w, t.r.h, t.z1 - t.z0]} material={m.tile}>
          <boxGeometry args={[1, 1, 1]} />
        </mesh>
        <mesh geometry={geo.page} material={m.page} position={[0, 0, 0.05]} />
        <mesh position={[env.hole.x + env.hole.w / 2, -(env.hole.y + env.hole.h / 2), env.fillZ + 0.05]} scale={[env.hole.w, env.hole.h, 1]} material={m.strips}>
          <planeGeometry args={[1, 1]} />
        </mesh>
        <mesh geometry={geo.card} material={m.card} position={[0, 0, env.card.z + 0.05]} />
        {env.card.slots.slice(0, 1).map((r, i) => (
          <mesh key={i} position={[r.x + r.w / 2, -(r.y + r.h / 2), env.card.floorZ + 0.05]} scale={[r.w, r.h, 1]} material={m.floor}>
            <planeGeometry args={[1, 1]} />
          </mesh>
        ))}
      </Stage>
      <div
        data-kit-tile={t.word}
        style={{
          position: 'absolute',
          left: s.x,
          top: s.y,
          width: t.r.w * k,
          height: t.r.h * k,
          lineHeight: `${t.r.h * k}px`,
          textAlign: 'center',
          fontFamily: theme.font,
          fontWeight: 800,
          fontSize: t.fs * k,
          color: t.text,
          whiteSpace: 'nowrap',
        }}
      >
        {t.word}
      </div>
    </>
  );
};
