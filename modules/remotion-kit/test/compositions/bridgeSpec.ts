import type { PageRect } from '../../src/index.js';

/**
 * 2D -> 3D -> 2D: a flat 2D scene, a real-physics 3D moment, and the 2D scene again. The 2D layer runs under the whole
 * timeline (a flat paper colour, a floor line, a small square that drifts); a flat stand-in block stands where the 3D
 * body appears and is shown in the 2D parts only, so a cut swaps the stand-in for the body on the same floor.
 *
 * The recorded clips are range-clamped by the mjbx import (a body or insert shows the clamped pose, not the recording;
 * numbers in each segment's chain.json). `jump`: the Blender insert (PNG RGBA frames). `fall`: the glTF body in a Stage. The 3D parts carry no cursor and no
 * notebook scene (the owner's style applies to textures only; there are none here: flat neutral colours).
 */
export const BRIDGE = {
  w: 1280,
  h: 720,
  fps: 30,
  /** frames of every 2D part, and of every 3D part (the clips have 61 samples) */
  lead: 30,
  clip: 61,
  tail: 30,
  bg: '#ece9e2',
  floorColor: '#b9b4a8',
  blockColor: '#8c8c8c',
  /** floor line (page y of the feet) */
  floorY: 581,
  /** insert placement (integer offset at scale 1) */
  insertX: 520,
  insertY: 280,
  insertW: 240,
  insertH: 320,
  /** stand-in block: x centre, width, height */
  blockCx: 640,
  blockW: 100,
  blockH: 250,
  /** Stage rect of the glTF body and its placement */
  stage: { x: 340, y: 140, w: 760, h: 480 } as PageRect,
  pxPerMetre: 140,
  yaw: Math.PI / 2,
} as const;

export type BridgeVariant = 'jump' | 'fall' | 'both';
export interface BridgeSegment {
  kind: '2d' | 'jump' | 'fall';
  from: number;
  frames: number;
}

/** The timeline of a variant: 2D, 3D, 2D (and for `both` a second 3D part and 2D again). */
export function bridgeTimeline(variant: BridgeVariant): BridgeSegment[] {
  const { lead, clip, tail } = BRIDGE;
  const segs: BridgeSegment[] = [{ kind: '2d', from: 0, frames: lead }];
  let at = lead;
  const parts: ('jump' | 'fall')[] = variant === 'both' ? ['jump', 'fall'] : [variant];
  parts.forEach((k, i) => {
    segs.push({ kind: k, from: at, frames: clip });
    at += clip;
    segs.push({ kind: '2d', from: at, frames: i === parts.length - 1 ? tail : lead });
    at += i === parts.length - 1 ? tail : lead;
  });
  return segs;
}
export const bridgeDuration = (variant: BridgeVariant): number => bridgeTimeline(variant).reduce((a, s) => a + s.frames, 0);

