import React from 'react';
import * as THREE from 'three';
import type { Rect } from './eye.js';

/* Page px in, three coords out: (x, -y, z). */

/** chamfered sheet outline (top-right corner cut), optional rectangular holes (page coords) */
export function chamferShape(x: number, y: number, w: number, h: number, c: number, holes: Rect[] = []): THREE.Shape {
  const s = new THREE.Shape();
  s.moveTo(x, -y - h);
  s.lineTo(x + w, -y - h);
  s.lineTo(x + w, -y - c);
  s.lineTo(x + w - c, -y);
  s.lineTo(x, -y);
  s.closePath();
  for (const r of holes) {
    const p = new THREE.Path();
    p.moveTo(r.x, -r.y);
    p.lineTo(r.x + r.w, -r.y);
    p.lineTo(r.x + r.w, -r.y - r.h);
    p.lineTo(r.x, -r.y - r.h);
    p.closePath();
    s.holes.push(p);
  }
  return s;
}

/** slab from a shape between heights z0..z1 */
export function slabGeo(shape: THREE.Shape, z0: number, z1: number): THREE.ExtrudeGeometry {
  const g = new THREE.ExtrudeGeometry(shape, { depth: z1 - z0, bevelEnabled: false, curveSegments: 1 });
  g.translate(0, 0, z0);
  return g;
}

/** axis-aligned box from a page rect and heights */
export const BoxP: React.FC<{ r: Rect; z0: number; z1: number; mat: THREE.Material }> = ({ r, z0, z1, mat }) => {
  if (r.w <= 0 || r.h <= 0 || z1 <= z0) return null;
  return (
    <mesh position={[r.x + r.w / 2, -(r.y + r.h / 2), (z0 + z1) / 2]} scale={[r.w, r.h, z1 - z0]} material={mat}>
      <boxGeometry args={[1, 1, 1]} />
    </mesh>
  );
};

/** flat quad on a horizontal plane z (page rect) */
export const QuadP: React.FC<{ r: Rect; z: number; mat: THREE.Material; order?: number }> = ({ r, z, mat, order }) => (
  <mesh position={[r.x + r.w / 2, -(r.y + r.h / 2), z]} scale={[r.w, r.h, 1]} material={mat} renderOrder={order ?? 0}>
    <planeGeometry args={[1, 1]} />
  </mesh>
);

/** page plane with a rectangular hole (depth-only occluder around a recess) */
export function holedPlane(outer: Rect, hole: Rect): THREE.ShapeGeometry {
  const s = new THREE.Shape();
  s.moveTo(outer.x, -outer.y - outer.h);
  s.lineTo(outer.x + outer.w, -outer.y - outer.h);
  s.lineTo(outer.x + outer.w, -outer.y);
  s.lineTo(outer.x, -outer.y);
  s.closePath();
  const p = new THREE.Path();
  p.moveTo(hole.x, -hole.y);
  p.lineTo(hole.x + hole.w, -hole.y);
  p.lineTo(hole.x + hole.w, -hole.y - hole.h);
  p.lineTo(hole.x, -hole.y - hole.h);
  p.closePath();
  s.holes.push(p);
  return new THREE.ShapeGeometry(s);
}

/** inner walls of a rectangular recess from z0 (floor) up to 0, facing inwards */
export const RecessWalls: React.FC<{ r: Rect; z0: number; mat: THREE.Material }> = ({ r, z0, mat }) => {
  const d = -z0;
  if (d <= 0.01) return null;
  const zc = z0 / 2;
  return (
    <>
      <mesh position={[r.x + r.w / 2, -r.y, zc]} rotation={[Math.PI / 2, 0, 0]} scale={[r.w, d, 1]} material={mat}><planeGeometry args={[1, 1]} /></mesh>
      <mesh position={[r.x + r.w / 2, -(r.y + r.h), zc]} rotation={[-Math.PI / 2, 0, 0]} scale={[r.w, d, 1]} material={mat}><planeGeometry args={[1, 1]} /></mesh>
      <mesh position={[r.x, -(r.y + r.h / 2), zc]} rotation={[0, Math.PI / 2, 0]} scale={[d, r.h, 1]} material={mat}><planeGeometry args={[1, 1]} /></mesh>
      <mesh position={[r.x + r.w, -(r.y + r.h / 2), zc]} rotation={[0, -Math.PI / 2, 0]} scale={[d, r.h, 1]} material={mat}><planeGeometry args={[1, 1]} /></mesh>
    </>
  );
};
