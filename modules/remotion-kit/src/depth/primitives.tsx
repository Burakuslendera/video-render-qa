import React from 'react';
import * as THREE from 'three';
import type { Rect } from './eye.js';

/** Unlit flat colour: the token value on screen (opted out of tone mapping). */
export const flatMaterial = (color: string): THREE.MeshBasicMaterial => new THREE.MeshBasicMaterial({ color, toneMapped: false });

/** Line material: the token value on screen (opted out of tone mapping). */
export const inkLineMaterial = (color: string): THREE.LineBasicMaterial => new THREE.LineBasicMaterial({ color, toneMapped: false });

/** Flat quad on a horizontal plane z (page rect; page y down, three.js y up). Stage plumbing, not an object. */
export const QuadP: React.FC<{ r: Rect; z: number; mat: THREE.Material; order?: number }> = ({ r, z, mat, order }) => (
  <mesh position={[r.x + r.w / 2, -(r.y + r.h / 2), z]} scale={[r.w, r.h, 1]} material={mat} renderOrder={order ?? 0}>
    <planeGeometry args={[1, 1]} />
  </mesh>
);
