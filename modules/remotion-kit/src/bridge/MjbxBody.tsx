import React, { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { cancelRender, useCurrentFrame, useDelayRender } from 'remotion';
import * as THREE from 'three';
import { DEFAULT_LIMBS, defaultMeshFor, leafWorld, loadMjbxGlb, poseAt, type MjbxRig, type RootMotion } from './mjbx.js';

/**
 * Loads a glb inside a render: the frame waits for the file (delayRender), a failure stops the render.
 *
 * The hold covers the whole span from the commit that mounts the hook to the commit that puts the rig into the tree, so
 * a frame is never marked ready while the 3D content is missing:
 * - it is taken in a layout effect (inside the commit, before Remotion's own frame hold is released on the next
 *   animation frame); a passive effect can run after that release, when the frame is already marked ready;
 * - it is released in a layout effect of the commit that renders the rig, not when the file has loaded. Layout effects
 *   of children run first, so a `Stage` rendered with the rig has already taken its own canvas hold by then. Releasing
 *   on load left a gap until React committed the rig, and a frame captured in that gap showed no 3D content.
 *
 * Render the `Stage` only once this hook returns a rig (as the `Bridge2D3D` fall part does): a `Stage` that is already
 * mounted takes no new hold and is not redrawn when the rig arrives, so that frame can still show no 3D content.
 */
export function useMjbxRig(url: string, fps: number): MjbxRig | null {
  const { delayRender, continueRender } = useDelayRender();
  const [loaded, setLoaded] = useState<{ url: string; fps: number; rig: MjbxRig } | null>(null);
  const hold = useRef<number | null>(null);
  const release = useCallback(() => {
    if (hold.current !== null) {
      continueRender(hold.current);
      hold.current = null;
    }
  }, [continueRender]);
  useLayoutEffect(() => {
    hold.current = delayRender(`mjbx glb ${url}`);
    let live = true;
    loadMjbxGlb(url, { fps })
      .then((r) => {
        if (live) setLoaded({ url, fps, rig: r });
      })
      .catch((e) => cancelRender(e));
    return () => {
      live = false;
      release();
    };
  }, [url, fps, delayRender, release]);
  const rig = loaded !== null && loaded.url === url && loaded.fps === fps ? loaded.rig : null;
  useLayoutEffect(() => {
    if (rig) release();
  }, [rig, release]);
  return rig;
}

export interface MjbxBodyProps {
  rig: MjbxRig;
  /** sample index shown at the current frame is `frame - from` (set `from` to the Sequence start when the frame is global) */
  from?: number;
  /** three position of the body origin (the glb origin, floor level under the clip's start) */
  position?: [number, number, number];
  /** world px per metre (glTF is metres); default 1 */
  scale?: number;
  /** `world` keeps the clip's travel; `inPlace` removes the horizontal root motion */
  rootMotion?: RootMotion;
  /** rotation about the up axis, radians (the body turns about its own origin, before `position` is applied); default 0 */
  yaw?: number;
  /**
   * mesh bound to a leaf by its `mjbx_key`; return null for no mesh. Default: neutral spheres, the racket leaf hidden.
   * Keep the function identity stable (a module constant or `useCallback`): a new function rebuilds every leaf mesh.
   */
  meshFor?: (key: string) => THREE.Object3D | null | undefined;
  /** leaf pairs joined by a thin cylinder; default {@link DEFAULT_LIMBS}, `[]` for none. Keep the identity stable. */
  limbs?: readonly (readonly [string, string])[];
  /** limb cylinder radius in metres */
  limbRadius?: number;
}

const UP = new THREE.Vector3(0, 1, 0);
const LIMB_GEOMETRY = new THREE.CylinderGeometry(1, 1, 1, 8, 1, false);
const LIMB_MATERIAL = new THREE.MeshBasicMaterial({ color: '#8c8c8c', toneMapped: false });

/** Puts a unit cylinder between two points (in the rig's own frame). */
function spanBetween(m: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3, radius: number): void {
  const d = new THREE.Vector3().subVectors(b, a);
  const len = d.length();
  m.visible = len > 1e-6;
  if (!m.visible) return;
  m.position.copy(a).addScaledVector(d, 0.5);
  m.quaternion.setFromUnitVectors(UP, d.multiplyScalar(1 / len));
  m.scale.set(radius, len, radius);
}

/**
 * A physics body from a recorded clip, inside a kit `Stage`: the pose is the glb's track value at index `frame - from`
 * (never a clock-driven mixer), leaves carry the meshes chosen by `meshFor`. The Stage canvas has no tone mapping and
 * sRGB output, and the default materials set `toneMapped = false`. No character, no mascot: neutral primitives only.
 */
export const MjbxBody: React.FC<MjbxBodyProps> = ({
  rig,
  from = 0,
  position = [0, 0, 0],
  scale = 1,
  rootMotion = 'world',
  yaw = 0,
  meshFor = defaultMeshFor,
  limbs = DEFAULT_LIMBS,
  limbRadius = 0.022,
}) => {
  const frame = useCurrentFrame();
  useMemo(() => {
    rig.leaves.forEach((leaf, key) => {
      leaf.clear();
      const m = meshFor(key);
      if (m) leaf.add(m);
    });
  }, [rig, meshFor]);
  const limbMeshes = useMemo(() => limbs.map(() => new THREE.Mesh(LIMB_GEOMETRY, LIMB_MATERIAL)), [limbs]);
  poseAt(rig, frame - from, rootMotion);
  limbs.forEach(([ka, kb], i) => spanBetween(limbMeshes[i], leafWorld(rig, ka), leafWorld(rig, kb), limbRadius));
  return (
    <group position={position} scale={scale} rotation={[0, yaw, 0]}>
      <primitive object={rig.scene} />
      {limbMeshes.map((m, i) => (
        <primitive key={i} object={m} />
      ))}
    </group>
  );
};
