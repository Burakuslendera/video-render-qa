import React, { useEffect, useMemo, useState } from 'react';
import { cancelRender, useCurrentFrame, useDelayRender } from 'remotion';
import type * as THREE from 'three';
import { defaultMeshFor, loadMjbxGlb, poseAt, type MjbxRig, type RootMotion } from './mjbx.js';

/** Loads a glb inside a render: the frame waits for the file (delayRender), a failure stops the render. */
export function useMjbxRig(url: string, fps: number): MjbxRig | null {
  const { delayRender, continueRender } = useDelayRender();
  const [rig, setRig] = useState<MjbxRig | null>(null);
  useEffect(() => {
    const h = delayRender(`mjbx glb ${url}`);
    let live = true;
    loadMjbxGlb(url, { fps })
      .then((r) => {
        if (live) setRig(r);
        continueRender(h);
      })
      .catch((e) => cancelRender(e));
    return () => {
      live = false;
    };
  }, [url, fps, delayRender, continueRender]);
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
  /** mesh bound to a leaf by its `mjbx_key`; return null for no mesh. Default: neutral spheres, the racket leaf hidden */
  meshFor?: (key: string) => THREE.Object3D | null | undefined;
}

/**
 * A physics body from a recorded clip, inside a kit `Stage`: the pose is the glb's track value at index `frame - from`
 * (never a clock-driven mixer), leaves carry the meshes chosen by `meshFor`. The Stage canvas has no tone mapping and
 * sRGB output, and the default materials set `toneMapped = false`. No character, no mascot: neutral primitives only.
 */
export const MjbxBody: React.FC<MjbxBodyProps> = ({ rig, from = 0, position = [0, 0, 0], scale = 1, rootMotion = 'world', meshFor = defaultMeshFor }) => {
  const frame = useCurrentFrame();
  useMemo(() => {
    rig.leaves.forEach((leaf, key) => {
      leaf.clear();
      const m = meshFor(key);
      if (m) leaf.add(m);
    });
  }, [rig, meshFor]);
  poseAt(rig, frame - from, rootMotion);
  return (
    <group position={position} scale={scale}>
      <primitive object={rig.scene} />
    </group>
  );
};
