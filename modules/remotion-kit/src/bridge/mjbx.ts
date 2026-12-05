/**
 * Frame-driven glTF body: loading and sampling, pure three.js (no React, no Remotion, no GL). The glb comes from
 * `mjbx-blender export-gltf`: a `mjbx_yup` node (the one Z-up to Y-up conversion, (x, y, z) -> (x, z, -y)), an animated
 * `root`, hinge nodes with rotation tracks, and leaf nodes carrying `extras.mjbx_key`. It has one LINEAR sample per
 * scene frame and stores no frame rate.
 *
 * Pose = the track values at sample index i. Nothing is interpolated and no clock is involved (an `AnimationMixer`
 * advanced per rendered frame keeps state between frames and gives other poses when a render starts at another frame).
 * Precondition: the clip rate is a whole multiple of the scene rate (the exporter keeps only keys on whole scene frames).
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

export type RootMotion = 'world' | 'inPlace';

export interface MjbxRig {
  /** the glTF scene: contains the `mjbx_yup` node and the body, in metres, Y up */
  scene: THREE.Object3D;
  /** frame rate of the samples (from the exporter's fk.npz or sidecar; the glb time step only cross-checks it) */
  fps: number;
  /** samples per track */
  samples: number;
  /** leaf nodes by `extras.mjbx_key` */
  leaves: Map<string, THREE.Object3D>;
  /** every track as {node, kind, values} (kind: position 3 floats per sample, quaternion 4) */
  tracks: { node: THREE.Object3D; kind: 'position' | 'quaternion'; values: ArrayLike<number> }[];
  /** the animated root node (the node with a position track) */
  root: THREE.Object3D;
  /** where `inPlace` pins the root's horizontal position (x and y of the Z-up clip frame); the origin by default, set it to anchor elsewhere */
  rootHome: THREE.Vector3;
}

export interface LoadOptions {
  /** frame rate of the clip: `fps` of fk.npz / fk.json or the sidecar next to it (required) */
  fps: number;
}

/** Uniform spacing and rate cross-check of a sampled time axis; returns problems (empty = consistent). */
export function timeAxisProblems(times: ArrayLike<number>, fps: number): string[] {
  if (times.length < 2) return [`the glb has ${times.length} sample(s); a rate cannot be cross-checked and a single pose is refused`];
  const dt0 = times[1] - times[0];
  const out: string[] = [];
  for (let i = 2; i < times.length; i++) {
    if (Math.abs(times[i] - times[i - 1] - dt0) > 1e-6) {
      out.push(`the time axis is not uniformly spaced at sample ${i}`);
      break;
    }
  }
  if (!(dt0 > 0) || Math.abs(1 / dt0 - fps) > 1e-3) out.push(`the glb time step ${dt0} s gives ${1 / dt0} fps, the clip says ${fps} fps`);
  return out;
}

/** Parses a glb (ArrayBuffer) into a rig. Throws on a rate mismatch, a one-sample file or a file without animation. */
export async function parseMjbxGlb(data: ArrayBuffer, opts: LoadOptions): Promise<MjbxRig> {
  if (!(opts.fps > 0)) throw new Error('loadMjbxGlb: the clip frame rate (fps of fk.npz or its sidecar) is required');
  const gltf = await new GLTFLoader().parseAsync(data, '');
  const clip = gltf.animations[0];
  if (!clip || clip.tracks.length === 0) throw new Error('loadMjbxGlb: the glb has no animation');
  const byName = new Map<string, THREE.Object3D>();
  gltf.scene.traverse((o) => {
    if (o.name) byName.set(o.name, o);
  });
  const leaves = new Map<string, THREE.Object3D>();
  gltf.scene.traverse((o) => {
    const key = (o.userData as { mjbx_key?: unknown }).mjbx_key;
    if (typeof key === 'string') leaves.set(key, o);
  });
  const tracks: MjbxRig['tracks'] = [];
  let samples = 0;
  let times: ArrayLike<number> | undefined;
  for (const t of clip.tracks) {
    const dot = t.name.lastIndexOf('.');
    const node = byName.get(t.name.slice(0, dot));
    const kind = t.name.slice(dot + 1);
    if (!node || (kind !== 'position' && kind !== 'quaternion')) throw new Error(`loadMjbxGlb: unsupported track ${t.name}`);
    if (t.getInterpolation() !== THREE.InterpolateLinear) throw new Error(`loadMjbxGlb: track ${t.name} is not LINEAR`);
    if (samples === 0) {
      samples = t.times.length;
      times = t.times;
    } else if (t.times.length !== samples) throw new Error(`loadMjbxGlb: track ${t.name} has ${t.times.length} samples, expected ${samples}`);
    tracks.push({ node, kind, values: t.values });
  }
  const problems = timeAxisProblems(times!, opts.fps);
  if (problems.length) throw new Error(`loadMjbxGlb: ${problems.join('; ')}`);
  const rootTrack = tracks.find((t) => t.kind === 'position');
  if (!rootTrack) throw new Error('loadMjbxGlb: no animated root (no translation track)');
  return { scene: gltf.scene, fps: opts.fps, samples, leaves, tracks, root: rootTrack.node, rootHome: new THREE.Vector3() };
}

/** Fetches and parses a glb. */
export async function loadMjbxGlb(url: string, opts: LoadOptions): Promise<MjbxRig> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`loadMjbxGlb: ${url} answered ${res.status}`);
  return parseMjbxGlb(await res.arrayBuffer(), opts);
}

/**
 * Sets every animated node to the values of sample `index` (a whole number, 0 .. samples-1). A pure function of the
 * index: the order in which indices are visited does not matter. `inPlace` removes the horizontal root travel (the
 * glb root lives in the Z-up frame of the clip, so x and y are the floor plane) and keeps the height.
 */
export function poseAt(rig: MjbxRig, index: number, rootMotion: RootMotion = 'world'): void {
  if (!Number.isInteger(index) || index < 0 || index >= rig.samples) {
    throw new Error(`poseAt: sample ${index} is outside 0..${rig.samples - 1}`);
  }
  for (const t of rig.tracks) {
    if (t.kind === 'position') t.node.position.fromArray(t.values as ArrayLike<number> as number[], 3 * index);
    else t.node.quaternion.fromArray(t.values as ArrayLike<number> as number[], 4 * index);
  }
  if (rootMotion === 'inPlace') {
    rig.root.position.x = rig.rootHome.x;
    rig.root.position.y = rig.rootHome.y;
  }
  rig.scene.updateMatrixWorld(true);
}

/** World position (metres, Y up) of a leaf in the current pose. */
export function leafWorld(rig: MjbxRig, key: string, out = new THREE.Vector3()): THREE.Vector3 {
  const n = rig.leaves.get(key);
  if (!n) throw new Error(`leafWorld: no leaf ${key}`);
  return n.getWorldPosition(out);
}

/** Leaves that never get a default mesh (the racket of the player model is hidden). */
export const HIDDEN_LEAVES: readonly RegExp[] = [/^racket/];

/** Neutral default for `meshFor`: a small flat-coloured sphere per leaf, nothing for hidden leaves. */
export function defaultMeshFor(key: string): THREE.Object3D | null {
  if (HIDDEN_LEAVES.some((r) => r.test(key))) return null;
  const m = new THREE.Mesh(new THREE.SphereGeometry(0.035, 12, 8), new THREE.MeshBasicMaterial({ color: '#9a9a9a', toneMapped: false }));
  m.name = `mesh_${key}`;
  return m;
}
