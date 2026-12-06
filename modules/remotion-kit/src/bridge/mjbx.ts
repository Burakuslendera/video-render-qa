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
  /** the glb's own clip: for controls that drive it with a clock; the component never plays it */
  clip: THREE.AnimationClip;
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
  return { scene: gltf.scene, fps: opts.fps, samples, leaves, tracks, root: rootTrack.node, clip, rootHome: new THREE.Vector3() };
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

/** Position (metres, Y up, in the rig's own frame) of a leaf in the current pose. */
export function leafWorld(rig: MjbxRig, key: string, out = new THREE.Vector3()): THREE.Vector3 {
  const n = rig.leaves.get(key);
  if (!n) throw new Error(`leafWorld: no leaf ${key}`);
  return rig.scene.worldToLocal(n.getWorldPosition(out));
}

/** Leaves that never get a default mesh (the racket of the player model is hidden). */
export const HIDDEN_LEAVES: readonly RegExp[] = [/^racket/, /^face_site$/];

/** Ball radius in metres by leaf key (neutral figure: head and trunk larger, hands and feet small). */
function ballRadius(key: string): number {
  if (key === 'head') return 0.11;
  if (key === 'torso') return 0.13;
  if (key.startsWith('waist') || key === 'butt') return 0.1;
  if (key.startsWith('thigh') || key.startsWith('upper_arm')) return 0.065;
  if (key.startsWith('shin') || key.startsWith('lower_arm')) return 0.05;
  return 0.04;
}

/** Neutral default for `meshFor`: a flat-coloured sphere per leaf, nothing for hidden leaves. */
export function defaultMeshFor(key: string): THREE.Object3D | null {
  if (HIDDEN_LEAVES.some((r) => r.test(key))) return null;
  const m = new THREE.Mesh(new THREE.SphereGeometry(ballRadius(key), 14, 10), new THREE.MeshBasicMaterial({ color: '#8c8c8c', toneMapped: false }));
  m.name = `mesh_${key}`;
  return m;
}

/** Neutral default for `limbs`: pairs of leaves joined by a thin flat-coloured cylinder (a stick-and-ball body). */
export const DEFAULT_LIMBS: readonly (readonly [string, string])[] = [
  ['head', 'torso'],
  ['torso', 'waist_upper'],
  ['waist_upper', 'waist_lower'],
  ['waist_lower', 'butt'],
  ['torso', 'upper_arm_left'],
  ['upper_arm_left', 'lower_arm_left'],
  ['lower_arm_left', 'hand_left'],
  ['torso', 'upper_arm_right'],
  ['upper_arm_right', 'lower_arm_right'],
  ['lower_arm_right', 'hand_right'],
  ['butt', 'thigh_left'],
  ['thigh_left', 'shin_left'],
  ['shin_left', 'foot1_left'],
  ['foot1_left', 'foot2_left'],
  ['butt', 'thigh_right'],
  ['thigh_right', 'shin_right'],
  ['shin_right', 'foot1_right'],
  ['foot1_right', 'foot2_right'],
];

export interface Placement {
  /** where the root of the body stands at sample `sample`: three position (x, floor y, z) in the stage, in world px */
  at: readonly [number, number, number];
  /** rotation about the up axis in radians (0: the clip's own Z-up x axis is the stage x axis) */
  yaw?: number;
  /** world px per metre */
  scale: number;
}

/**
 * The `position` prop that puts the root of the body, at sample `sample`, on the horizontal point `at` (x and z), with
 * the glb floor (clip z = 0) at `at[1]`. The clip frames of the recordings sit metres away from the origin, so a
 * scene needs this anchor; it does no clamping and changes no pose (pure: the rig is posed and left posed at `sample`).
 * The same `yaw`, `scale` and `rootMotion` must be given to `MjbxBody`.
 */
export function anchorPosition(rig: MjbxRig, sample: number, p: Placement, rootMotion: RootMotion = 'world'): [number, number, number] {
  poseAt(rig, sample, rootMotion);
  const w = rig.scene.worldToLocal(rig.root.getWorldPosition(new THREE.Vector3())); // in the rig's own frame, whatever it is parented to
  const yaw = p.yaw ?? 0;
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const x = (w.x * c + w.z * s) * p.scale;
  const z = (-w.x * s + w.z * c) * p.scale;
  return [p.at[0] - x, p.at[1], p.at[2] - z];
}
