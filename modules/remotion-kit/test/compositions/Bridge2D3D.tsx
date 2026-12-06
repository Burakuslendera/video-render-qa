import React from 'react';
import { AbsoluteFill, Sequence, staticFile, useCurrentFrame } from 'remotion';
import * as THREE from 'three';
import { Insert3D, MjbxBody, defaultMeshFor, Stage, anchorPosition, eyeFrom, useMjbxRig, type InsertManifest, type MjbxRig } from '../../src/index.js';
import { BRIDGE, bridgeTimeline, type BridgeSegment, type BridgeVariant } from './bridgeSpec.js';
import jumpManifest from '../segments/jump/insert/insert.json';
import fallFk from '../segments/fall/fk.json';

export interface Bridge2D3DProps {
  variant: BridgeVariant;
  /** false: the 2D layer alone (the reference of the transition tests) */
  withInsert?: boolean;
  /** negative control A: every 3D part starts this many frames later than its slot (the slot has no stand-in block) */
  insertShift?: number;
  /** negative control B: the 2D layer moves by this many px in x after the last 3D part has ended */
  layerShift?: number;
  /** control for the pose-position test: leaf key -> flat colour; only these leaves get a mesh (and no limbs) */
  markLeaves?: Record<string, string>;
  /**
   * glTF body only: the 3D part is cut into two sequences after this many frames (an edit inside the clip). With
   * `splitShift` 0 the picture equals the unsplit one; with 1 the second part starts a frame late and one frame is blank
   * between two frames of the same moving body (control A of test (7): a pop the flicker scanner can see).
   */
  /** control of test (7): the 3D part draws nothing on its first or last frame (a one-frame blank at a cut) */
  blank?: 'first' | 'last';
  /** control of test (7): the 2D stand-in comes back one frame late after the 3D part (a blank on the 2D side of the out cut) */
  standInLate?: boolean;
  split?: number;
  splitShift?: number;
  /** control of test (6): the body is posed by an AnimationMixer advanced by 1/fps on every render (a clock), not by the frame index */
  mixerControl?: boolean;
}

const Layer2D: React.FC<{ segments: BridgeSegment[]; shift: number; shiftAfter: number; late: boolean }> = ({ segments, shift, shiftAfter, late }) => {
  const frame = useCurrentFrame();
  const { w, bg, floorColor, blockColor, floorY, blockCx, blockW, blockH } = BRIDGE;
  const in3d = segments.some((s) => s.kind !== '2d' && frame >= s.from && frame < s.from + s.frames + (late ? 1 : 0));
  const dx = frame >= shiftAfter ? shift : 0;
  return (
    <AbsoluteFill style={{ background: bg }}>
      <div style={{ position: 'absolute', left: 60 + dx, top: floorY, width: w - 120, height: 4, background: floorColor }} />
      <div style={{ position: 'absolute', left: 80 + frame * 4 + dx, top: 90, width: 36, height: 36, background: floorColor }} />
      {!in3d && (
        <div style={{ position: 'absolute', left: blockCx - blockW / 2, top: floorY - blockH, width: blockW, height: blockH, background: blockColor, borderRadius: 18 }} />
      )}
    </AbsoluteFill>
  );
};

const stageEye = eyeFrom({ x: BRIDGE.w / 2, y: BRIDGE.h / 2, zoom: 1, rot: 0 }, BRIDGE.w, BRIDGE.h, false, { D: 2200, offset: { x: 0, y: 0 } });
/** the page point the stage maps to a three point (x, -y, z) */
export const BRIDGE_EYE = stageEye;

const markMesh = (colour: string): THREE.Object3D =>
  new THREE.Mesh(new THREE.SphereGeometry(0.06, 16, 12), new THREE.MeshBasicMaterial({ color: colour, toneMapped: false }));
const NO_LIMBS: readonly (readonly [string, string])[] = [];

/** The body of the fall clip as a glTF rig in a Stage, anchored on the stand-in block's floor point. */
const FallPart: React.FC<{ marks?: Record<string, string>; mixerControl?: boolean; from?: number }> = ({ marks, mixerControl, from = 0 }) => {
  const rig = useMjbxRig(staticFile('fall/body.glb'), fallFk.fps[0]);
  const meshFor = React.useMemo(() => (marks ? (k: string) => (marks[k] ? markMesh(marks[k]) : null) : undefined), [marks]);
  const { pxPerMetre: scale, yaw, floorY, blockCx } = BRIDGE;
  const position = React.useMemo(() => (rig ? anchorPosition(rig, 0, { at: [blockCx, -floorY, 0], yaw, scale }) : null), [rig, blockCx, floorY, yaw, scale]);
  if (!rig || !position) return null;
  return (
    <Stage r={BRIDGE.stage} eye={stageEye}>
      {mixerControl ? (
        <MixerBody rig={rig} position={position} />
      ) : (
        <MjbxBody rig={rig} from={from} position={position} scale={scale} yaw={yaw} meshFor={meshFor} limbs={marks ? NO_LIMBS : undefined} />
      )}
    </Stage>
  );
};

/**
 * The wrong way, kept as a control: the glb's own clip played by an AnimationMixer that is advanced by 1/fps every time
 * this component renders. Its pose is a function of how many renders happened since the page loaded, so a render that
 * starts at another frame shows other poses; the real component is a function of the frame number only.
 */
const MixerBody: React.FC<{ rig: MjbxRig; position: [number, number, number] }> = ({ rig, position }) => {
  useCurrentFrame(); // re-render on every frame, one clock tick per rendered frame
  const mixer = React.useMemo(() => {
    const m = new THREE.AnimationMixer(rig.scene);
    m.clipAction(rig.clip).play();
    rig.leaves.forEach((leaf, key) => {
      leaf.clear();
      const mesh = defaultMeshFor(key);
      if (mesh) leaf.add(mesh);
    });
    return m;
  }, [rig]);
  mixer.update(1 / BRIDGE.fps);
  return (
    <group position={position} scale={BRIDGE.pxPerMetre} rotation={[0, BRIDGE.yaw, 0]}>
      <primitive object={rig.scene} />
    </group>
  );
};

/** Draws its children except on the sequence-local frame `hideAt` (a control: a blank frame at a cut). */
const Gate: React.FC<{ hideAt: number; children: React.ReactNode }> = ({ hideAt, children }) => (useCurrentFrame() === hideAt ? null : <>{children}</>);

export const Bridge2D3D: React.FC<Bridge2D3DProps> = ({ variant, withInsert = true, insertShift = 0, layerShift = 0, markLeaves, mixerControl, blank, standInLate = false, split = 0, splitShift = 0 }) => {
  const segments = bridgeTimeline(variant);
  const lastEnd = Math.max(...segments.filter((s) => s.kind !== '2d').map((s) => s.from + s.frames));
  const { insertX, insertY } = BRIDGE;
  return (
    <AbsoluteFill>
      <Layer2D segments={segments} shift={layerShift} shiftAfter={lastEnd} late={standInLate} />
      {withInsert &&
        segments
          .filter((s) => s.kind !== '2d')
          .map((s) =>
            s.kind === 'fall' && split > 0 ? (
              <React.Fragment key={s.from}>
                <Sequence from={s.from + insertShift} durationInFrames={split} layout="none">
                  <FallPart marks={markLeaves} mixerControl={mixerControl} />
                </Sequence>
                <Sequence from={s.from + insertShift + split + splitShift} durationInFrames={s.frames - split} layout="none">
                  <FallPart marks={markLeaves} mixerControl={mixerControl} from={-split} />
                </Sequence>
              </React.Fragment>
            ) : (
              <Sequence key={s.from} from={s.from + insertShift} durationInFrames={s.frames} layout="none">
                <Gate hideAt={blank === 'first' ? 0 : blank === 'last' ? s.frames - 1 : -1}>
                  {s.kind === 'jump' && <Insert3D manifest={jumpManifest as unknown as InsertManifest} src={staticFile('jump')} x={insertX} y={insertY} />}
                  {s.kind === 'fall' && <FallPart marks={markLeaves} mixerControl={mixerControl} />}
                </Gate>
              </Sequence>
            ),
          )}
    </AbsoluteFill>
  );
};
