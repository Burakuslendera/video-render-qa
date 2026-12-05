import React from 'react';
import { AbsoluteFill, Sequence, staticFile, useCurrentFrame } from 'remotion';
import { Insert3D } from '../../src/index.js';
import type { InsertManifest } from '../../src/index.js';
import { InsertFramesUnchecked } from '../../src/bridge/Insert3D.js';
import unit from '../fixtures/insert-unit/insert.json';
import agx from '../fixtures/insert-unit-agx/insert.json';

/** The paper-like flat colour behind the insert: the composite of every test is computed against it. */
export const INSERT_BG = 'rgb(40,160,120)';

export type InsertProbeProps = {
  /** which fixture folder in the test public dir */
  fixture: 'insert-unit' | 'insert-unit-agx' | 'insert-unit-noalpha' | 'insert-unit-badsize';
  /** composition frame at which the insert starts */
  from: number;
  x: number;
  y: number;
  scale?: number;
  /** checked: Insert3D; unchecked: the picture without the manifest check (negative controls); nomanifest: no manifest */
  mode: 'checked' | 'unchecked' | 'nomanifest';
  /** Sequence length; default = the manifest's frame count */
  seqFrames?: number;
};

const manifests: Record<string, InsertManifest> = {
  'insert-unit': unit as unknown as InsertManifest,
  'insert-unit-agx': agx as unknown as InsertManifest,
  'insert-unit-noalpha': unit as unknown as InsertManifest,
  // the manifest claims 255 px for 256 px files: the render must stop on the real file size
  'insert-unit-badsize': { ...(unit as unknown as InsertManifest), width: 255 },
};

const folder = (fixture: string): string => (fixture === 'insert-unit-badsize' ? 'insert-unit' : fixture);

export const InsertProbe: React.FC<InsertProbeProps> = ({ fixture, from, x, y, scale = 1, mode, seqFrames }) => {
  const manifest = manifests[fixture];
  const src = staticFile(folder(fixture));
  return (
    <AbsoluteFill style={{ background: INSERT_BG }}>
      <Sequence from={from} durationInFrames={seqFrames ?? manifest.frames}>
        {mode === 'checked' && <Insert3D manifest={manifest} src={src} x={x} y={y} scale={scale} />}
        {mode === 'nomanifest' && <Insert3D manifest={undefined as unknown as InsertManifest} src={src} x={x} y={y} />}
        {mode === 'unchecked' && <UncheckedAt manifest={manifest} src={src} x={x} y={y} scale={scale} from={from} />}
      </Sequence>
    </AbsoluteFill>
  );
};

const UncheckedAt: React.FC<{ manifest: InsertManifest; src: string; x: number; y: number; scale: number; from: number }> = (p) => {
  const frame = useCurrentFrame();
  return <InsertFramesUnchecked manifest={p.manifest} src={p.src} x={p.x} y={p.y} scale={p.scale} frame={frame} />;
};
