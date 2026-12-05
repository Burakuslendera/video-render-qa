import React from 'react';
import { Composition } from 'remotion';
import { WorldProbe } from './WorldProbe.js';
import { GridPan, GRID_PAN_DURATION } from './GridPan.js';
import { BigSurface, GrainOnly, ScaleProbe } from './SurfaceProbes.js';

export const Root: React.FC = () => (
  <>
    <Composition id="WorldProbe" component={WorldProbe} durationInFrames={60} fps={30} width={1280} height={720} defaultProps={{ tokens: {} as Record<string, unknown> }} />
    <Composition id="GridPan" component={GridPan} durationInFrames={GRID_PAN_DURATION} fps={30} width={1280} height={720} defaultProps={{ kind: 'still', mode: 'light' }} />
    <Composition id="GrainOnly" component={GrainOnly} durationInFrames={60} fps={30} width={640} height={360} defaultProps={{ mode: 'light' as const }} />
    <Composition id="BigSurface" component={BigSurface} durationInFrames={1} fps={30} width={640} height={360} defaultProps={{ w: 8000, h: 7000 }} />
    <Composition id="ScaleProbe" component={ScaleProbe} durationInFrames={30} fps={30} width={640} height={360} />
  </>
);
