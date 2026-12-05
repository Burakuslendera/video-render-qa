import React from 'react';
import { Composition } from 'remotion';
import { WorldProbe } from './WorldProbe.js';

export const Root: React.FC = () => (
  <>
    <Composition id="WorldProbe" component={WorldProbe} durationInFrames={60} fps={30} width={1280} height={720} defaultProps={{ tokens: {} as Record<string, unknown> }} />
  </>
);
