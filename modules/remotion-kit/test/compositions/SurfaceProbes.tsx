import React from 'react';
import { PaperGround, ScreenGrain, MotionProvider, World, createMotion } from '../../src/index.js';

/** Grain only, under a moving camera: the overlay must be identical on every frame. */
export const GrainOnly: React.FC<{ mode: 'light' | 'dark' }> = ({ mode }) => {
  const m = React.useMemo(() => createMotion(), []);
  const track = React.useMemo(
    () => ({ at: (f: number) => ({ x: 960 + 20 * f, y: 540 + 7 * f, zoom: 1, rot: 0 }), events: [], peakPxPerFrame: 20, speedViolations: [], durationInFrames: 60 }),
    [],
  );
  return (
    <MotionProvider motion={m}>
      <div style={{ position: 'absolute', inset: 0, background: '#808080' }}>
        <World track={track}>
          <div />
        </World>
        <ScreenGrain mode={mode} />
      </div>
    </MotionProvider>
  );
};

/** One oversized paper layer: logs the warning text it triggered as `probe:{...}` after the effects ran. */
export const BigSurface: React.FC<{ w: number; h: number }> = ({ w, h }) => (
  <div style={{ position: 'absolute', inset: 0 }}>
    <PaperGround mode="light" x={0} y={0} w={w} h={h} name="BigSurface" />
  </div>
);

/** Plain composition that reports `devicePixelRatio` so the render scale path can be checked. */
export const ScaleProbe: React.FC = () => {
  const m = React.useMemo(() => createMotion(), []);
  const track = React.useMemo(() => ({ at: () => ({ x: 960, y: 540, zoom: 1, rot: 0 }), events: [], peakPxPerFrame: 0, speedViolations: [], durationInFrames: 30 }), []);
  return (
    <MotionProvider motion={m}>
      <World track={track}>
        <ScreenGrain mode="light" />
      </World>
    </MotionProvider>
  );
};
