import React, { useMemo } from 'react';
import { Layer, MotionProvider, NotebookGrid, ScreenGrain, World, createMotion, type CameraState, type CameraTrack } from '../../src/index.js';

/**
 * Grid-only ground under a synthetic camera motion (no content, so every pixel is background for shimmer
 * metrics). `kind`: still | pan16 | pan037 | pan05 | pan1 | push. `pan16` moves 16 px per frame.
 */
export type PanKind = 'still' | 'pan16' | 'pan037' | 'pan05' | 'pan1' | 'push';
export interface GridPanProps {
  kind: PanKind;
  mode: 'light' | 'dark';
  /** apply the speed fade (default true) */
  fade?: boolean;
  /** put a ScreenGrain overlay on top */
  grain?: boolean;
  [k: string]: unknown;
}
export const GRID_PAN_DURATION = 60;

function makeTrack(kind: PanKind, fps: number): CameraTrack {
  const push = 0.0125 / fps; // 1.25 % zoom per second
  const st = (f: number): CameraState => {
    switch (kind) {
      case 'pan16': return { x: 960 + 16 * f, y: 540, zoom: 1, rot: 0 };
      case 'pan037': return { x: 960 + 0.37 * f, y: 540 + 0.23 * f, zoom: 1, rot: 0 };
      case 'pan05': return { x: 960 + 0.5 * f, y: 540, zoom: 1, rot: 0 };
      case 'pan1': return { x: 960 + f, y: 540 + f, zoom: 1, rot: 0 };
      case 'push': return { x: 960, y: 540 + 0.1 * f, zoom: 1 + push * f * 30, rot: 0 };
      default: return { x: 960, y: 540, zoom: 1, rot: 0 };
    }
  };
  return { at: (f) => st(Math.round(f)), events: [], peakPxPerFrame: 0, speedViolations: [], durationInFrames: GRID_PAN_DURATION };
}

export const GridPan: React.FC<GridPanProps> = ({ kind, mode, fade = true, grain = false }) => {
  const m = useMemo(() => createMotion({ fps: 30 }), []);
  const track = useMemo(() => makeTrack(kind, m.fps), [kind, m]);
  const paper = mode === 'light' ? '#E4E4E4' : '#24272A';
  return (
    <MotionProvider motion={m}>
      <World track={track} background={paper} snap>
        <Layer depth="fg">
          <div style={{ position: 'absolute', left: -600, top: -600, width: 5200, height: 3400, backgroundColor: paper }} />
        </Layer>
        <NotebookGrid mode={mode} track={track} motionFade={fade ? {} : false} />
      </World>
      {grain && <ScreenGrain mode={mode} />}
    </MotionProvider>
  );
};
