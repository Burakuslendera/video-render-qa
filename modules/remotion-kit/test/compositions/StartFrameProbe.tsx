import React from 'react';
import { useVideoConfig } from 'remotion';
import { Layer, World, kOf, layerTransform, useCamera, useEye, type CameraState, type CameraTrack } from '../../src/index.js';

/**
 * #137 start-frame probe. Every value is a function of the frame only, yet before the fix the pixels of a frame
 * depended on the frame the render started at: the foreground Layer was a composited layer and Chrome kept raster
 * from earlier frames of the same tab. The camera moves every frame. Two scenes, one per measured trigger:
 *  - 'text': 100 px text printed on a raised surface (a test-local `Raised` wrapper: scale about the moving eye point), which re-maps it
 *    every frame (trigger: `will-change: transform`);
 *  - 'ink': a static stroke overlapped by a stroke that grows every frame (trigger: a 3D layer transform).
 * The two are separate scenes because the growing stroke re-rasters its surroundings and would hide the text case.
 * `composited` re-creates the old layer as a negative control; 'none' is the kit Layer as shipped.
 */
export const START_FRAME_PROBE = { frames: 40, width: 960, height: 540 };
export type StartFrameComposited = 'none' | 'will-change' | 'translate3d';
export type StartFrameParts = 'text' | 'ink';

const track: CameraTrack = {
  at: (f) => ({ x: 480 + f, y: 270 + 3 * f, zoom: 1, rot: 0 }),
  events: [],
  peakPxPerFrame: Math.hypot(1, 3),
  speedViolations: [],
  durationInFrames: START_FRAME_PROBE.frames,
};

const negativeControlStyle = (mode: StartFrameComposited, cam: CameraState, w: number, h: number): React.CSSProperties | undefined => {
  if (mode === 'will-change') return { willChange: 'transform' }; // lint-allow: will-change-transform (negative control)
  if (mode === 'none') return undefined;
  const t = layerTransform(cam, 1, w, h, true)!;
  return { transform: `translate3d(${t.tx}px, ${t.ty}px, 0) scale(${t.scale})` }; // lint-allow: transform-3d (negative control)
};

/** Test-only: DOM content at height z, scaled about the eye's page point like a raised surface. */
const Raised: React.FC<{ z: number; children?: React.ReactNode }> = ({ z, children }) => {
  const e = useEye();
  const k = kOf(z, e.D);
  return (
    <div style={{ position: 'absolute', left: 0, top: 0, width: 0, height: 0, transformOrigin: '0 0', transform: `translate(${e.ex}px, ${e.ey}px) scale(${k}) translate(${-e.ex}px, ${-e.ey}px)` }}>
      {children}
    </div>
  );
};

const stroke = { fill: 'none', stroke: '#1b1d1f', strokeWidth: 5, strokeLinecap: 'round', strokeLinejoin: 'round' } as const;
const svgBox: React.CSSProperties = { position: 'absolute', left: 0, top: 0, width: 1, height: 1, overflow: 'visible' };

const Foreground: React.FC<{ composited: StartFrameComposited; parts: StartFrameParts }> = ({ composited, parts }) => {
  const cam = useCamera();
  const { width, height } = useVideoConfig();
  const drawn = Math.min(900, 20 + (cam.y - 270) * 3.1); // the ink line grows with the frame
  return (
    <Layer depth="fg" style={negativeControlStyle(composited, cam, width, height)}>
      {parts === 'text' ? (
        <Raised z={30}>
          <div style={{ position: 'absolute', left: 60, top: 300, font: '800 100px sans-serif', whiteSpace: 'pre', color: '#1b1d1f' }}>Probe 01</div>
        </Raised>
      ) : (
        <>
          <svg style={svgBox}>
            <path d="M823,514 L850,480 L877,514" {...stroke} />
          </svg>
          <svg style={svgBox}>
            <path d="M850,482 L850,880 L1300,880" {...stroke} strokeDasharray="900 910" strokeDashoffset={900 - drawn} />
          </svg>
        </>
      )}
    </Layer>
  );
};

export const StartFrameProbe: React.FC<{ composited: StartFrameComposited; parts: StartFrameParts }> = ({ composited, parts }) => (
  <World track={track} background="#f4f6f2" snap>
    <Foreground composited={composited} parts={parts} />
  </World>
);
