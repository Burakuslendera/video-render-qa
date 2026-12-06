import React, { createContext, useContext, useMemo } from 'react';
import { useCurrentFrame, useVideoConfig } from 'remotion';
import type { CameraState, CameraTrack, LayerProps } from '../contracts.js';
import { useMotion } from '../motion/MotionProvider.js';
import { depthOf, layerTransform } from './layerMath.js';

const CameraCtx = createContext<CameraState>({ x: 0, y: 0, zoom: 1, rot: 0 });
const SnapCtx = createContext(false);
export const useCamera = () => useContext(CameraCtx);
/** Whether the enclosing <World> rounds layer translation (at scale 1). */
export const useWorldSnap = () => useContext(SnapCtx);

/**
 * <World track={...}>: full-frame viewport. Provides the camera for the current frame and renders its
 * children (Layers). Frame pure: camera = track.at(frame). `snap` rounds layer translation, but only at scale 1.
 */
export const World: React.FC<{ track: CameraTrack; background?: string; snap?: boolean; children?: React.ReactNode }> = ({
  track,
  background,
  snap = false,
  children,
}) => {
  const frame = useCurrentFrame();
  const cam = useMemo(() => track.at(frame), [track, frame]);
  return (
    <CameraCtx.Provider value={cam}>
      <SnapCtx.Provider value={snap}>
        <div style={{ position: 'absolute', inset: 0, overflow: 'hidden', background }}>{children}</div>
      </SnapCtx.Provider>
    </CameraCtx.Provider>
  );
};

/**
 * <Layer depth="far|mid|fg|hud">: children use WORLD coordinates (absolute, origin 0,0).
 * Depth factors come from the motion instance in context.
 *
 * The transform is a plain 2D `translate() scale()` with no `will-change`. A composited layer (`will-change:
 * transform`, or a 3D function such as `translate3d`) keeps raster made at an earlier frame of the same browser tab,
 * so a frame's pixels depended on the frame the render started at (#137: range-parallel renders differed from the
 * sequential one). The lint rules `will-change-transform` and `transform-3d` keep it that way.
 */
export const Layer: React.FC<LayerProps> = ({ depth, children, style }) => {
  const cam = useCamera();
  const snap = useContext(SnapCtx);
  const m = useMotion();
  const { width, height } = useVideoConfig();
  const t = layerTransform(cam, depthOf(depth, m), width, height, snap);
  if (!t) return <div style={{ position: 'absolute', inset: 0, ...style }}>{children}</div>;
  return (
    <div
      data-kit-layer=""
      style={{
        position: 'absolute',
        left: 0,
        top: 0,
        width: 0,
        height: 0,
        transformOrigin: '0 0',
        transform: `translate(${t.tx}px, ${t.ty}px) scale(${t.scale})`,
        ...style,
      }}
    >
      {children}
    </div>
  );
};
