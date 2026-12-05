import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import { ThreeCanvas } from '@remotion/three';
import { useCurrentFrame, useDelayRender, useRemotionEnvironment } from 'remotion';
import * as THREE from 'three';
import { integerRect, toScreen, visibleArea, type Eye, type Rect } from './eye.js';

/** virtual full image of the eye camera (big enough that every canvas offset is inside it) */
const VW = 16000;
const VH = 16000;

/**
 * Eye camera restricted to one canvas through `setViewOffset`. `scale` = 1 for a canvas inside a layer (the layer's
 * own transform scales it); in screen mode the canvas is drawn in screen pixels, so the virtual image is scaled by
 * the foreground layer's scale and `leftPx`/`topPx` (the canvas' integer screen position) are taken into account.
 */
export function eyeCamera(e: Eye, r: Rect, w: number, h: number, screen: { leftPx: number; topPx: number } | null): THREE.PerspectiveCamera {
  const cam = new THREE.PerspectiveCamera((2 * Math.atan(VH / 2 / e.D) * 180) / Math.PI, VW / VH, 1, 6000);
  cam.position.set(e.ex, -e.ey, e.D);
  cam.up.set(0, 1, 0);
  cam.lookAt(e.ex, -e.ey, 0);
  if (screen) {
    const s = e.s;
    cam.setViewOffset(VW * s, VH * s, screen.leftPx - e.tx - s * e.ex + (s * VW) / 2, screen.topPx - e.ty - s * e.ey + (s * VH) / 2, w, h);
  } else {
    cam.setViewOffset(VW, VH, r.x - e.ex + VW / 2, r.y - e.ey + VH / 2, w, h);
  }
  cam.updateProjectionMatrix();
  // R3F re-derives `aspect` from the canvas size on every resize unless the camera is `manual`; that would undo the
  // view offset and squash the page horizontally by (canvas aspect / virtual aspect).
  (cam as THREE.PerspectiveCamera & { manual?: boolean }).manual = true;
  return cam;
}

/** What the Stage canvas does to colours: nothing (K3 relies on this). Exported for tests. */
export const STAGE_COLOR = { outputColorSpace: THREE.SRGBColorSpace, toneMapping: THREE.NoToneMapping } as const;

/**
 * Inside the canvas: once the canvas has the size the Stage asked for, render and release the frame. Needed because
 * `ThreeCanvas` only holds a render for frames after 0 and renders at creation with the size R3F measured first
 * (300x150 until `setSize` lands), so frame 0 could be captured with a stale, wrongly sized buffer.
 */
const StageSync: React.FC<{ w: number; h: number; onReady: () => void }> = ({ w, h, onReady }) => {
  const advance = useThree((st) => st.advance);
  const size = useThree((st) => st.size);
  const frame = useCurrentFrame();
  const { isRendering } = useRemotionEnvironment();
  useEffect(() => {
    if (size.width !== w || size.height !== h) return;
    if (isRendering) advance(performance.now());
    onReady();
  }, [frame, size.width, size.height, w, h, advance, onReady, isRendering]);
  return null;
};

export interface StageProps {
  /** page rect the canvas covers (rounded out to integers, T20) */
  r: Rect;
  eye: Eye;
  /** draw in screen space (hud layer) instead of inside the foreground layer */
  screen?: boolean;
  /** called once with the renderer and its GL context when the canvas is created */
  onGlContext?: (gl: WebGLRenderingContext | WebGL2RenderingContext, renderer: THREE.WebGLRenderer) => void;
  children?: React.ReactNode;
}

/**
 * One 3D canvas covering page rect `r` (inside the foreground layer, or in screen space with `screen`), unmounted
 * when off screen. Children use three coordinates: (x, -y, z) of world px. The canvas is created without tone
 * mapping and with sRGB output, so theme colours reach the frame unchanged (X6): unlit and shader materials show the
 * token value, and lit materials are only shifted by their lighting. Canvas sizes are integers (T20) and follow the
 * composition size and the layer scale through the eye (A1).
 */
export const Stage: React.FC<StageProps> = ({ r: r0, eye, screen, onGlContext, children }) => {
  const r = integerRect(r0);
  const s = screen ? eye.s : 1;
  const w = Math.max(1, Math.ceil(r.w * s));
  const h = Math.max(1, Math.ceil(r.h * s));
  const pos = screen ? toScreen(eye, r) : r;
  const leftPx = Math.round(pos.x);
  const topPx = Math.round(pos.y);
  const cam = useMemo(
    () => eyeCamera(eye, r, w, h, screen ? { leftPx, topPx } : null),
    [eye.ex, eye.ey, eye.tx, eye.ty, eye.s, eye.D, r.x, r.y, w, h, screen, leftPx, topPx], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const active = visibleArea(eye, r) > 0;
  const frame = useCurrentFrame();
  const { delayRender, continueRender } = useDelayRender();
  const hold = useRef<number | null>(null);
  useLayoutEffect(() => {
    if (!active) return;
    hold.current = delayRender(`Stage canvas ${w}x${h} at frame ${frame}`);
    return () => {
      if (hold.current !== null) {
        continueRender(hold.current);
        hold.current = null;
      }
    };
  }, [active, frame, w, h, delayRender, continueRender]);
  const release = useCallback(() => {
    if (hold.current !== null) {
      continueRender(hold.current);
      hold.current = null;
    }
  }, [continueRender]);
  if (!active) return null;
  return (
    <div data-kit-stage="" style={{ position: 'absolute', left: screen ? leftPx : r.x, top: screen ? topPx : r.y, width: w, height: h, pointerEvents: 'none' }}>
      <ThreeCanvas
        width={w}
        height={h}
        camera={cam}
        flat
        gl={{ antialias: true, alpha: true, premultipliedAlpha: true }}
        onCreated={({ gl }) => {
          gl.outputColorSpace = STAGE_COLOR.outputColorSpace;
          gl.toneMapping = STAGE_COLOR.toneMapping;
          onGlContext?.(gl.getContext(), gl);
        }}
      >
        <StageSync w={w} h={h} onReady={release} />
        {children}
      </ThreeCanvas>
    </div>
  );
};
