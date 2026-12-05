/**
 * Contracts shared by the kit: camera, path and layer types. Pure types and tiny helpers, no Remotion or
 * React imports at runtime. Motion values are never bound here; they come from a `Motion` instance
 * (see motion/create.ts).
 */
import type { CSSProperties, ReactNode } from 'react';

export const CONTRACT_VERSION = '1.0.0';

// ---------- easing ----------
export type EaseToken = 'cam' | 'sym' | 'out' | 'lin';
/** t in [0,1] -> eased value in [0,1]. */
export type EaseFn = (t: number) => number;

// ---------- parallax ----------
export type LayerName = 'far' | 'mid' | 'fg' | 'hud';
/** Props of <Layer/>. Children are positioned in WORLD units (absolute, origin = world 0,0). */
export interface LayerProps {
  depth: LayerName | number;
  children?: ReactNode;
  style?: CSSProperties;
}

// ---------- world / stations ----------
/** A station is a rect in world units. Content is placed inside it; the camera travels between stations. */
export interface Station {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface CameraState {
  /** world point at screen centre, in foreground units */
  x: number;
  y: number;
  /** 1 = native. Applied as 1 + (zoom - 1) * depth per layer. */
  zoom: number;
  /** degrees, reserved (always 0) */
  rot: number;
}

export type CameraMove = 'pan' | 'nudge' | 'panSym' | 'punchZoom';
export type DriftMode = 'push' | 'slide' | 'none';

/** Path DSL. `at` = frame (path-local) at which the move STARTS. */
export type PathStep =
  | { to: string; at: number; move?: CameraMove; ms?: number; zoom?: number }
  | {
      hold: number;
      drift?: DriftMode;
      /** extra vertical camera slide during the hold, foreground px per second (+ = camera down) */
      dy?: number;
    };

export interface CameraEvent {
  kind: 'move' | 'hold';
  move?: CameraMove;
  to?: string;
  f0: number;
  f1: number;
  distPx?: number;
}

/** One camera segment whose speed is above `camera.maxSpeed`. */
export interface SpeedViolation {
  event: CameraEvent;
  /** index into `CameraTrack.events` */
  eventIndex: number;
  peakPxPerFrame: number;
  limitPxPerFrame: number;
}

/** Compiled camera track. `at(frame)` is the single source of camera truth. */
export interface CameraTrack {
  at(frame: number): CameraState;
  events: CameraEvent[];
  peakPxPerFrame: number;
  /** Segments faster than the limit (T22). Empty when the path respects `camera.maxSpeed`. */
  speedViolations: SpeedViolation[];
  durationInFrames: number;
}

export const stationCenter = (s: Station) => ({ x: s.x + s.w / 2, y: s.y + s.h / 2 });
