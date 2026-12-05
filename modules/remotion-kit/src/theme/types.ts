import type { DeepPartial, MotionTokens } from '../motion/tokens.js';

export type BlendMode = 'normal' | 'multiply' | 'screen' | 'overlay' | 'soft-light' | 'hard-light' | 'darken' | 'lighten';

/** One colour mode (light or dark paper). Scene specific values go into `extras`. */
export interface NotebookMode {
  paper: string;
  card: string;
  recess: string;
  stackTone: string;
  gridInk: string;
  gridAlpha: number;
  gridMajorAlpha: number;
  ink: string;
  inkSoft: string;
  marginRule: string;
  signal: string;
  marker: string;
  markerOpacity: number;
  markerBlend: BlendMode;
  /** "r,g,b" of the shadow colour */
  shadowRgb: string;
  /** inset highlight on sheet edges */
  edgeLight: string;
  capWash: string;
  dotFill: string;
  /** grain amplitude (0 = off) */
  grain: number;
  grainBlend: BlendMode;
  /** base grey of the grain tile */
  grainBase: string;
  extras?: Record<string, unknown>;
}

export type ShadowSteps = Array<[offset: number, alpha: number]>;

export interface CursorTheme {
  fill: string;
  stroke: string;
  size: number;
  /** pointer size while carrying an object */
  carrySize: number;
  handFill: string;
  handStroke: string;
  handShade: string;
  /** shape registry hints resolved by the Cursor */
  shapes?: Record<string, unknown>;
  /** press animation: frames down / hold / up and the depth of the dip */
  press?: { down: number; hold: number; up: number; depth: number };
  /** size ratio per hand kind (open, grab, point ...), relative to the pointer size */
  handScale?: Record<string, number>;
  /** px per frame above which a cursor path is reported */
  maxSpeed?: number;
}

export interface NotebookTheme {
  font: string;
  grid: {
    minor: number;
    major: number;
    line: number;
    /** lowest grid opacity while the camera moves (0..1); no engine default is applied silently */
    fadeFloor: number;
  };
  inkStroke: number;
  arrow: { len: number; halfW: number; gap: number; /** caret/arrow opening time, frames (min 6) */ openFrames?: number };
  shape: {
    chamfer: number;
    shadowSteps: ShadowSteps;
    lift: ShadowSteps;
    stackStep: [number, number];
    darkShadowGain: number;
  };
  modes: { light: NotebookMode; dark: NotebookMode };
  cursor: CursorTheme;
  motion?: DeepPartial<MotionTokens>;
  extras?: Record<string, unknown>;
}

export type SceneMode = 'light' | 'dark';
