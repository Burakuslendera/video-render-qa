import type { NotebookMode, NotebookTheme } from './types.js';

const common = {
  gridAlpha: 0.1,
  gridMajorAlpha: 0.04,
  markerOpacity: 0.6,
  grain: 8,
  grainBlend: 'soft-light',
  grainBase: '#808080',
} as const;

const light: NotebookMode = {
  ...common,
  paper: '#E4E4E4',
  card: '#F4F4F4',
  recess: '#D2D2D2',
  stackTone: '#EBEBEB',
  gridInk: '#202020',
  ink: '#202020',
  inkSoft: '#505050',
  marginRule: 'rgba(120,120,120,0.7)',
  signal: '#707070',
  marker: '#BDBDBD',
  markerBlend: 'multiply',
  shadowRgb: '32,32,32',
  edgeLight: 'rgba(255,255,255,0.6)',
  capWash: 'rgba(228,228,228,0.55)',
  dotFill: '#202020',
};

const dark: NotebookMode = {
  ...common,
  gridAlpha: 0.06,
  gridMajorAlpha: 0.022,
  markerOpacity: 0.3,
  paper: '#24272A',
  card: '#33373B',
  recess: '#1B1D20',
  stackTone: '#2D3033',
  gridInk: '#FFFFFF',
  ink: '#ECECEC',
  inkSoft: '#A0A0A0',
  marginRule: 'rgba(160,160,160,0.6)',
  signal: '#B0B0B0',
  marker: '#BDBDBD',
  markerBlend: 'normal',
  shadowRgb: '0,0,0',
  edgeLight: 'rgba(255,255,255,0.12)',
  capWash: 'rgba(36,39,42,0.55)',
  dotFill: '#ECECEC',
};

/** Neutral greys and a system monospace stack. Identity belongs to the consuming project. */
export const defaultNotebookTheme: NotebookTheme = {
  font: 'ui-monospace, Menlo, Consolas, "DejaVu Sans Mono", monospace',
  grid: { minor: 40, major: 200, line: 2, fadeFloor: 0.3 },
  inkStroke: 4,
  arrow: { len: 18, halfW: 10, gap: 12, openFrames: 9 },
  shape: {
    chamfer: 34,
    shadowSteps: [[2, 0.14], [8, 0.07]],
    lift: [[4, 0.16], [22, 0.1]],
    stackStep: [12, 11],
    darkShadowGain: 2,
  },
  modes: { light, dark },
  cursor: {
    fill: '#111111',
    stroke: '#FFFFFF',
    size: 24,
    carrySize: 48,
    handFill: '#F2F2F2',
    handStroke: '#111111',
    handShade: '#BBBBBB',
    press: { down: 2, hold: 2, up: 4, depth: 0.12 },
    handScale: { open: 1, grab: 1, point: 1 },
    maxSpeed: 24,
  },
};
