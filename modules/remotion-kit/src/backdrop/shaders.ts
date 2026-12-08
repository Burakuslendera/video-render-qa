import type { BackdropMode } from './recipe.js';
import { COMMON_GLSL } from './glsl/common.js';
import { VERTEX_GLSL } from './glsl/vertex.js';
import { PLASTER_FRAG } from './glsl/plaster.js';
import { GRID_FRAG } from './glsl/grid.js';
import { TOPO_FRAG } from './glsl/topo.js';
import { LINEN_FRAG } from './glsl/linen.js';
import { GLASS_FRAG } from './glsl/glass.js';
import { RISOGRAPH_FRAG } from './glsl/risograph.js';

export { BACKDROP_GLSL_PROVENANCE } from './glsl/provenance.js';

const MODE_FRAG: Record<BackdropMode, string> = {
  plaster: PLASTER_FRAG,
  grid: GRID_FRAG,
  topo: TOPO_FRAG,
  linen: LINEN_FRAG,
  glass: GLASS_FRAG,
  risograph: RISOGRAPH_FRAG,
};

/** Vertex shader: one full-screen quad. */
export const BACKDROP_VERTEX_SHADER = VERTEX_GLSL;

/** Complete fragment shader of a mode: the shared part, then the mode's own functions and `main`. */
export const backdropFragmentShader = (mode: BackdropMode): string => `${COMMON_GLSL}\n${MODE_FRAG[mode]}`;
