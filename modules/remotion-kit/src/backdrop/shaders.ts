import type { BackdropMode } from './recipe.js';
import type { BackdropUniforms } from './uniforms.js';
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

/**
 * Complete fragment shader of a mode: `defines` (see `backdropShaderDefines`), the shared part, then the mode's own
 * functions and `main`. With no defines this is the plain contract program (the same source for every frame).
 */
export const backdropFragmentShader = (mode: BackdropMode, defines = ''): string => `${defines}${COMMON_GLSL}\n${MODE_FRAG[mode]}`;

export interface BackdropShaderOptions {
  /**
   * Seed the 1/255 dither from the recipe seed only (`STATIC_DITHER`, contract section 13), so a backdrop whose film grain
   * is drawn by the engine (`film.grain.source = 'engine'`) has no temporal noise of its own. Default false.
   */
  staticDither?: boolean;
  /** Add the risograph and plaster compile-time constants (default true); false leaves those switches to the uniforms. */
  specialize?: boolean;
}

/**
 * The compile-time specialisation of one program (contract section 13): `#define` lines that make the risograph
 * sub-style, the risograph fluid switch and the plaster sub-style constants of the program, so the compiler drops the
 * branches this frame never takes. Each value is read from the uniform it replaces, so the image is the same as with the
 * uniform path; the renderer keeps one program per distinct string. Empty for the other modes (unless `staticDither`, or a warm light, which adds `WARM_GUARD`).
 */
export function backdropShaderDefines(mode: BackdropMode, u: BackdropUniforms, opts: BackdropShaderOptions = {}): string {
  let d = '';
  const sub = u.u_modP?.[3];
  const specialize = opts.specialize !== false;
  if (specialize && mode === 'risograph' && sub !== undefined && Number.isInteger(sub)) {
    d += `#define RISO_STYLE ${sub}.0\n`;
    // only the sand-flow sub-style (0) reads the fluid switch
    if (sub === 0 && u.u_fluidP) d += `#define RISO_FLUID ${u.u_fluidP[0] >= 1e-5 ? '1.0' : '0.0'}\n`;
  }
  if (specialize && mode === 'plaster' && sub !== undefined) d += `#define PLASTER_MARM ${sub > 0.5 ? 1 : 0}\n`;
  // light below 5400 K (red above blue in the tint): the program with the warm-light chroma guard (contract section 13b); a
  // program without the define is the earlier program. Not an optimisation, so `specialize: false` keeps it.
  const tint = u.u_lightTint;
  if (tint && tint[0] > tint[2]) d += '#define WARM_GUARD\n';
  if (opts.staticDither) d += '#define STATIC_DITHER\n';
  return d;
}
