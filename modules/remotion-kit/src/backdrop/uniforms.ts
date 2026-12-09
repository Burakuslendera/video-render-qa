import { UNIFORM_NAMES, packUniforms } from './core/render.js';
import type { BackdropRecipe } from './recipe.js';

/**
 * The shader inputs of one frame (contract section 5): name -> components (1 to 4). Keyed by string, not by the v1 list:
 * a newer contract may add uniforms (the core's `UNIFORM_NAMES` grows), and the renderer sets whatever the core packs.
 */
export type BackdropUniforms = Record<string, number[]>;
export interface BackdropFrame {
  frame: number;
  fps: number;
  width: number;
  height: number;
}

/** Uniform names of the vendored render core, in its order (17 with the 2026-12-09 additions; `u_lightTime` is a float). */
export const BACKDROP_UNIFORM_NAMES: readonly string[] = UNIFORM_NAMES;

/**
 * Uniforms of one frame: the render core's own `packUniforms` (never re-implemented here), called without the
 * interactive preview options, so the result is a pure function of (recipe, frame, fps, width, height):
 * texture time `u_resTime[2]` = frame / fps * speed * textureSpeed, light time `u_lightTime[0]` = frame / fps * speed *
 * lightSpeed (both multipliers 1 when the recipe leaves them out), grain seed = hashU32(seed, frame),
 * breath = amount * sin(2 pi * seconds / periodSec), grain amount 0 when `film.grain.source` is `'engine'`.
 */
export function backdropUniforms(recipe: BackdropRecipe, f: BackdropFrame): BackdropUniforms {
  // The core floors a fractional frame and clamps a negative one; the kit refuses both instead of hiding a caller bug.
  if (!Number.isInteger(f.frame) || f.frame < 0) throw new Error(`ShaderBackdrop: frame must be a non-negative integer, got ${f.frame}`);
  if (!(f.fps > 0)) throw new Error(`ShaderBackdrop: fps must be positive, got ${f.fps}`);
  if (!Number.isInteger(f.width) || !Number.isInteger(f.height) || f.width < 1 || f.height < 1) {
    throw new Error(`ShaderBackdrop: width and height must be positive integers, got ${f.width}x${f.height}`);
  }
  return packUniforms(recipe, f.frame, f.fps, f.width, f.height) as BackdropUniforms;
}
