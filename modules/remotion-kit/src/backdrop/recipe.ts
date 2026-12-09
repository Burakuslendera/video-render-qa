import { normalizeRecipe } from './core/render.js';
import { BACKDROP_RECIPE_SCHEMA } from './recipeSchema.js';
import { schemaErrors } from './schemaCheck.js';

/**
 * ShaderBackdrop recipe, schemaVersion 1: the recipe of the background generator render contract v1, with two kit
 * rules on top: a missing `film.grain.source` means `'engine'` (the kit ScreenGrain is the single grain source), and
 * only the English undertone ids are accepted (the generator also reads its legacy ids; the kit schema does not). The JSON Schema is `schema/shader-backdrop-recipe.schema.json`
 * (Node: `validateShaderBackdropRecipe` in `schema/validate.mjs`); `checkBackdropRecipe` is the same check for the
 * browser bundle. Every key and enum value is a stable English id, never a display string; a panel shows the
 * translation of `backdropParamI18nKey(...)` (see params.ts).
 */
export const BACKDROP_RECIPE_VERSION = 1;
export const BACKDROP_MODES = ['plaster', 'grid', 'topo', 'linen', 'glass', 'risograph'] as const;
export type BackdropMode = (typeof BACKDROP_MODES)[number];
export const BACKDROP_RIGS = ['softbox', 'dual', 'topwash', 'graze'] as const;
export const BACKDROP_GOBOS = ['none', 'window', 'blinds', 'leaf', 'arch', 'prism'] as const;
export const BACKDROP_STOCKS = ['digital', '8mm', '16mm', '35mm', '65mm', 'matte'] as const;
/** The render core's `UNDERTONE_KEYS` (the test checks they are equal). */
export const BACKDROP_UNDERTONES = ['none', 'lime', 'clay', 'slate', 'oxide', 'copper'] as const;
export const BACKDROP_GRAIN_SOURCES = ['engine', 'generator'] as const;
export type BackdropGrainSource = (typeof BACKDROP_GRAIN_SOURCES)[number];
/** The kit default of `film.grain.source` (the generator's own default is `'generator'`). */
export const BACKDROP_DEFAULT_GRAIN_SOURCE: BackdropGrainSource = 'engine';

type Hex = string;

/** Recipe as written by the generator or by hand (schema-valid JSON). Optional keys get the contract defaults. */
export interface BackdropRecipeInput {
  schemaVersion: 1;
  generator?: string;
  mode: BackdropMode;
  name?: string;
  presetId?: string | null;
  /** Texture variation offset and grain seed, 0..2^32-1. */
  seed: number;
  color: {
    /** Three palette colours (roles per mode: contract section 4) and the second colour. */
    base: { palette: Hex[]; second: Hex };
    pigment: {
      hue?: number;
      sat?: number;
      val?: number;
      undertone?: (typeof BACKDROP_UNDERTONES)[number];
      undertoneAmount?: number;
      mixSeed?: number | null;
    };
    /** Output only; ignored (the colours are recomputed from base + pigment). */
    resolved?: { palette?: Hex[]; second?: Hex };
  };
  texture: {
    scale?: number;
    detail?: number;
    p1?: number;
    p2?: number;
    p3?: number;
    p4?: number;
    p5?: number;
    subStyle?: number;
    frameStyle?: number;
    /** Risograph fluid motion (contract section 12): sand-flow style only; missing or `enabled: false` = off. */
    fluid?: { enabled?: boolean; speed?: number; curlScale?: number; viscosity?: number; mergeSplit?: number };
  };
  light: {
    rig?: (typeof BACKDROP_RIGS)[number];
    exposure?: number;
    contrast?: number;
    temperatureK?: number;
    haze?: number;
    /** Fixed key-light position in uv units (origin bottom-left); null = the rig's own path, a function of time. */
    anchor?: { x: number; y: number } | null;
    gobo?: { type?: (typeof BACKDROP_GOBOS)[number]; strength?: number; size?: number; softness?: number };
    dust?: boolean;
  };
  film: {
    stock?: (typeof BACKDROP_STOCKS)[number];
    grain?: { amount?: number; source?: BackdropGrainSource };
    halation?: number;
    vignette?: number;
  };
  /**
   * Base clock = frame / fps * speed; texture time = base * textureSpeed, light time = base * lightSpeed (contract
   * section 14; both multipliers optional, missing = 1, range 0 to 4). `textureSpeed: 0` holds the texture still while the
   * light keeps the frame's clock: a calm zone behind text. Breath = amount * sin(2 pi * seconds / periodSec), on frame time.
   */
  motion: { speed?: number; textureSpeed?: number; lightSpeed?: number; breath?: { enabled?: boolean; amount?: number; periodSec?: number } };
  /** Optional CRT display treatment (contract section 11); missing or `enabled: false` = off. */
  crt?: {
    enabled?: boolean;
    enabledBy?: 'user' | 'preset' | 'suggestion' | null;
    scanlines?: number;
    lines?: number;
    mask?: 'aperture' | 'slot' | 'shadow';
    maskStrength?: number;
    curvature?: number;
    edge?: number;
    bloom?: number;
    convergence?: number;
    flicker?: number;
    roll?: number;
  };
  /** Preview hints only; the component renders at the composition size. */
  output?: { width?: number; height?: number; fps?: number };
  [extra: string]: unknown;
}

declare const resolvedBrand: unique symbol;
/**
 * A validated, normalised recipe in the render core's own form (every default filled in, values clamped). Build it
 * with `resolveBackdropRecipe`; `backdropUniforms` turns it into uniforms.
 */
export interface BackdropRecipe {
  readonly [resolvedBrand]: true;
  readonly mode: BackdropMode;
  readonly seed: number;
  readonly film: { readonly grain: { readonly amount: number; readonly source: BackdropGrainSource } };
  readonly motion: { readonly speed: number; readonly textureSpeed?: number; readonly lightSpeed?: number };
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

/** Per-mode limits the schema subset cannot express (contract section 3). Twin of `backdropModeLimits` in schema/validate.mjs. */
function modeLimits(recipe: Record<string, unknown>, errors: string[]): void {
  const t = isObj(recipe.texture) ? recipe.texture : {};
  if (recipe.mode !== 'risograph' && typeof t.p2 === 'number' && t.p2 > 1) errors.push(`/texture/p2: must be <= 1 for mode ${String(recipe.mode)} (0..2 only for risograph)`);
  if (recipe.mode === 'risograph' && typeof t.p5 === 'number' && t.p5 > 90) errors.push('/texture/p5: must be <= 90 for mode risograph (screen angle)');
}

/** Validates a recipe against schema v1 plus the per-mode limits. */
export function checkBackdropRecipe(recipe: unknown): { ok: boolean; errors: string[] } {
  const errors = schemaErrors(BACKDROP_RECIPE_SCHEMA, recipe);
  if (errors.length === 0 && isObj(recipe)) modeLimits(recipe, errors);
  return { ok: errors.length === 0, errors };
}

const RESOLVED = Symbol.for('remotion-kit.backdrop.resolved');
const isResolved = (r: unknown): r is BackdropRecipe => isObj(r) && (r as Record<symbol, unknown>)[RESOLVED] === true;

/**
 * Validates (throws with every error listed) and normalises a recipe: the kit grain default, then the core's own
 * `normalizeRecipe` (defaults and clamps). A resolved recipe is returned as is.
 */
export function resolveBackdropRecipe(input: BackdropRecipeInput | BackdropRecipe): BackdropRecipe {
  if (isResolved(input)) return input;
  const { ok, errors } = checkBackdropRecipe(input);
  if (!ok) throw new Error(`ShaderBackdrop: invalid recipe:\n${errors.join('\n')}`);
  const r = input as BackdropRecipeInput;
  const core = {
    ...r,
    film: { ...r.film, grain: { ...r.film.grain, source: r.film.grain?.source ?? BACKDROP_DEFAULT_GRAIN_SOURCE } },
  };
  const normalized = normalizeRecipe(core) as Record<string | symbol, unknown>;
  Object.defineProperty(normalized, RESOLVED, { value: true });
  return normalized as unknown as BackdropRecipe;
}
