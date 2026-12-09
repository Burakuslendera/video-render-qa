import { BACKDROP_RECIPE_SCHEMA } from './recipeSchema.js';
import type { BackdropMode } from './recipe.js';

/**
 * Parameter metadata of the recipe for a future editing panel, read from the schema (so it cannot drift from it):
 * dotted key, group, type, range, default, options. There are no labels in the repository: a panel looks up the
 * translation of `i18nKey` (and of `optionI18nKey(...)` for each option) in its own string tables.
 *
 *   key 'light.haze' -> i18nKey 'backdrop.param.light.haze'
 *   option 'window' of 'light.gobo.type' -> 'backdrop.option.light.gobo.type.window'
 *
 * The texture parameters p1..p5, subStyle and frameStyle mean something different per mode (contract section 3):
 * `backdropParamI18nKey(key, mode)` gives 'backdrop.param.<mode>.texture.p1' for them.
 * Colours (`color.base.*`), the nullable `light.anchor`, the output-only blocks, the identity fields and `crt.enabledBy`
 * (who switched CRT on, set by the panel itself) are not panel parameters and are left out.
 */
export interface BackdropParamMeta {
  key: string;
  group: 'mode' | 'seed' | 'pigment' | 'texture' | 'light' | 'film' | 'motion' | 'crt';
  type: 'number' | 'integer' | 'boolean' | 'enum';
  min?: number;
  max?: number;
  /** Narrower or wider limits for some modes (p2 up to 2 and p5 up to 90 for risograph). */
  modeMax?: Partial<Record<BackdropMode, number>>;
  default?: unknown;
  /** Default per mode where it differs from `default` (plaster `texture.subStyle` is 1, marmorino). */
  modeDefault?: Partial<Record<BackdropMode, unknown>>;
  options?: readonly string[];
  /** True when the meaning depends on the mode (texture p1..p5, subStyle, frameStyle). */
  perMode: boolean;
  i18nKey: string;
}

type Node = { readonly [k: string]: unknown };
const SKIP = new Set(['schemaVersion', 'generator', 'name', 'presetId', 'color.base', 'color.resolved', 'light.anchor', 'output', 'crt.enabledBy']);
const PER_MODE = new Set(['texture.p1', 'texture.p2', 'texture.p3', 'texture.p4', 'texture.p5', 'texture.subStyle', 'texture.frameStyle']);
const MODE_MAX: Record<string, BackdropParamMeta['modeMax']> = {
  'texture.p2': { plaster: 1, grid: 1, topo: 1, linen: 1, glass: 1, risograph: 2 },
  'texture.p5': { risograph: 90 },
};
// Mirrors the schema's `allOf` branch for `mode: plaster` (the property default stays 0 for the other modes).
const MODE_DEFAULT: Record<string, BackdropParamMeta['modeDefault']> = {
  'texture.subStyle': { plaster: 1 },
};

function deref(n: Node): Node {
  const ref = n.$ref;
  if (typeof ref !== 'string') return n;
  let node: unknown = BACKDROP_RECIPE_SCHEMA;
  for (const part of ref.slice(2).split('/')) node = (node as Record<string, unknown>)[part];
  return { ...(node as Node), ...n, $ref: undefined };
}

export const backdropParamI18nKey = (key: string, mode?: BackdropMode): string =>
  mode && PER_MODE.has(key) ? `backdrop.param.${mode}.${key}` : `backdrop.param.${key}`;
export const backdropOptionI18nKey = (key: string, option: string): string => `backdrop.option.${key}.${option}`;

function collect(props: Record<string, Node>, prefix: string, out: BackdropParamMeta[]): void {
  for (const [name, raw] of Object.entries(props)) {
    const key = prefix ? `${prefix}.${name}` : name;
    if (SKIP.has(key)) continue;
    const n = deref(raw);
    if (n.type === 'object') {
      collect((n.properties ?? {}) as Record<string, Node>, key, out);
      continue;
    }
    const group = (key === 'mode' || key === 'seed' ? key : key.startsWith('color.pigment') ? 'pigment' : key.split('.')[0]) as BackdropParamMeta['group'];
    const meta: BackdropParamMeta = {
      key,
      group,
      // A nullable number (mixSeed) is listed as its number type; null means "not set".
      type: Array.isArray(n.enum) ? 'enum' : (([] as unknown[]).concat(n.type).find((t) => t !== 'null') as BackdropParamMeta['type']),
      perMode: PER_MODE.has(key),
      i18nKey: backdropParamI18nKey(key),
    };
    if (typeof n.minimum === 'number') meta.min = n.minimum;
    if (typeof n.maximum === 'number') meta.max = n.maximum;
    if (MODE_MAX[key]) meta.modeMax = MODE_MAX[key];
    if (n.default !== undefined) meta.default = n.default;
    if (MODE_DEFAULT[key]) meta.modeDefault = MODE_DEFAULT[key];
    if (Array.isArray(n.enum)) meta.options = n.enum as string[];
    out.push(meta);
  }
}

/** Every panel parameter of recipe v1, in schema order. */
export const BACKDROP_PARAMS: readonly BackdropParamMeta[] = (() => {
  const out: BackdropParamMeta[] = [];
  collect(BACKDROP_RECIPE_SCHEMA.properties as unknown as Record<string, Node>, '', out);
  return out;
})();
