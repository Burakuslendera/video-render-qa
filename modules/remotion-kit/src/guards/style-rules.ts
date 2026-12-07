/**
 * Pure rule helpers of the StyleGuard (no DOM, no React): CSS value parsing, the exemption grammar, the typed
 * `exceptions` list of the `channel-strict` profile and the strict-report tally. Kept DOM-free so the computed-style
 * logic is unit-testable without a browser.
 */

/** `default`: the kit-wide style assert with documented, reasoned escapes. `channel-strict`: no escapes at all. */
export type StyleProfile = 'default' | 'channel-strict';

/** Rule kinds that exist in every profile. */
export const BASE_STYLE_KINDS = ['filter', 'text-shadow', 'box-shadow-glow', 'svg-blur'] as const;
/** Rule kinds that only the `channel-strict` profile produces. */
export const STRICT_STYLE_KINDS = ['box-shadow-blur', 'shadow-offset', 'palette', 'border-radius', 'spacing-grid'] as const;
/** Findings about escape routes and missing tokens; never exceptable. */
export const META_STYLE_KINDS = ['style-escape', 'style-config'] as const;

export type StyleRuleKind =
  | (typeof BASE_STYLE_KINDS)[number]
  | (typeof STRICT_STYLE_KINDS)[number]
  | (typeof META_STYLE_KINDS)[number];

/** WARN-level kinds: logged, never fail the render. */
export const WARN_STYLE_KINDS: readonly StyleRuleKind[] = ['spacing-grid'];

// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label) palette channel tolerance for rounding in computed colors
export const PALETTE_TOLERANCE = 1;
// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label) default spacing step in px
export const DEFAULT_SPACING_GRID_PX = 4;
// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label) sub-pixel slack for the spacing grid
export const SPACING_TOLERANCE_PX = 0.5;
// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label) slack when matching a shadow offset token
export const SHADOW_OFFSET_TOLERANCE_PX = 0.01;
// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label) a corner radius below this is read as 0
export const RADIUS_EPSILON_PX = 0.01;

// ---------------------------------------------------------------------------------------------------------------
// CSS list and shadow parsing
// ---------------------------------------------------------------------------------------------------------------

/** Splits a CSS list on top-level commas. */
export function splitTopLevel(value: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let cur = '';
  for (const ch of value) {
    if (ch === '(') depth++;
    if (ch === ')') depth--;
    if (ch === ',' && depth === 0) {
      out.push(cur.trim());
      cur = '';
    } else cur += ch;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

const COLOR_FN = /(?:rgba?|hsla?|color|oklch|oklab|lab|lch|hwb)\([^)]*\)/gi;
const HEX_COLOR = /#[0-9a-f]{3,8}\b/gi;
const LENGTH = /-?(?:\d+\.?\d*|\.\d+)(?:px)?/g;

/** The numeric lengths of one shadow layer, colors and `inset` removed: x, y, blur, spread. */
function shadowLengths(layer: string): number[] {
  const stripped = layer.replace(COLOR_FN, ' ').replace(HEX_COLOR, ' ').replace(/\binset\b/i, ' ');
  return (stripped.match(LENGTH) ?? []).map((s) => parseFloat(s));
}

/** Blur radius (px) of one computed shadow layer: the third length ("rgba(..) 0px 4px 12px 0px" -> 12). */
export function shadowBlur(layer: string): number {
  const lengths = shadowLengths(layer);
  return lengths.length >= 3 ? Math.abs(lengths[2]) : 0;
}

export interface ShadowLayer {
  x: number;
  y: number;
  blur: number;
  spread: number;
  inset: boolean;
}

/** x, y, blur and spread of one shadow layer (missing lengths are 0). */
export function parseShadowLayer(layer: string): ShadowLayer {
  const [x = 0, y = 0, blur = 0, spread = 0] = shadowLengths(layer);
  return { x, y, blur: Math.abs(blur), spread, inset: /\binset\b/i.test(layer) };
}

/** True when `[x, y]` equals one of the allowed offset tokens. */
export function offsetAllowed(layer: ShadowLayer, offsets: ReadonlyArray<readonly [number, number]>): boolean {
  return offsets.some(([ox, oy]) => Math.abs(layer.x - ox) <= SHADOW_OFFSET_TOLERANCE_PX && Math.abs(layer.y - oy) <= SHADOW_OFFSET_TOLERANCE_PX);
}

/** True when a computed radius value (`"0px"`, `"10px 5px"`, `"50%"`) has a non-zero part. */
export function radiusNonZero(value: string): boolean {
  const parts = value.match(/-?\d*\.?\d+/g) ?? [];
  return parts.some((p) => Math.abs(parseFloat(p)) > RADIUS_EPSILON_PX);
}

/** True when a `clip-path` rounds corners (`circle()`, `ellipse()`, `inset(.. round ..)`), a radius bypass. */
export function clipPathRounds(value: string): boolean {
  return /\b(?:circle|ellipse)\s*\(/i.test(value) || /\binset\s*\([^)]*\bround\b/i.test(value);
}

/** True when `px` is off the `grid` step by more than the sub-pixel slack. */
export function offSpacingGrid(px: number, grid: number): boolean {
  if (!(grid > 0) || !Number.isFinite(px)) return false;
  const rem = Math.abs(px) % grid;
  return Math.min(rem, grid - rem) > SPACING_TOLERANCE_PX;
}

// ---------------------------------------------------------------------------------------------------------------
// Colors and palette
// ---------------------------------------------------------------------------------------------------------------

export interface Rgba {
  r: number;
  g: number;
  b: number;
  a: number;
}

/** Parses `#rgb[a]`, `#rrggbb[aa]`, `rgb()/rgba()` (comma or space syntax) and `transparent`; null for anything else. */
export function parseCssColor(value: string): Rgba | null {
  const v = value.trim().toLowerCase();
  if (v === 'transparent') return { r: 0, g: 0, b: 0, a: 0 };
  const hex = /^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/.exec(v);
  if (hex) {
    let h = hex[1];
    if (h.length <= 4) h = [...h].map((c) => c + c).join('');
    const n = (i: number) => parseInt(h.slice(i, i + 2), 16);
    return { r: n(0), g: n(2), b: n(4), a: h.length === 8 ? n(6) / 255 : 1 };
  }
  const fn = /^rgba?\(([^)]*)\)$/.exec(v);
  if (fn) {
    const parts = fn[1].replace(/[,/]/g, ' ').trim().split(/\s+/);
    if (parts.length !== 3 && parts.length !== 4) return null;
    const ch = (s: string) => (s.endsWith('%') ? (parseFloat(s) * 255) / 100 : parseFloat(s));
    const [r, g, b] = [ch(parts[0]), ch(parts[1]), ch(parts[2])];
    const a = parts.length === 4 ? (parts[3].endsWith('%') ? parseFloat(parts[3]) / 100 : parseFloat(parts[3])) : 1;
    if ([r, g, b, a].some((x) => Number.isNaN(x))) return null;
    return { r, g, b, a };
  }
  return null;
}

export type PaintClass =
  | { kind: 'skip' }
  | { kind: 'rgb'; color: Rgba }
  | { kind: 'paint-server' }
  | { kind: 'unknown' };

/**
 * Classifies one computed paint value. `skip`: nothing painted or nothing to verify (empty, `none`, `currentColor`,
 * `transparent` or alpha 0; `currentColor` resolves to `color`, which is checked on its own).
 */
export function classifyPaint(value: string): PaintClass {
  const v = value.trim().toLowerCase();
  if (v === '' || v === 'none' || v === 'currentcolor' || v === 'transparent') return { kind: 'skip' };
  if (v.startsWith('url(')) return { kind: 'paint-server' };
  const c = parseCssColor(v);
  if (!c) return { kind: 'unknown' };
  if (c.a === 0) return { kind: 'skip' };
  return { kind: 'rgb', color: c };
}

/** Parses the palette tokens (hex or rgb strings); `invalid` lists entries that are not a parseable color. */
export function normalizePalette(palette: readonly string[] | undefined): { colors: Rgba[]; invalid: string[] } {
  const colors: Rgba[] = [];
  const invalid: string[] = [];
  for (const entry of palette ?? []) {
    const c = typeof entry === 'string' ? parseCssColor(entry) : null;
    if (c) colors.push(c);
    else invalid.push(String(entry));
  }
  return { colors, invalid };
}

/** True when `c` matches a palette color on every channel within the rounding tolerance (alpha is ignored). */
export function inPalette(c: Rgba, colors: readonly Rgba[]): boolean {
  return colors.some((p) => Math.abs(p.r - c.r) <= PALETTE_TOLERANCE && Math.abs(p.g - c.g) <= PALETTE_TOLERANCE && Math.abs(p.b - c.b) <= PALETTE_TOLERANCE);
}

export const rgbText = (c: Rgba): string => `rgb(${Math.round(c.r)}, ${Math.round(c.g)}, ${Math.round(c.b)})`;

/** Color tokens (`rgb()`, `rgba()`, `#hex`) inside a computed `background-image` (gradient stops). */
export function gradientColors(value: string): string[] {
  if (!/gradient\s*\(/i.test(value)) return [];
  return value.match(/rgba?\([^)]*\)|#[0-9a-f]{3,8}\b/gi) ?? [];
}

// ---------------------------------------------------------------------------------------------------------------
// Escapes: default profile
// ---------------------------------------------------------------------------------------------------------------

export interface StyleAllow {
  id: string;
  kinds?: readonly StyleRuleKind[];
  frameRange?: [number, number];
  reason: string;
}

const validRange = (r: unknown): r is [number, number] =>
  Array.isArray(r) && r.length === 2 && r.every((n) => typeof n === 'number' && Number.isFinite(n)) && r[0] <= r[1];

/**
 * Returns true when a valid allow entry permits `kind` for `id` at `frame` (default profile only). An entry needs a
 * non-empty `reason`; an entry with `id: '*'` additionally needs a valid `frameRange` (a blanket, all-frames
 * opt-out is not an exemption).
 */
export function isStyleAllowed(allow: readonly StyleAllow[], id: string, kind: StyleRuleKind, frame?: number): boolean {
  return allow.some((entry) => {
    if (!entry.reason || entry.reason.trim().length === 0) return false;
    if (entry.id === '*') {
      if (!validRange(entry.frameRange)) return false;
    } else if (!(id.length > 0 && entry.id === id)) return false;
    if (entry.kinds && !entry.kinds.includes(kind)) return false;
    if (entry.frameRange && (frame === undefined || frame < entry.frameRange[0] || frame > entry.frameRange[1])) {
      return false;
    }
    return true;
  });
}

/** `allow` entries that the default profile ignores, with the reason (reported as warnings). */
export function ignoredAllowEntries(allow: readonly StyleAllow[]): string[] {
  const out: string[] = [];
  allow.forEach((entry, i) => {
    const label = `allow[${i}] id "${entry.id}"`;
    if (!entry.reason || entry.reason.trim().length === 0) out.push(`${label} has no reason and is ignored`);
    else if (entry.id === '*' && !validRange(entry.frameRange)) out.push(`${label} needs a frameRange ([from, to]) and is ignored`);
  });
  return out;
}

export interface ParsedDomExempt {
  /** why the value is not an exemption (empty, `true`, `*`) */
  problem?: 'empty' | 'true' | '*';
  /** the value is a legacy bare list of rule kinds, without a reason */
  legacyKinds?: StyleRuleKind[];
  /** the value is a reason text */
  reason?: string;
}

/**
 * Parses `data-style-exempt` (default profile). A non-empty reason text (`data-style-exempt="title card needs a
 * soft edge"`) exempts every base rule kind, or only the kinds listed in the sibling attribute
 * `data-style-exempt-kinds`. A bare whitespace/comma list of rule kinds still exempts only those kinds (legacy form,
 * reported as a warning because it carries no reason). Empty, `true` and `*` are not exemptions.
 */
export function parseDomExempt(raw: string): ParsedDomExempt {
  const text = raw.trim();
  const lower = text.toLowerCase();
  if (lower === '') return { problem: 'empty' };
  if (lower === 'true') return { problem: 'true' };
  if (lower === '*') return { problem: '*' };
  const tokens = lower.split(/[\s,]+/).filter(Boolean);
  if (tokens.every((t) => (BASE_STYLE_KINDS as readonly string[]).includes(t))) return { legacyKinds: tokens as StyleRuleKind[] };
  return { reason: text };
}

/** True when the parsed value exempts `kind` (`kindsAttr` is the sibling `data-style-exempt-kinds` value). */
export function domExemptCovers(parsed: ParsedDomExempt, kindsAttr: string | null, kind: StyleRuleKind): boolean {
  if (!(BASE_STYLE_KINDS as readonly string[]).includes(kind)) return false;
  if (parsed.problem) return false;
  if (parsed.legacyKinds) return parsed.legacyKinds.includes(kind);
  if (parsed.reason !== undefined) {
    const narrowed = (kindsAttr ?? '').toLowerCase().split(/[\s,]+/).filter(Boolean);
    return narrowed.length === 0 || narrowed.includes(kind);
  }
  return false;
}

/** Warning text for a `data-style-exempt` value that is not a clean reason, or null. */
export function domExemptWarning(parsed: ParsedDomExempt): string | null {
  if (parsed.problem) {
    const shown = parsed.problem === 'empty' ? 'is empty' : `is "${parsed.problem}"`;
    return `data-style-exempt ${shown}: it exempts nothing; give a reason text, e.g. data-style-exempt="reason"`;
  }
  if (parsed.legacyKinds) return `data-style-exempt lists rule kinds without a reason: add a reason text (kinds can move to data-style-exempt-kinds)`;
  return null;
}

// ---------------------------------------------------------------------------------------------------------------
// Escapes: channel-strict profile (the one legitimate exception: a typed, framed, reasoned list)
// ---------------------------------------------------------------------------------------------------------------

/**
 * One typed exception of the `channel-strict` profile (same shape idea as the channel allowlist): a single rule
 * kind, a mandatory frame range, a mandatory reason. `id` optionally narrows it to one element (`data-style-id`,
 * then `data-label`, then `id`); without it every element is excepted for that kind inside the range.
 */
export interface StyleException {
  kind: StyleRuleKind;
  frameRange: [number, number];
  reason: string;
  note?: string;
  id?: string;
}

/** Problem text for an invalid exception entry, or null when the entry is valid. */
export function styleExceptionProblem(entry: unknown): string | null {
  if (!entry || typeof entry !== 'object') return 'entry is not an object';
  const e = entry as Record<string, unknown>;
  if (typeof e.kind !== 'string' || e.kind === '' || e.kind === '*') return 'kind must be one concrete rule kind ("*" is not allowed)';
  const exceptable = [...BASE_STYLE_KINDS, ...STRICT_STYLE_KINDS] as readonly string[];
  if (!exceptable.includes(e.kind)) return `kind "${e.kind}" cannot be excepted`;
  if (!Array.isArray(e.frameRange) || !validRange(e.frameRange) || !e.frameRange.every(Number.isInteger)) {
    return 'frameRange [from, to] with integer frames and from <= to is required';
  }
  if (typeof e.reason !== 'string' || e.reason.trim().length === 0) return 'a non-empty reason is required';
  if (e.id !== undefined && (typeof e.id !== 'string' || e.id.trim() === '' || e.id === '*')) return 'id must be a concrete element id (not empty, not "*")';
  if (e.note !== undefined && typeof e.note !== 'string') return 'note must be a string';
  return null;
}

/** True when a VALID exception covers `kind` for element `id` at `frame` (invalid entries never match). */
export function isStyleExcepted(exceptions: readonly StyleException[], id: string, kind: StyleRuleKind, frame?: number): boolean {
  if (frame === undefined) return false;
  return exceptions.some((e) => {
    if (styleExceptionProblem(e) !== null) return false;
    if (e.kind !== kind) return false;
    if (frame < e.frameRange[0] || frame > e.frameRange[1]) return false;
    if (e.id !== undefined && e.id !== id) return false;
    return true;
  });
}

// ---------------------------------------------------------------------------------------------------------------
// channel-strict in `report` mode: record every violation, fail at the end of the render
// ---------------------------------------------------------------------------------------------------------------

export interface StrictTally {
  violations: number;
  frames: number;
  first: string | null;
}

export const newStrictTally = (): StrictTally => ({ violations: 0, frames: 0, first: null });

/** Adds one frame's hard violations (messages) to the tally. */
export function addToTally(tally: StrictTally, messages: readonly string[]): void {
  if (messages.length === 0) return;
  tally.violations += messages.length;
  tally.frames += 1;
  tally.first ??= messages[0];
}

/** Failure message for the last frame when the tally holds violations; null otherwise. */
export function tallyFailure(tally: StrictTally): string | null {
  if (tally.violations === 0) return null;
  return `channel-strict style recorded ${tally.violations} violation(s) over ${tally.frames} frame(s) in report mode; first: ${tally.first}`;
}
