import React from 'react';
import { cancelRender, useVideoConfig } from 'remotion';
import { guardMessage, guardReportLine, resolveGuardMode, useFrameGuard, type GuardMode, type Violation } from './runtime.js';
import {
  DEFAULT_SPACING_GRID_PX,
  addToTally,
  classifyPaint,
  clipPathRounds,
  domExemptCovers,
  domExemptWarning,
  gradientColors,
  ignoredAllowEntries,
  inPalette,
  isStyleAllowed,
  isStyleExcepted,
  newStrictTally,
  normalizePalette,
  offSpacingGrid,
  offsetAllowed,
  parseCssColor,
  parseDomExempt,
  parseShadowLayer,
  radiusNonZero,
  rgbText,
  shadowBlur,
  splitTopLevel,
  styleExceptionProblem,
  tallyFailure,
  type Rgba,
  type StrictTally,
  type StyleAllow,
  type StyleException,
  type StyleProfile,
  type StyleRuleKind,
} from './style-rules.js';

export { isStyleAllowed, isStyleExcepted, shadowBlur, splitTopLevel, styleExceptionProblem };
export type { StyleAllow, StyleException, StyleProfile, StyleRuleKind };

/**
 * Runtime style assert, per frame (K-E4): the static lint cannot see styles built at run time, so this reads the
 * computed style of every element and fails on the effects the style bans: a blur or drop-shadow in `filter` or
 * `backdrop-filter`, any `text-shadow`, a multi-layer blurred `box-shadow` (reads as a glow; stepped hard shadows
 * with 0 blur are fine) and SVG blur/drop-shadow filter primitives.
 *
 * Profiles:
 *  - `default` (kit-wide): the four rules above, with documented, reasoned escapes:
 *      - DOM attribute `data-style-exempt="reason text"` on the element or an ancestor exempts all four rule kinds
 *        (or only the kinds named in the sibling attribute `data-style-exempt-kinds`). A bare list of rule kinds
 *        (`data-style-exempt="filter text-shadow"`) still exempts only those kinds but warns about the missing
 *        reason. Empty, `"true"` and `"*"` exempt nothing and warn.
 *      - `allow` entries `{ id, kinds?, frameRange?, reason }` suppress matching violations when `reason` is
 *        non-empty; element identity resolves from `data-style-id`, then `data-label`, then `id`. `id: '*'` (any
 *        element) is only valid together with a `frameRange`.
 *  - `channel-strict`: no escapes. `allow` and `data-style-exempt` are ignored AND reported (`style-escape`), a
 *    single blurred `box-shadow` layer is a violation, and the channel style tokens are enforced: `palette` (color,
 *    background, border, SVG fill/stroke), `shadowOffsets` (every box-shadow layer, blur 0), no `border-radius`
 *    unless `allowRadius`, and a spacing grid (WARN). In `report` mode every violation is still recorded and the
 *    render fails on its last frame. The one legitimate exception is the typed `exceptions` list.
 *
 * Tokens (palette, shadowOffsets, allowRadius, chamfer, spacingGrid) come in as props; the caller passes them from
 * its theme.
 */
export interface StyleCheckOptions {
  frame?: number;
  allow?: readonly StyleAllow[];
  profile?: StyleProfile;
  /** channel-strict: allowed colors (hex or rgb strings); alpha is ignored */
  palette?: readonly string[];
  /** channel-strict: allowed [x, y] offsets of box-shadow layers (`[]` forbids every box-shadow) */
  shadowOffsets?: ReadonlyArray<readonly [number, number]>;
  /** channel-strict: permit non-zero border-radius (default false) */
  allowRadius?: boolean;
  /** channel-strict: the channel's chamfer size in px; named in the border-radius message as the replacement */
  chamfer?: number;
  /** channel-strict: spacing step in px for margin/padding/gap (default 4) */
  spacingGrid?: number;
  /** channel-strict: the only legitimate exceptions (typed, framed, reasoned) */
  exceptions?: readonly StyleException[];
}

export interface StyleGuardProps extends Omit<StyleCheckOptions, 'frame'> {
  mode?: GuardMode;
}

/** A finding of one check; `severity: 'warn'` findings are logged and never fail a render. */
export interface StyleFinding {
  msg: string;
  kind: StyleRuleKind;
  el?: string;
  severity?: 'error' | 'warn';
  [k: string]: unknown;
}

export interface StyleCheckResult {
  violations: StyleFinding[];
  warnings: StyleFinding[];
}

const SVG_NS = 'http://www.w3.org/2000/svg';
const SVG_PAINTED = new Set(['path', 'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'text', 'tspan', 'textpath']);
const PAGE_CHROME = new Set(['html', 'body']);
const BORDER_SIDES = ['top', 'right', 'bottom', 'left'] as const;
const RADIUS_CORNERS = ['top-left', 'top-right', 'bottom-right', 'bottom-left'] as const;
const SPACING_PROPS = [...BORDER_SIDES.map((s) => `margin-${s}`), ...BORDER_SIDES.map((s) => `padding-${s}`), 'row-gap', 'column-gap'];

function isDomExempt(el: Element, kind: StyleRuleKind): boolean {
  const carrier = el.closest('[data-style-exempt]');
  if (!carrier) return false;
  return domExemptCovers(parseDomExempt(carrier.getAttribute('data-style-exempt') ?? ''), carrier.getAttribute('data-style-exempt-kinds'), kind);
}

function styleIdOf(el: Element): string {
  return el.getAttribute('data-style-id') || el.getAttribute('data-label') || el.id || '';
}

// The banned names are assembled from parts so the static lint does not flag this file for naming them.
const DROP = ['drop', 'shadow'].join('-');
const FE_BLUR = ['fe', 'GaussianBlur'].join('');
const FE_DROP = ['fe', 'DropShadow'].join('');
const STD = ['std', 'Deviation'].join('');

export function filterProblem(value: string): string | null {
  if (!value || value === 'none') return null;
  const blur = /blur\(\s*([\d.]+)/i.exec(value);
  if (blur && parseFloat(blur[1]) > 0) return `blur(${blur[1]})`;
  if (new RegExp(`${DROP}\\s*\\(`, 'i').test(value)) return `${DROP}()`;
  return null;
}

const describe = (el: Element): string =>
  `${el.tagName.toLowerCase()}${el.id ? '#' + el.id : ''}${el.getAttribute('data-label') ? `[data-label=${el.getAttribute('data-label')}]` : ''}`;

/** True when the element directly owns visible text (colors of containers without text are not checked). */
function ownsText(el: Element): boolean {
  return Array.from(el.childNodes ?? []).some((n) => n.nodeType === 3 && (n.textContent ?? '').trim().length > 0);
}

/**
 * The style check of one frame. Returns the hard violations and the warnings separately; `checkStyles` is the
 * violations-only form.
 */
export function checkStylesDetailed(root: ParentNode = document, opts: StyleCheckOptions = {}): StyleCheckResult {
  const { frame, allow = [], profile = 'default', exceptions = [] } = opts;
  const strict = profile === 'channel-strict';
  const violations: StyleFinding[] = [];
  const warnings: StyleFinding[] = [];
  const hard = (f: StyleFinding) => violations.push(strict ? { ...f, severity: 'error' } : f);
  const warn = (f: StyleFinding) => warnings.push({ ...f, severity: 'warn' });
  const isExempt = (el: Element, kind: StyleRuleKind): boolean => {
    if (strict) return exceptions.length > 0 && isStyleExcepted(exceptions, styleIdOf(el), kind, frame);
    return isDomExempt(el, kind) || (allow.length > 0 && isStyleAllowed(allow, styleIdOf(el), kind, frame));
  };

  // Strict tokens, validated once. A missing token is a violation: a profile that silently skips a rule is an escape.
  const palette = strict ? normalizePalette(opts.palette) : { colors: [] as Rgba[], invalid: [] as string[] };
  const offsets = opts.shadowOffsets;
  const grid = opts.spacingGrid ?? DEFAULT_SPACING_GRID_PX;
  if (strict) {
    if (!opts.palette || palette.colors.length === 0) {
      hard({ msg: 'channel-strict needs a non-empty `palette` (hex or rgb colors) to check colors against', kind: 'style-config' });
    }
    if (palette.invalid.length > 0) hard({ msg: `channel-strict palette has unparseable entries: ${palette.invalid.join(', ')}`, kind: 'style-config' });
    if (!offsets) {
      hard({ msg: 'channel-strict needs `shadowOffsets` ([] forbids every box-shadow) to check shadow layers against', kind: 'style-config' });
    } else if (!offsets.every((o) => Array.isArray(o) && o.length === 2 && o.every((n) => Number.isFinite(n)))) {
      hard({ msg: 'channel-strict `shadowOffsets` must be [x, y] number pairs', kind: 'style-config' });
    }
    if (opts.chamfer !== undefined && !(Number.isFinite(opts.chamfer) && opts.chamfer >= 0)) {
      hard({ msg: 'channel-strict `chamfer` must be a number >= 0', kind: 'style-config' });
    }
    if (!(Number.isFinite(grid) && grid > 0)) hard({ msg: 'channel-strict `spacingGrid` must be a number > 0', kind: 'style-config' });
    allow.forEach((a, i) => {
      hard({ msg: `allow not permitted in channel-strict (allow[${i}] id "${a.id}" ignored; use a typed exception)`, kind: 'style-escape' });
    });
    exceptions.forEach((e, i) => {
      const problem = styleExceptionProblem(e);
      if (problem) hard({ msg: `invalid style exception #${i}: ${problem}`, kind: 'style-escape' });
    });
  } else {
    for (const text of ignoredAllowEntries(allow)) warn({ msg: text, kind: 'style-escape' });
  }

  const hiddenCache = new Map<Element, boolean>();
  const isHidden = (el: Element | null): boolean => {
    if (!el) return false;
    const known = hiddenCache.get(el);
    if (known !== undefined) return known;
    const res = getComputedStyle(el).display === 'none' || isHidden(el.parentElement);
    hiddenCache.set(el, res);
    return res;
  };

  root.querySelectorAll('*').forEach((el) => {
    const cs = getComputedStyle(el);
    const name = describe(el);
    const prop = (p: string): string => cs.getPropertyValue(p);

    // --- escapes ---------------------------------------------------------------------------------------------
    if (el.hasAttribute('data-style-exempt')) {
      if (strict) {
        hard({
          msg: `${name} carries data-style-exempt, which is not permitted in channel-strict (any value, including empty, "true" and "*"; use a typed exception)`,
          kind: 'style-escape',
          el: name,
        });
      } else {
        const text = domExemptWarning(parseDomExempt(el.getAttribute('data-style-exempt') ?? ''));
        if (text) warn({ msg: `${name}: ${text}`, kind: 'style-escape', el: name });
      }
    }

    // --- the four base rules ---------------------------------------------------------------------------------
    const f = filterProblem(cs.filter) ?? filterProblem(prop('backdrop-filter'));
    if (f && !isExempt(el, 'filter')) {
      hard({ msg: `${name} uses ${f}`, kind: 'filter', el: name });
    }
    if (cs.textShadow && cs.textShadow !== 'none' && !isExempt(el, 'text-shadow')) {
      hard({ msg: `${name} has a text-shadow`, kind: 'text-shadow', el: name });
    }
    const layers = cs.boxShadow && cs.boxShadow !== 'none' ? splitTopLevel(cs.boxShadow) : [];
    const blurred = layers.filter((l) => shadowBlur(l) > 0);
    if (blurred.length >= 2 && !isExempt(el, 'box-shadow-glow')) {
      hard({ msg: `${name} has a ${blurred.length}-layer blurred box-shadow (glow)`, kind: 'box-shadow-glow', el: name });
    }

    // The page chrome (html, body) is not the composition: Remotion paints its own body background behind it.
    if (!strict || isHidden(el) || PAGE_CHROME.has(el.tagName.toLowerCase())) return;

    // --- channel-strict: box-shadow --------------------------------------------------------------------------
    if (blurred.length === 1 && !isExempt(el, 'box-shadow-blur')) {
      hard({
        msg: `${name} has a blurred box-shadow layer (blur ${shadowBlur(blurred[0])}px; DESIGN_RULES 2: no blur, use a hard step)`,
        kind: 'box-shadow-blur',
        el: name,
      });
    }
    if (layers.length > 0 && offsets && !isExempt(el, 'shadow-offset')) {
      const off = layers.map(parseShadowLayer).filter((l) => !offsetAllowed(l, offsets));
      if (off.length > 0) {
        const shown = off.map((l) => `${l.x}px ${l.y}px`).join(', ');
        hard({
          msg: `${name} box-shadow offset ${shown} is not in shadowOffsets [${offsets.map((o) => `${o[0]},${o[1]}`).join(' | ')}]`,
          kind: 'shadow-offset',
          el: name,
        });
      }
    }

    // --- channel-strict: palette -----------------------------------------------------------------------------
    if (palette.colors.length > 0 && !isExempt(el, 'palette')) {
      const check = (what: string, value: string) => {
        const c = classifyPaint(value);
        if (c.kind === 'skip') return;
        if (c.kind === 'rgb') {
          if (!inPalette(c.color, palette.colors)) hard({ msg: `${name} ${what} ${rgbText(c.color)} is not in the channel palette`, kind: 'palette', el: name });
        } else if (c.kind === 'paint-server') {
          hard({ msg: `${name} ${what} is a paint server (${value.trim()}): its colors cannot be checked against the palette`, kind: 'palette', el: name });
        } else {
          hard({ msg: `${name} ${what} "${value.trim()}" is not a color the palette check can read (use rgb or hex)`, kind: 'palette', el: name });
        }
      };
      const tag = el.tagName.toLowerCase();
      const isSvg = el.namespaceURI === SVG_NS;
      if (isSvg && SVG_PAINTED.has(tag)) {
        check('fill', prop('fill'));
        check('stroke', prop('stroke'));
      } else if (isSvg && tag === 'stop') {
        check('stop-color', prop('stop-color'));
      } else if (!isSvg) {
        if (ownsText(el)) check('color', cs.color);
        check('background-color', prop('background-color'));
        for (const side of BORDER_SIDES) {
          const style = prop(`border-${side}-style`);
          const width = parseFloat(prop(`border-${side}-width`));
          if (style && style !== 'none' && style !== 'hidden' && width > 0) check(`border-${side}-color`, prop(`border-${side}-color`));
        }
        for (const token of gradientColors(prop('background-image'))) {
          const c = parseCssColor(token);
          if (c && c.a > 0 && !inPalette(c, palette.colors)) {
            hard({ msg: `${name} background-image gradient color ${rgbText(c)} is not in the channel palette`, kind: 'palette', el: name });
          }
        }
      }
    }

    // --- channel-strict: radius ------------------------------------------------------------------------------
    if (!opts.allowRadius && !isExempt(el, 'border-radius')) {
      const round = RADIUS_CORNERS.map((c) => prop(`border-${c}-radius`)).find((v) => v && radiusNonZero(v));
      const hint = opts.chamfer !== undefined && Number.isFinite(opts.chamfer) ? `; use a chamfer of ${opts.chamfer}px` : '';
      if (round) hard({ msg: `${name} has border-radius ${round}, which the channel style does not use${hint}`, kind: 'border-radius', el: name });
      else if (clipPathRounds(prop('clip-path'))) hard({ msg: `${name} rounds its corners through clip-path (${prop('clip-path')})${hint}`, kind: 'border-radius', el: name });
    }

    // --- channel-strict: spacing grid (WARN) -----------------------------------------------------------------
    if (Number.isFinite(grid) && grid > 0 && !isExempt(el, 'spacing-grid')) {
      const off: string[] = [];
      for (const p of SPACING_PROPS) {
        const v = prop(p).trim();
        if (/^-?[\d.]+px$/.test(v) && offSpacingGrid(parseFloat(v), grid)) off.push(`${p} ${v}`);
      }
      if (off.length > 0) warn({ msg: `${name} spacing is off the ${grid}px grid: ${off.join(', ')}`, kind: 'spacing-grid', el: name });
    }
  });

  root.querySelectorAll(`${FE_BLUR},${FE_DROP}`).forEach((el) => {
    const sd = parseFloat((el.getAttribute(STD) ?? '0').split(/[\s,]+/)[0]);
    if (sd > 0 && !isExempt(el, 'svg-blur')) {
      hard({ msg: `svg ${el.tagName} with ${STD} ${sd}`, kind: 'svg-blur' });
    }
  });
  return { violations, warnings };
}

/** The hard violations of one frame (warnings are in `checkStylesDetailed`). */
export function checkStyles(root: ParentNode = document, opts: StyleCheckOptions = {}): Violation[] {
  return checkStylesDetailed(root, opts).violations;
}

// Per-tab state of the guard (a render tab is one JS context): warnings logged once per distinct message, and the
// channel-strict violations seen so far in report mode.
const loggedWarnings = new Set<string>();
const strictTally: StrictTally = newStrictTally();

/** Test hook: clears the per-tab state. */
export function resetStyleGuardState(): void {
  loggedWarnings.clear();
  Object.assign(strictTally, newStrictTally());
}

/**
 * What one frame of the guard does with a check result, as plain data so it is testable without Remotion:
 * `lines` are report lines to log, `fail` is a render failure message (cancel the render), `violations` is what
 * the runtime handles itself (throw mode, or default-profile report mode).
 */
export function styleFrameOutcome(
  result: StyleCheckResult,
  ctx: { frame: number; lastFrame: number; mode: GuardMode; strict: boolean },
): { lines: string[]; fail: string | null; violations: Violation[] } {
  const lines: string[] = [];
  for (const w of result.warnings) {
    if (loggedWarnings.has(w.msg)) continue;
    loggedWarnings.add(w.msg);
    lines.push(guardReportLine('style', ctx.frame, w));
  }
  if (!ctx.strict || ctx.mode === 'throw') return { lines, fail: null, violations: result.violations };
  // channel-strict + report: every violation is logged and tallied, the render fails on its last frame.
  addToTally(strictTally, result.violations.map((v) => v.msg));
  for (const v of result.violations) lines.push(guardReportLine('style', ctx.frame, v));
  let fail: string | null = null;
  if (ctx.frame >= ctx.lastFrame) {
    const reason = tallyFailure(strictTally);
    if (reason) fail = guardMessage('style', ctx.frame, [reason]);
  }
  return { lines, fail, violations: [] };
}

export const StyleGuard: React.FC<StyleGuardProps> = ({ mode, allow, profile, palette, shadowOffsets, allowRadius, chamfer, spacingGrid, exceptions }) => {
  const { durationInFrames } = useVideoConfig();
  const tokensKey = JSON.stringify([allow, profile, palette, shadowOffsets, allowRadius, chamfer, spacingGrid, exceptions]);
  useFrameGuard(
    'style',
    (frame) => {
      const result = checkStylesDetailed(document, { frame, allow, profile, palette, shadowOffsets, allowRadius, chamfer, spacingGrid, exceptions });
      const out = styleFrameOutcome(result, { frame, lastFrame: durationInFrames - 1, mode: resolveGuardMode(mode, 'style'), strict: profile === 'channel-strict' });
      for (const line of out.lines) console.warn(line);
      if (out.fail) cancelRender(new Error(out.fail));
      return out.violations;
    },
    mode,
    [tokensKey],
  );
  return null;
};
