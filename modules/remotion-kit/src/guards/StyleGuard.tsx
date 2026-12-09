import React from 'react';
import { cancelRender, useVideoConfig } from 'remotion';
import { guardMessage, guardReportLine, resolveGuardMode, useFrameGuard, type GuardMode, type Violation } from './runtime.js';
import {
  addToTally,
  classifyPaint,
  domExemptCovers,
  domExemptWarning,
  gradientColors,
  ignoredAllowEntries,
  inPalette,
  isStyleAllowed,
  isStyleExcepted,
  newStrictTally,
  normalizePalette,
  parseCssColor,
  parseDomExempt,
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
 * computed style of every element and WARNS about the taste effects the style discourages: any `text-shadow`, and (channel-strict) off-palette colours. Taste checks are warnings (logged once per
 * message, never a violation, never a failed render); technical findings (`style-escape`, `style-config`) stay hard. Since 2026-12-09 box shadows (soft, blurred, multi-layer), drop
 * shadows on objects, SVG blur / drop-shadow primitives, blur filters, glow, corner radius, shadow offsets and off-grid spacing are NOT findings:
 * each scene chooses them from its subject.
 *
 * Profiles:
 *  - `default` (kit-wide): the rules above, with documented, reasoned escapes:
 *      - DOM attribute `data-style-exempt="reason text"` on the element or an ancestor exempts every rule kind
 *        (or only the kinds named in the sibling attribute `data-style-exempt-kinds`). A bare list of rule kinds
 *        (`data-style-exempt="text-shadow"`) still exempts only those kinds but warns about the missing
 *        reason. Empty, `"true"` and `"*"` exempt nothing and warn.
 *      - `allow` entries `{ id, kinds?, frameRange?, reason }` suppress matching violations when `reason` is
 *        non-empty; element identity resolves from `data-style-id`, then `data-label`, then `id`. `id: '*'` (any
 *        element) is only valid together with a `frameRange`.
 *  - `channel-strict`: the channel palette is enforced (`palette`: color, background, border, SVG fill/stroke), as a warning.
 *    `allow` and `data-style-exempt` are ignored (they exempt nothing) and reported as `style-escape` WARNINGS, because the
 *    findings they would hide only warn. A bad configuration (missing or unreadable palette, an invalid typed exception) is a
 *    hard violation; in `report` mode those are recorded and the render fails on its last frame. The typed `exceptions`
 *    list is the legitimate exception route; its removed kinds (border-radius, spacing-grid, shadow-offset, box-shadow-blur,
 *    filter, box-shadow-glow, svg-blur) are valid no-ops.
 *
 * The `palette` token comes in as a prop; the caller passes it from its theme. The deprecated props `shadowOffsets`,
 * `allowRadius`, `chamfer` and `spacingGrid` are accepted so existing callers compile and are IGNORED: corner radius,
 * shadow offsets and spacing are not checked (owner decision 2026-12-09; the rules were deleted, not softened).
 */
export interface StyleCheckOptions {
  frame?: number;
  allow?: readonly StyleAllow[];
  profile?: StyleProfile;
  /** channel-strict: allowed colors (hex or rgb strings); alpha is ignored */
  palette?: readonly string[];
  /** @deprecated ignored since 2026-12-09: shadow offsets are chosen per scene */
  shadowOffsets?: ReadonlyArray<readonly [number, number]>;
  /** @deprecated ignored since 2026-12-09: corner radius is chosen per scene */
  allowRadius?: boolean;
  /** @deprecated ignored since 2026-12-09 */
  chamfer?: number;
  /** @deprecated ignored since 2026-12-09: spacing is chosen per scene */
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

function isDomExempt(el: Element, kind: StyleRuleKind): boolean {
  const carrier = el.closest('[data-style-exempt]');
  if (!carrier) return false;
  return domExemptCovers(parseDomExempt(carrier.getAttribute('data-style-exempt') ?? ''), carrier.getAttribute('data-style-exempt-kinds'), kind);
}

function styleIdOf(el: Element): string {
  return el.getAttribute('data-style-id') || el.getAttribute('data-label') || el.id || '';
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
  if (strict) {
    if (!opts.palette || palette.colors.length === 0) {
      hard({ msg: 'channel-strict needs a non-empty `palette` (hex or rgb colors) to check colors against', kind: 'style-config' });
    }
    if (palette.invalid.length > 0) hard({ msg: `channel-strict palette has unparseable entries: ${palette.invalid.join(', ')}`, kind: 'style-config' });
    allow.forEach((a, i) => {
      // the underlying findings are warnings, so the ignored escape is reported as a warning too (never a failed render)
      warn({ msg: `allow not permitted in channel-strict (allow[${i}] id "${a.id}" ignored; use a typed exception)`, kind: 'style-escape' });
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
        warn({
          msg: `${name} carries data-style-exempt, which is not permitted in channel-strict (any value, including empty, "true" and "*"; use a typed exception)`,
          kind: 'style-escape',
          el: name,
        });
      } else {
        const text = domExemptWarning(parseDomExempt(el.getAttribute('data-style-exempt') ?? ''));
        if (text) warn({ msg: `${name}: ${text}`, kind: 'style-escape', el: name });
      }
    }

    // --- the base rules ---------------------------------------------------------------------------------
    if (cs.textShadow && cs.textShadow !== 'none' && !isExempt(el, 'text-shadow')) {
      warn({ msg: `${name} has a text-shadow`, kind: 'text-shadow', el: name });
    }
    // The page chrome (html, body) is not the composition: Remotion paints its own body background behind it.
    if (!strict || isHidden(el) || PAGE_CHROME.has(el.tagName.toLowerCase())) return;

    // --- channel-strict: palette -----------------------------------------------------------------------------
    if (palette.colors.length > 0 && !isExempt(el, 'palette')) {
      const check = (what: string, value: string) => {
        const c = classifyPaint(value);
        if (c.kind === 'skip') return;
        if (c.kind === 'rgb') {
          if (!inPalette(c.color, palette.colors)) warn({ msg: `${name} ${what} ${rgbText(c.color)} is not in the channel palette`, kind: 'palette', el: name });
        } else if (c.kind === 'paint-server') {
          warn({ msg: `${name} ${what} is a paint server (${value.trim()}): its colors cannot be checked against the palette`, kind: 'palette', el: name });
        } else {
          warn({ msg: `${name} ${what} "${value.trim()}" is not a color the palette check can read (use rgb or hex)`, kind: 'palette', el: name });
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
            warn({ msg: `${name} background-image gradient color ${rgbText(c)} is not in the channel palette`, kind: 'palette', el: name });
          }
        }
      }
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

export const StyleGuard: React.FC<StyleGuardProps> = ({ mode, allow, profile, palette, exceptions }) => {
  const { durationInFrames } = useVideoConfig();
  const tokensKey = JSON.stringify([allow, profile, palette, exceptions]);
  useFrameGuard(
    'style',
    (frame) => {
      const result = checkStylesDetailed(document, { frame, allow, profile, palette, exceptions });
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
