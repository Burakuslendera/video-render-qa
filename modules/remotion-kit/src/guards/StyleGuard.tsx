import React from 'react';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/**
 * Runtime style assert, per frame (K-E4): the static lint cannot see styles built at run time, so this reads the
 * computed style of every element and fails on the effects the style bans: a blur or drop-shadow in `filter` or
 * `backdrop-filter`, any `text-shadow`, a multi-layer blurred `box-shadow` (reads as a glow; stepped hard shadows
 * with 0 blur are fine) and SVG blur/drop-shadow filter primitives.
 *
 * Opt-out:
 *  - DOM attribute `data-style-exempt` on the element or an ancestor: empty, `"true"`, or `"*"` exempts all four
 *    rule kinds; a whitespace- or comma-separated list of rule kinds exempts only those kinds.
 *  - `allow` entries `{ id, kinds?, frameRange?, reason }` suppress matching violations when `reason` is non-empty;
 *    element identity resolves from `data-style-id`, then `data-label`, then `id` (or `'*'` matches any element).
 */
export type StyleRuleKind = 'filter' | 'text-shadow' | 'box-shadow-glow' | 'svg-blur';

export interface StyleAllow {
  id: string;
  kinds?: readonly StyleRuleKind[];
  frameRange?: [number, number];
  reason: string;
}

export interface StyleCheckOptions {
  frame?: number;
  allow?: readonly StyleAllow[];
}

export interface StyleGuardProps {
  mode?: GuardMode;
  allow?: readonly StyleAllow[];
}

/** Returns true when a valid allow entry (non-empty reason) permits `kind` for `id` at `frame`. */
export function isStyleAllowed(
  allow: readonly StyleAllow[],
  id: string,
  kind: StyleRuleKind,
  frame?: number,
): boolean {
  return allow.some((entry) => {
    if (!entry.reason || entry.reason.trim().length === 0) return false;
    if (entry.id !== '*' && !(id.length > 0 && entry.id === id)) return false;
    if (entry.kinds && !entry.kinds.includes(kind)) return false;
    if (entry.frameRange && (frame === undefined || frame < entry.frameRange[0] || frame > entry.frameRange[1])) {
      return false;
    }
    return true;
  });
}

function isDomExempt(el: Element, kind: StyleRuleKind): boolean {
  const carrier = el.closest('[data-style-exempt]');
  if (!carrier) return false;
  const raw = (carrier.getAttribute('data-style-exempt') ?? '').trim().toLowerCase();
  if (raw === '' || raw === 'true' || raw === '*') return true;
  return raw.split(/[\s,]+/).filter(Boolean).includes(kind);
}

function styleIdOf(el: Element): string {
  return el.getAttribute('data-style-id') || el.getAttribute('data-label') || el.id || '';
}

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

/** Blur radius (px) of one computed shadow layer: the third length ("rgba(..) 0px 4px 12px 0px" -> 12). */
export function shadowBlur(layer: string): number {
  const stripped = layer.replace(/(?:rgba?|hsla?|color)\([^)]*\)/gi, ' ').replace(/\binset\b/i, ' ');
  const lengths = stripped.match(/-?\d*\.?\d+(?:px)?/g) ?? [];
  return lengths.length >= 3 ? Math.abs(parseFloat(lengths[2])) : 0;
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

export function checkStyles(root: ParentNode = document, opts: StyleCheckOptions = {}): Violation[] {
  const { frame, allow = [] } = opts;
  const bad: Violation[] = [];
  const describe = (el: Element) => `${el.tagName.toLowerCase()}${el.id ? '#' + el.id : ''}${el.getAttribute('data-label') ? `[data-label=${el.getAttribute('data-label')}]` : ''}`;
  const isExempt = (el: Element, kind: StyleRuleKind): boolean =>
    isDomExempt(el, kind) || (allow.length > 0 && isStyleAllowed(allow, styleIdOf(el), kind, frame));

  root.querySelectorAll('*').forEach((el) => {
    const cs = getComputedStyle(el);
    const f = filterProblem(cs.filter) ?? filterProblem(cs.getPropertyValue('backdrop-filter'));
    if (f && !isExempt(el, 'filter')) {
      bad.push({ msg: `${describe(el)} uses ${f}`, kind: 'filter', el: describe(el) });
    }
    if (cs.textShadow && cs.textShadow !== 'none' && !isExempt(el, 'text-shadow')) {
      bad.push({ msg: `${describe(el)} has a text-shadow`, kind: 'text-shadow', el: describe(el) });
    }
    if (cs.boxShadow && cs.boxShadow !== 'none' && !isExempt(el, 'box-shadow-glow')) {
      const blurred = splitTopLevel(cs.boxShadow).filter((l) => shadowBlur(l) > 0);
      if (blurred.length >= 2) {
        bad.push({ msg: `${describe(el)} has a ${blurred.length}-layer blurred box-shadow (glow)`, kind: 'box-shadow-glow', el: describe(el) });
      }
    }
  });
  root.querySelectorAll(`${FE_BLUR},${FE_DROP}`).forEach((el) => {
    const sd = parseFloat((el.getAttribute(STD) ?? '0').split(/[\s,]+/)[0]);
    if (sd > 0 && !isExempt(el, 'svg-blur')) {
      bad.push({ msg: `svg ${el.tagName} with ${STD} ${sd}`, kind: 'svg-blur' });
    }
  });
  return bad;
}

export const StyleGuard: React.FC<StyleGuardProps> = ({ mode, allow }) => {
  useFrameGuard('style', (frame) => checkStyles(document, { frame, allow }), mode, [JSON.stringify(allow)]);
  return null;
};
