import React from 'react';
import { getInputProps, useVideoConfig } from 'remotion';
import { attr, effOpacity } from './dom.js';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/** Smallest on-screen text size (px at the composition's size) the guard accepts by default. */
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; readability style floor; warns by default)
export const TEXT_FLOOR_PX = 28;

/** Minimum effective opacity for text or capture elements to be checked by TextFloorGuard. */
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; readability style floor; warns by default)
export const TEXT_FLOOR_MIN_OPACITY = 0.35;

// threshold-source: M (subpixel rounding tolerance for CSS fontSize * layout scale)
const TEXT_FLOOR_SUBPIXEL_TOL_PX = 0.25;

// threshold-source: M (ignore zero-width or sub-1px collapsed layout boxes)
const MIN_VISIBLE_WIDTH_PX = 1;
const FIX_FLOOR = 'text below the floor is unreadable at video size; raise the font size to the floor or exempt a deliberate small element with data-floor-exempt';
const FIX_FLOOR_CAPTURE = 'a captured screenshot text below the floor is unreadable at its display scale; show the capture larger or crop to the relevant part';

/**
 * Resolves the effective mode for TextFloorGuard: explicit `mode` prop, else Remotion input prop `guardMode`,
 * else `'report'` (warn by default, since text floor is a readability style floor rather than a hard layout defect).
 */
export function resolveTextFloorMode(
  mode?: GuardMode,
  readInputProps: () => unknown = getInputProps,
): GuardMode {
  if (mode) return mode;
  try {
    const m = (readInputProps() as { guardMode?: unknown } | null)?.guardMode;
    if (m === 'throw' || m === 'report') return m;
  } catch {
    // outside a Remotion context: keep the default
  }
  return 'report';
}

/**
 * Text-floor check, per frame. Defaults to `'report'` (warn) mode unless `mode="throw"` or input prop
 * `guardMode="throw"` is explicitly set. For every element that directly owns visible text, the effective on-screen
 * font size (computed font-size x accumulated CSS scale, read from the layout box) must be >= `floor` px. Only
 * elements that are on screen and effectively visible (opacity product >= 0.35, after entry fades) count.
 * Deliberate exceptions carry `data-floor-exempt`.
 *
 * Capture text floor (F5): a captured page shown as an image has text the DOM cannot see. Mark its element
 * `data-capture-text-px="<source text px>"` and `data-capture-src-w="<source image width px>"` (from the capture
 * metadata); the on-screen size is source text px x (displayed width / source width) and must also reach `floor`.
 */
export function checkTextFloor(W: number, H: number, floor = TEXT_FLOOR_PX, root: ParentNode = document): Violation[] {
  const bad: Violation[] = [];
  const seen = new Set<Element>();
  const walker = document.createTreeWalker(root === document ? document.body : (root as Node), NodeFilter.SHOW_TEXT);
  let n: Node | null;
  while ((n = walker.nextNode())) {
    const txt = (n.textContent ?? '').trim();
    if (!txt) continue;
    const el = n.parentElement;
    if (!el || seen.has(el)) continue;
    seen.add(el);
    if (el.closest('[data-floor-exempt]')) continue;
    const r = el.getBoundingClientRect();
    if (r.width < MIN_VISIBLE_WIDTH_PX || r.right < 0 || r.bottom < 0 || r.left > W || r.top > H) continue;
    if (effOpacity(el) < TEXT_FLOOR_MIN_OPACITY) continue;
    const scale = (el as HTMLElement).offsetWidth > 0 ? r.width / (el as HTMLElement).offsetWidth : 1;
    const px = parseFloat(getComputedStyle(el).fontSize) * scale;
    if (px + TEXT_FLOOR_SUBPIXEL_TOL_PX < floor) bad.push({ msg: `"${txt.slice(0, 30)}" ${px.toFixed(1)}px`, kind: 'text', text: txt.slice(0, 30), px: Math.round(px * 10) / 10, fix: FIX_FLOOR });
  }
  (root as ParentNode).querySelectorAll<HTMLElement>('[data-capture-text-px]').forEach((el) => {
    if (el.closest('[data-floor-exempt]')) return;
    const r = el.getBoundingClientRect();
    if (r.width < MIN_VISIBLE_WIDTH_PX || r.right < 0 || r.bottom < 0 || r.left > W || r.top > H) return;
    if (effOpacity(el) < TEXT_FLOOR_MIN_OPACITY) return;
    const src = parseFloat(attr(el, 'data-capture-text-px') ?? '');
    const srcW = parseFloat(attr(el, 'data-capture-src-w') ?? '');
    if (!(src > 0) || !(srcW > 0)) return;
    const px = src * (r.width / srcW);
    if (px + TEXT_FLOOR_SUBPIXEL_TOL_PX < floor) bad.push({ msg: `capture text ${src}px at display scale ${(r.width / srcW).toFixed(2)} is ${px.toFixed(1)}px`, kind: 'capture', px: Math.round(px * 10) / 10, fix: FIX_FLOOR_CAPTURE });
  });
  return bad;
}

export const TextFloorGuard: React.FC<{ mode?: GuardMode; floor?: number }> = ({ mode, floor = TEXT_FLOOR_PX }) => {
  const { width, height } = useVideoConfig();
  const effectiveMode = resolveTextFloorMode(mode);
  useFrameGuard('text-floor', () => checkTextFloor(width, height, floor), effectiveMode, [width, height, floor]);
  return null;
};
