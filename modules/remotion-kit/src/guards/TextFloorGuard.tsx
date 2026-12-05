import React from 'react';
import { useVideoConfig } from 'remotion';
import { attr, effOpacity } from './dom.js';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/** Smallest on-screen text size (px at the composition's size) the guard accepts by default. */
export const TEXT_FLOOR_PX = 28;

/**
 * Text-floor assert, per frame. For every element that directly owns visible text, the effective on-screen font
 * size (computed font-size x accumulated CSS scale, read from the layout box) must be >= `floor` px. Only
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
    if (r.width < 1 || r.right < 0 || r.bottom < 0 || r.left > W || r.top > H) continue;
    if (effOpacity(el) < 0.35) continue;
    const scale = (el as HTMLElement).offsetWidth > 0 ? r.width / (el as HTMLElement).offsetWidth : 1;
    const px = parseFloat(getComputedStyle(el).fontSize) * scale;
    if (px + 0.25 < floor) bad.push({ msg: `"${txt.slice(0, 30)}" ${px.toFixed(1)}px`, kind: 'text', text: txt.slice(0, 30), px: Math.round(px * 10) / 10 });
  }
  (root as ParentNode).querySelectorAll<HTMLElement>('[data-capture-text-px]').forEach((el) => {
    if (el.closest('[data-floor-exempt]')) return;
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.right < 0 || r.bottom < 0 || r.left > W || r.top > H) return;
    if (effOpacity(el) < 0.35) return;
    const src = parseFloat(attr(el, 'data-capture-text-px') ?? '');
    const srcW = parseFloat(attr(el, 'data-capture-src-w') ?? '');
    if (!(src > 0) || !(srcW > 0)) return;
    const px = src * (r.width / srcW);
    if (px + 0.25 < floor) bad.push({ msg: `capture text ${src}px at display scale ${(r.width / srcW).toFixed(2)} is ${px.toFixed(1)}px`, kind: 'capture', px: Math.round(px * 10) / 10 });
  });
  return bad;
}

export const TextFloorGuard: React.FC<{ mode?: GuardMode; floor?: number }> = ({ mode, floor = TEXT_FLOOR_PX }) => {
  const { width, height } = useVideoConfig();
  useFrameGuard('text-floor', () => checkTextFloor(width, height, floor), mode, [width, height, floor]);
  return null;
};
