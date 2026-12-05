import { measureText } from '@remotion/layout-utils';

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}
export interface TextStyle {
  fontFamily: string;
  fontSize: number;
  fontWeight?: number | string;
  letterSpacing?: string;
  fontStyle?: string;
}
export interface LaidLine extends Box {
  text: string;
}

/** Width of a string, measured with @remotion/layout-utils (cached by the library). Call it only after the fonts are ready (T31). */
export const textWidth = (text: string, s: TextStyle): number =>
  measureText({ text, fontFamily: s.fontFamily, fontSize: s.fontSize, fontWeight: s.fontWeight ?? 400, letterSpacing: s.letterSpacing }).width;

/**
 * Greedy word wrap using measured word widths. One box per line (x, y relative to the block origin).
 * `lineHeight` is a multiple of fontSize; use the same numbers for the rendered element so boxes match the glyphs.
 */
export function layoutLines(text: string, s: TextStyle, maxWidth: number, lineHeight = 1.25): LaidLine[] {
  const words = text.split(/\s+/).filter(Boolean);
  const space = textWidth(' ', s);
  const lines: { text: string; w: number }[] = [];
  let cur = '';
  let curW = 0;
  for (const w of words) {
    const ww = textWidth(w, s);
    if (cur && curW + space + ww > maxWidth) {
      lines.push({ text: cur, w: curW });
      cur = w;
      curW = ww;
    } else {
      cur = cur ? `${cur} ${w}` : w;
      curW = cur === w ? ww : curW + space + ww;
    }
  }
  if (cur) lines.push({ text: cur, w: curW });
  const lh = s.fontSize * lineHeight;
  return lines.map((l, i) => ({ text: l.text, x: 0, y: i * lh, w: l.w, h: lh }));
}

/** Boxes of the words [from, to] (inclusive) inside a laid-out block, merged to one rect per line. */
export function wordRects(text: string, s: TextStyle, maxWidth: number, from: number, to: number, lineHeight = 1.25): Box[] {
  const words = text.split(/\s+/).filter(Boolean);
  const space = textWidth(' ', s);
  const lh = s.fontSize * lineHeight;
  let line = 0;
  let x = 0;
  const out: Box[] = [];
  let cur: Box | null = null;
  words.forEach((w, i) => {
    const ww = textWidth(w, s);
    if (x > 0 && x + space + ww > maxWidth) {
      line++;
      x = 0;
      cur = null;
    }
    const wx = x > 0 ? x + space : 0;
    if (i >= from && i <= to) {
      if (!cur) {
        cur = { x: wx, y: line * lh, w: ww, h: lh };
        out.push(cur);
      } else cur.w = wx + ww - cur.x;
    }
    x = wx + ww;
  });
  return out;
}

/** The part of a document the font helpers need; lets tests pass a mock. */
export interface FontsReadyDoc {
  fonts: { ready: Promise<unknown> };
}

/**
 * Runs `fn` once the document's fonts are ready (T31: measuring before that reads the fallback font and makes
 * boxes 3-6 % narrow). Resolves after `fn`; errors from `fn` reject the returned promise.
 */
export function runAfterFontsReady<T>(doc: FontsReadyDoc, fn: () => T): Promise<T> {
  return Promise.resolve(doc.fonts.ready).then(() => fn());
}

/** Merges the word spans' offset boxes into one rect per text line (a new line starts when offsetTop moves by 4 px or more). */
export function mergeWordBoxes(spans: Array<{ offsetLeft: number; offsetTop: number; offsetWidth: number; offsetHeight: number }>, from = 0, to = Infinity): Box[] {
  const out: Box[] = [];
  spans.forEach((s, i) => {
    if (i < from || i > to) return;
    const last = out[out.length - 1];
    if (last && Math.abs(last.y - s.offsetTop) < 4) last.w = s.offsetLeft + s.offsetWidth - last.x;
    else out.push({ x: s.offsetLeft, y: s.offsetTop, w: s.offsetWidth, h: s.offsetHeight });
  });
  return out;
}
