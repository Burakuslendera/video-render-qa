import React from 'react';
import { FitText, HighlightedText, useFonts } from '../../src/index.js';
import { useProbe } from './probe.js';

// Built from code points so the source stays ASCII: S-cedilla, dotted I, G-breve, dotless i, o/u-umlaut, c-cedilla.
const TURKISH_GLYPHS = String.fromCodePoint(0x15e, 0x130, 0x11e, 0x131, 0xf6, 0xfc, 0xe7);
const MONO = '"Courier New", Courier, monospace';

/** HighlightedText over system text; logs the highlight box width and the word extents (T31). */
export const HighlightProbe: React.FC<{ text: string; fontSize: number; mode?: 'light' | 'dark' }> = ({ text, fontSize, mode }) => {
  const m = mode ?? 'light';
  // the neutral theme's paper and ink for the mode; without `mode` the old white page
  const paper = mode === 'dark' ? '#24272A' : mode === 'light' ? '#E4E4E4' : '#fff';
  const ref = React.useRef<HTMLDivElement>(null);
  useProbe(() => {
    const root = ref.current!;
    const spans = Array.from(root.querySelectorAll<HTMLElement>('[data-w]'));
    const first = spans[0];
    const last = spans[spans.length - 1];
    const hl = root.querySelector<HTMLElement>('[data-hl]');
    const b = hl?.getBoundingClientRect();
    return { hlWidth: hl?.offsetWidth ?? null, textWidth: last.offsetLeft + last.offsetWidth - first.offsetLeft, pad: 6, hl: b ? { l: b.left, t: b.top, r: b.right, b: b.bottom } : null };
  });
  return (
    <div ref={ref} style={{ position: 'absolute', inset: 0, background: paper }}>
      <HighlightedText text={text} x={40} y={40} maxW={1200} mode={m} at={0} ms={1} style={{ fontFamily: MONO, fontSize, color: m === 'dark' ? '#ECECEC' : '#111' }} />
    </div>
  );
};

/** FitText with a caller font size; logs the final font size and widths (T32). */
export const FitProbe: React.FC<{ text: string; maxW: number; fontSize: number }> = ({ text, maxW, fontSize }) => {
  const ref = React.useRef<HTMLDivElement>(null);
  useProbe(() => {
    const el = ref.current!.querySelector<HTMLElement>('[data-fit]')!;
    return { fontSize: parseFloat(getComputedStyle(el).fontSize), scrollWidth: el.scrollWidth, wraps: getComputedStyle(el).whiteSpace === 'normal' };
  });
  return (
    <div ref={ref} style={{ position: 'absolute', inset: 0, background: '#fff' }}>
      <div style={{ position: 'absolute', left: 40, top: 40 }}>
        <FitText text={text} maxW={maxW} style={{ fontFamily: MONO, fontSize, color: '#111' }} />
      </div>
    </div>
  );
};

const FACE = (range: string) => `@font-face { font-family: "KitCoverage"; font-weight: 400; src: local("Arial"), local("Liberation Sans"), local("DejaVu Sans"); unicode-range: ${range}; }`;

/**
 * Declares family "KitCoverage" from `latin` only, or from `latin` + `latin-ext` unicode ranges, and asks useFonts to
 * check the Turkish glyph list (X9). With `latin` only the render must fail.
 */
export const CoverageProbe: React.FC<{ variant: 'latin' | 'latin-ext' }> = ({ variant }) => {
  useFonts({ KitCoverage: ['400'] }, { requiredChars: TURKISH_GLYPHS });
  const css = FACE('U+0000-00FF') + (variant === 'latin-ext' ? FACE('U+0100-024F') : '');
  return (
    <div style={{ position: 'absolute', inset: 0, background: '#fff', fontFamily: 'KitCoverage, sans-serif', fontSize: 40 }}>
      <style>{css}</style>
      {TURKISH_GLYPHS.slice(0, 4)}
    </div>
  );
};
