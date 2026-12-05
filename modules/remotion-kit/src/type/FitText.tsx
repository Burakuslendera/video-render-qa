import React from 'react';
import { continueRender, delayRender } from 'remotion';
import { runAfterFontsReady } from './measure.js';

/**
 * Single-line text fit inside a content box of width `maxW`. Measured on the REAL DOM after the fonts are
 * ready: the font shrinks to fit (never below `minSize`); when it still does not fit at `minSize` the text wraps.
 * The caller's font size is kept whenever the text fits (T32): `size`, or `style.fontSize` when given as a number.
 * `onFit` reports the final natural width and size.
 */
export const FitText: React.FC<{
  text: string;
  maxW: number;
  size?: number;
  minSize?: number;
  style?: React.CSSProperties;
  onFit?: (w: number, fs: number) => void;
}> = ({ text, maxW, size, minSize, style, onFit }) => {
  const base = typeof style?.fontSize === 'number' ? style.fontSize : size;
  if (base === undefined) throw new Error('FitText: pass `size` or a numeric style.fontSize');
  const ref = React.useRef<HTMLSpanElement>(null);
  const [st, setSt] = React.useState({ fs: base, wrap: false });
  const [handle] = React.useState(() => delayRender('fit text'));
  const started = React.useRef(false);
  const min = minSize ?? base * 0.6;
  const onFitRef = React.useRef(onFit);
  onFitRef.current = onFit;
  const fit = React.useCallback(() => {
    const el = ref.current;
    if (!el) return;
    el.style.fontSize = `${base}px`;
    el.style.whiteSpace = 'nowrap';
    const w = el.scrollWidth;
    let fs = base;
    let wrap = false;
    if (w > maxW) {
      fs = Math.max(min, Math.floor(((base * maxW) / w) * 100) / 100);
      el.style.fontSize = `${fs}px`;
      if (el.scrollWidth > maxW + 0.5) wrap = true;
    }
    const fw = Math.min(maxW, el.scrollWidth);
    el.style.fontSize = `${fs}px`;
    el.style.whiteSpace = wrap ? 'normal' : 'nowrap';
    setSt((p) => (p.fs === fs && p.wrap === wrap ? p : { fs, wrap }));
    onFitRef.current?.(fw, fs);
  }, [text, maxW, base, min]);
  React.useLayoutEffect(() => {
    fit();
    if (!started.current) {
      started.current = true;
      void runAfterFontsReady(document, fit).finally(() => continueRender(handle));
    }
  }, [fit]);
  return (
    <span ref={ref} data-fit="1" style={{ display: 'block', width: 'max-content', maxWidth: maxW, ...style, fontSize: st.fs, whiteSpace: st.wrap ? 'normal' : 'nowrap' }}>
      {text}
    </span>
  );
};
