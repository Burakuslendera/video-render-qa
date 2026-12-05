import { useEffect } from 'react';
import { useCurrentScale } from 'remotion';

/** Longest side (px) of a surface the kit accepts without a warning (T46: 8000x7000 took ~4 s/frame and crashed the encoder). */
export const MAX_SURFACE_SIDE = 4096;

export function surfaceSizeWarning(component: string, width: number, height: number, limit = MAX_SURFACE_SIDE): string | null {
  if (Math.max(width, height) <= limit) return null;
  return `[surface] ${component}: ${width}x${height} px exceeds ${limit} px per side; such layers make frames very slow and can crash the encoder. Tile it or shrink it.`;
}

/** X2: a render scale other than 1 puts 3 px lines on half pixels and breaks the pixel-exact grid. */
export function renderScaleWarning(component: string, devicePixelRatio: number, currentScale = 1): string | null {
  if (devicePixelRatio === 1 && currentScale === 1) return null;
  return `[surface] ${component}: render scale ${devicePixelRatio !== 1 ? devicePixelRatio : currentScale} is not 1; pixel-exact lines and grain assume scale 1 (do not render with --scale).`;
}

const seen = new Set<string>();
/** Warns once per message per page (console.warn); `onWarn` is for tests. */
export function warnOnce(message: string, onWarn: (m: string) => void = (m) => console.warn(m)): void {
  if (seen.has(message)) return;
  seen.add(message);
  onWarn(message);
}
export const resetWarnOnce = (): void => seen.clear();

/** Component hook: warns (once) when the render scale is not 1. */
export function useScaleWarning(component: string): void {
  const scale = useCurrentScale({ dontThrowIfOutsideOfRemotion: true });
  useEffect(() => {
    const message = renderScaleWarning(component, typeof window === 'undefined' ? 1 : window.devicePixelRatio, scale);
    if (message) warnOnce(message);
  }, [component, scale]);
}
