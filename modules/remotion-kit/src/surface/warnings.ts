import { useEffect } from 'react';
import { useCurrentScale } from 'remotion';

/** X2: a render scale other than 1 breaks the pixel-exact grain tile (and any other pixel-aligned layer). */
export function renderScaleWarning(component: string, devicePixelRatio: number, currentScale = 1): string | null {
  if (devicePixelRatio === 1 && currentScale === 1) return null;
  return `[surface] ${component}: render scale ${devicePixelRatio !== 1 ? devicePixelRatio : currentScale} is not 1; pixel-exact grain assumes scale 1 (do not render with --scale).`;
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
