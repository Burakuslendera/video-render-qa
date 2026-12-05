import React from 'react';
import { continueRender, delayRender } from 'remotion';

/**
 * Runs `measure` in the browser after fonts are ready and one paint later, logs its result as a `probe:{...}`
 * line and releases the render. Browser tests read the line through the harness. `ready` (optional) is polled every
 * 50 ms (at most 8 s) before measuring, for content that appears after a paint (for example a WebGL canvas).
 */
export function useProbe(measure: () => unknown, deps: React.DependencyList = [], ready?: () => boolean): void {
  const [handle] = React.useState(() => delayRender('probe'));
  React.useEffect(() => {
    let cancelled = false;
    void document.fonts.ready.then(() => {
      const run = () => {
        if (cancelled) return;
        try {
          console.log('probe:' + JSON.stringify(measure()));
        } finally {
          continueRender(handle);
        }
      };
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          const t0 = Date.now();
          const poll = () => {
            if (cancelled) return;
            if (!ready || ready() || Date.now() - t0 > 8000) run();
            else setTimeout(poll, 50);
          };
          poll();
        }),
      );
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}
