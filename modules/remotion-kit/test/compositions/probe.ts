import React from 'react';
import { continueRender, delayRender } from 'remotion';

/**
 * Runs `measure` in the browser after fonts are ready and one paint later, logs its result as a `probe:{...}`
 * line and releases the render. Browser tests read the line through the harness.
 */
export function useProbe(measure: () => unknown, deps: React.DependencyList = []): void {
  const [handle] = React.useState(() => delayRender('probe'));
  React.useEffect(() => {
    let cancelled = false;
    void document.fonts.ready.then(() => {
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          if (cancelled) return;
          try {
            console.log('probe:' + JSON.stringify(measure()));
          } finally {
            continueRender(handle);
          }
        }),
      );
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}
