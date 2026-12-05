import React from 'react';
import { cancelRender, continueRender, delayRender, getInputProps, useCurrentFrame } from 'remotion';

/**
 * Shared runtime of the render-time guards. Every guard re-runs its check on EVERY frame (K-E1): it reads the
 * frame, holds the render with one `delayRender` per frame, and checks the DOM after the frame's layout settled
 * (and, on the first frame, after `document.fonts.ready`). A check that only ran on mount would see the first
 * frame of every render tab and nothing else.
 *
 * Modes:
 *  - `throw` (default): the first violating frame fails the render (`cancelRender`); the message names the guard,
 *    the frame and the elements.
 *  - `report`: nothing fails; every violation is one console line `[GUARD] {json}` (the Remotion CLI forwards it
 *    to the render log), so a full render lists all violations.
 * Resolution: the guard's `mode` prop, else the input prop `guardMode`, else `throw`.
 */
export type GuardMode = 'throw' | 'report';
export const GUARD_PREFIX = '[GUARD]';

export function resolveGuardMode(mode?: GuardMode): GuardMode {
  if (mode) return mode;
  try {
    const m = (getInputProps() as { guardMode?: unknown } | null)?.guardMode;
    if (m === 'throw' || m === 'report') return m;
  } catch {
    // outside a Remotion context: keep the default
  }
  return 'throw';
}

/** A violation: text for the throw message plus optional structured detail for the report. */
export type Violation = string | { msg: string; [k: string]: unknown };
const msgOf = (v: Violation) => (typeof v === 'string' ? v : v.msg);

/** Formats the failure message of a guard (exported for tests). */
export const guardMessage = (name: string, frame: number, bad: Violation[]): string => `${name.toUpperCase()} @frame ${frame}: ${bad.map(msgOf).join(' | ')}`;

/** One report line per violation (exported for tests). */
export const guardReportLine = (name: string, frame: number, v: Violation): string =>
  `${GUARD_PREFIX} ${JSON.stringify({ guard: name, frame, ...(typeof v === 'string' ? { msg: v } : v) })}`;

/**
 * Runs `check` once per frame. `deps` are extra values that re-run the check on the same frame. Returns the frame.
 * `settleMs` is the wait before the check on the first frame (after fonts); later frames check on the next task.
 */
export function useFrameGuard(name: string, check: (frame: number) => Violation[], modeProp: GuardMode | undefined, deps: unknown[] = [], settleMs = 60): number {
  const frame = useCurrentFrame();
  const mode = resolveGuardMode(modeProp);
  const key = JSON.stringify(deps.map((d) => (typeof d === 'object' ? null : d)));
  const handle = React.useMemo(() => delayRender(`${name} guard, frame ${frame}`), [name, frame, mode, key]); // eslint-disable-line react-hooks/exhaustive-deps
  const first = React.useRef(true);
  const checkRef = React.useRef(check);
  checkRef.current = check;
  React.useLayoutEffect(() => {
    let live = true;
    let released = false;
    const release = () => {
      if (!released) {
        released = true;
        continueRender(handle);
      }
    };
    const run = () => {
      if (!live) return release();
      try {
        const bad = checkRef.current(frame);
        if (bad.length) {
          if (mode === 'report') for (const v of bad) console.warn(guardReportLine(name, frame, v));
          else cancelRender(new Error(guardMessage(name, frame, bad)));
        }
      } finally {
        release();
      }
    };
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (first.current) {
      first.current = false;
      void document.fonts.ready.then(() => {
        timer = setTimeout(run, settleMs);
      });
    } else {
      timer = setTimeout(run, 0);
    }
    return () => {
      live = false;
      if (timer !== undefined) clearTimeout(timer);
      release();
    };
  }, [handle]); // eslint-disable-line react-hooks/exhaustive-deps
  return frame;
}
