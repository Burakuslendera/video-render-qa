import React from 'react';
import { cancelRender, continueRender, delayRender, getInputProps, useCurrentFrame } from 'remotion';

/**
 * Shared runtime of the render-time guards. Every guard re-runs its check on EVERY frame (K-E1): it reads the
 * frame, holds the render with one `delayRender` per frame, and checks the DOM after the frame's layout settled
 * (and, on the first frame, after `document.fonts.ready`). A check that only ran on mount would see the first
 * frame of every render tab and nothing else.
 *
 * Modes:
 *  - `throw`: the first violating frame fails the render (`cancelRender`); the message names the guard, the frame,
 *    the elements and, when the violation carries a `fix`, how to correct it.
 *  - `report`: nothing fails; every violation is one console line `[GUARD] {json}` (the Remotion CLI forwards it
 *    to the render log, `fix` included), so a full render lists all violations.
 *
 * Mode resolution, `resolveGuardMode(mode, category)`, first match wins:
 *  1. the guard's `mode` prop (explicit; always wins);
 *  2. the input prop `guardMode` (`throw` | `report`), for a whole render;
 *  3. the category default:
 *     - `technical` (OverflowGuard, CollisionGuard, DataGuard, EdgeGuard, RouteGuard): `throw` under EVERY preset.
 *       The technical floor (clipped text, overlaps, wrong numbers) stays strict, also under `off`.
 *     - `style` (StyleGuard): follows the active lint preset. `strict` -> `throw`; `technical-only` (also the value
 *       when no preset is known) and `off` -> `report`, so a style finding does not abort the render of a user who
 *       took the kit as is. A channel or strict profile keeps strict style by running `lintPreset: 'strict'`.
 *  4. TextFloorGuard is separate (`resolveTextFloorMode`): explicit prop, else `guardMode`, else `report` under every
 *     preset (a readability floor, not a layout defect). It never follows the preset.
 *
 * The preset reaches the browser bundle two ways, first match: the input prop `lintPreset`, else the build-time
 * constant `__STYLE_KIT_LINT_PRESET__` (a bundler `DefinePlugin` value; `applyStyleKitConfig` has to define it from its
 * `lintPreset` option, which config.ts does not do yet). Unknown or invalid values count as `technical-only`.
 */
export type GuardMode = 'throw' | 'report';
/** `technical`: layout/data defects, always strict. `style`: aesthetic findings, follow the lint preset. */
export type GuardCategory = 'technical' | 'style';
export type GuardPreset = 'technical-only' | 'strict' | 'off';
export const GUARD_PREFIX = '[GUARD]';

/** Guard names (the `name` of `useFrameGuard`) whose findings are aesthetic; every other guard is technical. */
const STYLE_GUARDS: readonly string[] = ['style'];
export const guardCategoryOf = (name: string): GuardCategory => (STYLE_GUARDS.includes(name) ? 'style' : 'technical');

/** Build-time lint preset constant; defined by the bundler, absent in unit tests and plain Node. */
declare const __STYLE_KIT_LINT_PRESET__: unknown;

/** Where the resolver reads from; tests inject these. */
export interface GuardModeSources {
  inputProps?: () => unknown;
  buildPreset?: () => unknown;
}

const isMode = (m: unknown): m is GuardMode => m === 'throw' || m === 'report';
const isPreset = (p: unknown): p is GuardPreset => p === 'technical-only' || p === 'strict' || p === 'off';

/** The active lint preset as the browser bundle sees it: input prop `lintPreset`, else the build constant. */
export function resolveGuardPreset(sources: GuardModeSources = {}): GuardPreset {
  try {
    const p = ((sources.inputProps ?? getInputProps)() as { lintPreset?: unknown } | null)?.lintPreset;
    if (isPreset(p)) return p;
  } catch {
    // outside a Remotion context
  }
  try {
    const p = sources.buildPreset ? sources.buildPreset() : typeof __STYLE_KIT_LINT_PRESET__ !== 'undefined' ? __STYLE_KIT_LINT_PRESET__ : undefined;
    if (isPreset(p)) return p;
  } catch {
    // constant not defined
  }
  return 'technical-only';
}

/** Default mode of a category under a preset: technical is always `throw`; style is `throw` only under `strict`. */
export const defaultGuardMode = (category: GuardCategory, preset: GuardPreset): GuardMode => (category === 'technical' || preset === 'strict' ? 'throw' : 'report');

export function resolveGuardMode(mode?: GuardMode, category: GuardCategory = 'technical', sources: GuardModeSources = {}): GuardMode {
  if (mode) return mode;
  try {
    const m = ((sources.inputProps ?? getInputProps)() as { guardMode?: unknown } | null)?.guardMode;
    if (isMode(m)) return m;
  } catch {
    // outside a Remotion context: keep the default
  }
  return defaultGuardMode(category, category === 'technical' ? 'technical-only' : resolveGuardPreset(sources));
}

/** A violation: text for the throw message plus optional structured detail for the report. */
export type Violation = string | { msg: string; /** why it matters and how to correct it, one short sentence */ fix?: string; [k: string]: unknown };
const msgOf = (v: Violation) => (typeof v === 'string' ? v : v.msg);

/**
 * Formats the failure message of a guard (exported for tests): `NAME @frame N: what | what. Fix: how | how`.
 * Identical fixes are listed once; a violation without `fix` adds nothing.
 */
export const guardMessage = (name: string, frame: number, bad: Violation[]): string => {
  const fixes = [...new Set(bad.map((v) => (typeof v === 'string' ? undefined : v.fix)).filter((f): f is string => !!f))];
  return `${name.toUpperCase()} @frame ${frame}: ${bad.map(msgOf).join(' | ')}${fixes.length ? `. Fix: ${fixes.join(' | ')}` : ''}`;
};

/** One report line per violation (exported for tests). */
export const guardReportLine = (name: string, frame: number, v: Violation): string =>
  `${GUARD_PREFIX} ${JSON.stringify({ guard: name, frame, ...(typeof v === 'string' ? { msg: v } : v) })}`;

/**
 * Runs `check` once per frame. `deps` are extra values that re-run the check on the same frame. Returns the frame.
 * `settleMs` is the wait before the check on the first frame (after fonts); later frames check on the next task.
 * `category` selects the default mode (see `resolveGuardMode`); it defaults from the guard `name` (`style` is the only style guard).
 */
export function useFrameGuard(name: string, check: (frame: number) => Violation[], modeProp: GuardMode | undefined, deps: unknown[] = [], settleMs = 60, category: GuardCategory = guardCategoryOf(name)): number {
  const frame = useCurrentFrame();
  const mode = resolveGuardMode(modeProp, category);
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
