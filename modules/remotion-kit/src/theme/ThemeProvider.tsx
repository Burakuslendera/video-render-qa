import React, { createContext, useContext } from 'react';
import { defaultNotebookTheme } from './default.js';
import { hexToRgb } from './color.js';
import type { NotebookMode, NotebookTheme, SceneMode } from './types.js';

const ThemeCtx = createContext<NotebookTheme>(defaultNotebookTheme);

/**
 * Provides the theme to the kit components. Validation against the strict schema is not done here (the
 * validator reads the schema from disk and is for Node: `@video-render-qa/remotion-kit/validate`); run it in a
 * test or a script that loads your theme file.
 */
export const NotebookThemeProvider: React.FC<{ theme: NotebookTheme; children?: React.ReactNode }> = ({ theme, children }) => (
  <ThemeCtx.Provider value={theme}>{children}</ThemeCtx.Provider>
);
export const useNotebookTheme = (): NotebookTheme => useContext(ThemeCtx);

export function modeOf(theme: NotebookTheme, mode: SceneMode): NotebookMode {
  return theme.modes[mode];
}

/** `rgba(r,g,b,a)` from the mode's `shadowRgb`. */
export function shadowRgba(theme: NotebookTheme, mode: SceneMode, a: number): string {
  return `rgba(${theme.modes[mode].shadowRgb},${a})`;
}

export { hexToRgb };
