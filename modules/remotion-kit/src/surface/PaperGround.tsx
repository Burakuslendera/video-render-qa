import React, { useEffect } from 'react';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';
import { surfaceSizeWarning, warnOnce } from './warnings.js';

/** Paper colour only, in world coordinates. No baked grain (see ScreenGrain). Warns when a side exceeds 4096 px (T46). */
export const PaperGround: React.FC<{ mode: SceneMode; x: number; y: number; w: number; h: number; name?: string }> = ({ mode, x, y, w, h, name = 'PaperGround' }) => {
  const md = modeOf(useNotebookTheme(), mode);
  useEffect(() => {
    const warning = surfaceSizeWarning(name, w, h);
    if (warning) warnOnce(warning);
  }, [name, w, h]);
  return <div data-kit-paper="" style={{ position: 'absolute', left: x, top: y, width: w, height: h, backgroundColor: md.paper }} />;
};
