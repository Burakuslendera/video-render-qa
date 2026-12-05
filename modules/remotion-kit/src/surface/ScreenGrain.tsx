import React, { useMemo } from 'react';
import { modeOf, useNotebookTheme } from '../theme/ThemeProvider.js';
import type { SceneMode } from '../theme/types.js';
import { grainTile } from './noise.js';
import { useScaleWarning } from './warnings.js';

/**
 * One fixed SCREEN-space grain overlay: a static tile, so the temporal change is zero (T12). Never bake grain
 * into camera-moving layers: it shimmers. Amplitude, blend and base grey come from the theme mode; the blend
 * decides how mid-tone fills react (soft-light keeps them from turning sandy).
 */
export const ScreenGrain: React.FC<{ mode: SceneMode; amp?: number; seed?: number }> = ({ mode, amp, seed = 77 }) => {
  const md = modeOf(useNotebookTheme(), mode);
  const a = amp ?? md.grain;
  const base = md.grainBase;
  useScaleWarning('ScreenGrain');
  const url = useMemo(() => (a > 0 ? grainTile(base, a, seed).url : null), [a, base, seed]);
  if (!url) return null;
  return (
    <div
      data-kit-grain=""
      style={{
        position: 'absolute',
        inset: 0,
        pointerEvents: 'none',
        backgroundImage: `url(${url})`,
        backgroundSize: '1024px 1024px',
        mixBlendMode: md.grainBlend,
      }}
    />
  );
};
