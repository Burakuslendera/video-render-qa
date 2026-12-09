import React, { useLayoutEffect } from 'react';
import { useVideoConfig } from 'remotion';
import { backdropUniforms, createBackdropRenderer, resolveBackdropRecipe, type BackdropRecipeInput } from '../../src/index.js';

/**
 * Split-clock probe (contract section 14). One draw is a recipe at a frame, with optional uniform overrides taken from
 * another frame of the same recipe: `textureTimeOf` holds the texture time (`u_resTime[2]`), `lightTimeOf` the light
 * time (`u_lightTime`), `allOf` every uniform (a frozen-time control). Each case draws `a` and `b` on a fresh context,
 * reads both back and logs `probe:[ClockOutcome]`. The overrides only move values the core computed; nothing is drawn
 * outside the kit renderer.
 */
export interface ClockDraw {
  recipe: BackdropRecipeInput;
  frame: number;
  textureTimeOf?: number;
  lightTimeOf?: number;
  allOf?: number;
}

export interface ClockCase {
  label: string;
  a: ClockDraw;
  b: ClockDraw;
}

export interface ClockOutcome {
  label: string;
  /** channel values (RGB and alpha) that differ, the largest difference, and the mean absolute RGB difference (0..255) */
  diffValues: number;
  maxDiff: number;
  meanAbs: number;
  /** u_resTime[2] and u_lightTime[0] of each draw as sent */
  clocks: { a: [number, number]; b: [number, number] };
}

export const BackdropClocks: React.FC<{ cases: ClockCase[] }> = ({ cases }) => {
  const { fps, width, height } = useVideoConfig();
  useLayoutEffect(() => {
    const out: ClockOutcome[] = [];
    for (const c of cases) {
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const rd = createBackdropRenderer(canvas);
      const draw = (d: ClockDraw): { px: Uint8Array; clocks: [number, number] } => {
        const r = resolveBackdropRecipe(d.recipe);
        const at = (frame: number) => backdropUniforms(r, { frame, fps, width, height });
        let u = at(d.frame);
        if (d.allOf !== undefined) u = at(d.allOf);
        if (d.textureTimeOf !== undefined) u.u_resTime[2] = at(d.textureTimeOf).u_resTime[2];
        if (d.lightTimeOf !== undefined) u.u_lightTime = at(d.lightTimeOf).u_lightTime;
        rd.draw(r.mode, u, { staticDither: r.film.grain.source === 'engine' });
        const px = new Uint8Array(width * height * 4);
        rd.gl.readPixels(0, 0, width, height, rd.gl.RGBA, rd.gl.UNSIGNED_BYTE, px);
        return { px, clocks: [u.u_resTime[2], u.u_lightTime[0]] };
      };
      const a = draw(c.a);
      const b = draw(c.b);
      let diffValues = 0;
      let maxDiff = 0;
      let sum = 0;
      for (let i = 0; i < a.px.length; i++) {
        const d = Math.abs(a.px[i] - b.px[i]);
        if (d) diffValues++;
        if (d > maxDiff) maxDiff = d;
        if (i % 4 !== 3) sum += d;
      }
      rd.dispose({ loseContext: true });
      out.push({ label: c.label, diffValues, maxDiff, meanAbs: sum / (width * height * 3), clocks: { a: a.clocks, b: b.clocks } });
    }
    console.log('probe:' + JSON.stringify(out));
  }, [cases, fps, width, height]);
  return <div style={{ position: 'absolute', inset: 0, background: '#000' }} />;
};
