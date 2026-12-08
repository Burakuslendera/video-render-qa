import React, { useLayoutEffect, useRef } from 'react';
import { useCurrentFrame, useVideoConfig } from 'remotion';
import {
  ShaderBackdrop,
  backdropUniforms,
  createBackdropRenderer,
  resolveBackdropRecipe,
  type BackdropMode,
  type BackdropRecipeInput,
  type BackdropRenderer,
} from '../../src/index.js';

/**
 * ShaderBackdrop probes. `BackdropProbe` renders the kit component (control 'none') or one of two negative controls
 * that re-create how the source generator tool drove its shader, so the determinism test can show that it detects them:
 *  - 'clock': the grain seed read from the page clock (the tool fed `now / 1000` to its noise);
 *  - 'accumulated': the time is advanced by one frame step per drawn frame (the tool's `time += dt * speed`), so a
 *    frame depends on how many frames this tab drew before it, that is on the render start frame (the generator UI
 *    still does this for its live preview, through `packUniforms` opts.t).
 */
export const BACKDROP_PROBE = { frames: 24, width: 480, height: 270, fps: 30 };
export const BACKDROP_BENCH_FRAMES = 120;
export type BackdropControl = 'none' | 'clock' | 'accumulated';

/**
 * Probe recipe per mode (contract v1 recipe): colours of one built-in look per mode, every look feature on (gobo, dust,
 * breath, halation, a moving rig light), shader grain on by default so the grain seed is exercised too.
 */
export function probeRecipe(mode: BackdropMode, grain: 'engine' | 'generator' = 'generator'): BackdropRecipeInput {
  const palette: Record<BackdropMode, [string, string, string, string]> = {
    plaster: ['#1a3650', '#3b6688', '#719cbb', '#4a6f8a'],
    grid: ['#efece4', '#6d8299', '#b85c52', '#6d8299'],
    topo: ['#e7e0d2', '#4a4338', '#d6cbb8', '#4a4338'],
    linen: ['#b5aa9a', '#d6cdc0', '#ebe3d7', '#8f8474'],
    glass: ['#152c42', '#2f5778', '#6d99ba', '#3d6b8c'],
    risograph: ['#e8e4d6', '#1c46b4', '#2a3c9a', '#c2405a'],
  };
  const [c1, c2, c3, second] = palette[mode];
  const sub: Record<BackdropMode, [number, number]> = { plaster: [0, 0], grid: [1, 2], topo: [0, 0], linen: [0, 0], glass: [2, 0], risograph: [1, 0] };
  return {
    schemaVersion: 1,
    mode,
    seed: 7,
    color: { base: { palette: [c1, c2, c3], second }, pigment: { undertone: 'clay', undertoneAmount: 0.3 } },
    texture: { p5: mode === 'risograph' ? 45 : 35, subStyle: sub[mode][0], frameStyle: sub[mode][1] },
    light: { rig: 'dual', anchor: null, gobo: { type: 'leaf', strength: 0.5 }, dust: true },
    film: { stock: '16mm', grain: { amount: 0.4, source: grain }, halation: 0.3 },
    motion: { speed: 0.6, breath: { enabled: true, amount: 0.1, periodSec: 3 } },
  };
}

const ControlCanvas: React.FC<{ recipe: BackdropRecipeInput; control: Exclude<BackdropControl, 'none'> }> = ({ recipe, control }) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const ref = useRef<HTMLCanvasElement>(null);
  const rd = useRef<BackdropRenderer | null>(null);
  const drawn = useRef(0);
  useLayoutEffect(() => {
    rd.current = createBackdropRenderer(ref.current!);
    return () => rd.current?.dispose();
  }, []);
  useLayoutEffect(() => {
    const r = resolveBackdropRecipe(recipe);
    const u = backdropUniforms(r, { frame, fps, width, height });
    if (control === 'clock') u.u_filmP[3] = (performance.now() % 1000) / 1000;
    else u.u_resTime[2] = (drawn.current++ / fps) * r.motion.speed;
    rd.current!.draw(r.mode, u);
  }, [recipe, control, frame, fps, width, height]);
  return <canvas ref={ref} width={width} height={height} style={{ position: 'absolute', left: 0, top: 0, width: '100%', height: '100%' }} />;
};

export const BackdropProbe: React.FC<{ recipe: BackdropRecipeInput; control: BackdropControl }> = ({ recipe, control }) => (
  <div style={{ position: 'absolute', inset: 0, background: '#000' }}>
    {control === 'none' ? <ShaderBackdrop recipe={recipe} /> : <ControlCanvas recipe={recipe} control={control} />}
  </div>
);

/**
 * Compile and draw timing of one mode, for the render-cost note: logs `probe:{mode, adapter, firstDrawMs, drawMs[]}`.
 * The first draw includes the shader compile and link (programs are built lazily); `readPixels` of one pixel makes
 * every timed draw finish on the GPU before the clock is read. Measurement only: the clock never reaches a pixel.
 */
export const BackdropTiming: React.FC<{ recipe: BackdropRecipeInput }> = ({ recipe }) => {
  const { fps, width, height } = useVideoConfig();
  const ref = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const rd = createBackdropRenderer(ref.current!);
    const r = resolveBackdropRecipe(recipe);
    const px = new Uint8Array(4);
    const timed = (frame: number) => {
      const t0 = performance.now();
      rd.draw(r.mode, backdropUniforms(r, { frame, fps, width, height }));
      rd.gl.readPixels(0, 0, 1, 1, rd.gl.RGBA, rd.gl.UNSIGNED_BYTE, px);
      return performance.now() - t0;
    };
    const firstDrawMs = timed(0);
    const drawMs = [1, 2, 3, 4, 5].map(timed);
    console.log('probe:' + JSON.stringify({ mode: r.mode, adapter: rd.adapter, width, height, firstDrawMs, drawMs }));
    return () => rd.dispose();
  }, [recipe, fps, width, height]);
  return <canvas ref={ref} width={width} height={height} style={{ position: 'absolute', left: 0, top: 0, width: '100%', height: '100%' }} />;
};
