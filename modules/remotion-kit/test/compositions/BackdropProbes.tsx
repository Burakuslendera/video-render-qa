import React, { Activity, useLayoutEffect, useRef } from 'react';
import { Sequence, useCurrentFrame, useVideoConfig } from 'remotion';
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
 *    still does this for its live preview, through `packUniforms` opts.t);
 *  - 'frozen': every uniform of frame 0 (time, breathing, light) except the grain seed, which follows the frame: what a
 *    backdrop that does not advance looks like. The "time advances" check must reject it, and its frame difference is
 *    the noise floor (film grain and dither) the real backdrop has to exceed.
 */
export const BACKDROP_PROBE = { frames: 24, width: 480, height: 270, fps: 30 };
export const BACKDROP_BENCH_FRAMES = 120;
export type BackdropControl = 'none' | 'clock' | 'accumulated' | 'frozen';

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
  // plaster leaves the look unpinned: the default (marmorino) is what the plaster rows of the determinism table draw
  const sub: Record<BackdropMode, [number | undefined, number]> = { plaster: [undefined, 0], grid: [1, 2], topo: [0, 0], linen: [0, 0], glass: [2, 0], risograph: [1, 0] };
  return {
    schemaVersion: 1,
    mode,
    seed: 7,
    color: { base: { palette: [c1, c2, c3], second }, pigment: { undertone: 'clay', undertoneAmount: 0.3 } },
    texture: { p5: mode === 'risograph' ? 45 : 35, ...(sub[mode][0] === undefined ? {} : { subStyle: sub[mode][0] }), frameStyle: sub[mode][1] },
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
    else if (control === 'frozen') {
      // every uniform of frame 0 (time, breath, light drift); only the grain seed follows the frame
      const still = backdropUniforms(r, { frame: 0, fps, width, height });
      still.u_filmP[3] = u.u_filmP[3];
      Object.assign(u, still);
    } else u.u_resTime[2] = (drawn.current++ / fps) * r.motion.speed;
    rd.current!.draw(r.mode, u, { staticDither: r.film.grain.source === 'engine' });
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
export const BackdropTiming: React.FC<{ recipe: BackdropRecipeInput; specialize?: boolean }> = ({ recipe, specialize = true }) => {
  const { fps, width, height } = useVideoConfig();
  const ref = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const rd = createBackdropRenderer(ref.current!, { specialize });
    const r = resolveBackdropRecipe(recipe);
    const px = new Uint8Array(4);
    const timed = (frame: number) => {
      const t0 = performance.now();
      rd.draw(r.mode, backdropUniforms(r, { frame, fps, width, height }), { staticDither: r.film.grain.source === 'engine' });
      rd.gl.readPixels(0, 0, 1, 1, rd.gl.RGBA, rd.gl.UNSIGNED_BYTE, px);
      return performance.now() - t0;
    };
    const firstDrawMs = timed(0);
    const drawMs = [1, 2, 3, 4, 5].map(timed);
    console.log('probe:' + JSON.stringify({ mode: r.mode, specialize, adapter: rd.adapter, width, height, firstDrawMs, drawMs }));
    return () => rd.dispose();
  }, [recipe, specialize, fps, width, height]);
  return <canvas ref={ref} width={width} height={height} style={{ position: 'absolute', left: 0, top: 0, width: '100%', height: '100%' }} />;
};

/** FNV-1a (32 bit) of the RGB bytes of a top-down RGBA image: a checksum the page and the test compute the same way. */
export function fnvRgb(rgba: Uint8Array | Uint8ClampedArray): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < rgba.length; i += 4) {
    for (let k = 0; k < 3; k++) {
      h ^= rgba[i + k];
      h = Math.imul(h, 0x01000193) >>> 0;
    }
  }
  return h >>> 0;
}

/**
 * Capture path: draws the kit component and, in the same commit (the parent's layout effect runs after the child's),
 * reads the canvas back with `readPixels` and logs `probe:{fnv, width, height}` of the top-down RGB bytes. The test
 * compares it with the PNG that Remotion's frame capture produced for the same frame.
 */
export const BackdropReadback: React.FC<{ recipe: BackdropRecipeInput }> = ({ recipe }) => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();
  useLayoutEffect(() => {
    const el = document.querySelector('canvas[data-kit-backdrop]') as HTMLCanvasElement;
    const gl = el.getContext('webgl')!;
    const w = gl.drawingBufferWidth;
    const h = gl.drawingBufferHeight;
    const bottomUp = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bottomUp);
    const top = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) top.set(bottomUp.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4);
    console.log('probe:' + JSON.stringify({ frame, width, height, w, h, fnv: fnvRgb(top) }));
  }, [frame, width, height]);
  return (
    <div style={{ position: 'absolute', inset: 0, background: '#000' }}>
      <ShaderBackdrop recipe={recipe} logAdapter={false} />
    </div>
  );
};

export interface PixelCase {
  label: string;
  /** 'bands': the single-pass draw against the banded draw (`bandPixels`); 'specialize': the specialised program against the plain contract program. */
  kind: 'bands' | 'specialize';
  recipe: BackdropRecipeInput;
  frame?: number;
  /** the frame of the second draw, when it should differ (a control that must be detected) */
  frameB?: number;
  bandPixels?: number;
  /** drawing buffer size of this case (default: the composition size) */
  size?: [number, number];
}

export interface PixelOutcome {
  label: string;
  kind: PixelCase['kind'];
  /** number of channel values that differ, and the largest difference */
  diffValues: number;
  maxDiff: number;
  /** drawArrays calls of the second draw (bands: one per band) */
  drawCalls: number;
  /** the `#define` lines of the program each draw used (the renderer's own record, not a recomputation) */
  definesA: string;
  definesB: string;
  pixels: number;
}

/**
 * Pixel comparisons at a small size, one fresh context per draw pair: two renderers on one canvas, drawn one after the
 * other and read back with `readPixels`. Logs `probe:[PixelOutcome]`.
 */
export const BackdropPixels: React.FC<{ cases: PixelCase[] }> = ({ cases }) => {
  const { fps, width: compWidth, height: compHeight } = useVideoConfig();
  useLayoutEffect(() => {
    const out: PixelOutcome[] = [];
    for (const c of cases) {
      const [width, height] = c.size ?? [compWidth, compHeight];
      const read = (gl: WebGLRenderingContext) => {
        const px = new Uint8Array(width * height * 4);
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, px);
        return px;
      };
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const r = resolveBackdropRecipe(c.recipe);
      const opts = { staticDither: r.film.grain.source === 'engine' };
      const a = createBackdropRenderer(canvas);
      a.draw(r.mode, backdropUniforms(r, { frame: c.frame ?? 0, fps, width, height }), opts);
      const first = read(a.gl);
      const b = createBackdropRenderer(canvas, c.kind === 'bands' ? { bandPixels: c.bandPixels } : { specialize: false });
      let drawCalls = 0;
      const real = b.gl.drawArrays.bind(b.gl);
      b.gl.drawArrays = (...args: Parameters<WebGLRenderingContext['drawArrays']>) => {
        drawCalls++;
        real(...args);
      };
      // the two renderers share the canvas' one context: clear to a sentinel, or the pixels of the first draw would hide
      // whatever the second one failed to draw (a misplaced or missing band)
      b.gl.disable(b.gl.SCISSOR_TEST);
      b.gl.clearColor(0, 0, 0, 0);
      b.gl.clear(b.gl.COLOR_BUFFER_BIT);
      b.draw(r.mode, backdropUniforms(r, { frame: c.frameB ?? c.frame ?? 0, fps, width, height }), opts);
      b.gl.drawArrays = real;
      const second = read(b.gl);
      let diffValues = 0;
      let maxDiff = 0;
      for (let i = 0; i < first.length; i++) {
        const d = Math.abs(first[i] - second[i]);
        if (d) diffValues++;
        if (d > maxDiff) maxDiff = d;
      }
      const definesA = a.defines;
      const definesB = b.defines;
      a.dispose();
      b.dispose({ loseContext: true });
      out.push({ label: c.label, kind: c.kind, diffValues, maxDiff, drawCalls, definesA, definesB, pixels: width * height });
    }
    console.log('probe:' + JSON.stringify(out));
  }, [cases, fps, compWidth, compHeight]);
  return <div style={{ position: 'absolute', inset: 0, background: '#000' }} />;
};

/** Canvases kept alive on purpose, so the garbage collector cannot release their contexts during a scene test. */
const keep: HTMLCanvasElement[] = [];

/** The pre-fix behaviour: a backdrop that frees its programs on unmount but never releases the WebGL context. */
const LeakyBackdrop: React.FC<{ recipe: BackdropRecipeInput }> = ({ recipe }) => {
  const { fps, width, height } = useVideoConfig();
  const ref = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const el = ref.current!;
    keep.push(el);
    const rd = createBackdropRenderer(el);
    const r = resolveBackdropRecipe(recipe);
    rd.draw(r.mode, backdropUniforms(r, { frame: 0, fps, width, height }));
    return () => rd.dispose();
  }, [recipe, fps, width, height]);
  return <canvas ref={ref} width={width} height={height} style={{ position: 'absolute', left: 0, top: 0, width: '100%', height: '100%' }} />;
};

/** The kit component, with its canvas kept alive by this probe (only an explicit `loseContext` frees the context). */
const KeptBackdrop: React.FC<{ recipe: BackdropRecipeInput }> = ({ recipe }) => {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current?.querySelector('canvas');
    if (el) keep.push(el);
  }, []);
  return (
    <div ref={ref} style={{ position: 'absolute', inset: 0 }}>
      <ShaderBackdrop recipe={recipe} logAdapter={false} />
    </div>
  );
};

/**
 * `count` scenes of one frame each, one after the other (one `Sequence` per frame), every scene with its own backdrop:
 * the browser keeps at most 16 active WebGL contexts and warns "Too many active WebGL contexts" past that. 'kit' is the
 * component, 'strict' the component inside React.StrictMode (the double effect run only happens in a development
 * bundle, which the harness does not build: see `BackdropReshown` for a path that always re-runs the effects), 'leak' the
 * pre-fix behaviour (must warn).
 */
export const BackdropScenes: React.FC<{ recipe: BackdropRecipeInput; count: number; control: 'kit' | 'strict' | 'leak' }> = ({ recipe, count, control }) => {
  const Scene = control === 'leak' ? LeakyBackdrop : KeptBackdrop;
  return (
    <div style={{ position: 'absolute', inset: 0, background: '#000' }}>
      {Array.from({ length: count }, (_, i) => (
        <Sequence key={i} from={i} durationInFrames={1} layout="none">
          {control === 'strict' ? (
            <React.StrictMode>
              <Scene recipe={recipe} />
            </React.StrictMode>
          ) : (
            <Scene recipe={recipe} />
          )}
        </Sequence>
      ))}
    </div>
  );
};

/** The canvas identity in the logs of `BackdropReshown`: the number of the canvas element, in order of first sight. */
const canvasIds = new WeakMap<Element, number>();
let canvasCount = 0;
let lastCanvas: HTMLCanvasElement | null = null;

/**
 * A subtree that React hides at frame 1 and shows again at frame 2 (`Activity`): hiding runs the layout-effect cleanups
 * and showing runs the effects again, as StrictMode's simulated remount does. After every commit it logs
 * `probe:{frame, id, absent, lost, lit, prevLost}`: the identity of the canvas in the DOM (`absent` when there is none),
 * whether its context is lost, whether it holds a non-black pixel, and whether the context of the canvas seen before is lost.
 */
export const BackdropReshown: React.FC<{ recipe: BackdropRecipeInput }> = ({ recipe }) => {
  const frame = useCurrentFrame();
  useLayoutEffect(() => {
    const el = document.querySelector('canvas[data-kit-backdrop]') as HTMLCanvasElement | null;
    const prevLost = lastCanvas ? lastCanvas.getContext('webgl')!.isContextLost() : null;
    if (!el) {
      console.log('probe:' + JSON.stringify({ frame, id: 0, absent: true, lost: null, lit: false, prevLost }));
      return;
    }
    if (!canvasIds.has(el)) canvasIds.set(el, ++canvasCount);
    const gl = el.getContext('webgl')!;
    const lost = gl.isContextLost();
    let lit = false;
    if (!lost) {
      const px = new Uint8Array(el.width * el.height * 4);
      gl.readPixels(0, 0, el.width, el.height, gl.RGBA, gl.UNSIGNED_BYTE, px);
      for (let k = 0; k < px.length; k += 4) if (px[k] + px[k + 1] + px[k + 2] > 6) lit = true;
    }
    console.log('probe:' + JSON.stringify({ frame, id: canvasIds.get(el), absent: false, lost, lit, prevLost }));
    lastCanvas = el;
  });
  return (
    <div style={{ position: 'absolute', inset: 0, background: '#000' }}>
      <Activity mode={frame === 1 ? 'hidden' : 'visible'}>
        <ShaderBackdrop recipe={recipe} logAdapter={false} />
      </Activity>
    </div>
  );
};
