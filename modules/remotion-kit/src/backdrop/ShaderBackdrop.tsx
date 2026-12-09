import React, { useLayoutEffect, useMemo, useRef } from 'react';
import { cancelRender, useCurrentFrame, useVideoConfig } from 'remotion';
import { useScaleWarning } from '../surface/warnings.js';
import { resolveBackdropRecipe, type BackdropRecipe, type BackdropRecipeInput } from './recipe.js';
import { backdropUniforms } from './uniforms.js';
import { assertBackdropBufferSize, createBackdropRenderer, type BackdropRenderer } from './renderer.js';

export interface ShaderBackdropProps {
  /** Recipe v1 (see `schema/shader-backdrop-recipe.schema.json`). An invalid recipe fails the render with every error listed. */
  recipe: BackdropRecipeInput | BackdropRecipe;
  /** Print `GL_ADAPTER <renderer>` once per canvas (the line the seek-parity adapter check reads). Default true. */
  logAdapter?: boolean;
  /** Style of the element that holds the canvas (the canvas fills it; default: the whole frame, absolutely positioned). */
  style?: React.CSSProperties;
}

/**
 * Full-frame procedural background drawn by a WebGL fragment shader. The image is a pure function of
 * (recipe, frame, fps, width, height): time is frame / fps * speed, the light drift and the
 * breathing light are functions of that time, there is no pointer input and no clock. Each frame is drawn synchronously
 * in a layout effect, before Remotion's frame capture; the canvas keeps its drawing buffer, so the capture reads that
 * frame. The canvas buffer is the composition size.
 *
 * Grain: with `grain.source: 'engine'` (default) the shader draws no film grain and the kit `ScreenGrain` is the only
 * grain source, and its 1/255 dither is seeded by the recipe seed only (a fixed pattern, no temporal noise of its own,
 * `STATIC_DITHER` of contract section 13); with `'generator'` the shader draws grain seeded by the recipe seed and the
 * frame (the dither follows the frame too), so do not add a `ScreenGrain` on top. This is a separate, optional
 * background; it is the scene ground of the channel (the old notebook surface components were removed on 2026-12-09).
 *
 * The capture path: the canvas keeps its drawing buffer (`preserveDrawingBuffer`) and the draw happens in a layout
 * effect. Both are defensive: with Remotion 4.0.547 the frame is captured only after the commit, and a test compares the
 * captured PNG with `readPixels` of the same frame. The drawing buffer must be the composition size: a browser that
 * clamps a large canvas makes the render fail (`cancelRender`) instead of stretching a smaller frame.
 *
 * The canvas is created and removed by the effect (inside a host element), not by React's markup: when the effect is
 * cleaned up its WebGL context is released (`WEBGL_lose_context`), so a video of many scenes stays under the browser's
 * limit of active contexts. A lost context cannot be revived, so an effect that runs again (React StrictMode's
 * simulated remount, a hidden then shown subtree) starts with a new canvas.
 */
export const ShaderBackdrop: React.FC<ShaderBackdropProps> = ({ recipe, logAdapter = true, style }) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const resolved = useMemo(() => resolveBackdropRecipe(recipe), [recipe]);
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const renderer = useRef<BackdropRenderer | null>(null);
  const size = useRef({ width, height });
  size.current = { width, height };
  const staticDither = resolved.film.grain.source === 'engine';
  useScaleWarning('ShaderBackdrop');

  useLayoutEffect(() => {
    const parent = host.current;
    if (!parent) return;
    const el = document.createElement('canvas');
    el.width = size.current.width;
    el.height = size.current.height;
    Object.assign(el.style, { position: 'absolute', left: '0', top: '0', width: '100%', height: '100%', display: 'block' });
    parent.appendChild(el);
    canvas.current = el;
    const onLost = (e: Event) => {
      e.preventDefault();
      cancelRender(new Error('ShaderBackdrop: the WebGL context was lost during the render'));
    };
    el.addEventListener('webglcontextlost', onLost);
    try {
      renderer.current = createBackdropRenderer(el);
      if (logAdapter) console.log(`GL_ADAPTER ${renderer.current.adapter}`);
    } catch (e) {
      cancelRender(e);
    }
    return () => {
      el.removeEventListener('webglcontextlost', onLost);
      renderer.current?.dispose({ loseContext: true });
      renderer.current = null;
      canvas.current = null;
      el.remove();
    };
  }, [logAdapter]);

  // the canvas follows the composition size (a changed attribute clears the buffer; the draw below runs again)
  useLayoutEffect(() => {
    const el = canvas.current;
    if (el && (el.width !== width || el.height !== height)) {
      el.width = width;
      el.height = height;
    }
  }, [width, height, logAdapter]);

  useLayoutEffect(() => {
    const r = renderer.current;
    const el = canvas.current;
    if (!r || !el) return;
    try {
      el.setAttribute('data-kit-backdrop', resolved.mode);
      assertBackdropBufferSize(r.gl, width, height);
      r.draw(resolved.mode, backdropUniforms(resolved, { frame, fps, width, height }), { staticDither });
    } catch (e) {
      cancelRender(e);
    }
  }, [resolved, frame, fps, width, height, staticDither, logAdapter]);

  return <div ref={host} style={{ position: 'absolute', left: 0, top: 0, width: '100%', height: '100%', display: 'block', ...style }} />;
};
