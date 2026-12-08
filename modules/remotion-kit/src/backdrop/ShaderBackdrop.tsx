import React, { useLayoutEffect, useMemo, useRef } from 'react';
import { cancelRender, useCurrentFrame, useVideoConfig } from 'remotion';
import { useScaleWarning } from '../surface/warnings.js';
import { resolveBackdropRecipe, type BackdropRecipe, type BackdropRecipeInput } from './recipe.js';
import { backdropUniforms } from './uniforms.js';
import { createBackdropRenderer, type BackdropRenderer } from './renderer.js';

export interface ShaderBackdropProps {
  /** Recipe v1 (see `schema/shader-backdrop-recipe.schema.json`). An invalid recipe fails the render with every error listed. */
  recipe: BackdropRecipeInput | BackdropRecipe;
  /** Print `GL_ADAPTER <renderer>` once per canvas (the line the seek-parity adapter check reads). Default true. */
  logAdapter?: boolean;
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
 * grain source; with `'generator'` the shader draws grain seeded by the recipe seed and the frame, so do not add a
 * `ScreenGrain` on top. This is a separate, optional background: the notebook surface (`NotebookGrid`, `PaperGround`)
 * does not use it.
 */
export const ShaderBackdrop: React.FC<ShaderBackdropProps> = ({ recipe, logAdapter = true, style }) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const resolved = useMemo(() => resolveBackdropRecipe(recipe), [recipe]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const renderer = useRef<BackdropRenderer | null>(null);
  useScaleWarning('ShaderBackdrop');

  useLayoutEffect(() => {
    const el = canvas.current;
    if (!el) return;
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
      renderer.current?.dispose();
      renderer.current = null;
    };
  }, [logAdapter]);

  useLayoutEffect(() => {
    const r = renderer.current;
    if (!r) return;
    try {
      r.draw(resolved.mode, backdropUniforms(resolved, { frame, fps, width, height }));
    } catch (e) {
      cancelRender(e);
    }
  }, [resolved, frame, fps, width, height]);

  return (
    <canvas
      ref={canvas}
      width={width}
      height={height}
      data-kit-backdrop={resolved.mode}
      style={{ position: 'absolute', left: 0, top: 0, width: '100%', height: '100%', display: 'block', ...style }}
    />
  );
};
