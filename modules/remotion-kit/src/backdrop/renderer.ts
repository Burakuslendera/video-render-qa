import type { BackdropMode } from './recipe.js';
import { BACKDROP_UNIFORM_NAMES, type BackdropUniforms } from './uniforms.js';
import { BACKDROP_VERTEX_SHADER, backdropFragmentShader, backdropShaderDefines, type BackdropShaderOptions } from './shaders.js';

/**
 * WebGL 1 renderer of one backdrop canvas. `draw` is synchronous: it sets the uniforms, draws the full-screen quad and
 * returns. The context keeps its drawing buffer (`preserveDrawingBuffer`), so the frame capture after the commit reads
 * exactly what the last `draw` produced, whatever the compositor does in between.
 */
export interface BackdropRenderer {
  readonly gl: WebGLRenderingContext;
  /** The unmasked GL renderer string, or the masked one when the debug extension is not exposed. */
  readonly adapter: string;
  /**
   * Draws one frame. The program is compiled on first use for the mode and for the compile-time specialisation of this
   * frame (see `backdropShaderDefines`); `options.staticDither` selects the static-dither variant.
   */
  draw(mode: BackdropMode, uniforms: BackdropUniforms, options?: BackdropShaderOptions): void;
  /** Frees the programs and the buffer; `loseContext` also releases the WebGL context (the canvas cannot draw again). */
  dispose(options?: { loseContext?: boolean }): void;
}

export interface BackdropRendererOptions {
  /**
   * Pixels per draw call above which a frame is drawn in horizontal bands (default 1048576, the contract renderer's
   * value; the band is that many pixels tall at the drawing buffer's width). Injectable so a test can force the banded
   * path at a small size: any value makes the frame banded as soon as it has more pixels than the value.
   */
  bandPixels?: number;
  /**
   * Compile-time specialisation of the programs (contract section 13, default true). `false` compiles the plain contract
   * program of every mode (the sub-style and fluid switches stay uniforms): the image is the same, the compile is slower
   * on ANGLE/Direct3D 11. For measurements and the pixel-identity test.
   */
  specialize?: boolean;
}

export const BACKDROP_CONTEXT_ATTRIBUTES: WebGLContextAttributes = {
  alpha: false,
  antialias: false,
  depth: false,
  stencil: false,
  premultipliedAlpha: true,
  preserveDrawingBuffer: true,
  powerPreference: 'high-performance',
  failIfMajorPerformanceCaveat: false,
};

/** Pixels per draw call above which a frame is drawn in horizontal bands (the contract renderer's value). */
export const BACKDROP_BAND_PIXELS = 1048576;

/**
 * The drawing buffer is the composition size or the render fails: a browser clamps a canvas that is larger than its
 * limit (for example 8192 px or an area limit), and a clamped buffer would silently render a smaller, stretched frame.
 * Takes anything with the two size properties, so a test can pass a mocked clamp.
 */
export function assertBackdropBufferSize(gl: { drawingBufferWidth: number; drawingBufferHeight: number }, width: number, height: number): void {
  if (gl.drawingBufferWidth !== width || gl.drawingBufferHeight !== height) {
    throw new Error(
      `ShaderBackdrop: the browser gave a ${gl.drawingBufferWidth}x${gl.drawingBufferHeight} drawing buffer for the ${width}x${height} composition (a canvas size limit clamped it); the frame would be stretched, so the render stops. Render a smaller composition or at a smaller scale.`,
    );
  }
}

/** True when the canvas' WebGL context was lost (for example released by `dispose({ loseContext: true })`). */
export function backdropCanvasContextLost(canvas: HTMLCanvasElement): boolean {
  const gl = canvas.getContext('webgl') as WebGLRenderingContext | null;
  return !!gl && gl.isContextLost();
}

interface Program {
  program: WebGLProgram;
  position: number;
  uniforms: Record<string, WebGLUniformLocation | null>;
}

function compile(gl: WebGLRenderingContext, type: number, src: string, what: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error(`ShaderBackdrop: cannot create the ${what} shader (context lost?)`);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) ?? '';
    gl.deleteShader(sh);
    throw new Error(`ShaderBackdrop: the ${what} shader does not compile:\n${log}`);
  }
  return sh;
}

function adapterOf(gl: WebGLRenderingContext): string {
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const name = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  return String(name ?? 'unknown');
}

/** Creates the renderer on a canvas; throws when WebGL is not available or a shader does not compile. */
export function createBackdropRenderer(canvas: HTMLCanvasElement, rendererOptions: BackdropRendererOptions = {}): BackdropRenderer {
  const bandPixels = rendererOptions.bandPixels ?? BACKDROP_BAND_PIXELS;
  if (!(bandPixels >= 1)) throw new Error(`ShaderBackdrop: bandPixels must be at least 1, got ${bandPixels}`);
  const injectedBand = rendererOptions.bandPixels !== undefined;
  const specialize = rendererOptions.specialize !== false;
  const gl = canvas.getContext('webgl', BACKDROP_CONTEXT_ATTRIBUTES) as WebGLRenderingContext | null;
  if (!gl) throw new Error('ShaderBackdrop: WebGL is not available in this browser (check the --gl setting of the render)');
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
  const vertex = compile(gl, gl.VERTEX_SHADER, BACKDROP_VERTEX_SHADER, 'vertex');
  const adapter = adapterOf(gl);
  // one program per (mode, defines): the risograph sub-style and fluid switch, the plaster sub-style, the dither seed
  const programs = new Map<string, Program>();

  const programOf = (mode: BackdropMode, defines: string): Program => {
    const key = `${mode}|${defines}`;
    const hit = programs.get(key);
    if (hit) return hit;
    if (/Direct3D11/.test(adapter) && (mode === 'plaster' || mode === 'risograph')) {
      console.warn(
        `ShaderBackdrop: ANGLE on Direct3D 11 (${adapter}) compiles the ${mode} shader inside the browser on this frame. Measured on one laptop: plaster 3 to 11 s, risograph 2 to 35 s (the sand-flow sub-style with fluid motion the longest), per browser tab and a few times that on a slower machine, against Remotion's default timeout of 30 s (the render fails with a timeout while rendering the component initially). Raise the timeout (--timeout=120000 / timeoutInMilliseconds; for seek-parity: --remotion-arg=--timeout=120000) or render with --gl=vulkan and check the GL_ADAPTER line. See docs/SHADER_BACKDROP.md.`,
      );
    }
    const frag = compile(gl, gl.FRAGMENT_SHADER, backdropFragmentShader(mode, defines), `${mode} fragment`);
    const program = gl.createProgram();
    if (!program) throw new Error('ShaderBackdrop: cannot create a program (context lost?)');
    gl.attachShader(program, vertex);
    gl.attachShader(program, frag);
    gl.linkProgram(program);
    gl.deleteShader(frag);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`ShaderBackdrop: the ${mode} program does not link:\n${gl.getProgramInfoLog(program) ?? ''}`);
    const uniforms: Program['uniforms'] = {};
    for (const n of BACKDROP_UNIFORM_NAMES) uniforms[n] = gl.getUniformLocation(program, n);
    const p = { program, position: gl.getAttribLocation(program, 'a_position'), uniforms };
    programs.set(key, p);
    return p;
  };

  return {
    gl,
    adapter,
    draw(mode, u, options) {
      if (gl.isContextLost()) throw new Error('ShaderBackdrop: the WebGL context was lost');
      const p = programOf(mode, backdropShaderDefines(mode, u, { ...options, specialize }));
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      gl.useProgram(p.program);
      gl.bindBuffer(gl.ARRAY_BUFFER, quad);
      gl.enableVertexAttribArray(p.position);
      gl.vertexAttribPointer(p.position, 2, gl.FLOAT, false, 0, 0);
      for (const n of BACKDROP_UNIFORM_NAMES) {
        const loc = p.uniforms[n];
        if (!loc) continue; // a uniform the mode does not read is optimised out
        const v = u[n];
        if (!v) throw new Error(`ShaderBackdrop: no value for uniform ${n}`);
        if (v.length === 1) gl.uniform1f(loc, v[0]);
        else if (v.length === 2) gl.uniform2f(loc, v[0], v[1]);
        else if (v.length === 3) gl.uniform3f(loc, v[0], v[1], v[2]);
        else gl.uniform4f(loc, v[0], v[1], v[2], v[3]);
      }
      // Large targets are drawn in horizontal bands of about 1 Mpx, each finished before the next, as the contract's own
      // renderer does: one full-frame draw of a heavy mode at 4K can exceed the OS GPU watchdog (about 2 s on Windows) on
      // integrated GPUs and lose the context. Every pixel depends only on gl_FragCoord and the uniforms, so the image is
      // the same either way.
      const w = gl.drawingBufferWidth;
      const h = gl.drawingBufferHeight;
      if (w * h <= (injectedBand ? bandPixels : bandPixels * 1.5)) {
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      } else {
        const rows = Math.max(injectedBand ? 1 : 16, Math.floor(bandPixels / w));
        gl.enable(gl.SCISSOR_TEST);
        for (let y = 0; y < h; y += rows) {
          gl.scissor(0, y, w, Math.min(rows, h - y));
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          gl.finish();
        }
        gl.disable(gl.SCISSOR_TEST);
      }
    },
    dispose(options) {
      for (const p of programs.values()) gl.deleteProgram(p.program);
      programs.clear();
      gl.deleteShader(vertex);
      gl.deleteBuffer(quad);
      if (options?.loseContext) gl.getExtension('WEBGL_lose_context')?.loseContext();
    },
  };
}
