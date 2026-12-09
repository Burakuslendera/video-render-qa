import type { BackdropMode } from './recipe.js';
import { BACKDROP_UNIFORM_NAMES, type BackdropUniforms } from './uniforms.js';
import { BACKDROP_VERTEX_SHADER, backdropFragmentShader } from './shaders.js';

/**
 * WebGL 1 renderer of one backdrop canvas. `draw` is synchronous: it sets the uniforms, draws the full-screen quad and
 * returns. The context keeps its drawing buffer (`preserveDrawingBuffer`), so the frame capture after the commit reads
 * exactly what the last `draw` produced, whatever the compositor does in between.
 */
export interface BackdropRenderer {
  readonly gl: WebGLRenderingContext;
  /** The unmasked GL renderer string, or the masked one when the debug extension is not exposed. */
  readonly adapter: string;
  draw(mode: BackdropMode, uniforms: BackdropUniforms): void;
  dispose(): void;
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
const BAND_PIXELS = 1048576;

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
export function createBackdropRenderer(canvas: HTMLCanvasElement): BackdropRenderer {
  const gl = canvas.getContext('webgl', BACKDROP_CONTEXT_ATTRIBUTES) as WebGLRenderingContext | null;
  if (!gl) throw new Error('ShaderBackdrop: WebGL is not available in this browser (check the --gl setting of the render)');
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
  const vertex = compile(gl, gl.VERTEX_SHADER, BACKDROP_VERTEX_SHADER, 'vertex');
  const programs = new Map<BackdropMode, Program>();

  const programOf = (mode: BackdropMode): Program => {
    const hit = programs.get(mode);
    if (hit) return hit;
    const frag = compile(gl, gl.FRAGMENT_SHADER, backdropFragmentShader(mode), `${mode} fragment`);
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
    programs.set(mode, p);
    return p;
  };

  return {
    gl,
    adapter: adapterOf(gl),
    draw(mode, u) {
      if (gl.isContextLost()) throw new Error('ShaderBackdrop: the WebGL context was lost');
      const p = programOf(mode);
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
      if (w * h <= BAND_PIXELS * 1.5) {
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      } else {
        const rows = Math.max(16, Math.floor(BAND_PIXELS / w));
        gl.enable(gl.SCISSOR_TEST);
        for (let y = 0; y < h; y += rows) {
          gl.scissor(0, y, w, Math.min(rows, h - y));
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          gl.finish();
        }
        gl.disable(gl.SCISSOR_TEST);
      }
    },
    dispose() {
      for (const p of programs.values()) gl.deleteProgram(p.program);
      programs.clear();
      gl.deleteShader(vertex);
      gl.deleteBuffer(quad);
    },
  };
}
