import * as THREE from 'three';
import { hexToRgb } from '../theme/color.js';

/**
 * Materials for the paper-depth stage. Every colour is read from the theme and written raw: the paper and shadow
 * shaders output the token value itself (no lights, no tone mapping, no colour-space conversion), and the helper
 * materials for toon bodies and ink lines set `toneMapped = false` (X6), so a theme colour on a 3D surface equals the
 * theme colour on screen.
 */
const v3 = (hex: string): THREE.Vector3 => {
  const [r, g, b] = hexToRgb(hex);
  return new THREE.Vector3(r / 255, g / 255, b / 255);
};

/** light comes from the upper left of the page (the side opposite a stepped card shadow, which falls down-right); three coords (y up) */
export const LIGHT_XY = new THREE.Vector2(-0.45, 0.89).normalize();
/** shadow shift per px of height (page px, y down), penumbra growth and base alpha */
export const SH = { dx: 0.3, dy: 0.55, w0: 2.0, wk: 0.42, alpha: 0.2 };

const PAPER_V = `varying vec3 vN; varying vec3 vW;
void main(){ vN = normalize(mat3(modelMatrix) * normal); vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;

/** flat paper: top faces keep the exact token colour; edges are shaded by their facing to the light (no gradients) */
const PAPER_F = `uniform vec3 uC; uniform vec2 uL; varying vec3 vN; varying vec3 vW;
void main(){
  vec3 n = normalize(vN);
  float s = n.z > 0.5 ? 1.0 : (n.z < -0.5 ? 0.6 : 0.80 + 0.13 * dot(normalize(n.xy + 1e-5), uL));
  gl_FragColor = vec4(uC * s, 1.0);
}`;

export function paperMat(hex: string): THREE.ShaderMaterial {
  const m = new THREE.ShaderMaterial({
    uniforms: { uC: { value: v3(hex) }, uL: { value: LIGHT_XY } },
    vertexShader: PAPER_V,
    fragmentShader: PAPER_F,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  m.toneMapped = false;
  return m;
}

/** invisible depth-only occluder (the page around a recess) */
export const occluderMat = (): THREE.MeshBasicMaterial => new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true, toneMapped: false });

/**
 * Soft shadow receiver (analytic, no blur filter): a flat surface at height uZ, shadowed by up to 4 chamfered rect
 * casters (page coords x0,y0,x1,y1 + top height + chamfer). The shadow footprint is the caster shifted by h*(dx,dy),
 * its edge is a smoothstep ramp whose width grows with h (area light penumbra). `uOpening` = 1 turns caster 0 into
 * the OPENING of a recess: the floor is lit only through the opening (the page around it casts the shadow).
 */
const SHADOW_F = `uniform vec3 uS; uniform float uZ; uniform vec4 uR[4]; uniform vec2 uH[4]; uniform int uN; uniform float uA; uniform float uOpening;
uniform vec3 uBase; uniform float uHasBase; uniform vec2 uL;
varying vec3 vN; varying vec3 vW;
float ramp(float d, float w){ return smoothstep(0.0, 1.0, clamp(0.5 + d / w, 0.0, 1.0)); }
float cover(vec2 p, vec4 r, float h, float ch){
  vec2 o = vec2(${SH.dx.toFixed(3)}, ${SH.dy.toFixed(3)}) * h; float w = ${SH.w0.toFixed(3)} + ${SH.wk.toFixed(3)} * h;
  float x0 = r.x + o.x, y0 = r.y + o.y, x1 = r.z + o.x, y1 = r.w + o.y;
  float c = ramp(p.x - x0, w) * ramp(x1 - p.x, w) * ramp(p.y - y0, w) * ramp(y1 - p.y, w);
  if (ch > 0.0) c *= ramp(((x1 - p.x) + (p.y - y0) - ch) * 0.7071, w);
  return c;
}
void main(){
  vec2 p = vec2(vW.x, -vW.y);
  float sh = 0.0;
  for (int i = 0; i < 4; i++) {
    if (i >= uN) break;
    float h = uH[i].x - uZ;
    if (uOpening > 0.5 && i == 0) { sh = max(sh, 1.0 - cover(p, uR[0], max(h, 0.0), 0.0)); continue; }
    if (h <= 0.0) continue;
    sh = max(sh, cover(p, uR[i], h, uH[i].y) * (1.0 - min(h, 300.0) / 600.0));
  }
  float a = sh * uA;
  if (uHasBase > 0.5) { gl_FragColor = vec4(mix(uBase, uS, a), 1.0); }
  else { gl_FragColor = vec4(uS * a, a); }
}`;

export interface Caster {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  z: number;
  ch?: number;
}

/** shadow layer at height z. `shadowRgb` = "r,g,b" (theme mode). base: opaque surface colour (floor) or undefined = transparent shadow-only overlay */
export function shadowMat(shadowRgb: string, base?: string): THREE.ShaderMaterial {
  const m = new THREE.ShaderMaterial({
    uniforms: {
      uS: { value: new THREE.Vector3(...(shadowRgb.split(',').map((v) => Number(v) / 255) as [number, number, number])) },
      uZ: { value: 0 },
      uR: { value: [0, 1, 2, 3].map(() => new THREE.Vector4()) },
      uH: { value: [0, 1, 2, 3].map(() => new THREE.Vector2()) },
      uN: { value: 0 },
      uA: { value: SH.alpha },
      uOpening: { value: 0 },
      uBase: { value: base ? v3(base) : new THREE.Vector3() },
      uHasBase: { value: base ? 1 : 0 },
      uL: { value: LIGHT_XY },
    },
    vertexShader: PAPER_V,
    fragmentShader: SHADOW_F,
    transparent: !base,
    depthWrite: !!base,
  });
  m.toneMapped = false;
  return m;
}

export function setCasters(m: THREE.ShaderMaterial, z: number, cs: Caster[], opts: { opening?: boolean; alpha?: number } = {}): void {
  m.uniforms.uZ.value = z;
  m.uniforms.uN.value = Math.min(4, cs.length);
  cs.slice(0, 4).forEach((c, i) => {
    (m.uniforms.uR.value as THREE.Vector4[])[i].set(c.x0, c.y0, c.x1, c.y1);
    (m.uniforms.uH.value as THREE.Vector2[])[i].set(c.z, c.ch ?? 0);
  });
  m.uniforms.uOpening.value = opts.opening ? 1 : 0;
  m.uniforms.uA.value = opts.alpha ?? SH.alpha;
}

/** Unlit flat colour: the token value on screen. */
export const flatMaterial = (color: string): THREE.MeshBasicMaterial => new THREE.MeshBasicMaterial({ color, toneMapped: false });

/** Ink line material: the token value on screen. */
export const inkLineMaterial = (color: string): THREE.LineBasicMaterial => new THREE.LineBasicMaterial({ color, toneMapped: false });

/**
 * Toon body: a `steps`-level ramp (a RedFormat data texture) on a MeshToonMaterial. `toneMapped = false` keeps the
 * theme colour from being shifted by a tone-mapping curve. The ramp's brightest level is 1, so a fully lit face under
 * light of intensity PI (three.js physical units) shows the token colour itself.
 */
export function toonMaterial(color: string, steps = 3): THREE.MeshToonMaterial {
  const n = Math.max(2, Math.round(steps));
  const data = new Uint8Array(n);
  for (let i = 0; i < n; i++) data[i] = Math.round(((i + 1) / n) * 255);
  const ramp = new THREE.DataTexture(data, n, 1, THREE.RedFormat);
  ramp.minFilter = THREE.NearestFilter;
  ramp.magFilter = THREE.NearestFilter;
  ramp.needsUpdate = true;
  return new THREE.MeshToonMaterial({ color, gradientMap: ramp, toneMapped: false });
}
