/**
 * Manifest of a Blender insert (`insert.json`, written by blender/insert_export.py) and the contract it must meet.
 * Pure TypeScript, no Remotion imports: the same checks run in Node tests and in the browser.
 * The pinned values mirror schema/insert-contract.json (a test keeps them equal) and the python tool `insert-check`.
 */

export const INSERT_SCHEMA = 'insert3d/1';

/** The values every insert must carry: engine, determinism and the colour path (Standard view, no look, sRGB). */
export const INSERT_PINNED = {
  alpha: 'straight',
  fileFormat: 'PNG',
  colorMode: 'RGBA',
  colorDepth: 8,
  filmTransparent: true,
  engine: 'CYCLES',
  device: 'CPU',
  samples: 32,
  seed: 7,
  adaptiveSampling: false,
  animatedSeed: false,
  denoise: false,
  dither: 0,
  temporalBlurOff: true,
  outputColorManagement: 'FOLLOW_SCENE',
  viewTransform: 'Standard',
  look: 'None',
  exposure: 0,
  gamma: 1,
  curveMapping: false,
  displayDevice: 'sRGB',
} as const;

export const INSERT_FRAME_NAME = { framePrefix: 'f', frameDigits: 3, frameExtension: '.png' } as const;

export type InsertPinned = { -readonly [K in keyof typeof INSERT_PINNED]: (typeof INSERT_PINNED)[K] };

export interface InsertCoverageFrame {
  /** share of pixels with alpha > 0 (information only) */
  alphaShare: number;
  /** [x0, y0, x1, y1] of those pixels, y down; null when the frame is empty */
  bboxPx: [number, number, number, number] | null;
}

export interface InsertManifest extends InsertPinned {
  schema: typeof INSERT_SCHEMA;
  fps: number;
  frames: number;
  width: number;
  height: number;
  framePrefix: string;
  frameDigits: number;
  frameExtension: string;
  blender: { version: string; buildDate?: string; buildHash?: string };
  coverage?: { perFrame: InsertCoverageFrame[]; maxShare: number; meanShare: number };
  note?: string;
}

export interface InsertContext {
  /** frame rate of the composition */
  fps: number;
  /** frames the insert is shown for (the enclosing Sequence's durationInFrames) */
  durationInFrames: number;
  /** pinned Blender version; a different one is returned as a warning, never as a problem */
  expectBlender?: string;
}

const wholePositive = (v: unknown): boolean => typeof v === 'number' && Number.isInteger(v) && v > 0;

/** Problems that stop a render. An empty list means the manifest meets the contract for this composition. */
export function insertProblems(manifest: unknown, ctx: InsertContext): string[] {
  if (manifest === undefined || manifest === null || typeof manifest !== 'object') {
    return ['the insert has no manifest (insert.json); a clip without one is refused'];
  }
  const m = manifest as Record<string, unknown>;
  const bad: string[] = [];
  if (m.schema !== INSERT_SCHEMA) bad.push(`schema ${JSON.stringify(m.schema)}, expected ${INSERT_SCHEMA}`);
  for (const [k, want] of Object.entries({ ...INSERT_PINNED, ...INSERT_FRAME_NAME })) {
    if (!(k in m)) bad.push(`missing field ${k}`);
    else if (m[k] !== want) bad.push(`${k} is ${JSON.stringify(m[k])}, the contract pins ${JSON.stringify(want)}`);
  }
  for (const k of ['fps', 'frames', 'width', 'height']) {
    if (!wholePositive(m[k])) bad.push(`${k} ${JSON.stringify(m[k])} is not a positive whole number`);
  }
  const ver = (m.blender as { version?: unknown } | undefined)?.version;
  if (typeof ver !== 'string' || ver === '') bad.push('blender.version is missing');
  if (bad.length) return bad;
  if (m.fps !== ctx.fps) bad.push(`manifest fps ${String(m.fps)} differs from the composition fps ${ctx.fps}`);
  if (m.frames !== ctx.durationInFrames) {
    bad.push(`manifest frame count ${String(m.frames)} differs from durationInFrames ${ctx.durationInFrames}`);
  }
  return bad;
}

/** Warnings that do not stop a render (the pinned Blender build is chosen outside the kit). */
export function insertWarnings(manifest: InsertManifest, ctx: InsertContext): string[] {
  const out: string[] = [];
  if (ctx.expectBlender && manifest.blender.version !== ctx.expectBlender) {
    out.push(`Blender ${manifest.blender.version} differs from the pinned build ${ctx.expectBlender}`);
  }
  return out;
}

/** File name of insert frame i (counted from 0). */
export function insertFrameName(m: Pick<InsertManifest, 'framePrefix' | 'frameDigits' | 'frameExtension'>, i: number): string {
  return `${m.framePrefix}${String(i).padStart(m.frameDigits, '0')}${m.frameExtension}`;
}

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

/**
 * Problems of a frame file found in its first 26 bytes (signature, IHDR chunk, bit depth, colour type). The contract is
 * 8-bit colour type 6 (RGBA, straight alpha): a manifest that says RGBA does not make an RGB or 16-bit file one, so the
 * render reads the file itself. The image size is compared elsewhere (against the decoded picture).
 */
export function pngHeaderProblems(head: Uint8Array, frame: number): string[] {
  const name = `frame ${frame}`;
  if (head.length < 26 || PNG_SIGNATURE.some((b, i) => head[i] !== b) || String.fromCharCode(...head.subarray(12, 16)) !== 'IHDR') {
    return [`${name} is not a PNG file`];
  }
  const out: string[] = [];
  if (head[24] !== 8) out.push(`${name}: bit depth ${head[24]}, the contract pins 8`);
  if (head[25] !== 6) out.push(`${name}: PNG colour type ${head[25]} has no straight alpha channel (RGBA is 6)`);
  return out;
}
