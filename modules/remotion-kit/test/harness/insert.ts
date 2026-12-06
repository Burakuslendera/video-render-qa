import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { bundle } from '@remotion/bundler';
import { renderFrames, selectComposition } from '@remotion/renderer';
import { browserExecutable, getSharedBrowser } from './browser.js';
import { decodePng } from './png.js';

const kitRoot = path.resolve(import.meta.dirname, '..', '..');
export const fixtureDir = (name: string): string => path.join(kitRoot, 'test', 'fixtures', name);
const outRoot = path.join(kitRoot, '.kit-test-out');

/** Writes an 8-bit RGBA or RGB PNG (filter 0). Used to derive the "carrier without alpha" control from a fixture. */
export function encodePng(w: number, h: number, ch: 3 | 4, data: Uint8Array): Buffer {
  const rows = Buffer.alloc((w * ch + 1) * h);
  for (let y = 0; y < h; y++) {
    rows[y * (w * ch + 1)] = 0;
    Buffer.from(data.buffer, data.byteOffset + y * w * ch, w * ch).copy(rows, y * (w * ch + 1) + 1);
  }
  const chunk = (t: string, body: Buffer): Buffer => {
    const head = Buffer.alloc(8);
    head.writeUInt32BE(body.length, 0);
    head.write(t, 4, 'latin1');
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(zlib.crc32(Buffer.concat([head.subarray(4), body])), 0);
    return Buffer.concat([head, body, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = ch === 4 ? 6 : 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(rows)), chunk('IEND', Buffer.alloc(0))]);
}

let serve: Promise<string> | undefined;
/**
 * A bundle of test/compositions whose public dir holds the insert fixtures (insert-unit, insert-unit-agx) and a derived
 * `insert-unit-noalpha` (the same frames with the alpha channel dropped: a carrier without alpha), plus `jump/` and
 * `fall/body.glb` of the real-physics segments.
 */
export function getInsertBundle(): Promise<string> {
  serve ??= (async () => {
    const pub = path.join(outRoot, `insert-public-${process.pid}`);
    fs.rmSync(pub, { recursive: true, force: true });
    for (const n of ['insert-unit', 'insert-unit-agx']) fs.cpSync(fixtureDir(n), path.join(pub, n), { recursive: true });
    // the real-physics segments used by the Bridge2D3D compositions: the jump insert (PNG frames) and the fall body (glb)
    fs.cpSync(path.join(kitRoot, 'test', 'segments', 'jump', 'insert'), path.join(pub, 'jump'), { recursive: true });
    fs.mkdirSync(path.join(pub, 'fall'), { recursive: true });
    fs.copyFileSync(path.join(kitRoot, 'test', 'segments', 'fall', 'body.glb'), path.join(pub, 'fall', 'body.glb'));
    const na = path.join(pub, 'insert-unit-noalpha');
    fs.mkdirSync(na, { recursive: true });
    for (const f of fs.readdirSync(fixtureDir('insert-unit')).filter((n) => n.endsWith('.png'))) {
      const img = decodePng(fs.readFileSync(path.join(fixtureDir('insert-unit'), f)));
      const rgb = new Uint8Array(img.w * img.h * 3);
      for (let i = 0, j = 0; i < img.data.length; i += 4) {
        rgb[j++] = img.data[i];
        rgb[j++] = img.data[i + 1];
        rgb[j++] = img.data[i + 2];
      }
      fs.writeFileSync(path.join(na, f), encodePng(img.w, img.h, 3, rgb));
    }
    return bundle({
      entryPoint: path.join(kitRoot, 'test', 'compositions', 'index.ts'),
      publicDir: pub,
      webpackOverride: (config) => ({ ...config, resolve: { ...config.resolve, extensionAlias: { '.js': ['.tsx', '.ts', '.js'] } } }),
    });
  })();
  return serve;
}

let runCounter = 0;

export interface SequenceResult {
  error: string | null;
  /** decoded frames keyed by composition frame number */
  frames: Map<number, ReturnType<typeof decodePng>>;
  console: { type: string; text: string }[];
}

/** Renders composition frames [from, to] serially as PNG and decodes them. A failed render reports its message. */
export async function renderInsertFrames(id: string, from: number, to: number, inputProps: Record<string, unknown>): Promise<SequenceResult> {
  const url = await getInsertBundle();
  const puppeteerInstance = await getSharedBrowser();
  const dir = path.join(outRoot, `insert-${id}-${from}-${process.pid}-${++runCounter}`);
  const all: { type: string; text: string }[] = [];
  const frames = new Map<number, ReturnType<typeof decodePng>>();
  let error: string | null = null;
  try {
    const composition = await selectComposition({ serveUrl: url, id, inputProps, browserExecutable, puppeteerInstance });
    await renderFrames({
      composition,
      serveUrl: url,
      imageFormat: 'png',
      outputDir: dir,
      frameRange: [from, to],
      concurrency: 1,
      inputProps,
      browserExecutable,
      puppeteerInstance,
      onBrowserLog: (log) => all.push({ type: log.type, text: log.text }),
      onStart: () => undefined,
      onFrameUpdate: () => undefined,
    });
    for (const f of fs.readdirSync(dir).filter((n) => n.endsWith('.png'))) {
      frames.set(Number(/(\d+)\.png$/.exec(f)![1]), decodePng(fs.readFileSync(path.join(dir, f))));
    }
  } catch (e) {
    error = String((e as Error).message ?? e);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
  return { error, frames, console: all };
}

/**
 * Renders composition frames [from, to] serially and keeps them as files: `<dir>/f<NNNN>.png`, N = composition frame
 * (the python tools read a directory of consecutively numbered images). Returns the error message or null.
 */
export async function renderToDir(id: string, from: number, to: number, inputProps: Record<string, unknown>, dir: string): Promise<string | null> {
  const url = await getInsertBundle();
  const puppeteerInstance = await getSharedBrowser();
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  const tmp = path.join(outRoot, `seq-${id}-${from}-${process.pid}-${++runCounter}`);
  try {
    const composition = await selectComposition({ serveUrl: url, id, inputProps, browserExecutable, puppeteerInstance });
    await renderFrames({
      composition,
      serveUrl: url,
      imageFormat: 'png',
      outputDir: tmp,
      frameRange: [from, to],
      concurrency: 1,
      inputProps,
      browserExecutable,
      puppeteerInstance,
      onStart: () => undefined,
      onFrameUpdate: () => undefined,
    });
    for (const f of fs.readdirSync(tmp).filter((n) => n.endsWith('.png'))) {
      const n = Number(/(\d+)\.png$/.exec(f)![1]);
      fs.renameSync(path.join(tmp, f), path.join(dir, `f${String(n).padStart(4, '0')}.png`));
    }
    return null;
  } catch (e) {
    return String((e as Error).message ?? e);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}
