import fs from 'node:fs';
import path from 'node:path';
import net from 'node:net';
import { execFileSync } from 'node:child_process';
import { bundle } from '@remotion/bundler';
import { openBrowser, renderFrames, renderStill, selectComposition, type ChromiumOptions } from '@remotion/renderer';

/**
 * Browser harness for tests that need a real Chrome: bundles test/compositions once per process and renders
 * stills or frame ranges of a composition. Set KIT_BROWSER_EXECUTABLE to a chrome-headless-shell to enable.
 */
export const browserExecutable = process.env.KIT_BROWSER_EXECUTABLE;
export const browserSkip: string | false = browserExecutable ? false : 'KIT_BROWSER_EXECUTABLE is not set (path of a chrome-headless-shell for Remotion)';

/**
 * A free TCP port (the OS picks it). Remotion serves the bundle on a port of its own choosing starting at 3000, so two
 * test processes at once (auditors, other branches) collide there (`ERR_CONNECTION_RESET`); every render here passes
 * its own free port instead.
 */
export function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address() as net.AddressInfo;
      srv.close(() => resolve(port));
    });
  });
}

/** Synchronous `freePort` for tests that spawn the CLI (`--port=`). */
export function freePortSync(): number {
  const code = "const s=require('net').createServer();s.listen(0,'127.0.0.1',()=>{console.log(s.address().port);s.close();});";
  return Number(execFileSync(process.execPath, ['-e', code], { encoding: 'utf8' }).trim());
}

const kitRoot = path.resolve(import.meta.dirname, '..', '..');
let serveUrl: Promise<string> | undefined;

export function getBundle(): Promise<string> {
  serveUrl ??= bundle({
    entryPoint: path.join(kitRoot, 'test', 'compositions', 'index.ts'),
    webpackOverride: (config) => ({
      ...config,
      resolve: { ...config.resolve, extensionAlias: { '.js': ['.tsx', '.ts', '.js'] } },
    }),
  });
  return serveUrl;
}

export interface ProbeResult {
  /** console.log lines written by the composition (prefix `probe:` stripped) */
  logs: string[];
  /** every console line (type + text), warnings included */
  console: { type: string; text: string }[];
  png: Buffer;
}

/** Renders one frame of a test composition. Rejects with the composition's thrown error message. */
async function renderFrameOnce(id: string, frame: number, inputProps: Record<string, unknown> = {}, scale = 1, shared = false, opts: { chromiumOptions?: ChromiumOptions; timeoutInMilliseconds?: number } = {}): Promise<ProbeResult> {
  const { chromiumOptions, timeoutInMilliseconds } = opts;
  const url = await getBundle();
  const puppeteerInstance = shared ? await getSharedBrowser() : undefined;
  const port = await freePort();
  const composition = await selectComposition({ serveUrl: url, id, inputProps, browserExecutable, puppeteerInstance, port, chromiumOptions, timeoutInMilliseconds });
  const logs: string[] = [];
  const all: { type: string; text: string }[] = [];
  const dir = path.join(kitRoot, '.kit-test-out');
  fs.mkdirSync(dir, { recursive: true });
  const output = path.join(dir, `${id}-${frame}-${process.pid}.png`);
  await renderStill({
    composition,
    serveUrl: url,
    frame,
    output,
    inputProps,
    browserExecutable,
    puppeteerInstance,
    port,
    scale,
    chromiumOptions,
    timeoutInMilliseconds,
    onBrowserLog: (log) => {
      all.push({ type: log.type, text: log.text });
      if (log.text.startsWith('probe:')) logs.push(log.text.slice('probe:'.length));
    },
  });
  const png = fs.readFileSync(output);
  fs.rmSync(output, { force: true });
  return { logs, console: all, png };
}

/** Parses the JSON payloads of `probe:` log lines. */
export const probeJson = (logs: string[]): any[] => logs.map((l) => JSON.parse(l));

/**
 * Renders frames [from, to] of a composition into a PNG sequence in `dir` (element-N.png, N = frame number),
 * serially (concurrency 1). Used for tool runs and hash checks. `opts.chromiumOptions` (for example a `gl` value) applies to
 * the composition selection and the render, `opts.timeoutInMilliseconds` to both as well (Remotion default 30000); default:
 * neither, as in every other harness call.
 */
export async function renderSequence(
  id: string,
  dir: string,
  from: number,
  to: number,
  inputProps: Record<string, unknown> = {},
  opts: { chromiumOptions?: ChromiumOptions; timeoutInMilliseconds?: number } = {},
): Promise<string[]> {
  const { chromiumOptions, timeoutInMilliseconds } = opts;
  const url = await getBundle();
  fs.rmSync(dir, { recursive: true, force: true });
  const port = await freePort();
  const composition = await selectComposition({ serveUrl: url, id, inputProps, browserExecutable, port, chromiumOptions, timeoutInMilliseconds });
  await renderFrames({
    composition,
    serveUrl: url,
    imageFormat: 'png',
    outputDir: dir,
    frameRange: [from, to],
    concurrency: 1,
    inputProps,
    browserExecutable,
    port,
    chromiumOptions,
    timeoutInMilliseconds,
    onStart: () => undefined,
    onFrameUpdate: () => undefined,
  });
  return fs.readdirSync(dir).filter((f) => f.endsWith('.png')).sort().map((f) => path.join(dir, f));
}

/**
 * Renders one frame; retries once when the browser page crashes (observed rarely after many renders in one process).
 * `opts.chromiumOptions` (a `gl` value, flags) and `opts.timeoutInMilliseconds` apply to the composition selection and the
 * render; default: neither, as in every other harness call.
 */
export async function renderFrame(id: string, frame: number, inputProps: Record<string, unknown> = {}, scale = 1, opts: { chromiumOptions?: ChromiumOptions; timeoutInMilliseconds?: number } = {}): Promise<ProbeResult> {
  try {
    return await renderFrameOnce(id, frame, inputProps, scale, false, opts);
  } catch (e) {
    if (!String((e as Error).message).includes('Page crashed')) throw e;
    return renderFrameOnce(id, frame, inputProps, scale, false, opts);
  }
}

/**
 * Same as `renderFrame`, in the shared browser (no launch per still): for tests that render dozens of frames. The
 * caller closes the browser once with `closeSharedBrowser()` in an `after` hook.
 */
export async function renderFrameShared(id: string, frame: number, inputProps: Record<string, unknown> = {}): Promise<ProbeResult> {
  try {
    return await renderFrameOnce(id, frame, inputProps, 1, true);
  } catch (e) {
    if (!String((e as Error).message).includes('Page crashed')) throw e;
    return renderFrameOnce(id, frame, inputProps, 1, true);
  }
}

type SharedBrowser = Awaited<ReturnType<typeof openBrowser>>;
let shared: Promise<SharedBrowser> | undefined;
/** One browser for many short renders (a render per launch costs seconds). Close it with closeSharedBrowser(). */
export function getSharedBrowser(): Promise<SharedBrowser> {
  shared ??= openBrowser('chrome', { browserExecutable });
  return shared;
}
export async function closeSharedBrowser(): Promise<void> {
  if (!shared) return;
  const b = await shared;
  shared = undefined;
  await b.close({ silent: true });
}

export interface RangeOutcome {
  /** message of the error that stopped the render, or null when every frame rendered */
  error: string | null;
  console: { type: string; text: string }[];
  /** parsed `[GUARD] {...}` lines of the report mode */
  guardLines: Array<Record<string, any>>;
}

/**
 * Renders frames [from, to] serially (no image output) in the shared browser and reports how it ended: the error
 * message of a failed render (a guard in throw mode) and every console line, guard report lines parsed.
 */
export async function renderRange(
  id: string,
  from: number,
  to: number,
  inputProps: Record<string, unknown> = {},
  opts: { chromiumOptions?: ChromiumOptions; timeoutInMilliseconds?: number } = {},
): Promise<RangeOutcome> {
  const { chromiumOptions, timeoutInMilliseconds } = opts;
  const url = await getBundle();
  // the shared browser has the default launch flags; a `gl` value or flags are launch arguments, so they get their own browser
  const own = chromiumOptions ? await openBrowser('chrome', { browserExecutable, chromiumOptions }) : undefined;
  const puppeteerInstance = own ?? (await getSharedBrowser());
  const port = await freePort();
  const composition = await selectComposition({ serveUrl: url, id, inputProps, browserExecutable, puppeteerInstance, port, chromiumOptions, timeoutInMilliseconds });
  const all: { type: string; text: string }[] = [];
  let error: string | null = null;
  try {
    await renderFrames({
      composition,
      serveUrl: url,
      imageFormat: 'none',
      outputDir: null,
      frameRange: [from, to],
      concurrency: 1,
      inputProps,
      browserExecutable,
      puppeteerInstance,
      port,
      chromiumOptions,
      timeoutInMilliseconds,
      onBrowserLog: (log) => all.push({ type: log.type, text: log.text }),
      onStart: () => undefined,
      onFrameUpdate: () => undefined,
    });
  } catch (e) {
    error = String((e as Error).message ?? e);
  } finally {
    await own?.close({ silent: true });
  }
  const guardLines = all
    .map((c) => c.text.indexOf('[GUARD] '))
    .map((i, k) => (i >= 0 ? all[k].text.slice(i + '[GUARD] '.length) : null))
    .filter((t): t is string => t !== null)
    .map((t) => JSON.parse(t));
  return { error, console: all, guardLines };
}
