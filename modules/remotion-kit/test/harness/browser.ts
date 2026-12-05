import fs from 'node:fs';
import path from 'node:path';
import { bundle } from '@remotion/bundler';
import { renderStill, selectComposition } from '@remotion/renderer';

/**
 * Browser harness for tests that need a real Chrome: bundles test/compositions once per process and renders
 * stills or frame ranges of a composition. Set KIT_BROWSER_EXECUTABLE to a chrome-headless-shell to enable.
 */
export const browserExecutable = process.env.KIT_BROWSER_EXECUTABLE;
export const browserSkip: string | false = browserExecutable ? false : 'KIT_BROWSER_EXECUTABLE is not set (path of a chrome-headless-shell for Remotion)';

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
  png: Buffer;
}

/** Renders one frame of a test composition. Rejects with the composition's thrown error message. */
export async function renderFrame(id: string, frame: number, inputProps: Record<string, unknown> = {}): Promise<ProbeResult> {
  const url = await getBundle();
  const composition = await selectComposition({ serveUrl: url, id, inputProps, browserExecutable });
  const logs: string[] = [];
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
    onBrowserLog: (log) => {
      if (log.text.startsWith('probe:')) logs.push(log.text.slice('probe:'.length));
    },
  });
  const png = fs.readFileSync(output);
  fs.rmSync(output, { force: true });
  return { logs, png };
}

/** Parses the JSON payloads of `probe:` log lines. */
export const probeJson = (logs: string[]): any[] => logs.map((l) => JSON.parse(l));
