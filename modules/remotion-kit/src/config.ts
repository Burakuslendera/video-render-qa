import { formatFindings, lintPaths } from '../tools/lint-banned-motion.mjs';

/** The slice of the Remotion `Config` object the helper uses (structural, so no CLI import is needed). */
export interface RemotionConfigLike {
  setConcurrency(concurrency: number | null): void;
  overrideWebpackConfig(fn: (config: any) => any): void;
}

export interface StyleKitConfigOptions {
  /** Directories (or files) linted during bundling. Missing entries are skipped. */
  lintDirs?: string[];
  /** Base for relative `lintDirs`. Default: the current working directory. */
  root?: string;
  /**
   * Lint preset:
   * - `'technical-only'` (default): determinism and technical rules only; aesthetic rules are opt-in.
   * - `'strict'`: enables aesthetic rules in addition to technical rules.
   * - `'off'`: skips the lint (serial `--concurrency=1` enforcement still applies).
   */
  lintPreset?: 'technical-only' | 'strict' | 'off';
  /** Rule ids to disable on top of the selected `lintPreset`. */
  disableLintRules?: readonly string[];
  /** Your own webpack override, composed after the kit's. */
  webpack?: (config: any) => any;
  /** Command line to inspect for a conflicting `--concurrency`. Default: `process.argv`. Tests inject it. */
  argv?: readonly string[];
}

export const DEFAULT_LINT_DIRS = ['src', 'style', 'scenes'];

/** Reads `--concurrency=N` / `--concurrency N` from a command line; undefined when absent. */
export function concurrencyFromArgv(argv: readonly string[]): string | undefined {
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--concurrency=')) return a.slice('--concurrency='.length);
    if (a === '--concurrency') return argv[i + 1];
  }
  return undefined;
}

/** Messages that must fail the bundle: lint findings and a non-serial command line request. */
export function collectBundleProblems(options: StyleKitConfigOptions = {}): string[] {
  const root = options.root ?? process.cwd();
  const dirs = options.lintDirs ?? DEFAULT_LINT_DIRS;
  const preset = options.lintPreset ?? 'technical-only';
  const problems: string[] = [];
  if (preset !== 'off') {
    const disableRules = options.disableLintRules ? [...options.disableLintRules] : undefined;
    const findings = lintPaths(dirs, { root, preset, disableRules });
    if (findings.length) problems.push(`banned-motion lint failed (${findings.length}):\n${formatFindings(findings)}`);
  }
  const asked = concurrencyFromArgv(options.argv ?? process.argv);
  if (asked !== undefined && asked !== '1') {
    problems.push(`style renders are serial: --concurrency=${asked} on the command line conflicts with the kit config (concurrency 1)`);
  }
  return problems;
}

/** Webpack plugin: fails the compilation (before any frame is rendered) when the lint or serial rule is violated. */
export class StyleKitLintPlugin {
  constructor(private readonly options: StyleKitConfigOptions = {}) {}
  apply(compiler: any): void {
    compiler.hooks.thisCompilation.tap('StyleKitLintPlugin', (compilation: any) => {
      for (const message of collectBundleProblems(this.options)) compilation.errors.push(new Error(message));
    });
  }
}

/**
 * Call from `remotion.config.ts`: `applyStyleKitConfig(Config)`.
 * Pins concurrency 1 and runs the banned-motion lint at bundle time, so the lint and the serial rule hold
 * on `npx remotion render` and `npx remotion still` as well as in a wrapper script.
 * Residual: `renderMedia()` called from your own code does not read `remotion.config.ts`.
 */
export function applyStyleKitConfig(config: RemotionConfigLike, options: StyleKitConfigOptions = {}): { concurrency: 1 } {
  config.setConcurrency(1);
  config.overrideWebpackConfig((webpack) => {
    const next = { ...webpack, plugins: [...(webpack.plugins ?? []), new StyleKitLintPlugin(options)] };
    return options.webpack ? options.webpack(next) : next;
  });
  return { concurrency: 1 };
}
