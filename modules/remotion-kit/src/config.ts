import { errorsOf, formatFindings, lintPaths, resolveLintSettings, warningsOf } from '../tools/lint-banned-motion.mjs';
import { LINT_PRESET_DEFINE, PROFILE_DEFINE, setActiveStyleKitSettings, type StyleKitLintPreset, type StyleKitProfile } from './profile.js';

export { getActiveLintPreset, getActiveProfile, type StyleKitLintPreset, type StyleKitProfile } from './profile.js';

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
   *
   * Under `profile: 'channel-strict'` the preset is `strict`: leave this unset or set `'strict'`; any other value is an error.
   */
  lintPreset?: StyleKitLintPreset;
  /**
   * Rule ids to disable on top of the selected `lintPreset`. An unknown id is an error (a typo is never ignored).
   * Under `profile: 'channel-strict'` a style rule id is an error.
   */
  disableLintRules?: readonly string[];
  /**
   * Kit profile. `'default'` (default): technical-only lint preset, escapes work as configured.
   * `'channel-strict'`: fixed channel look, no escape for style rules (see `StyleKitProfile`).
   * Read it back with `getActiveProfile()`.
   */
  profile?: StyleKitProfile;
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

/** Messages that must fail the bundle: lint errors (taste checks only warn) and a non-serial command line request. */
export function collectBundleProblems(options: StyleKitConfigOptions = {}): string[] {
  const root = options.root ?? process.cwd();
  const dirs = options.lintDirs ?? DEFAULT_LINT_DIRS;
  const problems: string[] = [];
  try {
    const lintOptions = {
      root,
      profile: options.profile,
      preset: options.lintPreset,
      disableRules: options.disableLintRules ? [...options.disableLintRules] : undefined,
    };
    // an invalid combination (unknown rule id, channel-strict with another preset) throws here and fails the bundle
    if (resolveLintSettings(lintOptions).preset !== 'off') {
      const findings = lintPaths(dirs, lintOptions);
      const errors = errorsOf(findings);
      const warnings = warningsOf(findings);
      if (warnings.length) console.warn(`banned-motion lint warnings (${warnings.length}, taste checks, not failures):\n${formatFindings(warnings)}`);
      if (errors.length) problems.push(`banned-motion lint failed (${errors.length}):\n${formatFindings(errors)}`);
    }
  } catch (err) {
    problems.push(`banned-motion lint configuration error: ${err instanceof Error ? err.message : String(err)}`);
  }
  const asked = concurrencyFromArgv(options.argv ?? process.argv);
  if (asked !== undefined && asked !== '1') {
    problems.push(`style renders are serial: --concurrency=${asked} on the command line conflicts with the kit config (concurrency 1)`);
  }
  return problems;
}

/** The profile and preset that apply to these options. Throws on an invalid combination. */
function effectiveSettings(options: StyleKitConfigOptions): { profile: StyleKitProfile; preset: StyleKitLintPreset } {
  const { profile, preset } = resolveLintSettings({
    profile: options.profile,
    preset: options.lintPreset,
    disableRules: options.disableLintRules,
  });
  return { profile, preset };
}

/** Webpack plugin: fails the compilation (before any frame is rendered) when the lint or serial rule is violated. */
export class StyleKitLintPlugin {
  constructor(private readonly options: StyleKitConfigOptions = {}) {}
  apply(compiler: any): void {
    // Carry the effective profile and preset into the browser bundle, so guards can read them (`getActiveProfile()`).
    const DefinePlugin = compiler.webpack?.DefinePlugin;
    if (DefinePlugin) {
      try {
        const { profile, preset } = effectiveSettings(this.options);
        new DefinePlugin({ [PROFILE_DEFINE]: JSON.stringify(profile), [LINT_PRESET_DEFINE]: JSON.stringify(preset) }).apply(compiler);
      } catch {
        // invalid options: no define; collectBundleProblems reports the configuration error as a compilation error
      }
    }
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
 *
 * Throws at once for an invalid lint configuration (unknown rule id in `disableLintRules`, `profile: 'channel-strict'`
 * with a preset other than `strict` or with a style rule disabled, or any profile with a fixed-owner-decision rule such as `mascot` disabled). Records the effective profile and preset for
 * `getActiveProfile()` / `getActiveLintPreset()`.
 */
export function applyStyleKitConfig(config: RemotionConfigLike, options: StyleKitConfigOptions = {}): { concurrency: 1 } {
  const { profile, preset } = effectiveSettings(options);
  setActiveStyleKitSettings(profile, preset);
  config.setConcurrency(1);
  config.overrideWebpackConfig((webpack) => {
    const next = { ...webpack, plugins: [...(webpack.plugins ?? []), new StyleKitLintPlugin(options)] };
    return options.webpack ? options.webpack(next) : next;
  });
  return { concurrency: 1 };
}
