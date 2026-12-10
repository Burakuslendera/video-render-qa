export type LintCategory = 'technical' | 'style';
export type LintPreset = 'technical-only' | 'strict' | 'off';
/**
 * - `default`: the preset and escapes work as configured.
 * - `channel-strict`: preset forced to `strict`; no `disableRules`/`--disable` and no `lint-allow` for style rules;
 *   a `strict`-incompatible preset is an error; `lint-allow` for a technical rule needs `-- <reason>`.
 */
export type LintProfile = 'default' | 'channel-strict';

export interface LintOptions {
  root?: string;
  preset?: LintPreset;
  profile?: LintProfile;
  disableRules?: readonly string[];
}

export interface LintFinding {
  file: string;
  line: number;
  rule: string;
  text: string;
  /** Overrides the rule's fix hint (used by findings about the lint configuration itself). */
  hint?: string;
  /** `error` fails a run (technical safeguards); `warn` is a taste check that is only reported. */
  severity?: 'error' | 'warn';
}

export interface LintRule {
  id: string;
  category: LintCategory;
  why: string;
  /** How to fix a finding of this rule. */
  hint: string;
  /** Overrides the category default (`style` warns): `error` for a fixed owner decision such as the mascot check. */
  severity?: 'error' | 'warn';
  re?: RegExp;
  test?: (line: string) => boolean;
  /** Marks a property or call whose value may continue on the next lines. */
  anchor?: RegExp;
}

export interface PathLintRule {
  id: string;
  category: LintCategory;
  severity?: 'error' | 'warn';
  why: string;
  hint: string;
}

export interface MetaLintRule {
  id: string;
  why: string;
  hint: string;
}

export const RULES: LintRule[];
/** Rules that act on file paths (`banned-asset-name`, `asset-without-meta`). */
export const PATH_RULES: PathLintRule[];
/** Findings about the lint configuration itself; they cannot be disabled or allowed. */
export const META_RULES: MetaLintRule[];
/** Every id that `--disable`, `disableRules` and `lint-allow:` accept. */
export const RULE_IDS: string[];
/** Ids of deleted rules, still accepted by `--disable`, `disableRules` and `lint-allow:` as no-op aliases. */
export const REMOVED_RULE_IDS: string[];
export const ASSET_NAME_BANNED: RegExp;
/** Validates lint settings and returns the effective ones; throws on an unknown id, profile or preset. */
export function resolveLintSettings(options?: LintOptions): { profile: LintProfile; preset: LintPreset; disabled: Set<string> };
export function lintSource(text: string, file?: string, options?: LintOptions): LintFinding[];
export function lintPaths(paths: string[], options?: LintOptions): LintFinding[];
export function formatFindings(findings: LintFinding[]): string;

/** Severity of a rule id: `style` rules warn (except `mascot` and `banned-asset-name`, which are errors), everything else is an error. */
export function severityOf(id: string): 'error' | 'warn';
/** The findings that fail a run. */
export function errorsOf<T extends { severity?: 'error' | 'warn' }>(findings: readonly T[]): T[];
/** The findings that are only reported. */
export function warningsOf<T extends { severity?: 'error' | 'warn' }>(findings: readonly T[]): T[];
