export type LintCategory = 'technical' | 'style';
export type LintPreset = 'technical-only' | 'strict' | 'off';

export interface LintOptions {
  root?: string;
  preset?: LintPreset;
  disableRules?: readonly string[];
}

export interface LintFinding {
  file: string;
  line: number;
  rule: string;
  text: string;
}

export interface LintRule {
  id: string;
  category: LintCategory;
  why: string;
  re?: RegExp;
  test?: (line: string) => boolean;
}

export const RULES: LintRule[];
export const ASSET_NAME_BANNED: RegExp;
export function lintSource(text: string, file?: string, options?: LintOptions): LintFinding[];
export function lintPaths(paths: string[], options?: LintOptions): LintFinding[];
export function formatFindings(findings: LintFinding[]): string;
