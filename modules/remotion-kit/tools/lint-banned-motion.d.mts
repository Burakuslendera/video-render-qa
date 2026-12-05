export interface LintFinding {
  file: string;
  line: number;
  rule: string;
  text: string;
}
export interface LintRule {
  id: string;
  why: string;
  re?: RegExp;
  test?: (line: string) => boolean;
}
export const RULES: LintRule[];
export const ASSET_NAME_BANNED: RegExp;
export function lintSource(text: string, file?: string): LintFinding[];
export function lintPaths(paths: string[], options?: { root?: string }): LintFinding[];
export function formatFindings(findings: LintFinding[]): string;
