#!/usr/bin/env node
// CLI: node kit-lint.mjs <dir|file>...   Exit 1 with findings, 0 when clean.
import { formatFindings, lintPaths } from './lint-banned-motion.mjs';

const targets = process.argv.slice(2);
const findings = lintPaths(targets.length ? targets : ['src']);
if (findings.length) {
  console.error(`banned-motion lint failed (${findings.length}):\n${formatFindings(findings)}`);
  process.exit(1);
}
console.log('banned-motion lint: clean');
