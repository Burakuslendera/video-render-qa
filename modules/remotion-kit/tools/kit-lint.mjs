#!/usr/bin/env node
// CLI: node kit-lint.mjs [--profile=default|channel-strict] [--preset=technical-only|strict|off] [--disable=id1,id2] <dir|file>...
// Exit 1 with error findings (technical safeguards) or invalid arguments, 0 otherwise. Taste checks are warnings and never fail.
import { errorsOf, formatFindings, lintPaths, warningsOf } from './lint-banned-motion.mjs';

const args = process.argv.slice(2);
const targets = [];
let preset;
let profile;
const disableRules = [];

for (let i = 0; i < args.length; i++) {
  const arg = args[i];
  if (arg === '--preset') {
    if (i + 1 >= args.length) {
      console.error('banned-motion lint: --preset requires a value');
      process.exit(1);
    }
    preset = args[++i];
  } else if (arg.startsWith('--preset=')) {
    preset = arg.slice('--preset='.length);
  } else if (arg === '--profile') {
    if (i + 1 >= args.length) {
      console.error('banned-motion lint: --profile requires a value');
      process.exit(1);
    }
    profile = args[++i];
  } else if (arg.startsWith('--profile=')) {
    profile = arg.slice('--profile='.length);
  } else if (arg === '--disable') {
    if (i + 1 >= args.length) {
      console.error('banned-motion lint: --disable requires a comma-separated list of rule ids');
      process.exit(1);
    }
    disableRules.push(...args[++i].split(',').map((s) => s.trim()).filter(Boolean));
  } else if (arg.startsWith('--disable=')) {
    disableRules.push(...arg.slice('--disable='.length).split(',').map((s) => s.trim()).filter(Boolean));
  } else if (arg.startsWith('--')) {
    console.error(`banned-motion lint: unknown option "${arg}"`);
    process.exit(1);
  } else {
    targets.push(arg);
  }
}

let findings;
try {
  findings = lintPaths(targets.length ? targets : ['src'], {
    ...(preset !== undefined ? { preset } : {}),
    ...(profile !== undefined ? { profile } : {}),
    ...(disableRules.length ? { disableRules } : {}),
  });
} catch (err) {
  console.error(`banned-motion lint error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
}

const errors = errorsOf(findings);
const warnings = warningsOf(findings);
if (warnings.length) console.warn(`banned-motion lint warnings (${warnings.length}, taste checks, not failures):\n${formatFindings(warnings)}`);
if (errors.length) {
  console.error(`banned-motion lint failed (${errors.length}):\n${formatFindings(errors)}`);
  process.exit(1);
}
console.log(warnings.length ? 'banned-motion lint: no errors' : 'banned-motion lint: clean');
