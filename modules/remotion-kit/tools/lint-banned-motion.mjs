#!/usr/bin/env node
// Banned-motion lint for code-generated video.
//
// Static, line based. It cannot see styles that are built at runtime from variables;
// the runtime StyleGuard (added with the per-frame guards) covers computed styles on every
// frame. Direct `remotion render` without the kit config helper skips this lint (see README).
//
// Exception: an inline comment `lint-allow: <rule-id>` on the same line. Every allowance
// must be justified in review; the rule ids are the ones listed in RULES below.
// Nothing is ignored silently: an unknown rule id (in --disable, disableRules or lint-allow) is an error, not a
// no-op. The `channel-strict` profile removes every escape for style rules, and the error-severity rules (mascot, banned-asset-name) accept
// no escape (disable or lint-allow) in any profile (see resolveLintSettings).
import fs from 'node:fs';
import path from 'node:path';

const EXTENSIONS = new Set(['.ts', '.tsx', '.js', '.jsx', '.mjs', '.json', '.css', '.svg', '.html']);
const SKIP_DIRS = new Set(['node_modules', 'out', 'dist', '.git', '.typecheck-lab', '.kit-test-out']);
const SKIP_FILES = new Set(['package.json', 'package-lock.json']);

/**
 * @typedef {'technical' | 'style'} LintCategory
 * @typedef {'technical-only' | 'strict' | 'off'} LintPreset
 * @typedef {'default' | 'channel-strict'} LintProfile
 * @typedef {{ root?: string, preset?: LintPreset, profile?: LintProfile, disableRules?: readonly string[] }} LintOptions
 */

const VALID_PRESETS = new Set(['technical-only', 'strict', 'off']);
const VALID_PROFILES = new Set(['default', 'channel-strict']);

/** Longest value (in lines) that is joined back together for a multi-line declaration. */
const MAX_CONTINUATION_LINES = 12;

/**
 * Spring, bounce, overshoot easing and motion blur are allowed (owner decision 2026-12-09); the rules that banned them were removed.
 * Box shadows (soft, blurred, multi-layer), drop shadows on objects, SVG blur / drop-shadow primitives, blur filters,
 * trails, glow / bloom / chromatic aberration, CSS case mapping and animated grain are not checked at all (owner
 * decisions 2026-12-09; the rules were deleted). Determinism (no Math.random; every animation a pure function of the
 * frame) is the technical gate. Text shadow is free (owner decision: the rule was deleted; a shadow is not a substitute for contrast, which the kit does not check). The mascot / character / AI-imagery
 * checks (`mascot`, `banned-asset-name`) are a fixed owner decision: they stay `style` rules (no escape in
 * `channel-strict`) but they run in every preset except `off` (also the default `technical-only`) and are errors.
 * Each rule: id, category, why, hint (how to fix it), and either `re` or `test(line)`.
 * `anchor` marks rules whose value may continue on the next lines (`boxShadow:` + newline + value); when the anchor
 * line leaves the value open, the following lines are joined and tested again.
 */
export const RULES = [
  { id: 'math-random', category: 'technical', why: 'Math.random breaks frame determinism; use the seeded generator', hint: 'use a seeded generator such as mulberry32(seed) or remotion random(seed)', re: /\bMath\s*\.\s*random\s*\(/ },
  { id: 'mascot', category: 'style', severity: 'error', why: 'no mascot / character imagery (fixed owner decision, not a taste check)', hint: 'remove the mascot / character; rename identifiers and assets that mention it', re: /mascot|maskot/i },
  // #137: a composited layer keeps raster from earlier frames of the same tab, so a frame depends on the render start
  {
    id: 'will-change-transform',
    category: 'technical',
    why: 'will-change: transform composites the layer; its raster is reused across frames, so pixels depend on the render start frame (#137)',
    hint: 'drop will-change: transform (will-change: opacity is fine)',
    re: /will-?change["']?\s*:\s*[`'"]?[^;}\n:'"]*\btransform/i,
    anchor: /will-?change["']?\s*:/i,
  },
  {
    id: 'transform-3d',
    category: 'technical',
    why: '3D transform functions composite the layer; its raster is reused across frames, so pixels depend on the render start frame (#137)',
    hint: 'use 2D transforms only: translate(), scale(), rotate()',
    re: /\b(?:translate3d|translateZ|scale3d|scaleZ|rotate3d|matrix3d|perspective)\s*\(/,
  },
];

/** Rules that act on file paths and names instead of source lines. They take part in `--disable` and category checks. */
export const PATH_RULES = [
  { id: 'banned-asset-name', category: 'style', severity: 'error', why: 'asset file names must not mention a mascot or character, or an AI-generation tag', hint: 'rename the file and use neutral, non-character imagery' },
  { id: 'asset-without-meta', category: 'technical', why: 'a raster image needs a sidecar json that records its source and license', hint: 'add a .json file with the same base name that records source and license' },
];

/**
 * Findings about the lint configuration itself (an escape comment that is unknown, forbidden or unjustified).
 * They cannot be disabled or allowed.
 */
export const META_RULES = [
  { id: 'lint-allow-unknown-id', why: 'lint-allow names a rule id that does not exist, so it would silently allow nothing', hint: '' },
  { id: 'lint-allow-forbidden', why: 'no lint-allow escape is allowed for a fixed owner decision (mascot, banned-asset-name) in any profile, nor for a style rule in channel-strict', hint: 'remove the lint-allow comment and fix the code (see the fix of the underlying rule)' },
  { id: 'lint-allow-needs-reason', why: 'the channel-strict profile requires a written reason for a technical lint-allow', hint: 'write it as "lint-allow: <rule-id> -- <reason>"' },
];

/** Every id that `--disable`, `disableRules` and `lint-allow:` accept. */
export const RULE_IDS = [...RULES.map((r) => r.id), ...PATH_RULES.map((r) => r.id)];

/**
 * Ids of rules that were deleted on 2026-12-09 (spring, bounce, overshoot, blur, trail, glow, shadows, case mapping,
 * animated grain; `text-shadow` followed later). They stay accepted as no-op aliases so a `lint-allow: spring` comment or a `disableLintRules`
 * entry in an existing project does not start to fail: nothing is checked under these ids, and nothing is reported.
 */
export const REMOVED_RULE_IDS = [
  'spring',
  'easing-elastic-back-bounce',
  'overshoot',
  'bezier-overshoot',
  'motion-blur',
  'trail',
  'filter-blur',
  'filter-blur-fn',
  'drop-shadow',
  'svg-blur',
  'box-shadow-glow',
  'animated-grain',
  'bloom-glow-ca',
  'text-transform-case',
  'text-shadow',
];
const REMOVED_IDS = new Set(REMOVED_RULE_IDS);

/**
 * Severity of a finding. Two classes (owner decision, 2026-12-09):
 *  - technical safeguards are errors (determinism, composited layers, asset provenance, a bad lint configuration);
 *  - taste checks are warnings: every `style` rule unless the rule sets `severity: 'error'` (mascot / character imagery,
 *    a fixed owner decision). Warnings are reported and never fail the CLI, the bundle or a test.
 */
export const severityOf = (id) => (META_IDS.has(id) ? 'error' : SEVERITY_OVERRIDE.get(id) ?? (CATEGORY_BY_ID.get(id) === 'style' ? 'warn' : 'error'));
/** The findings that fail a run (errors only). */
export const errorsOf = (findings) => findings.filter((f) => f.severity !== 'warn');
/** The findings that are reported without failing a run. */
export const warningsOf = (findings) => findings.filter((f) => f.severity === 'warn');

const CATEGORY_BY_ID = new Map([...RULES, ...PATH_RULES].map((r) => [r.id, r.category]));
const SEVERITY_OVERRIDE = new Map([...RULES, ...PATH_RULES].filter((r) => r.severity).map((r) => [r.id, r.severity]));
const META_IDS = new Set(META_RULES.map((m) => m.id));
const INFO_BY_ID = new Map([...RULES, ...PATH_RULES, ...META_RULES].map((r) => [r.id, r]));

const validIdsMessage = () => `Valid rule ids: ${RULE_IDS.join(', ')}.`;

/**
 * Validate and normalize lint settings. Throws on anything that would otherwise be ignored silently:
 * - unknown profile or preset
 * - unknown rule id in `disableRules`
 * - a rule of error severity from a fixed owner decision (mascot, banned-asset-name) in `disableRules`, in every profile
 * - `channel-strict`: a preset other than `strict`, or a style rule in `disableRules`
 * @param {LintOptions} [options]
 * @returns {{ profile: LintProfile, preset: LintPreset, disabled: Set<string> }}
 */
export function resolveLintSettings(options = {}) {
  const profile = options?.profile ?? 'default';
  if (!VALID_PROFILES.has(profile)) {
    throw new Error(`Invalid lint profile "${String(profile)}". Expected one of: default, channel-strict.`);
  }
  let preset = options?.preset;
  if (profile === 'channel-strict') {
    if (preset !== undefined && preset !== 'strict') {
      throw new Error(`The channel-strict profile forces the strict lint preset; preset "${String(preset)}" is not allowed.`);
    }
    preset = 'strict';
  } else {
    preset = preset ?? 'technical-only';
    if (!VALID_PRESETS.has(preset)) {
      throw new Error(`Invalid lint preset "${String(preset)}". Expected one of: technical-only, strict, off.`);
    }
  }
  const disabled = new Set();
  for (const id of options?.disableRules ?? []) {
    if (REMOVED_IDS.has(id)) continue; // a deleted rule: nothing to disable (accepted as a no-op alias)
    if (!CATEGORY_BY_ID.has(id)) throw new Error(`Unknown lint rule id "${String(id)}" in disableRules/--disable. ${validIdsMessage()}`);
    if (SEVERITY_OVERRIDE.get(id) === 'error') {
      throw new Error(`The lint rule "${id}" is a fixed owner decision (error severity) and cannot be disabled in any profile. Remove it from disableRules/--disable.`);
    }
    if (profile === 'channel-strict' && CATEGORY_BY_ID.get(id) === 'style') {
      throw new Error(`The channel-strict profile does not allow disabling the style rule "${id}".`);
    }
    disabled.add(id);
  }
  return { profile, preset, disabled };
}

/**
 * Determine whether a rule is active under the given preset and disabled list.
 * @param {string} id
 * @param {LintCategory} category
 * @param {LintPreset} preset
 * @param {Set<string>} disabled
 */
function isRuleEnabled(id, category, preset, disabled) {
  if (preset === 'off' || disabled.has(id)) return false;
  if (preset === 'technical-only') return category === 'technical' || SEVERITY_OVERRIDE.get(id) === 'error'; // the mascot checks run in every preset but `off`
  return true;
}

export const ASSET_NAME_BANNED = /mascot|maskot|character|karakter|ai[-_]?gen/i;
const IMAGE_EXT = /\.(?:png|jpe?g|webp|svg)$/i;

/**
 * Per line: the code text with block comments removed, or null for lines that are comment only.
 * @param {string[]} lines
 * @returns {(string | null)[]}
 */
function cleanLines(lines) {
  let inBlock = false;
  return lines.map((raw) => {
    let ln = raw;
    if (inBlock) {
      const end = ln.indexOf('*/');
      if (end < 0) return null;
      inBlock = false;
      ln = ln.slice(end + 2);
    }
    // strip block comments that start and end on the line, then detect an unterminated one
    ln = ln.replace(/\/\*.*?\*\//g, ' ');
    const open = ln.indexOf('/*');
    if (open >= 0 && !/(['"`]).*\/\*.*\1/.test(ln)) {
      inBlock = true;
      ln = ln.slice(0, open);
    }
    // a line starting with `*` continues a comment, except a universal selector (`* {`)
    if (/^\s*(?:\/\/|\*(?!\s*[{,]))/.test(ln)) return null;
    return ln;
  });
}

/**
 * Every `lint-allow:` escape on a raw line: the id as written and the reason after ` -- ` (empty when absent).
 * @param {string} raw
 * @returns {{ id: string, reason: string }[]}
 */
function parseAllows(raw) {
  const out = [];
  const starts = [...raw.matchAll(/lint-allow:/gi)].map((m) => m.index);
  starts.forEach((start, k) => {
    const segment = raw.slice(start + 'lint-allow:'.length, starts[k + 1] ?? raw.length);
    const m = /^\s*([a-z0-9-]*)(.*)$/is.exec(segment);
    const r = /^\s*--\s*(.*)$/s.exec(m[2]);
    const reason = r ? r[1].replace(/(?:\*\/|-->)\s*$/, '').trim() : '';
    out.push({ id: m[1], reason: reason.length >= 3 ? reason : '' });
  });
  return out;
}

/** Whether the value that follows the anchor in this text is still open (empty, or an unbalanced quote, backtick or paren). */
function valueIsOpen(text, anchor) {
  const m = anchor.exec(text);
  if (!m) return false;
  const rest = text.slice(m.index + m[0].length);
  if (rest.trim() === '') return true;
  // an unquoted CSS layer list (`0 0 8px red,`) continues after a trailing comma; a JS property (`shadow,`) does not
  if (/,\s*$/.test(rest) && /^\s*[-.\d]/.test(rest) && !/[`'"]/.test(rest)) return true;
  const count = (ch) => rest.split(ch).length - 1;
  return count('`') % 2 === 1 || count("'") % 2 === 1 || count('"') % 2 === 1 || count('(') > count(')');
}

/**
 * Test one rule on a line, and on the joined following lines when a multi-line value starts here.
 * @returns {number} the last line index covered by the hit, or -1 for no hit
 */
function ruleHit(rule, cleaned, i) {
  const check = (text) => (rule.re ? rule.re.test(text) : rule.test(text));
  const ln = cleaned[i];
  if (check(ln)) return i;
  if (!rule.anchor || !rule.anchor.test(ln) || !valueIsOpen(ln, rule.anchor)) return -1;
  let joined = ln;
  for (let j = i + 1; j < Math.min(cleaned.length, i + 1 + MAX_CONTINUATION_LINES); j++) {
    joined += ` ${cleaned[j] ?? ''}`;
    if (check(joined)) return j;
    if (!valueIsOpen(joined, rule.anchor)) return -1;
  }
  return -1;
}

/**
 * Lint one source text.
 * @param {string} text
 * @param {string} [file='<memory>']
 * @param {LintOptions} [options={}]
 * @returns {{file:string,line:number,rule:string,text:string,hint?:string,severity:'error'|'warn'}[]}
 */
export function lintSource(text, file = '<memory>', options = {}) {
  const { profile, preset, disabled } = resolveLintSettings(options);
  if (preset === 'off') return [];
  const channelStrict = profile === 'channel-strict';
  const activeRules = RULES.filter((r) => isRuleEnabled(r.id, r.category, preset, disabled));
  const out = [];
  const lines = text.split(/\r?\n/);
  const cleaned = cleanLines(lines);

  // escape comments: validate each one once; only a valid one suppresses
  const grants = lines.map(() => new Set());
  lines.forEach((raw, i) => {
    if (cleaned[i] === null) return;
    for (const { id, reason } of parseAllows(raw)) {
      const finding = (rule, hint, severity) => out.push({ file, line: i + 1, rule, text: raw.trim().slice(0, 160), ...(hint ? { hint } : {}), ...(severity ? { severity } : {}) });
      const category = CATEGORY_BY_ID.get(id);
      if (REMOVED_IDS.has(id)) {
        // a deleted rule: the escape is a harmless leftover; it grants nothing and is not reported
      } else if (!category) {
        finding('lint-allow-unknown-id', `"${id}" is not a rule id. ${validIdsMessage()}`);
      } else if (SEVERITY_OVERRIDE.get(id) === 'error') {
        // a fixed owner decision cannot be allowed in any profile: the escape is itself an error and grants nothing
        finding('lint-allow-forbidden', undefined, 'error');
      } else if (channelStrict && category === 'style') {
        // an ignored escape for a taste check (warning) is itself a warning; for an error-level rule it is an error
        finding('lint-allow-forbidden', undefined, severityOf(id));
      } else if (channelStrict && !reason) {
        finding('lint-allow-needs-reason');
      } else {
        grants[i].add(id);
      }
    }
  });

  lines.forEach((raw, i) => {
    if (cleaned[i] === null) return;
    for (const r of activeRules) {
      const last = ruleHit(r, cleaned, i);
      if (last < 0) continue;
      let allowed = false;
      for (let j = i; j <= last; j++) if (grants[j].has(r.id)) allowed = true;
      if (!allowed) out.push({ file, line: i + 1, rule: r.id, text: raw.trim().slice(0, 160) });
    }
  });
  return out.map((f) => ({ ...f, severity: f.severity ?? severityOf(f.rule) })).sort((a, b) => a.line - b.line);
}

/**
 * Walk dirs (files allowed too) and lint everything with a linted extension.
 * @param {string[]} paths
 * @param {LintOptions} [options={}]
 * @returns {{file:string,line:number,rule:string,text:string,hint?:string}[]}
 */
export function lintPaths(paths, options = {}) {
  const { root = process.cwd() } = options ?? {};
  const { profile, preset, disabled } = resolveLintSettings(options);
  if (preset === 'off') return [];
  const checkBannedAssetName = isRuleEnabled('banned-asset-name', 'style', preset, disabled);
  const checkAssetWithoutMeta = isRuleEnabled('asset-without-meta', 'technical', preset, disabled);
  const findings = [];
  const visit = (p) => {
    let stat;
    try {
      stat = fs.statSync(p);
    } catch {
      return;
    }
    if (stat.isDirectory()) {
      for (const e of fs.readdirSync(p, { withFileTypes: true })) {
        if (e.isDirectory() && SKIP_DIRS.has(e.name)) continue;
        visit(path.join(p, e.name));
      }
      return;
    }
    const base = path.basename(p);
    if (checkBannedAssetName && IMAGE_EXT.test(base) && ASSET_NAME_BANNED.test(base)) {
      findings.push({ file: path.relative(root, p), line: 0, rule: 'banned-asset-name', text: base });
    }
    if (checkAssetWithoutMeta && /\.(?:png|jpe?g|webp)$/i.test(base) && !fs.existsSync(p.replace(/\.[^.]+$/, '.json'))) {
      findings.push({ file: path.relative(root, p), line: 0, rule: 'asset-without-meta', text: `${base}: raster image needs a sidecar .json (source, license)` });
    }
    if (!EXTENSIONS.has(path.extname(p)) || SKIP_FILES.has(base)) return;
    findings.push(...lintSource(fs.readFileSync(p, 'utf8'), path.relative(root, p), { preset, profile, disableRules: options?.disableRules }));
  };
  for (const p of paths) visit(path.resolve(root, p));
  return findings.map((f) => (f.severity ? f : { ...f, severity: severityOf(f.rule) }));
}

/** One block per finding: location and source line, then why the rule exists and how to fix it. */
export function formatFindings(findings) {
  return findings
    .map((f) => {
      const info = INFO_BY_ID.get(f.rule);
      const hint = f.hint ?? info?.hint;
      return [`${f.file}:${f.line} [${f.rule}] ${f.text}`, info ? `    why: ${info.why}` : '', hint ? `    fix: ${hint}` : ''].filter(Boolean).join('\n');
    })
    .join('\n');
}
