#!/usr/bin/env node
// Banned-motion lint for code-generated video.
//
// Static, line based. It cannot see styles that are built at runtime from variables;
// the runtime StyleGuard (added with the per-frame guards) covers computed styles on every
// frame. Direct `remotion render` without the kit config helper skips this lint (see README).
//
// Exception: an inline comment `lint-allow: <rule-id>` on the same line. Every allowance
// must be justified in review; the rule ids are the ones listed in RULES below.
import fs from 'node:fs';
import path from 'node:path';

const EXTENSIONS = new Set(['.ts', '.tsx', '.js', '.jsx', '.mjs', '.json', '.css']);
const SKIP_DIRS = new Set(['node_modules', 'out', 'dist', '.git', '.typecheck-lab', '.kit-test-out']);
const SKIP_FILES = new Set(['package.json', 'package-lock.json']);

/** Count comma separated layers of a CSS shadow list, ignoring commas inside parentheses. */
function splitLayers(value) {
  const layers = [];
  let depth = 0;
  let current = '';
  for (const ch of value) {
    if (ch === '(') depth++;
    if (ch === ')') depth--;
    if (ch === ',' && depth === 0) {
      layers.push(current.trim());
      current = '';
    } else current += ch;
  }
  if (current.trim()) layers.push(current.trim());
  return layers;
}

/** Blur radius of one box-shadow layer: the third length. Unknown (variables) counts as blurred. */
function layerBlur(layer) {
  const stripped = layer.replace(/\b(?:rgba?|hsla?|oklch|oklab|color-mix)\([^)]*\)/gi, ' ').replace(/#[0-9a-f]{3,8}\b/gi, ' ');
  const lengths = stripped.match(/-?\d*\.?\d+(?:px|em|rem)?|\$\{[^}]*\}/g) ?? [];
  if (lengths.length < 3) return 0;
  const blur = lengths[2];
  if (blur.startsWith('${')) return Infinity;
  return Math.abs(parseFloat(blur));
}

function boxShadowGlow(line) {
  const m = /box-?shadow["']?\s*:\s*([`'"])([^`'"]*)\1/i.exec(line) ?? /box-?shadow["']?\s*:\s*([^;}]+)/i.exec(line);
  if (!m) return false;
  const value = m[2] ?? m[1];
  const layers = splitLayers(value).filter((l) => !/^(none|inherit|initial|unset)$/i.test(l));
  const blurred = layers.filter((l) => layerBlur(l) > 0);
  return blurred.length >= 2;
}

function nonZeroOvershoot(line) {
  const re = /["']?overshoot["']?\s*:\s*(-?[\d.]+)/gi;
  let m;
  while ((m = re.exec(line))) if (parseFloat(m[1]) !== 0) return true;
  return false;
}

function bezierOvershoot(line) {
  const re = /(?:cubic-bezier|Easing\s*\.\s*bezier)\s*\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)/gi;
  let m;
  while ((m = re.exec(line))) {
    const y1 = parseFloat(m[2]);
    const y2 = parseFloat(m[4]);
    if (y1 < 0 || y1 > 1 || y2 < 0 || y2 > 1) return true;
  }
  return false;
}

/**
 * @typedef {'technical' | 'style'} LintCategory
 * @typedef {'technical-only' | 'strict' | 'off'} LintPreset
 * @typedef {{ root?: string, preset?: LintPreset, disableRules?: readonly string[] }} LintOptions
 */

const VALID_PRESETS = new Set(['technical-only', 'strict', 'off']);

/**
 * Validate and normalize a lint preset name.
 * @param {LintPreset} [preset='technical-only']
 * @returns {LintPreset}
 */
function resolvePreset(preset = 'technical-only') {
  if (!VALID_PRESETS.has(preset)) {
    throw new Error(`Invalid lint preset "${String(preset)}". Expected one of: technical-only, strict, off.`);
  }
  return preset;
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
  if (preset === 'technical-only') return category === 'technical';
  return true;
}

/** Each rule: id, category, why, and either `re` or `test(line)`. */
export const RULES = [
  { id: 'spring', category: 'style', why: 'spring motion overshoots; use a bounded ease', re: /\bspring\s*\(/ },
  { id: 'easing-elastic-back-bounce', category: 'style', why: 'elastic/back/bounce easing overshoots', re: /Easing\s*\.\s*(?:elastic|back|bounce)\b/ },
  { id: 'overshoot', category: 'style', why: 'non-zero overshoot value', test: nonZeroOvershoot },
  { id: 'bezier-overshoot', category: 'style', why: 'cubic-bezier with a control ordinate outside 0..1 overshoots', test: bezierOvershoot },
  { id: 'motion-blur', category: 'style', why: 'motion blur', re: /motionBlur|CameraMotionBlur/i },
  { id: 'trail', category: 'style', why: 'trail effects', re: /\bTrail\b/ },
  { id: 'filter-blur', category: 'style', why: 'CSS blur filter', re: /(?:filter|backdropFilter|backdrop-filter)["']?\s*:\s*[`'"][^`'"]*blur\(/i },
  { id: 'filter-blur-fn', category: 'style', why: 'blur() with a non-zero radius', re: /\bblur\(\s*[1-9.]/ },
  { id: 'drop-shadow', category: 'style', why: 'drop-shadow() filter (glow)', re: /\bdrop-shadow\s*\(/i },
  { id: 'text-shadow', category: 'style', why: 'text-shadow (glow)', re: /text-?shadow["']?\s*:/i },
  { id: 'svg-blur', category: 'style', why: 'SVG blur / drop-shadow filter primitive', re: /feGaussianBlur|feDropShadow|stdDeviation/ },
  { id: 'box-shadow-glow', category: 'style', why: 'multi-layer blurred box-shadow reads as a glow; use stepped hard shadows', test: boxShadowGlow },
  { id: 'animated-grain', category: 'technical', why: 'grain must be static in screen space', re: /animated?Grain|grainAnim|movingGrain/i },
  { id: 'bloom-glow-ca', category: 'style', why: 'bloom, glow, chromatic aberration', re: /\b(?:UnrealBloom|BloomEffect|Bloom|ChromaticAberration|glowFilter)\b/ },
  { id: 'text-transform-case', category: 'technical', why: 'CSS case mapping ignores locale rules (Turkish dotted I); use upper(text, locale)', re: /text-?transform["']?\s*:\s*[`'"]?\s*(?:uppercase|lowercase)/i },
  { id: 'math-random', category: 'technical', why: 'Math.random breaks frame determinism; use the seeded generator', re: /\bMath\s*\.\s*random\s*\(/ },
  { id: 'mascot', category: 'style', why: 'no mascot / character imagery', re: /mascot|maskot/i },
  // #137: a composited layer keeps raster from earlier frames of the same tab, so a frame depends on the render start
  {
    id: 'will-change-transform',
    category: 'technical',
    why: 'will-change: transform composites the layer; its raster is reused across frames, so pixels depend on the render start frame (#137)',
    re: /will-?change["']?\s*:\s*[`'"]?[^;}\n:'"]*\btransform/i,
  },
  {
    id: 'transform-3d',
    category: 'technical',
    why: '3D transform functions composite the layer; its raster is reused across frames, so pixels depend on the render start frame (#137)',
    re: /\b(?:translate3d|translateZ|scale3d|scaleZ|rotate3d|matrix3d|perspective)\s*\(/,
  },
];

export const ASSET_NAME_BANNED = /mascot|maskot|character|karakter|ai[-_]?gen/i;
const IMAGE_EXT = /\.(?:png|jpe?g|webp|svg)$/i;

/**
 * Lint one source text.
 * @param {string} text
 * @param {string} [file='<memory>']
 * @param {LintOptions} [options={}]
 * @returns {{file:string,line:number,rule:string,text:string}[]}
 */
export function lintSource(text, file = '<memory>', options = {}) {
  const preset = resolvePreset(options?.preset);
  if (preset === 'off') return [];
  const disabled = new Set(options?.disableRules ?? []);
  const activeRules = RULES.filter((r) => isRuleEnabled(r.id, r.category, preset, disabled));
  if (activeRules.length === 0) return [];
  const out = [];
  const lines = text.split(/\r?\n/);
  let inBlock = false;
  lines.forEach((raw, i) => {
    let ln = raw;
    if (inBlock) {
      const end = ln.indexOf('*/');
      if (end < 0) return;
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
    if (/^\s*(?:\/\/|\*(?!\s*[{,]))/.test(ln)) return;
    const allowed = new Set([...raw.matchAll(/lint-allow:\s*([a-z0-9-]+)/gi)].map((m) => m[1]));
    for (const r of activeRules) {
      if (allowed.has(r.id)) continue;
      const hit = r.re ? r.re.test(ln) : r.test(ln);
      if (hit) out.push({ file, line: i + 1, rule: r.id, text: raw.trim().slice(0, 160) });
    }
  });
  return out;
}

/**
 * Walk dirs (files allowed too) and lint everything with a linted extension.
 * @param {string[]} paths
 * @param {LintOptions} [options={}]
 * @returns {{file:string,line:number,rule:string,text:string}[]}
 */
export function lintPaths(paths, options = {}) {
  const { root = process.cwd() } = options ?? {};
  const preset = resolvePreset(options?.preset);
  if (preset === 'off') return [];
  const disabled = new Set(options?.disableRules ?? []);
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
      return;
    }
    if (checkAssetWithoutMeta && /\.(?:png|jpe?g|webp)$/i.test(base) && !fs.existsSync(p.replace(/\.[^.]+$/, '.json'))) {
      findings.push({ file: path.relative(root, p), line: 0, rule: 'asset-without-meta', text: `${base}: raster image needs a sidecar .json (source, license)` });
    }
    if (!EXTENSIONS.has(path.extname(p)) || SKIP_FILES.has(base)) return;
    findings.push(...lintSource(fs.readFileSync(p, 'utf8'), path.relative(root, p), { preset, disableRules: options?.disableRules }));
  };
  for (const p of paths) visit(path.resolve(root, p));
  return findings;
}

export function formatFindings(findings) {
  return findings.map((f) => `${f.file}:${f.line} [${f.rule}] ${f.text}`).join('\n');
}
