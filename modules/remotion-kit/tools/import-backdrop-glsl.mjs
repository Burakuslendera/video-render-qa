#!/usr/bin/env node
// Imports the shader sources (and optionally the render core) of ShaderBackdrop into src/backdrop/ as TypeScript modules.
//
//   node tools/import-backdrop-glsl.mjs --from DIR --label TEXT [--contract TEXT] [--rename old=new,...] [--core-empty NAME,...]
//
// DIR is a generator output folder that follows the background generator render contract:
//   glsl/common.glsl, glsl/<mode>.frag (plaster, grid, topo, linen, glass, risograph), glsl/fullscreen.vert,
//   core/render.js (optional: the contract's plain ES module with packUniforms / normalizeRecipe / colour helpers).
// A fragment shader is `common.glsl` + newline + `<mode>.frag` (GLSL ES 1.00, WebGL 1).
//
// What the tool changes, and nothing else:
//   - GLSL comments are removed (`//` to the end of the line and `/* */`), trailing spaces trimmed and comment-only lines
//     dropped: repository text is English and comments in the sources are not; the code itself is unchanged.
//   - `--rename old=new` renames GLSL identifiers (whole words) to English names.
//   - core/render.js is copied byte for byte into src/backdrop/core/render.ts behind a `// @ts-nocheck` header (it is
//     plain JavaScript); its exported functions are called, never re-implemented. One exception: `--core-empty NAME`
//     replaces the body of `export const NAME = { ... }` with `{}`. It is meant for the core's legacy alias tables (old
//     non-English ids mapped to the English keys on input): the kit schema accepts only the English ids, so the tables
//     are dead code here and their keys are not English repository text. Lookups `TABLE[x] || x` keep working.
//   - tools/backdrop-threshold-tags.mjs lists constants of the core that need a threshold-source tag (docs/THRESHOLDS.md);
//     the tool appends the tag as a comment on the constant's line and fails when a mapped constant is missing.
// Every output is refused if it still holds a non-ASCII character. provenance.ts records the label, the contract name,
// the renames, the emptied tables and the sha256 of every input file and of every written source, so a later sync is a
// re-run plus a diff review. Labels must not contain paths.
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { THRESHOLD_TAGS, applyThresholdTags } from './backdrop-threshold-tags.mjs';

const MODES = ['plaster', 'grid', 'topo', 'linen', 'glass', 'risograph'];
const kit = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const glslOut = path.join(kit, 'src', 'backdrop', 'glsl');
const coreOut = path.join(kit, 'src', 'backdrop', 'core');

const arg = (name) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : undefined;
};
const from = arg('from');
const label = arg('label');
const contract = arg('contract') ?? null;
const renames = (arg('rename') ?? '').split(',').filter(Boolean).map((p) => p.split('='));
const coreEmpty = (arg('core-empty') ?? '').split(',').filter(Boolean);
if (!from || !label) {
  console.error('usage: import-backdrop-glsl.mjs --from DIR --label TEXT [--contract TEXT] [--rename old=new,...] [--core-empty NAME,...]');
  process.exit(2);
}
for (const v of [label, contract ?? '']) {
  if (/[\\/]/.test(v)) {
    console.error('--label and --contract must not contain paths');
    process.exit(2);
  }
}
const ident = /^[A-Za-z_]\w*$/;
for (const r of renames) {
  if (r.length !== 2 || !ident.test(r[0]) || !ident.test(r[1])) {
    console.error(`bad --rename entry ${r.join('=')}`);
    process.exit(2);
  }
}
for (const n of coreEmpty) {
  if (!ident.test(n)) {
    console.error(`bad --core-empty entry ${n}`);
    process.exit(2);
  }
}

const read = (name) => fs.readFileSync(path.join(from, name), 'utf8').replace(/\r\n/g, '\n');
const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');
const ascii = (s, what) => {
  const m = /[^\x00-\x7f]/.exec(s);
  if (m) throw new Error(`${what}: non-ASCII character ${JSON.stringify(m[0])} left after the import`);
  return s;
};

/** GLSL without comments; code lines are kept as they are (only trailing spaces trimmed). */
function stripComments(src) {
  const noBlock = src.replace(/\/\*[\s\S]*?\*\//g, '');
  const lines = [];
  for (const line of noBlock.split('\n')) {
    const i = line.indexOf('//');
    const code = (i >= 0 ? line.slice(0, i) : line).replace(/\s+$/, '');
    if (code === '' && line.trim() !== '') continue; // comment-only line
    lines.push(code);
  }
  return lines.join('\n').replace(/\n{3,}/g, '\n\n').replace(/^\n+/, '').replace(/\s+$/, '') + '\n';
}
const rename = (src) => renames.reduce((s, [a, b]) => s.replace(new RegExp(`\\b${a}\\b`, 'g'), b), src);

/** `export const NAME = { ... }` -> `export const NAME = {}` (brace matched; refuses when the table is not there). */
function emptyObject(src, name) {
  const head = `export const ${name} = {`;
  const at = src.indexOf(head);
  if (at < 0) throw new Error(`--core-empty: core/render.js has no "${head}"`);
  let depth = 0;
  for (let i = at + head.length - 1; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return `${src.slice(0, at)}export const ${name} = {}${src.slice(i + 1)}`;
  }
  throw new Error(`--core-empty: unbalanced braces after "${head}"`);
}

function literal(src, what) {
  if (src.includes('`') || src.includes('${') || src.includes('\\')) throw new Error(`${what}: contains a backtick, \${ or a backslash`);
  return '`' + src + '`';
}

const header = '// Generated by tools/import-backdrop-glsl.mjs; do not edit by hand (re-run the tool).\n';
const inputs = {};
const outputs = {};
fs.mkdirSync(glslOut, { recursive: true });
const glsl = (inName, outName, exportName) => {
  const raw = read(inName);
  inputs[inName] = sha(raw);
  const src = ascii(rename(stripComments(raw)), inName);
  outputs[`glsl/${outName}`] = sha(src);
  fs.writeFileSync(path.join(glslOut, `${outName}.ts`), `${header}// GLSL ES 1.00.\nexport const ${exportName} = ${literal(src, inName)};\n`);
};
glsl('glsl/common.glsl', 'common', 'COMMON_GLSL');
glsl('glsl/fullscreen.vert', 'vertex', 'VERTEX_GLSL');
for (const m of MODES) glsl(`glsl/${m}.frag`, m, `${m.toUpperCase()}_FRAG`);

let core = null;
if (fs.existsSync(path.join(from, 'core', 'render.js'))) {
  const raw = read('core/render.js');
  inputs['core/render.js'] = sha(raw);
  let src = raw;
  for (const name of coreEmpty) src = emptyObject(src, name);
  src = applyThresholdTags(src);
  ascii(src, 'core/render.js');
  outputs['core/render'] = sha(src);
  const tagged = Object.keys(THRESHOLD_TAGS).join(', ');
  const how = `${coreEmpty.length ? `byte for byte except the emptied tables ${coreEmpty.join(', ')}` : 'byte for byte except'}${coreEmpty.length ? ' and' : ''} the threshold-source tags on ${tagged}`;
  fs.mkdirSync(coreOut, { recursive: true });
  fs.writeFileSync(
    path.join(coreOut, 'render.ts'),
    `// @ts-nocheck\n${header}// The render core of the background generator contract, copied ${how} below this header (plain JavaScript).\n${src}`,
  );
  core = 'core/render.ts';
} else if (coreEmpty.length) {
  throw new Error('--core-empty given but the folder has no core/render.js');
}

const provenance = { label, contract, renames: Object.fromEntries(renames), comments: 'removed', coreEmptied: coreEmpty, thresholdTags: THRESHOLD_TAGS, inputs, outputs, core };
fs.writeFileSync(
  path.join(glslOut, 'provenance.ts'),
  `${header}/** Where the shader sources came from: label, uniform contract, renames, and the sha256 of each input and output. */\nexport const BACKDROP_GLSL_PROVENANCE = ${JSON.stringify(provenance, null, 2)} as const;\n`,
);
console.log(JSON.stringify(provenance, null, 1));
