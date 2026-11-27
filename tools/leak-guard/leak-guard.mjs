#!/usr/bin/env node
// leak-guard: blocks commits that would publish private material.
//
// Checks (pre-commit):
//   1. Author/committer e-mail must be a GitHub noreply address.
//   2. Staged files: blocked extensions (renders, audio, scene files) and size limit.
//   3. Added lines: e-mail addresses, absolute user/drive paths, repo config patterns,
//      optional non-ASCII-language guard, and the maintainer's PRIVATE patterns.
// Checks (commit-msg):  the commit message against the same text rules.
//
// Private patterns never live in a repository. They are read from
//   $LEAK_GUARD_PATTERNS  or  ~/.config/leak-guard/patterns.txt
// one case-insensitive regular expression per line ('#' starts a comment).
//
// Usage:
//   node leak-guard.mjs pre-commit
//   node leak-guard.mjs commit-msg <message-file>
//   node leak-guard.mjs scan <file...>      (manual check, e.g. on existing files)

import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const git = (...args) =>
  execFileSync("git", args, { encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });

const repoRoot = git("rev-parse", "--show-toplevel").trim();

const DEFAULT_CONFIG = {
  maxFileBytes: 2 * 1024 * 1024,
  blockedExtensions: [
    ".mp4", ".mov", ".mkv", ".webm", ".avi",
    ".wav", ".flac", ".mp3", ".aac", ".m4a", ".ogg",
    ".blend", ".blend1", ".exr", ".hdr",
  ],
  allowPaths: [],          // path prefixes exempt from extension/size checks
  forbidNonAscii: false,   // true for repos that must stay English-only
  extraPatterns: [],       // repo-level (non-private) regexes
};

function loadConfig() {
  const p = join(repoRoot, "leak-guard.config.json");
  if (!existsSync(p)) return DEFAULT_CONFIG;
  return { ...DEFAULT_CONFIG, ...JSON.parse(readFileSync(p, "utf8")) };
}

function loadPrivatePatterns() {
  const p = process.env.LEAK_GUARD_PATTERNS || join(homedir(), ".config", "leak-guard", "patterns.txt");
  if (!existsSync(p)) {
    console.error(`leak-guard: private pattern file not found (${p}).`);
    console.error("leak-guard: refusing to commit without it. Create it, or set LEAK_GUARD_PATTERNS.");
    process.exit(1);
  }
  return readFileSync(p, "utf8")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#"))
    .map((l) => new RegExp(l, "iu"));
}

const config = loadConfig();
const NOREPLY = /^[0-9]+\+[A-Za-z0-9-]+@users\.noreply\.github\.com$|^[A-Za-z0-9-]+@users\.noreply\.github\.com$/;

const builtinRules = [
  // Any e-mail except no-reply addresses (GitHub noreply, Co-Authored-By noreply@...).
  { name: "e-mail address", re: /(?<![A-Za-z0-9._%+-])(?!noreply@)(?![0-9]*\+?[A-Za-z0-9-]+@users\.noreply\.github\.com)[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/u },
  { name: "absolute user path", re: /\b[A-Za-z]:[\\/]+(Users|Documents and Settings)[\\/]/iu },
  { name: "absolute home path", re: /(^|[\s"'(=])\/(home|Users)\/[^\s/]+/u },
  { name: "absolute drive path", re: /\b[A-Za-z]:[\\/]+[A-Za-z0-9_.-]+/u },
];

let privateRules = [];

function textRules() {
  const rules = [...builtinRules];
  for (const s of config.extraPatterns) rules.push({ name: `repo pattern ${s}`, re: new RegExp(s, "iu") });
  privateRules.forEach((re, i) => rules.push({ name: `private pattern #${i + 1}`, re }));
  if (config.forbidNonAscii) rules.push({ name: "non-ASCII text (repo is English-only)", re: /[^\x00-\x7F]/u });
  return rules;
}

function checkText(label, lines) {
  const problems = [];
  const rules = textRules();
  lines.forEach(({ n, text }) => {
    for (const r of rules) {
      if (r.re.test(text)) problems.push(`${label}:${n}: ${r.name}`);
    }
  });
  return problems; // never echo the matched text itself
}

function allowed(path) {
  return config.allowPaths.some((p) => path.startsWith(p));
}

function preCommit() {
  const problems = [];
  for (const v of ["GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"]) {
    const ident = git("var", v);
    const mail = (ident.match(/<([^>]*)>/) || [])[1] || "";
    if (!NOREPLY.test(mail)) problems.push(`${v}: e-mail is not a GitHub noreply address`);
  }

  const staged = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    .split("\0").filter(Boolean);
  for (const f of staged) {
    if (f === "leak-guard.config.json") continue;
    const lower = f.toLowerCase();
    if (!allowed(f) && config.blockedExtensions.some((e) => lower.endsWith(e))) {
      problems.push(`${f}: blocked file type`);
      continue;
    }
    const size = Number(git("cat-file", "-s", `:${f}`).trim());
    if (!allowed(f) && size > config.maxFileBytes) problems.push(`${f}: ${size} bytes > limit`);
    problems.push(...checkText(f, [{ n: 0, text: f }]).map((p) => p.replace(":0:", " (path):")));
  }

  const diff = git("diff", "--cached", "-U0", "--no-color", "--diff-filter=ACMR", "--", ".", ":(exclude)leak-guard.config.json");
  let file = "?";
  let n = 0;
  const lines = [];
  for (const raw of diff.split("\n")) {
    if (raw.startsWith("+++ ")) { file = raw.replace(/^\+\+\+ (b\/)?/, ""); continue; }
    const h = raw.match(/^@@ -\d+(?:,\d+)? \+(\d+)/);
    if (h) { n = Number(h[1]); continue; }
    if (raw.startsWith("+") && !raw.startsWith("+++")) { lines.push({ file, n, text: raw.slice(1) }); n++; }
  }
  const byFile = new Map();
  for (const l of lines) {
    if (!byFile.has(l.file)) byFile.set(l.file, []);
    byFile.get(l.file).push(l);
  }
  for (const [f, ls] of byFile) problems.push(...checkText(f, ls));
  return problems;
}

function commitMsg(file) {
  const lines = readFileSync(file, "utf8").split(/\r?\n/)
    .map((text, i) => ({ n: i + 1, text }))
    .filter((l) => !l.text.startsWith("#"));
  return checkText("commit message", lines);
}

function scan(files) {
  const problems = [];
  for (const f of files) {
    if (statSync(f).isDirectory()) continue;
    const lines = readFileSync(f, "utf8").split(/\r?\n/).map((text, i) => ({ n: i + 1, text }));
    problems.push(...checkText(f, lines));
  }
  return problems;
}

const [mode, ...rest] = process.argv.slice(2);
privateRules = loadPrivatePatterns();
let problems;
if (mode === "pre-commit") problems = preCommit();
else if (mode === "commit-msg") problems = commitMsg(rest[0]);
else if (mode === "scan") problems = scan(rest);
else { console.error("usage: leak-guard.mjs pre-commit | commit-msg <file> | scan <file...>"); process.exit(2); }

if (problems.length) {
  console.error("leak-guard: commit blocked.");
  for (const p of problems) console.error("  - " + p);
  console.error("Move private material to the maintainer's notes, or adjust leak-guard.config.json (allowPaths) for legitimate files.");
  process.exit(1);
}
