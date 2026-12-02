#!/usr/bin/env node
// leak-guard: blocks commits that would publish private material.
//
// Checks (pre-commit):
//   1. Author/committer e-mail must be a GitHub noreply address.
//   2. Staged files: blocked extensions (renders, audio, scene files) and size limit.
//   3. Added lines: e-mail addresses, absolute user/drive paths, repo config patterns,
//      optional non-ASCII-language guard, path-scoped config patterns (scopedPatterns:
//      [{pattern, exceptPaths}], applied to every file except the excepted paths), and the
//      maintainer's PRIVATE patterns.
//      ruleExceptions: [{path, rules}] lets ONE exact existing file skip ONLY the listed built-in or exact extraPattern text
//      rules (everything else still applies to it); a malformed or stale entry stops leak-guard with exit 1.
// Checks (commit-msg):  the commit message against the same text rules.
// Checks (pre-push):    for every commit being pushed (new branches: commits not on any remote ref):
//   author/committer e-mail is noreply, the message and the added diff lines pass the text rules,
//   and the commit is not in the purged list.
// Audit:                the same per-commit checks over every commit reachable from all local
//   branches and tags (refs matching backup/* are reported separately as local-only), plus purged
//   SHAs that are still reachable locally; with --remote, each purged SHA of this repo must
//   return 404 on GitHub (checked with `gh api`).
//
// Private patterns never live in a repository. They are read from
//   $LEAK_GUARD_PATTERNS  or  ~/.config/leak-guard/patterns.txt
// one case-insensitive regular expression per line ('#' starts a comment).
//
// The purged list is read from
//   $LEAK_GUARD_PURGED  or  ~/.config/leak-guard/purged-shas.txt
// Lines are "<owner/name><TAB><sha>", or a bare "<sha>" meaning any repo; '#' starts a comment.
// GitHub answers an unknown abbreviated SHA with 422 "No commit found"; that counts as not served as well.
// $LEAK_GUARD_GH overrides the gh executable (a .js/.mjs file is run with node; used by the tests).
//
// Matched text is never printed: problems name the commit, file, line and rule only.
//
// Usage:
//   node leak-guard.mjs pre-commit
//   node leak-guard.mjs commit-msg <message-file>
//   node leak-guard.mjs pre-push [<remote-name> <remote-url>]   (ref list on stdin, as git sends it)
//   node leak-guard.mjs audit [--remote]
//   node leak-guard.mjs scan <file...>      (manual check, e.g. on existing files)

import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join, relative, resolve } from "node:path";

const git = (...args) =>
  execFileSync("git", args, { encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });

// Fixed diff options: no rename detection (a renamed file must still show its added lines),
// fixed a/ b/ prefixes (a local diff.*Prefix setting must not change the paths), unquoted
// paths, and no external diff or textconv driver.
const DIFF_OPTS = ["--no-renames", "--src-prefix=a/", "--dst-prefix=b/", "--no-ext-diff", "--no-textconv"];
const QUOTE = ["-c", "core.quotePath=false"];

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
  scopedPatterns: [],      // [{pattern, exceptPaths, name?, flags?}]: regex applied everywhere except exceptPaths
  ruleExceptions: [],      // [{path, rules}]: ONE exact file may skip ONLY the listed text rules (see below)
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
    console.error("leak-guard: refusing to continue without it. Create it, or set LEAK_GUARD_PATTERNS.");
    process.exit(1);
  }
  return readFileSync(p, "utf8")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#"))
    .map((l) => new RegExp(l, "iu"));
}

const config = loadConfig();

// ---- path-scoped patterns ----
// exceptPaths entries: an exact path, a directory prefix ("audio/" or "audio"), or a glob where
// "*" matches within one path segment ("dir/*" = direct children only), "**" matches across
// segments and "?" one character. A glob that ends with "/" covers everything below it.
// Scoped pattern flags: "g" and "y" are stripped (stateful); default "iu". Text is NFC-normalized
// before scoped matching.
const normPath = (p) => String(p).replace(/\\/g, "/").replace(/^(\.\/)+/, "");

function globToRegExp(glob) {
  let g = normPath(glob);
  if (g.endsWith("/")) g += "**";
  let re = "";
  for (let i = 0; i < g.length; i++) {
    const c = g[i];
    if (c === "*") {
      if (g[i + 1] === "*") {
        i++;
        if (g[i + 1] === "/") { i++; re += "(?:.*/)?"; } else re += ".*";
      } else re += "[^/]*";
    } else if (c === "?") re += "[^/]";
    else re += c.replace(/[.+^${}()|[\]\\]/g, "\\$&");
  }
  return new RegExp(`^${re}$`);
}

function pathExcepted(path, specs) {
  const p = normPath(path);
  return specs.some((s) => {
    const spec = normPath(s);
    if (/[*?]/.test(spec)) return globToRegExp(spec).test(p);
    return p === spec || p.startsWith(spec.endsWith("/") ? spec : spec + "/");
  });
}

function compileScoped(list) {
  if (!Array.isArray(list)) throw new Error("leak-guard.config.json: scopedPatterns must be an array");
  return list.map((e, i) => {
    if (!e || typeof e.pattern !== "string") throw new Error(`leak-guard.config.json: scopedPatterns[${i}].pattern must be a string`);
    const except = e.exceptPaths ?? [];
    if (!Array.isArray(except) || except.some((x) => typeof x !== "string")) {
      throw new Error(`leak-guard.config.json: scopedPatterns[${i}].exceptPaths must be an array of strings`);
    }
    // "g" and "y" make RegExp.test stateful (lastIndex) and would skip matches, so they are stripped.
    const flags = String(e.flags || "iu").replace(/[gy]/g, "");
    let re;
    try { re = new RegExp(e.pattern, flags); } catch (err) {
      throw new Error(`leak-guard.config.json: scopedPatterns[${i}] is not a valid regular expression or flags (${err.message.split(":")[0]})`);
    }
    return { name: `scoped pattern ${e.name || "#" + (i + 1)}`, re, except };
  });
}

// ---- per-file rule exceptions ----
// ruleExceptions: [{path, rules}]. `path` is one exact repo-relative file (no globs, no directories) that
// must exist; `rules` lists the only text rules that file may skip: a built-in rule name ("e-mail address",
// "absolute user path", "absolute home path", "absolute drive path") or {"extraPattern": "<exact text of one extraPatterns entry>"}. Every other rule
// (private patterns, scoped patterns, non-ASCII guard, the remaining built-ins) still applies to that file.
// Any malformed entry, unknown rule name or missing file stops leak-guard with exit 1 (it never allows silently).
const BUILTIN_NAMES = ["e-mail address", "absolute user path", "absolute home path", "absolute drive path"];

function compileRuleExceptions(list) {
  if (!Array.isArray(list)) throw new Error("leak-guard.config.json: ruleExceptions must be an array");
  const byPath = new Map();
  list.forEach((e, i) => {
    const where = `leak-guard.config.json: ruleExceptions[${i}]`;
    if (!e || typeof e.path !== "string" || !e.path) throw new Error(`${where}.path must be a non-empty string`);
    const p = normPath(e.path);
    if (/[*?]/.test(p) || p.endsWith("/") || p.startsWith("/") || p.split("/").includes("..")) {
      throw new Error(`${where}.path must be one exact repo-relative file (no globs, directories or ..)`);
    }
    if (!existsSync(join(repoRoot, p)) || !statSync(join(repoRoot, p)).isFile()) {
      throw new Error(`${where}.path does not name an existing file`);
    }
    if (!Array.isArray(e.rules) || e.rules.length === 0) {
      throw new Error(`${where}.rules must be a non-empty array of rule names`);
    }
    const names = new Set();
    for (const r of e.rules) {
      if (r && typeof r === "object" && !Array.isArray(r)) {
        // An extraPatterns rule is bound by its exact pattern text, never by position: adding or reordering
        // patterns must not move the exemption to a different pattern.
        if (Object.keys(r).length !== 1 || typeof r.extraPattern !== "string") {
          throw new Error(`${where}.rules has an unknown rule object`);
        }
        if (!config.extraPatterns.includes(r.extraPattern)) {
          throw new Error(`${where}.rules: extraPattern does not match any configured extraPatterns entry`);
        }
        names.add(`repo pattern ${r.extraPattern}`);
      } else if (typeof r === "string" && BUILTIN_NAMES.includes(r)) names.add(r);
      else throw new Error(`${where}.rules has an unknown rule name`);
    }
    byPath.set(p, new Set([...(byPath.get(p) ?? []), ...names]));
  });
  return byPath;
}

let ruleExceptions;
try { ruleExceptions = compileRuleExceptions(config.ruleExceptions); } catch (err) {
  console.error(err.message);
  process.exit(1);
}

let scopedRules;
try { scopedRules = compileScoped(config.scopedPatterns); } catch (err) {
  console.error(err.message);
  process.exit(1);
}
// GitHub noreply identities, plus exactly the web-flow committer address GitHub uses for merges.
const NOREPLY = /^[0-9]+\+[A-Za-z0-9-]+@users\.noreply\.github\.com$|^[A-Za-z0-9-]+@users\.noreply\.github\.com$|^noreply@github\.com$/;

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

// `path` is the repo-relative file the lines belong to (null: no file, e.g. a commit message).
// Scoped patterns skip files matched by their exceptPaths; every other rule always applies.
function checkText(label, lines, path = null) {
  const problems = [];
  const rules = textRules();
  const scoped = scopedRules.filter((r) => path === null || !pathExcepted(path, r.except));
  const skip = path === null ? null : ruleExceptions.get(normPath(path));
  lines.forEach(({ n, text }) => {
    const nfc = text.normalize("NFC"); // decomposed letters must not slip past scoped patterns
    for (const r of scoped) {
      if (r.re.test(nfc)) problems.push(`${label}:${n}: ${r.name}`);
    }
    for (const r of rules) {
      if (skip && skip.has(r.name)) continue;
      if (r.re.test(text)) problems.push(`${label}:${n}: ${r.name}`);
    }
  });
  return problems; // never echo the matched text itself
}

function allowed(path) {
  return config.allowPaths.some((p) => path.startsWith(p));
}

// Added lines of a unified diff, grouped by file: Map<file, [{n, text}]>.
function addedLines(diff) {
  let file = "?";
  let n = 0;
  let inHunk = false; // "+++ " is a file header only between "diff --git" and the first "@@"
  const byFile = new Map();
  for (const raw of diff.split("\n")) {
    if (raw.startsWith("diff --git ") || raw.startsWith("diff --cc ")) { inHunk = false; continue; }
    if (!inHunk && raw.startsWith("+++ ")) { file = raw.replace(/^\+\+\+ (b\/)?/, "").replace(/\t+$/, ""); continue; }
    const h = raw.match(/^@@ -\d+(?:,\d+)? \+(\d+)/);
    if (h) { n = Number(h[1]); inHunk = true; continue; }
    if (inHunk && raw.startsWith("+")) {
      if (!byFile.has(file)) byFile.set(file, []);
      byFile.get(file).push({ n, text: raw.slice(1) });
      n++;
    }
  }
  return byFile;
}

function preCommit() {
  const problems = [];
  for (const v of ["GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"]) {
    const ident = git("var", v);
    const mail = (ident.match(/<([^>]*)>/) || [])[1] || "";
    if (!NOREPLY.test(mail)) problems.push(`${v}: e-mail is not a GitHub noreply address`);
  }

  const staged = git(...QUOTE, "diff", "--cached", ...DIFF_OPTS, "--name-only", "--diff-filter=ACMR", "-z")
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
    problems.push(...checkText(f, [{ n: 0, text: f }], f).map((p) => p.replace(":0:", " (path):")));
  }

  const diff = git(...QUOTE, "diff", "--cached", ...DIFF_OPTS, "-U0", "--no-color", "--diff-filter=ACMR", "--", ".", ":(exclude)leak-guard.config.json");
  for (const [f, ls] of addedLines(diff)) problems.push(...checkText(f, ls, f));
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
    problems.push(...checkText(f, lines, normPath(relative(realpathSync.native(repoRoot), realpathSync.native(resolve(f))))));
  }
  return problems;
}

// ---- history checks (pre-push, audit) ----

const ZERO = /^0+$/;
const LOCAL_ONLY = /^refs\/(heads|tags)\/backup\//;
const short = (sha) => sha.slice(0, 10);

function gitOk(...args) {
  try { git(...args); return true; } catch { return false; }
}

function revList(args) {
  return git("rev-list", ...args).split("\n").map((l) => l.trim()).filter(Boolean);
}

function parseOwnerRepo(url) {
  const m = String(url || "").trim().match(/github\.com[:/]+([^/\s]+)\/([^/\s]+?)(?:\.git)?\/?$/i);
  return m ? { owner: m[1], repo: m[2] } : null;
}

// owner/repo from a remote URL (if it is a GitHub one), else from the origin remote.
function originRepo(urlHint) {
  if (parseOwnerRepo(urlHint)) return parseOwnerRepo(urlHint);
  try { return parseOwnerRepo(git("remote", "get-url", "origin")); } catch { return null; }
}

// Purged list: [{repo: "owner/name" (lower-case) | null for any repo, sha}]. A missing file means no list.
function loadPurged() {
  const p = process.env.LEAK_GUARD_PURGED || join(homedir(), ".config", "leak-guard", "purged-shas.txt");
  if (!existsSync(p)) {
    console.error("leak-guard: purged-SHA list not found; the purged-SHA checks are skipped.");
    return [];
  }
  const out = [];
  for (const raw of readFileSync(p, "utf8").split(/\r?\n/)) {
    const line = raw.replace(/(^|\s)#.*$/, "").trim();
    if (!line) continue;
    const parts = line.split(/\s+/);
    const sha = parts[parts.length - 1].toLowerCase();
    if (!/^[0-9a-f]{7,40}$/.test(sha)) continue;
    out.push({ repo: parts.length > 1 ? parts[0].toLowerCase() : null, sha });
  }
  return out;
}

function purgedFor(purged, slug) {
  const mine = slug ? `${slug.owner}/${slug.repo}`.toLowerCase() : null;
  return purged.filter((e) => e.repo === null || e.repo === mine);
}

// Purged entries may be abbreviated; a commit matches when its SHA starts with the entry.
const purgedHit = (entries, sha) => entries.some((e) => sha.toLowerCase().startsWith(e.sha));

// Checks one commit against every rule; never echoes matched text.
function checkCommit(sha, entries) {
  const id = short(sha);
  const problems = [];
  const idents = git("show", "-s", "--format=%ae%n%ce", sha).split("\n");
  [["author", idents[0]], ["committer", idents[1]]].forEach(([who, mail]) => {
    if (!NOREPLY.test((mail || "").trim())) problems.push(`${id}: ${who} e-mail is not a GitHub noreply address`);
  });
  const msg = git("show", "-s", "--format=%B", sha).split(/\r?\n/).map((text, i) => ({ n: i + 1, text }));
  problems.push(...checkText(`${id} message`, msg));
  const diff = git(...QUOTE, "show", ...DIFF_OPTS, "--format=", "-m", "--first-parent", "-U0", "--no-color", "--diff-filter=ACMR",
    sha, "--", ".", ":(exclude)leak-guard.config.json");
  for (const [f, ls] of addedLines(diff)) problems.push(...checkText(`${id} ${f}`, ls, f));
  if (purgedHit(entries, sha)) problems.push(`${id}: commit is in the purged list`);
  return problems;
}

function prePush(args) {
  const input = readFileSync(0, "utf8");
  const entries = purgedFor(loadPurged(), originRepo(args[1]));
  const seen = new Set();
  const problems = [];
  for (const line of input.split(/\r?\n/)) {
    const [, localSha, , remoteSha] = line.trim().split(/\s+/);
    if (!localSha || ZERO.test(localSha)) continue; // deleting a ref
    const known = remoteSha && !ZERO.test(remoteSha) && gitOk("cat-file", "-e", `${remoteSha}^{commit}`);
    // new branch (or unknown remote sha): commits not already on any remote ref
    const range = known ? [`${remoteSha}..${localSha}`] : [localSha, "--not", "--remotes"];
    for (const sha of revList(range)) {
      if (seen.has(sha)) continue;
      seen.add(sha);
      problems.push(...checkCommit(sha, entries));
    }
  }
  return problems;
}

function runGh(args) {
  const gh = process.env.LEAK_GUARD_GH || "gh";
  const [cmd, argv] = /\.m?js$/.test(gh) ? [process.execPath, [gh, ...args]] : [gh, args];
  try {
    return { ok: true, text: execFileSync(cmd, argv, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }) };
  } catch (e) {
    return { ok: false, text: `${e.stderr || ""}${e.stdout || ""}${e.code === "ENOENT" ? "gh not found" : ""}` };
  }
}

function audit(args) {
  const remote = args.includes("--remote");
  const slug = originRepo();
  const entries = purgedFor(loadPurged(), slug);
  const refs = git("for-each-ref", "--format=%(refname)", "refs/heads", "refs/tags")
    .split("\n").map((r) => r.trim()).filter(Boolean);
  const normal = refs.filter((r) => !LOCAL_ONLY.test(r));
  const localOnly = refs.filter((r) => LOCAL_ONLY.test(r));
  const problems = [];

  const commits = normal.length ? revList(normal) : [];
  for (const sha of commits) problems.push(...checkCommit(sha, entries));
  for (const sha of commits) {
    if (purgedHit(entries, sha)) problems.push(`${short(sha)}: purged commit is still reachable locally`);
  }
  console.log(`leak-guard audit: ${commits.length} commit(s) on ${normal.length} ref(s) checked.`);

  if (localOnly.length) {
    const onlyThere = revList(localOnly).filter((c) => !commits.includes(c));
    const purgedThere = onlyThere.filter((c) => purgedHit(entries, c));
    console.log(`leak-guard audit: local-only refs, not scanned and never to be pushed: ${localOnly.map((r) => r.replace(/^refs\//, "")).join(", ")}`);
    console.log(`leak-guard audit: ${onlyThere.length} commit(s) are reachable only from them, ${purgedThere.length} of those purged.`);
  }

  if (remote) {
    if (!slug) problems.push("remote check: could not derive owner/repo from the origin URL");
    else if (!runGh(["api", `repos/${slug.owner}/${slug.repo}`, "--jq", ".full_name"]).ok) {
      // A repo-level 404 (no access, wrong account, renamed repo) would make every
      // purged SHA look "not served", so the remote check must fail instead.
      problems.push("remote check: the repository itself is not accessible with the current gh login; purged SHAs were not verified");
    } else {
      const targets = [...new Set(entries.map((e) => e.sha))];
      for (const sha of targets) {
        const r = runGh(["api", `repos/${slug.owner}/${slug.repo}/commits/${sha}`]);
        if (r.ok) problems.push(`${short(sha)}: purged commit is still reachable on GitHub`);
        else if (/\b404\b|Not Found|No commit found/i.test(r.text)) console.log(`leak-guard audit: ${short(sha)} is not served by GitHub (404/422, ok).`);
        else problems.push(`${short(sha)}: could not verify on GitHub (gh failed with something other than 404)`);
      }
      console.log(`leak-guard audit: ${targets.length} purged SHA(s) checked on GitHub.`);
    }
  }
  return problems;
}

const [mode, ...rest] = process.argv.slice(2);
privateRules = loadPrivatePatterns();
let problems;
if (mode === "pre-commit") problems = preCommit();
else if (mode === "commit-msg") problems = commitMsg(rest[0]);
else if (mode === "scan") problems = scan(rest);
else if (mode === "pre-push") problems = prePush(rest);
else if (mode === "audit") problems = audit(rest);
else { console.error("usage: leak-guard.mjs pre-commit | commit-msg <file> | pre-push | audit [--remote] | scan <file...>"); process.exit(2); }

if (problems.length) {
  console.error(mode === "audit" ? "leak-guard: audit found problems."
    : mode === "pre-push" ? "leak-guard: push blocked." : "leak-guard: commit blocked.");
  for (const p of problems) console.error("  - " + p);
  if (mode !== "audit") {
    console.error("Move private material to the maintainer's notes, or adjust leak-guard.config.json for legitimate files (allowPaths for type/size rules, scopedPatterns[].exceptPaths for scoped text rules).");
  }
  process.exit(1);
}
if (mode === "audit") console.log("leak-guard audit: no problems found.");
