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
//   return 404 on GitHub (checked with `gh api`). When every failing commit is already reachable
//   from refs/remotes/*, audit says so: a local fix cannot help, the history must be rewritten (#208).
// CI (ci --base <sha|zero> --head <sha>): the pre-push per-commit checks over a range, after the push
//   (a server-side backstop for clones that run no hooks). The range:
//   - base present locally (ancestor or not, e.g. a force-push): base..head;
//   - base zero, empty or not present locally (new branch, or a force-push whose old tip was not
//     fetched): the full history of head. No remote-tracking ref is excluded: other branches may
//     hold commits that no CI run checked (a branch pushed without a pull request), and in a CI
//     clone the pushed branch itself is a remote-tracking ref.
//   - a shallow clone fails: a missing base would silently shrink the range (use fetch-depth: 0).
//   A missing private pattern file stops ci like every other mode, unless --no-private-patterns (or
//   LEAK_GUARD_NO_PRIVATE_PATTERNS=1) is given: then ci runs without them and prints that it did.
// Doctor:               checks this clone outside the hooks (setup/preflight scripts, `npm run doctor`):
//   core.hooksPath must resolve to the repository's .githooks folder with the hook files in it, and
//   the effective author and committer identities (`git var`) must be GitHub noreply addresses.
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
//   node leak-guard.mjs ci --base <sha|zero> --head <sha> [--no-private-patterns]
//   node leak-guard.mjs doctor
//   node leak-guard.mjs scan <file...>      (manual check, e.g. on existing files)

import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";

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

// allowMissing (ci mode only): a missing file returns null instead of stopping.
function loadPrivatePatterns({ allowMissing = false } = {}) {
  const p = process.env.LEAK_GUARD_PATTERNS || join(homedir(), ".config", "leak-guard", "patterns.txt");
  if (!existsSync(p)) {
    if (allowMissing) return null;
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

// The effective identity, as git would use it for the next commit (config and GIT_* variables).
function identityProblems() {
  const problems = [];
  for (const v of ["GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"]) {
    let ident;
    try {
      ident = execFileSync("git", ["var", v], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
    } catch {
      problems.push(`${v}: no identity is configured (git var failed)`);
      continue;
    }
    const mail = (ident.match(/<([^>]*)>/) || [])[1] || "";
    if (!NOREPLY.test(mail)) problems.push(`${v}: e-mail is not a GitHub noreply address`);
  }
  return problems;
}

function preCommit() {
  const problems = identityProblems();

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
    problems.push(...checkRange(range, entries, seen));
  }
  return problems;
}

// The per-commit checks over the commits of a rev-list range; shared by pre-push and ci.
function checkRange(range, entries, seen) {
  const problems = [];
  for (const sha of revList(range)) {
    if (seen.has(sha)) continue;
    seen.add(sha);
    problems.push(...checkCommit(sha, entries));
  }
  return problems;
}

const resolveCommit = (rev) => {
  try { return git("rev-parse", "--verify", "--quiet", `${rev}^{commit}`).trim() || null; } catch { return null; }
};

// ci --base <sha|zero> --head <sha> [--no-private-patterns]: the pre-push checks over one range, after the push.
// The range rule is described in the header comment; every run prints the rule it used and the commit count.
function ci(args) {
  const opt = (name) => {
    const i = args.indexOf(name);
    if (i >= 0) return args[i + 1] ?? "";
    const eq = args.find((a) => a.startsWith(`${name}=`));
    return eq === undefined ? undefined : eq.slice(name.length + 1);
  };
  const baseArg = (opt("--base") ?? "").trim();
  const headArg = (opt("--head") ?? "").trim();
  if (!headArg || headArg.startsWith("--")) {
    console.error("usage: leak-guard.mjs ci --base <sha|zero> --head <sha> [--no-private-patterns]");
    process.exit(2);
  }

  const allowMissing = args.includes("--no-private-patterns") || process.env.LEAK_GUARD_NO_PRIVATE_PATTERNS === "1";
  const loaded = loadPrivatePatterns({ allowMissing });
  if (loaded === null) {
    console.log("leak-guard ci: private pattern file not found; private patterns were NOT checked (--no-private-patterns or LEAK_GUARD_NO_PRIVATE_PATTERNS=1).");
  } else privateRules = loaded;

  if (git("rev-parse", "--is-shallow-repository").trim() === "true") {
    console.error("leak-guard ci: this clone is shallow; the range cannot be checked reliably (fetch the full history, e.g. fetch-depth: 0).");
    process.exit(1);
  }

  const head = resolveCommit(headArg);
  if (!head) {
    console.error(`leak-guard ci: head ${short(headArg)} is not a commit in this clone (fetch the full history, e.g. fetch-depth: 0).`);
    process.exit(1);
  }

  const zero = !baseArg || baseArg.startsWith("--") || ZERO.test(baseArg) || baseArg === "zero";
  const base = zero ? null : resolveCommit(baseArg);
  let range;
  let rule;
  if (base) {
    range = [`${base}..${head}`];
    rule = gitOk("merge-base", "--is-ancestor", base, head)
      ? `${short(base)}..${short(head)}`
      : `${short(base)}..${short(head)} (base is not an ancestor of head, e.g. a force-push: commits of head not reachable from base)`;
  } else {
    // Nothing is excluded: another remote-tracking ref may hold commits that no CI run has checked
    // (a branch pushed without a pull request), and in a CI clone the pushed branch is one of them.
    const why = zero ? "zero or empty base (new branch)" : `base ${short(baseArg)} is not present in this clone (e.g. a force-push)`;
    range = [head];
    rule = `${why}: full history of ${short(head)}`;
  }

  const entries = purgedFor(loadPurged(), originRepo());
  const seen = new Set();
  const problems = checkRange(range, entries, seen);
  console.log(`leak-guard ci: range ${rule}; ${seen.size} commit(s) checked.`);
  return problems;
}

// doctor: is this clone set up so that the hooks run, with a noreply identity? Runs outside the hooks.
const HOOK_DIR = ".githooks";
const HOOK_FILES = ["pre-commit", "commit-msg", "pre-push"];

function doctor() {
  const problems = [];
  const want = join(repoRoot, HOOK_DIR);
  let configured = "";
  try { configured = git("config", "--type=path", "--get", "core.hooksPath").trim(); } catch { /* unset */ }
  const real = (p) => { try { return realpathSync.native(p); } catch { return null; } };
  if (!configured) {
    problems.push(`core.hooksPath is not set; no hook runs in this clone (run: git config core.hooksPath ${HOOK_DIR})`);
  } else {
    const got = real(resolve(repoRoot, configured));
    // In a linked worktree an absolute path to the main checkout's .githooks also runs the hooks.
    let mainCheckout = null;
    try { mainCheckout = dirname(resolve(repoRoot, git("rev-parse", "--git-common-dir").trim())); } catch { /* not a repo */ }
    const accepted = [real(want), mainCheckout && real(join(mainCheckout, HOOK_DIR))].filter(Boolean);
    const eq = (a, b) => (process.platform === "win32" ? a.toLowerCase() === b.toLowerCase() : a === b);
    const same = got && accepted.some((e) => eq(got, e));
    if (!same) problems.push(`core.hooksPath does not resolve to this repository's ${HOOK_DIR} folder (run: git config core.hooksPath ${HOOK_DIR})`);
  }
  for (const f of HOOK_FILES) {
    const p = join(want, f);
    if (!existsSync(p) || !statSync(p).isFile()) problems.push(`${HOOK_DIR}/${f} is missing`);
    else if (process.platform !== "win32" && !(statSync(p).mode & 0o111)) problems.push(`${HOOK_DIR}/${f} is not executable; git skips it`);
  }
  problems.push(...identityProblems());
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
  const failing = [];
  for (const sha of commits) {
    const found = checkCommit(sha, entries);
    if (found.length) failing.push(sha);
    problems.push(...found);
  }
  for (const sha of commits) {
    if (purgedHit(entries, sha)) problems.push(`${short(sha)}: purged commit is still reachable locally`);
  }
  console.log(`leak-guard audit: ${commits.length} commit(s) on ${normal.length} ref(s) checked.`);

  // Commits that are already on the remote cannot be fixed by a local amend or rebase alone.
  if (failing.length) {
    const onRemote = new Set(revList(["--remotes=origin"]));
    const pushed = failing.filter((sha) => onRemote.has(sha));
    if (pushed.length) {
      const which = pushed.length === failing.length ? "Every failing commit is" : `${pushed.length} of ${failing.length} failing commits are`;
      afterNotes.push(
        `${which} already on the remote (reachable from refs/remotes/origin/*, as of the last fetch): ${pushed.map(short).join(", ")}.`,
        "A local fix will not help for those: removing them needs a history rewrite and a force-push. Recovery steps: see #208.",
      );
    }
  }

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

const afterNotes = []; // printed after the problem list

const [mode, ...rest] = process.argv.slice(2);
const USAGE = "usage: leak-guard.mjs pre-commit | commit-msg <file> | pre-push | audit [--remote] | scan <file...>"
  + " | ci --base <sha|zero> --head <sha> [--no-private-patterns] | doctor";
// doctor never needs the private patterns (a clone without them must still be diagnosable);
// ci loads them itself, so that only ci can run without them (--no-private-patterns).
if (!["doctor", "ci"].includes(mode)) privateRules = loadPrivatePatterns();
let problems;
if (mode === "pre-commit") problems = preCommit();
else if (mode === "commit-msg") problems = commitMsg(rest[0]);
else if (mode === "scan") problems = scan(rest);
else if (mode === "pre-push") problems = prePush(rest);
else if (mode === "audit") problems = audit(rest);
else if (mode === "ci") problems = ci(rest);
else if (mode === "doctor") problems = doctor();
else { console.error(USAGE); process.exit(2); }

const HEADLINE = {
  audit: "leak-guard: audit found problems.",
  "pre-push": "leak-guard: push blocked.",
  ci: "leak-guard ci: the range has problems (detected after the push).",
  doctor: "leak-guard doctor: this clone is not set up for leak-guard.",
};
if (problems.length) {
  console.error(HEADLINE[mode] ?? "leak-guard: commit blocked.");
  for (const p of problems) console.error("  - " + p);
  for (const n of afterNotes) console.error(n);
  if (!["audit", "doctor"].includes(mode)) {
    console.error("Move private material to the maintainer's notes, or adjust leak-guard.config.json for legitimate files (allowPaths for type/size rules, scopedPatterns[].exceptPaths for scoped text rules).");
  }
  if (mode === "ci") console.error("Commits that are already on the remote need a history rewrite; recovery steps: see #208.");
  process.exit(1);
}
if (mode === "audit") console.log("leak-guard audit: no problems found.");
if (mode === "ci") console.log("leak-guard ci: no problems found.");
if (mode === "doctor") console.log("leak-guard doctor: ok (core.hooksPath and the hook files are in place, the identity is a GitHub noreply address).");
