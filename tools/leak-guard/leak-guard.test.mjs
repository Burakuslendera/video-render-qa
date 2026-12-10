// Tests for the leak-guard history modes (pre-push, audit, ci) and doctor. Run: node --test tools/leak-guard
// Every test works in a throw-away git repo under the OS temp dir; the private pattern is synthetic.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "leak-guard.mjs");
const NOREPLY = "1+tester@users.noreply.github.com";
const SECRET = "zzsecretzz"; // synthetic private pattern for the tests
const ZEROS = "0".repeat(40);
const BAD_MAIL = "someone" + "@" + "example.org"; // built at run time so the file itself holds no address

function sandbox() {
  const dir = mkdtempSync(join(tmpdir(), "lg-test-"));
  const repo = join(dir, "repo");
  const env = {
    ...process.env,
    LEAK_GUARD_PATTERNS: join(dir, "patterns.txt"),
    LEAK_GUARD_PURGED: join(dir, "purged.txt"),
    GIT_CONFIG_GLOBAL: join(dir, "gitconfig"),
    GIT_CONFIG_NOSYSTEM: "1",
  };
  delete env.LEAK_GUARD_GH;
  writeFileSync(env.LEAK_GUARD_PATTERNS, `# test\n${SECRET}\n`);
  writeFileSync(env.LEAK_GUARD_PURGED, "");
  writeFileSync(env.GIT_CONFIG_GLOBAL, "");
  const git = (...a) => execFileSync("git", a, { cwd: repo, env, encoding: "utf8" }).trim();
  execFileSync("git", ["init", "-q", "-b", "main", repo], { env });
  git("config", "user.name", "Tester");
  git("config", "user.email", NOREPLY);
  git("config", "commit.gpgsign", "false");
  git("remote", "add", "origin", "https://github.com/Owner/Repo.git");
  let counter = 0;
  const commit = (content, msg = "change", extraEnv = {}) => {
    writeFileSync(join(repo, `f${++counter}.txt`), content + "\n");
    git("add", "-A");
    execFileSync("git", ["commit", "-q", "-m", msg], { cwd: repo, env: { ...env, ...extraEnv } });
    return git("rev-parse", "HEAD");
  };
  const run = (args, input = "") =>
    spawnSync(process.execPath, [SCRIPT, ...args], { cwd: repo, env, input, encoding: "utf8" });
  const prePush = (lines) =>
    run(["pre-push", "origin", "https://github.com/Owner/Repo.git"], lines.join("\n") + "\n");
  const setPurged = (text) => writeFileSync(env.LEAK_GUARD_PURGED, text);
  return { dir, repo, env, git, commit, run, prePush, setPurged, done: () => rmSync(dir, { recursive: true, force: true }) };
}

const out = (r) => r.stdout + r.stderr;
const update = (remote, local, remoteSha) => `refs/heads/${local} ${remote} refs/heads/${local} ${remoteSha}`;

test("pre-push passes clean commits on an existing branch", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit("world");
    const r = s.prePush([update(head, "main", base)]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("pre-push blocks a non-noreply author e-mail", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit("world", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    const r = s.prePush([update(head, "main", base)]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /author e-mail is not a GitHub noreply/);
    assert.ok(!out(r).includes("example.org"));
  } finally { s.done(); }
});

test("pre-push blocks a non-noreply committer e-mail", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit("world", "change", { GIT_COMMITTER_EMAIL: BAD_MAIL });
    const r = s.prePush([update(head, "main", base)]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /committer e-mail is not a GitHub noreply/);
  } finally { s.done(); }
});

test("pre-push blocks private text in the diff and never echoes it", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit(`this has ${SECRET} inside`);
    const r = s.prePush([update(head, "main", base)]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /private pattern #1/);
    assert.ok(!out(r).includes(SECRET));
  } finally { s.done(); }
});

test("pre-push blocks private text in the commit message and never echoes it", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit("world", `note about ${SECRET}`);
    const r = s.prePush([update(head, "main", base)]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, / message:\d+: private pattern #1/);
    assert.ok(!out(r).includes(SECRET));
  } finally { s.done(); }
});

test("pre-push only inspects commits that are new relative to the remote sha", () => {
  const s = sandbox();
  try {
    const old = s.commit(`old ${SECRET}`); // already on the remote: not re-checked
    const head = s.commit("clean");
    const r = s.prePush([update(head, "main", old)]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("pre-push blocks a purged SHA (full entry, abbreviated entry, bare entry)", () => {
  const entries = [
    (sha) => `Owner/Repo\t${sha}\n`,
    (sha) => `owner/repo\t${sha.slice(0, 7)}\n`,
    (sha) => `# comment\n${sha.slice(0, 7)}  # trailing comment\n`,
  ];
  for (const mk of entries) {
    const s = sandbox();
    try {
      const base = s.commit("hello");
      const head = s.commit("world");
      s.setPurged(mk(head));
      const r = s.prePush([update(head, "main", base)]);
      assert.equal(r.status, 1);
      assert.match(r.stderr, /commit is in the purged list/);
    } finally { s.done(); }
  }
});

test("purged entries of another repo do not apply", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit("world");
    s.setPurged(`Other/Thing\t${head}\n`);
    const r = s.prePush([update(head, "main", base)]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("pre-push on a new branch checks commits not on any remote ref", () => {
  const s = sandbox();
  try {
    const onRemote = s.commit(`published ${SECRET}`); // pretend it is already on the remote
    s.git("update-ref", "refs/remotes/origin/main", onRemote);
    s.git("checkout", "-q", "-b", "feature");
    const clean = s.commit("clean work");
    let r = s.prePush([update(clean, "feature", ZEROS)]);
    assert.equal(r.status, 0, out(r));
    const bad = s.commit(`new ${SECRET}`);
    r = s.prePush([update(bad, "feature", ZEROS)]);
    assert.equal(r.status, 1);
    assert.ok(!out(r).includes(SECRET));
  } finally { s.done(); }
});

test("pre-push ignores ref deletions", () => {
  const s = sandbox();
  try {
    s.commit("hello");
    const r = s.prePush([`(delete) ${ZEROS} refs/heads/old ${"a".repeat(40)}`]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("audit passes a clean repository", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.commit("b");
    s.git("tag", "v1");
    const r = s.run(["audit"]);
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, /2 commit\(s\)/);
  } finally { s.done(); }
});

test("audit scans every branch and tag", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.git("checkout", "-q", "-b", "side");
    s.commit(`on a branch ${SECRET}`);
    s.git("checkout", "-q", "main");
    s.git("checkout", "-q", "-b", "tagged");
    s.commit("author", "msg", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    s.git("tag", "t1");
    s.git("checkout", "-q", "main");
    s.git("branch", "-D", "tagged");
    const r = s.run(["audit"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /private pattern #1/);
    assert.match(r.stderr, /author e-mail is not a GitHub noreply/);
    assert.ok(!out(r).includes(SECRET) && !out(r).includes("example.org"));
  } finally { s.done(); }
});

test("audit reports backup/* refs separately and does not fail on them", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.git("checkout", "-q", "-b", "backup/old");
    const bad = s.commit(`secret ${SECRET}`);
    s.git("checkout", "-q", "main");
    s.setPurged(`${bad}\n`);
    const r = s.run(["audit"]);
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, /local-only refs/);
    assert.match(r.stdout, /heads\/backup\/old/);
    assert.match(r.stdout, /1 of those purged/);
    assert.ok(!out(r).includes(SECRET));
  } finally { s.done(); }
});

test("audit reports a purged SHA that is still reachable locally", () => {
  const s = sandbox();
  try {
    s.commit("a");
    const head = s.commit("b");
    s.setPurged(`Owner/Repo\t${head.slice(0, 7)}\n`);
    const r = s.run(["audit"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /purged commit is still reachable locally/);
  } finally { s.done(); }
});

// A stand-in for `gh`, run with node through $LEAK_GUARD_GH; logs its arguments.
// The repository-level access check (`--jq .full_name`) succeeds unless repoOk is false.
function fakeGh(dir, behaviour, { repoOk = true } = {}) {
  const p = join(dir, "fake-gh.mjs");
  writeFileSync(p, [
    'import { appendFileSync } from "node:fs";',
    `appendFileSync(${JSON.stringify(join(dir, "gh-calls.txt"))}, process.argv.slice(2).join(" ") + "\\n");`,
    repoOk ? 'if (process.argv.includes("--jq")) { console.log("Owner/Repo"); process.exit(0); }' : "",
    behaviour,
  ].join("\n"));
  return p;
}

test("audit --remote expects 404 for each purged SHA of this repo", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.setPurged(["Owner/Repo\t1111111", "Other/Thing\t2222222", "3333333", "# comment", ""].join("\n"));
    s.env.LEAK_GUARD_GH = fakeGh(s.dir, 'console.error("gh: Not Found (HTTP 404)"); process.exit(1);');
    const r = s.run(["audit", "--remote"]);
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, /2 purged SHA\(s\) checked on GitHub/);
    const calls = readFileSync(join(s.dir, "gh-calls.txt"), "utf8");
    assert.match(calls, /api repos\/Owner\/Repo\/commits\/1111111/);
    assert.match(calls, /api repos\/Owner\/Repo\/commits\/3333333/);
    assert.ok(!calls.includes("2222222"));
  } finally { s.done(); }
});

test("audit --remote fails when a purged SHA is still served by GitHub", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.setPurged("Owner/Repo\t1111111\n");
    s.env.LEAK_GUARD_GH = fakeGh(s.dir, 'console.log("{}");');
    const r = s.run(["audit", "--remote"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /still reachable on GitHub/);
  } finally { s.done(); }
});

test("audit --remote fails (never passes) when gh breaks for a reason other than 404", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.setPurged("Owner/Repo\t1111111\n");
    s.env.LEAK_GUARD_GH = fakeGh(s.dir, 'console.error("gh: authentication required"); process.exit(1);');
    const r = s.run(["audit", "--remote"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /could not verify on GitHub/);
  } finally { s.done(); }
});

test("audit --remote accepts GitHub's 422 answer for an unknown abbreviated SHA", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.setPurged("Owner/Repo\t1111111\n");
    s.env.LEAK_GUARD_GH = fakeGh(s.dir, 'console.error("gh: No commit found for SHA: 1111111 (HTTP 422)"); process.exit(1);');
    const r = s.run(["audit", "--remote"]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("audit --remote fails when the repository itself is not accessible (no false ok)", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.setPurged("Owner/Repo\t1111111\n");
    s.env.LEAK_GUARD_GH = fakeGh(s.dir, 'console.error("gh: Not Found (HTTP 404)"); process.exit(1);', { repoOk: false });
    const r = s.run(["audit", "--remote"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /repository itself is not accessible/);
  } finally { s.done(); }
});

// ---- ci mode ----

const ci = (s, ...args) => s.run(["ci", ...args]);

test("ci passes a clean range and names the range it checked", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit("world");
    const r = ci(s, "--base", base, "--head", head);
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, new RegExp(`range ${base.slice(0, 10)}\\.\\.${head.slice(0, 10)}; 1 commit\\(s\\) checked`));
  } finally { s.done(); }
});

test("ci flags a non-noreply author in base..head and never echoes the address", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    s.commit("bad", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    const head = s.commit("clean again");
    const r = ci(s, "--base", base, "--head", head);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /author e-mail is not a GitHub noreply/);
    assert.match(r.stdout, /2 commit\(s\) checked/);
    assert.ok(!out(r).includes("example.org"));
  } finally { s.done(); }
});

test("ci with a zero or empty base checks the full history of the new branch, also when its own remote-tracking ref exists (CI clone)", () => {
  const s = sandbox();
  try {
    const m = s.commit("published");
    s.git("update-ref", "refs/remotes/origin/main", m);
    s.git("checkout", "-q", "-b", "feature");
    const clean = s.commit("clean work");
    s.git("update-ref", "refs/remotes/origin/feature", clean); // actions/checkout fetches the pushed branch too
    let r = ci(s, "--base", ZEROS, "--head", clean);
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, /zero or empty base \(new branch\): full history of \w+; 2 commit\(s\) checked/);
    const bad = s.commit("bad", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    s.git("update-ref", "refs/remotes/origin/feature", bad);
    for (const base of [ZEROS, "", "zero"]) {
      r = ci(s, "--base", base, "--head", bad);
      assert.equal(r.status, 1, `base "${base}": ${out(r)}`);
      assert.match(r.stdout, /3 commit\(s\) checked/);
      assert.match(r.stderr, /author e-mail is not a GitHub noreply/);
      assert.ok(!out(r).includes(SECRET) && !out(r).includes("example.org"));
    }
  } finally { s.done(); }
});

test("ci with a zero base and no other remote-tracking ref checks the full history of head", () => {
  const s = sandbox();
  try {
    s.commit("a", "change", { GIT_COMMITTER_EMAIL: BAD_MAIL });
    const head = s.commit("b");
    s.git("update-ref", "refs/remotes/origin/main", head);
    const r = ci(s, "--base", ZEROS, "--head", head);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stdout, /full history of \w+; 2 commit\(s\) checked/);
    assert.match(r.stderr, /committer e-mail is not a GitHub noreply/);
  } finally { s.done(); }
});

test("ci with a missing base does not trust other remote-tracking refs: a leak on an unchecked branch is caught", () => {
  const s = sandbox();
  try {
    s.commit("a");
    const leaked = s.commit("b", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    s.git("update-ref", "refs/remotes/origin/wip", s.commit("c")); // a branch pushed without a pull request: never checked
    const head = s.commit("d");
    s.git("update-ref", "refs/remotes/origin/main", head); // main force-pushed onto it; the old tip was not fetched
    const r = ci(s, "--base", "3".repeat(40), "--head", head);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stdout, /is not present in this clone .*full history of \w+; 4 commit\(s\) checked/);
    assert.match(r.stderr, new RegExp(`${leaked.slice(0, 10)}.*author e-mail is not a GitHub noreply`));
  } finally { s.done(); }
});

test("ci fails in a shallow clone instead of checking a shrunken range", () => {
  const s = sandbox();
  try {
    s.commit("a");
    s.commit("b");
    const head = s.commit("c");
    const shallow = join(s.dir, "shallow");
    execFileSync("git", ["clone", "-q", "--depth", "1", `file://${s.repo.replace(/\\/g, "/")}`, shallow], { env: s.env });
    const r = spawnSync(process.execPath, [SCRIPT, "ci", "--base", ZEROS, "--head", head], { cwd: shallow, env: s.env, encoding: "utf8" });
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /this clone is shallow/);
  } finally { s.done(); }
});

test("ci handles a force-push base: not an ancestor, and not present in the clone", () => {
  const s = sandbox();
  try {
    const a = s.commit("a");
    const oldTip = s.commit("old tip");
    s.git("reset", "-q", "--hard", a);
    const newTip = s.commit("rewritten", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    s.git("update-ref", "refs/remotes/origin/main", newTip);
    s.git("update-ref", "refs/remotes/origin/other", a);
    let r = ci(s, "--base", oldTip, "--head", newTip);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stdout, /base is not an ancestor of head/);
    assert.match(r.stdout, /1 commit\(s\) checked/);
    assert.match(r.stderr, /author e-mail is not a GitHub noreply/);
    r = ci(s, "--base", "1".repeat(40), "--head", newTip); // the old tip was never fetched into this clone
    assert.equal(r.status, 1, out(r));
    assert.match(r.stdout, /base 1111111111 is not present in this clone/);
    assert.match(r.stdout, /full history of \w+; 2 commit\(s\) checked/);
    assert.match(r.stderr, /author e-mail is not a GitHub noreply/);
  } finally { s.done(); }
});

test("ci fails (never passes) when head is not a commit in the clone", () => {
  const s = sandbox();
  try {
    const base = s.commit("a");
    const r = ci(s, "--base", base, "--head", "2".repeat(40));
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /is not a commit in this clone/);
  } finally { s.done(); }
});

test("ci: a missing private pattern file fails without the flag, passes with it and says so", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit("world");
    s.env.LEAK_GUARD_PATTERNS = join(s.dir, "missing-patterns.txt");
    let r = ci(s, "--base", base, "--head", head);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /private pattern file not found/);
    r = ci(s, "--base", base, "--head", head, "--no-private-patterns");
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, /private patterns were NOT checked/);
    s.env.LEAK_GUARD_NO_PRIVATE_PATTERNS = "1";
    r = ci(s, "--base", base, "--head", head);
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, /private patterns were NOT checked/);
    // the escape hatch is ci-only: pre-push still refuses
    r = s.prePush([update(head, "main", base)]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /private pattern file not found/);
  } finally { s.done(); }
});

test("ci: --no-private-patterns still applies a pattern file that exists", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const head = s.commit(`has ${SECRET}`);
    const r = ci(s, "--base", base, "--head", head, "--no-private-patterns");
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /private pattern #1/);
    assert.ok(!out(r).includes(SECRET) && !r.stdout.includes("NOT checked"));
  } finally { s.done(); }
});

// ---- doctor ----

function doctorSandbox({ hooks = ["pre-commit", "commit-msg", "pre-push"] } = {}) {
  const s = sandbox();
  mkdirSync(join(s.repo, ".githooks"));
  for (const h of hooks) writeFileSync(join(s.repo, ".githooks", h), "#!/bin/sh\nexit 0\n", { mode: 0o755 });
  s.env.LEAK_GUARD_PATTERNS = join(s.dir, "missing-patterns.txt"); // doctor never needs the private patterns
  return s;
}

test("doctor fails on a clone without core.hooksPath", () => {
  const s = doctorSandbox();
  try {
    const r = s.run(["doctor"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /core\.hooksPath is not set/);
    assert.doesNotMatch(r.stderr, /Move private material/);
  } finally { s.done(); }
});

test("doctor fails when core.hooksPath points elsewhere or a hook file is missing", () => {
  const s = doctorSandbox({ hooks: ["pre-commit", "commit-msg"] });
  try {
    mkdirSync(join(s.repo, "other"));
    s.git("config", "core.hooksPath", "other");
    let r = s.run(["doctor"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /does not resolve to this repository's \.githooks folder/);
    assert.match(r.stderr, /\.githooks\/pre-push is missing/);
    s.git("config", "core.hooksPath", ".githooks");
    r = s.run(["doctor"]);
    assert.equal(r.status, 1, out(r));
    assert.doesNotMatch(r.stderr, /does not resolve/);
    assert.match(r.stderr, /\.githooks\/pre-push is missing/);
  } finally { s.done(); }
});

test("doctor fails on a non-noreply effective identity and never echoes it", () => {
  const s = doctorSandbox();
  try {
    s.git("config", "core.hooksPath", ".githooks");
    s.env.GIT_COMMITTER_EMAIL = BAD_MAIL; // config is noreply; the effective identity is not
    const r = s.run(["doctor"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /GIT_COMMITTER_IDENT: e-mail is not a GitHub noreply address/);
    assert.doesNotMatch(r.stderr, /GIT_AUTHOR_IDENT/);
    assert.ok(!out(r).includes("example.org"));
  } finally { s.done(); }
});

test("doctor passes on a correctly configured clone (relative and absolute core.hooksPath)", () => {
  const s = doctorSandbox();
  try {
    s.git("config", "core.hooksPath", ".githooks");
    let r = s.run(["doctor"]);
    assert.equal(r.status, 0, out(r));
    assert.match(r.stdout, /leak-guard doctor: ok/);
    s.git("config", "core.hooksPath", join(s.repo, ".githooks"));
    r = s.run(["doctor"]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("doctor in a linked worktree accepts the worktree's .githooks and the main checkout's absolute path", () => {
  const s = doctorSandbox();
  try {
    s.git("add", "-A");
    s.git("commit", "-q", "-m", "hooks");
    const wt = join(s.dir, "wt");
    s.git("worktree", "add", "-q", wt, "-b", "side");
    const doctorIn = (cwd) => spawnSync(process.execPath, [SCRIPT, "doctor"], { cwd, env: s.env, encoding: "utf8" });
    s.git("config", "core.hooksPath", ".githooks");
    let r = doctorIn(wt);
    assert.equal(r.status, 0, out(r));
    s.git("config", "core.hooksPath", join(s.repo, ".githooks"));
    r = doctorIn(wt);
    assert.equal(r.status, 0, out(r));
    mkdirSync(join(s.dir, "elsewhere"));
    s.git("config", "core.hooksPath", join(s.dir, "elsewhere"));
    r = doctorIn(wt);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /does not resolve to this repository's \.githooks folder/);
  } finally { s.done(); }
});

test("doctor reports a missing identity without printing anything personal", () => {
  const s = doctorSandbox();
  try {
    s.git("config", "core.hooksPath", ".githooks");
    s.git("config", "--unset", "user.email");
    s.git("config", "--unset", "user.name");
    const env = { ...s.env, GIT_AUTHOR_NAME: "", GIT_AUTHOR_EMAIL: "", GIT_COMMITTER_NAME: "", GIT_COMMITTER_EMAIL: "", EMAIL: "" };
    const r = spawnSync(process.execPath, [SCRIPT, "doctor"], { cwd: s.repo, env, encoding: "utf8" });
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /GIT_(AUTHOR|COMMITTER)_IDENT/);
  } finally { s.done(); }
});

// ---- audit: commits already on the remote ----

function withBareRemote(s) {
  const bare = join(s.dir, "remote.git");
  execFileSync("git", ["init", "-q", "--bare", bare], { env: s.env });
  s.git("remote", "set-url", "origin", bare);
  return () => { s.git("push", "-q", "origin", "main"); s.git("fetch", "-q", "origin"); };
}

test("audit names failing commits that are already on the remote and points to the recovery", () => {
  const s = sandbox();
  try {
    const push = withBareRemote(s);
    s.commit("a");
    const bad = s.commit("b", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    s.commit("c");
    push();
    const r = s.run(["audit"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, new RegExp(`already on the remote .*: ${bad.slice(0, 10)}\\.`));
    assert.match(r.stderr, /A local fix will not help.*see #208/);
    assert.ok(!out(r).includes("example.org"));
  } finally { s.done(); }
});

test("audit does not claim 'already on the remote' while every failing commit is local only", () => {
  const s = sandbox();
  try {
    const push = withBareRemote(s);
    s.commit("a");
    push();
    s.commit("b", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL }); // not pushed
    const r = s.run(["audit"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /author e-mail is not a GitHub noreply/);
    assert.doesNotMatch(r.stderr, /already on the remote/);
  } finally { s.done(); }
});

test("audit names the pushed subset when only some failing commits are on the remote", () => {
  const s = sandbox();
  try {
    const push = withBareRemote(s);
    const pushedBad = s.commit("a", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL });
    push();
    const localBad = s.commit("b", "change", { GIT_AUTHOR_EMAIL: BAD_MAIL }); // not pushed
    const r = s.run(["audit"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, new RegExp(`1 of 2 failing commits are already on the remote .*: ${pushedBad.slice(0, 10)}\\.`));
    const note = r.stderr.split("\n").find((l) => l.includes("already on the remote")) ?? "";
    assert.ok(!note.includes(localBad.slice(0, 10)), note);
    assert.ok(!out(r).includes("example.org"));
  } finally { s.done(); }
});

// ---- path-scoped patterns ----

const NON_ASCII_LETTER = "[\u00e7\u011f\u0131\u00f6\u015f\u00fc\u00c7\u011e\u0130\u00d6\u015e\u00dc]";
const TR = String.fromCodePoint(0x15f) + "u " + String.fromCodePoint(0xe7) + "ok"; // non-ASCII letters built at run time so this file stays ASCII
const SCOPED = {
  scopedPatterns: [{
    name: "tr-letters",
    pattern: NON_ASCII_LETTER,
    exceptPaths: ["scenes/**/ui/", "audio/", "scripts/exact.mjs", "*.txt"],
  }],
};

function scopedSandbox(config = SCOPED) {
  const s = sandbox();
  if (config) writeFileSync(join(s.repo, "leak-guard.config.json"), JSON.stringify(config));
  const put = (rel, content) => {
    const full = join(s.repo, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, content + "\n");
  };
  const stage = (rel, content) => { put(rel, content); s.git("add", "-A"); };
  return { ...s, put, stage };
}

test("scoped pattern blocks a new .py line and never echoes the match", () => {
  const s = scopedSandbox();
  try {
    s.stage("tools/x.py", `print("${TR}")`);
    const r = s.run(["pre-commit"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /tools\/x\.py:1: scoped pattern tr-letters/);
    assert.ok(!out(r).includes(TR));
  } finally { s.done(); }
});

test("scoped pattern exempts directory prefixes, globs and exact paths", () => {
  const s = scopedSandbox();
  try {
    s.stage("scenes/arena/ui/Hud.tsx", TR);
    s.stage("scenes/ui/Top.tsx", TR);
    s.stage("audio/mix.mjs", TR);
    s.stage("scripts/exact.mjs", TR);
    s.stage("notes.txt", TR);
    const r = s.run(["pre-commit"]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("scoped exemption is exact: sibling and look-alike paths are still checked", () => {
  const s = scopedSandbox();
  try {
    s.stage("scenes/arena/uix/Hud.tsx", TR);
    s.stage("scripts/exact.mjs.bak", TR);
    s.stage("audio2/mix.mjs", TR);
    s.stage("scenes/arena/ui_extra/a.ts", TR);
    const r = s.run(["pre-commit"]);
    assert.equal(r.status, 1);
    for (const f of ["scenes/arena/uix/Hud.tsx", "scripts/exact.mjs.bak", "audio2/mix.mjs", "scenes/arena/ui_extra/a.ts"]) {
      assert.ok(r.stderr.includes(`${f}:1: scoped pattern`), `${f} should be flagged: ${r.stderr}`);
    }
  } finally { s.done(); }
});

test("scoped pattern applies to commit messages (no path, never exempt)", () => {
  const s = scopedSandbox();
  try {
    s.commit("clean", "base");
    const head = s.commit("more", `msg ${TR}`);
    const r = s.prePush([update(head, "main", s.git("rev-parse", "HEAD~1"))]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /message:1: scoped pattern tr-letters/);
  } finally { s.done(); }
});

test("audit applies the scope to history: exempt files clean, others flagged", () => {
  const s = scopedSandbox();
  try {
    s.stage("audio/mix.mjs", TR);
    s.git("add", "-A");
    s.git("commit", "-q", "-m", "exempt");
    let r = s.run(["audit"]);
    assert.equal(r.status, 0, out(r));
    s.stage("tools/y.py", TR);
    s.git("commit", "-q", "-m", "code");
    r = s.run(["audit"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /tools\/y\.py:1: scoped pattern tr-letters/);
    assert.ok(!r.stderr.includes("audio/mix.mjs"));
  } finally { s.done(); }
});

test("scan honours the scope using repo-relative paths", () => {
  const s = scopedSandbox();
  try {
    s.put("audio/mix.mjs", TR);
    s.put("code.py", TR);
    assert.equal(s.run(["scan", "audio/mix.mjs"]).status, 0);
    const r = s.run(["scan", "code.py"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /code\.py:1: scoped pattern/);
  } finally { s.done(); }
});

test("configs without scopedPatterns behave as before", () => {
  const s = scopedSandbox({ extraPatterns: ["forbiddenword"] });
  try {
    s.stage("a.py", TR);
    assert.equal(s.run(["pre-commit"]).status, 0);
    s.stage("b.py", "has forbiddenword");
    const r = s.run(["pre-commit"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /b\.py:1: repo pattern/);
  } finally { s.done(); }
});

test("scoped patterns do not weaken private or built-in rules inside exempt paths", () => {
  const s = scopedSandbox();
  try {
    s.stage("audio/mix.mjs", `${TR} ${SECRET}`);
    s.stage("scenes/a/ui/x.tsx", BAD_MAIL);
    const r = s.run(["pre-commit"]);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /audio\/mix\.mjs:1: private pattern/);
    assert.match(r.stderr, /scenes\/a\/ui\/x\.tsx:1: e-mail address/);
    assert.ok(!r.stderr.includes("scoped pattern"));
  } finally { s.done(); }
});

test("a malformed scopedPatterns entry fails closed", () => {
  const s = scopedSandbox({ scopedPatterns: [{ exceptPaths: ["a/"] }] });
  try {
    s.stage("a.txt", "x");
    const r = s.run(["pre-commit"]);
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /scopedPatterns\[0\]\.pattern must be a string/);
  } finally { s.done(); }
});

// ---- hardening (audit follow-up) ----

const bad = (r, re) => { assert.equal(r.status, 1, out(r)); assert.match(r.stderr, re); };

test("rename evasion: a pure rename out of an exempt path is flagged (pre-commit and audit)", () => {
  const s = scopedSandbox();
  try {
    s.stage("audio/mix.mjs", TR);
    s.git("commit", "-q", "-m", "exempt");
    mkdirSync(join(s.repo, "tools"), { recursive: true });
    s.git("mv", "audio/mix.mjs", "tools/mix.py");
    bad(s.run(["pre-commit"]), /tools\/mix\.py:1: scoped pattern tr-letters/);
    s.git("commit", "-q", "-m", "rename");
    bad(s.run(["audit"]), /tools\/mix\.py:1: scoped pattern tr-letters/);
  } finally { s.done(); }
});

test("rename evasion: rename plus edit is flagged on every line (pre-push)", () => {
  const s = scopedSandbox();
  try {
    s.put("audio/mix.mjs", `${TR}\nplain\n`);
    s.git("add", "-A");
    s.git("commit", "-q", "-m", "exempt");
    const base = s.git("rev-parse", "HEAD");
    mkdirSync(join(s.repo, "tools"), { recursive: true });
    s.git("mv", "audio/mix.mjs", "tools/mix.py");
    s.put("tools/mix.py", `${TR}\nplain\nmore ${TR}\n`);
    s.git("add", "-A");
    s.git("commit", "-q", "-m", "rename+edit");
    const r = s.prePush([update(s.git("rev-parse", "HEAD"), "main", base)]);
    bad(r, /tools\/mix\.py:1: scoped pattern/);
    assert.match(r.stderr, /tools\/mix\.py:3: scoped pattern/);
  } finally { s.done(); }
});

test("content lines starting with '++' cannot reassign the file path", () => {
  const s = scopedSandbox();
  try {
    s.stage("tools/x.py", `++ b/audio/y.mjs\n${TR}`);
    const r = s.run(["pre-commit"]);
    bad(r, /tools\/x\.py:2: scoped pattern/);
    // and a '++' content line is itself scanned
    s.git("reset", "-q");
    s.stage("tools/z.py", `++ ${TR}`);
    bad(s.run(["pre-commit"]), /tools\/z\.py:1: scoped pattern/);
  } finally { s.done(); }
});

test("stateful g/y flags are stripped: every matching line is reported", () => {
  const s = scopedSandbox({ scopedPatterns: [{ name: "t", pattern: NON_ASCII_LETTER, flags: "giuy" }] });
  try {
    s.stage("a.py", `${TR}\n${TR}\n${TR}`);
    const r = s.run(["pre-commit"]);
    for (const n of [1, 2, 3]) assert.match(r.stderr, new RegExp(`a\.py:${n}: scoped pattern t`));
  } finally { s.done(); }
});

test("invalid pattern or flags fail with a short message and no stack trace", () => {
  for (const entry of [{ pattern: "(", exceptPaths: [] }, { pattern: "a", flags: "zz" }]) {
    const s = scopedSandbox({ scopedPatterns: [entry] });
    try {
      s.stage("a.txt", "x");
      const r = s.run(["pre-commit"]);
      assert.equal(r.status, 1);
      assert.match(r.stderr, /scopedPatterns\[0\] is not a valid regular expression or flags/);
      assert.ok(!/\n\s+at /.test(r.stderr), r.stderr);
    } finally { s.done(); }
  }
});

test("decomposed (NFD) letters are matched by scoped patterns", () => {
  const s = scopedSandbox();
  try {
    s.stage("a.py", "s" + String.fromCodePoint(0x327) + "x"); // s + combining cedilla
    bad(s.run(["pre-commit"]), /a\.py:1: scoped pattern/);
  } finally { s.done(); }
});

test("glob semantics: dir/* is direct children only; dir/** and dir/ cover everything below", () => {
  const s = scopedSandbox({ scopedPatterns: [{ name: "t", pattern: NON_ASCII_LETTER, exceptPaths: ["one/*", "two/**", "three/"] }] });
  try {
    s.stage("one/a.ts", TR);
    s.stage("two/x/y.ts", TR);
    s.stage("three/x/y.ts", TR);
    s.stage("one/sub/b.ts", TR);
    const r = s.run(["pre-commit"]);
    bad(r, /one\/sub\/b\.ts:1: scoped pattern/);
    for (const f of ["one/a.ts", "two/x/y.ts", "three/x/y.ts"]) assert.ok(!r.stderr.includes(`${f}:`), r.stderr);
  } finally { s.done(); }
});

test("a local diff.dstPrefix or mnemonicPrefix setting cannot exempt a path", () => {
  for (const [k, v] of [["diff.dstPrefix", "audio/"], ["diff.mnemonicPrefix", "true"], ["diff.noprefix", "true"]]) {
    const s = scopedSandbox();
    try {
      s.git("config", k, v);
      s.stage("tools/x.py", TR);
      bad(s.run(["pre-commit"]), /tools\/x\.py:1: scoped pattern/);
    } finally { s.done(); }
  }
});

test("block message points at exceptPaths", () => {
  const s = scopedSandbox();
  try {
    s.stage("tools/x.py", TR);
    assert.match(s.run(["pre-commit"]).stderr, /exceptPaths/);
  } finally { s.done(); }
});

test("commit-msg mode applies scoped patterns to the message", () => {
  const s = scopedSandbox();
  try {
    const f = join(s.dir, "msg.txt");
    writeFileSync(f, `subject ${TR}\n# comment ${TR}\n`);
    bad(s.run(["commit-msg", f]), /commit message:1: scoped pattern tr-letters/);
    writeFileSync(f, "plain subject\n");
    assert.equal(s.run(["commit-msg", f]).status, 0);
  } finally { s.done(); }
});

test("committer noreply@github.com (web-flow merges) is accepted; look-alikes are not", () => {
  const s = sandbox();
  try {
    const base = s.commit("hello");
    const ok = s.commit("web", "merge", { GIT_COMMITTER_EMAIL: "noreply" + "@github.com" });
    assert.equal(s.prePush([update(ok, "main", base)]).status, 0);
    for (const mail of ["other" + "@github.com", "noreply" + "@github.com.example.org", "xnoreply" + "@github.com"]) {
      const head = s.commit("x" + mail, "m", { GIT_COMMITTER_EMAIL: mail });
      bad(s.prePush([update(head, "main", ok)]), /committer e-mail is not a GitHub noreply/);
    }
  } finally { s.done(); }
});

// ---- per-file rule exceptions (ruleExceptions) ----

const EXC_FILE = "t/vectors.py";
const excConfig = (over = {}) => ({
  extraPatterns: [NON_ASCII_LETTER],
  ruleExceptions: [{ path: EXC_FILE, rules: ["e-mail address", { extraPattern: NON_ASCII_LETTER }] }],
  ...over,
});

test("ruleExceptions: the named file may carry exactly the listed rules' text", () => {
  const s = scopedSandbox(excConfig());
  try {
    s.stage(EXC_FILE, `mail ${BAD_MAIL} and ${TR}`);
    const r = s.run(["pre-commit"]);
    assert.equal(r.status, 0, out(r));
  } finally { s.done(); }
});

test("ruleExceptions: other rules still apply inside the excepted file", () => {
  const s = scopedSandbox(excConfig());
  try {
    s.stage(EXC_FILE, `token ${SECRET}`);
    bad(s.run(["pre-commit"]), /t\/vectors\.py:1: private pattern #1/);
  } finally { s.done(); }
});

test("ruleExceptions: a rule that is not in the list still fires in that file", () => {
  const s = scopedSandbox(excConfig({ ruleExceptions: [{ path: EXC_FILE, rules: ["e-mail address"] }] }));
  try {
    s.stage(EXC_FILE, `mail ${BAD_MAIL} and ${TR}`);
    const r = s.run(["pre-commit"]);
    bad(r, /t\/vectors\.py:1: repo pattern/);
    assert.ok(!/e-mail address/.test(r.stderr));
  } finally { s.done(); }
});

test("ruleExceptions: the non-ASCII guard is not covered by an extraPatterns exception", () => {
  const s = scopedSandbox(excConfig({ forbidNonAscii: true }));
  try {
    s.stage(EXC_FILE, TR);
    bad(s.run(["pre-commit"]), /t\/vectors\.py:1: non-ASCII text/);
  } finally { s.done(); }
});

test("ruleExceptions: the same vectors in any other file are still caught", () => {
  const s = scopedSandbox(excConfig());
  try {
    s.stage(EXC_FILE, BAD_MAIL);
    for (const other of ["t/other.py", "t/vectors.py.bak", "t/vectors.pyx", "x/t/vectors.py", "tt/vectors.py", "t/vectors_py"]) {
      s.stage(other, `mail ${BAD_MAIL}`);
      const r = s.run(["pre-commit"]);
      bad(r, new RegExp(`${other.replace(/[./]/g, "\$&")}:1: e-mail address`));
      s.git("rm", "-q", "-f", "--cached", other);
      rmSync(join(s.repo, other), { force: true });
      s.git("add", "-A");
    }
    s.stage("t/other.py", TR);
    bad(s.run(["pre-commit"]), /t\/other\.py:1: repo pattern/);
  } finally { s.done(); }
});

test("ruleExceptions: bad configuration fails loudly instead of allowing anything", () => {
  const cases = {
    "missing file": [{ path: "t/typo.py", rules: ["e-mail address"] }],
    "glob path": [{ path: "t/*.py", rules: ["e-mail address"] }],
    "directory path": [{ path: "t/", rules: ["e-mail address"] }],
    "directory path without a slash": [{ path: "t", rules: ["e-mail address"] }],
    "trailing slash on a file": [{ path: EXC_FILE + "/", rules: ["e-mail address"] }],
    "trailing backslash on a file": [{ path: EXC_FILE + "\\", rules: ["e-mail address"] }],
    "parent path": [{ path: "../x.py", rules: ["e-mail address"] }],
    "misspelled rule": [{ path: EXC_FILE, rules: ["e-mail adress"] }],
    "extraPattern text not configured": [{ path: EXC_FILE, rules: [{ extraPattern: "not-a-configured-pattern" }] }],
    "index form is gone": [{ path: EXC_FILE, rules: ["extraPatterns[0]"] }],
    "rule object with extra keys": [{ path: EXC_FILE, rules: [{ extraPattern: NON_ASCII_LETTER, name: "x" }] }],
    "dot-dot path to an existing file": [{ path: "t/../t/vectors.py", rules: ["e-mail address"] }],
    "absolute-looking path": [{ path: "/t/vectors.py", rules: ["e-mail address"] }],
    "non-ASCII rule name": [{ path: EXC_FILE, rules: ["non-ASCII text (repo is English-only)"] }],
    "private pattern rule name": [{ path: EXC_FILE, rules: ["private pattern #1"] }],
    "empty rules": [{ path: EXC_FILE, rules: [] }],
    "missing rules": [{ path: EXC_FILE }],
    "not an array": { path: EXC_FILE, rules: ["e-mail address"] },
  };
  for (const [name, list] of Object.entries(cases)) {
    const s = scopedSandbox(excConfig({ ruleExceptions: list }));
    try {
      s.stage(EXC_FILE, `mail ${BAD_MAIL}`);
      const r = s.run(["pre-commit"]);
      assert.equal(r.status, 1, name + ": " + out(r));
      assert.match(r.stderr, /leak-guard\.config\.json: ruleExceptions/, name);
      assert.ok(!out(r).includes(BAD_MAIL), name);
    } finally { s.done(); }
  }
});

test("ruleExceptions: no configuration keeps the default behaviour", () => {
  const s = scopedSandbox({ extraPatterns: [NON_ASCII_LETTER] });
  try {
    s.stage(EXC_FILE, `mail ${BAD_MAIL}`);
    bad(s.run(["pre-commit"]), /t\/vectors\.py:1: e-mail address/);
  } finally { s.done(); }
});

test("ruleExceptions: also honoured by scan and pre-push, never leaks the match", () => {
  const s = scopedSandbox(excConfig());
  try {
    s.put(EXC_FILE, `mail ${BAD_MAIL} ${TR}`);
    s.put("t/other.py", `mail ${BAD_MAIL}`);
    assert.equal(s.run(["scan", EXC_FILE]).status, 0);
    const r = s.run(["scan", "t/other.py"]);
    bad(r, /e-mail address/);
    assert.ok(!out(r).includes(BAD_MAIL));
    const base = s.commit("x");
    s.put(EXC_FILE, `mail ${BAD_MAIL} ${TR} again`);
    s.git("add", "-A");
    execFileSync("git", ["commit", "-q", "-m", "m"], { cwd: s.repo, env: s.env });
    const head = s.git("rev-parse", "HEAD");
    const p = s.prePush([update(head, "main", base)]);
    assert.equal(p.status, 0, out(p));
  } finally { s.done(); }
});

test("ruleExceptions: the exemption is bound to the pattern text, not its position", () => {
  const OTHER = "zzextrazz";
  // another pattern is placed BEFORE the excepted one: the exemption must stay with the Turkish-letter pattern
  const s = scopedSandbox(excConfig({ extraPatterns: [OTHER, NON_ASCII_LETTER] }));
  try {
    s.stage(EXC_FILE, `mail ${BAD_MAIL} ${TR}`);
    assert.equal(s.run(["pre-commit"]).status, 0);
    s.put(EXC_FILE, `${OTHER}`);
    s.git("add", "-A");
    bad(s.run(["pre-commit"]), /t\/vectors\.py:1: repo pattern zzextrazz/);
  } finally { s.done(); }
});

test("ruleExceptions: removing the named pattern from extraPatterns fails loudly", () => {
  const s = scopedSandbox(excConfig({ extraPatterns: ["zzextrazz"] }));
  try {
    s.stage(EXC_FILE, `mail ${BAD_MAIL}`);
    const r = s.run(["pre-commit"]);
    assert.equal(r.status, 1, out(r));
    assert.match(r.stderr, /ruleExceptions\[0\]\.rules: extraPattern does not match/);
  } finally { s.done(); }
});

test("ruleExceptions: scoped patterns still apply inside an excepted file", () => {
  const s = scopedSandbox(excConfig({
    scopedPatterns: [{ name: "scoped-word", pattern: "scopedword", exceptPaths: ["other/"] }],
  }));
  try {
    s.stage(EXC_FILE, "has scopedword here");
    bad(s.run(["pre-commit"]), /t\/vectors\.py:1: scoped pattern scoped-word/);
  } finally { s.done(); }
});

test("ruleExceptions: the commit message is never excepted", () => {
  const s = scopedSandbox(excConfig());
  try {
    s.stage(EXC_FILE, "plain");
    const f = join(s.dir, "msg.txt");
    writeFileSync(f, `subject ${BAD_MAIL}
`);
    bad(s.run(["commit-msg", f]), /commit message:1: e-mail address/);
  } finally { s.done(); }
});

test("ruleExceptions: scan resolves ./ and absolute spellings to the same file, and no other", () => {
  const s = scopedSandbox(excConfig());
  try {
    s.put(EXC_FILE, `mail ${BAD_MAIL}`);
    s.put("t/other.py", `mail ${BAD_MAIL}`);
    assert.equal(s.run(["scan", "./" + EXC_FILE]).status, 0);
    assert.equal(s.run(["scan", join(s.repo, EXC_FILE)]).status, 0);
    bad(s.run(["scan", "./t/other.py"]), /e-mail address/);
    bad(s.run(["scan", join(s.repo, "t", "other.py")]), /e-mail address/);
  } finally { s.done(); }
});

test("ruleExceptions: the repository's own exception list is pinned (any widening breaks this test)", () => {
  const cfg = JSON.parse(readFileSync(join(dirname(SCRIPT), "..", "..", "leak-guard.config.json"), "utf8"));
  assert.deepEqual(cfg.allowPaths, []);
  assert.deepEqual(cfg.ruleExceptions, [
    {
      path: "modules/motion_archive/tests/test_lint.py",
      rules: ["e-mail address", "absolute user path", "absolute home path", "absolute drive path"],
    },
    {
      path: "modules/motion_archive/tests/test_human.py",
      rules: ["e-mail address"],
    },
  ]);
  assert.ok(cfg.extraPatterns.includes(NON_ASCII_LETTER));
});
