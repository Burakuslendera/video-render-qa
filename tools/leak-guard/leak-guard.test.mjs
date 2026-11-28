// Tests for the leak-guard history modes (pre-push, audit). Run: node --test tools/leak-guard
// Every test works in a throw-away git repo under the OS temp dir; the private pattern is synthetic.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from "node:fs";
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
