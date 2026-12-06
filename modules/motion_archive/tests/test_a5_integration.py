"""A5 acceptance tests: target repository setup, sync checks, drill, pipeline stages (archive, bind, render), AR13, AR40.

Uses real git and git-lfs with local bare remotes; skipped without git-lfs. Blender-dependent steps are skipped
unless a Blender and the mjbx-blender binary are configured; they are then NOT counted as passed (see the report).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import conftest
from conftest import TERMINAL, entry_ids, gate, make_env, open_archive, select_fields, setup_preview, verify_doc
from motion_archive import binding, budget, drillcmd, ids, repo

needs_lfs = pytest.mark.skipif(shutil.which("git-lfs") is None, reason="git-lfs is not installed")
HAVE_BLENDER = bool(os.environ.get("RENDER_QA_BLENDER")) and bool(os.environ.get("MJBX_BLENDER_BIN"))
MODULE = Path(__file__).resolve().parents[1]


@pytest.fixture
def gitenv(tmp_path, monkeypatch):
    gc = tmp_path / "gitconfig"
    gc.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gc))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("RENDER_QA_GPU_LOCK", raising=False)
    return tmp_path


def git(cwd, *args, check=True):
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, encoding="utf-8")
    if check:
        assert r.returncode == 0, (args, r.stderr)
    return r


def repo_env(tmp_path, *, lfs=True, ignore="", name="repo", config_extra=""):
    """An archive inside a fresh git repository. ``ignore`` is written to .gitignore BEFORE init."""
    base = tmp_path / name
    base.mkdir()
    git(base, "init", "-q", "-b", "main")
    git(base, "config", "user.name", "t")
    git(base, "config", "user.email", "t@users.noreply.github.com")
    git(base, "config", "core.autocrlf", "false")
    if ignore:
        (base / ".gitignore").write_text(ignore, encoding="utf-8", newline="\n")
    if lfs:
        git(base, "lfs", "install", "--local", "--skip-repo")
    env = conftest.Env(base)
    r = env.run("init", "--name", "test-archive")
    assert r.code == 0, r
    if config_extra:
        p = base / "motion-archive.toml"
        p.write_text(p.read_text(encoding="utf-8") + config_extra, encoding="utf-8")
    git(base, "add", *[n for n in ("motion-archive.toml", ".gitattributes", ".gitignore") if (base / n).exists()])       # what a project commits once, by hand
    git(base, "commit", "-qm", "setup")
    return env


def add_remote(tmp_path, env, name="remote.git"):
    remote = tmp_path / name
    git(tmp_path, "init", "-q", "--bare", str(remote))
    git(env.base, "remote", "add", "origin", str(remote))
    return remote


def choose(env, n=3, slot_chosen=1):
    """n entries, a preview and a confirmed select of entry ``slot_chosen`` for video 'vid' / slot 'slot1'."""
    arc, mids, pv = setup_preview(env, n)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[slot_chosen], [m for i, m in enumerate(mids) if i != slot_chosen],
                                                 TERMINAL(str(slot_chosen + 1))))
    return arc, mids, pv, sel


def l1_sha(arc, mid):
    return ids.ref_hex(arc.fold().entries[mid].latest["entry"]["layers"]["L1"]["object"])


# ------------------------------------------------------------------------------------------------ A5.1 setup
@needs_lfs
def test_a5_1_init_makes_objects_trackable_and_measures_it(gitenv):
    e = repo_env(gitenv, ignore="*.npz\n*.png\n*.json\n*.bin\n")
    top = e.base
    for ext in ("npz", "png", "json", "bin"):
        assert git(top, "check-ignore", "-q", f"archive/objects/sha256/aa/bb/{'a' * 64}.{ext}", check=False).returncode == 1
    attr = git(top, "check-attr", "filter", "--", f"archive/objects/sha256/aa/bb/{'a' * 64}.npz").stdout
    assert attr.strip().endswith("lfs")
    assert git(top, "check-attr", "merge", "--", "archive/catalog/2026-12.jsonl").stdout.strip().endswith("union")
    assert "!/archive/objects/**" in (top / ".gitignore").read_text()
    # a second init changes nothing
    before = (top / ".gitignore").read_bytes()
    assert e.run("init", "--name", "test-archive").code == 0
    assert (top / ".gitignore").read_bytes() == before
    assert e.add(1).code == 0
    names = git(top, "status", "--porcelain", "-uall").stdout
    assert "objects/sha256" in names                     # git sees the objects (they are not ignored)


@needs_lfs
def test_a5_1_init_refuses_when_a_parent_folder_stays_ignored(gitenv):
    base = gitenv / "repo"
    base.mkdir()
    git(base, "init", "-q", "-b", "main")
    (base / ".gitignore").write_text("archive/\n", encoding="utf-8")
    e = conftest.Env(base)
    r = e.run("init", "--name", "test-archive")
    assert r.code == 1 and "ignores archive objects" in r.err


@needs_lfs
def test_a5_1_doctor_measures_ignore_and_union(gitenv):
    e = repo_env(gitenv)
    p = e.work / "d.json"
    assert e.run("doctor", "--json", p).code == 0
    doc = json.loads(p.read_text())
    assert gate(doc, "AD09")["status"] == "PASS" and gate(doc, "AD10")["status"] == "PASS"
    (e.base / ".gitignore").write_text("*.npz\n", encoding="utf-8")
    ga = e.base / ".gitattributes"
    ga.write_text(ga.read_text().replace("merge=union", ""), encoding="utf-8")
    assert e.run("doctor", "--json", p).code == 1
    doc = json.loads(p.read_text())
    assert gate(doc, "AD09")["status"] == "FAIL" and gate(doc, "AD10")["status"] == "FAIL"


@needs_lfs
def test_a5_1_merge_union_measured_with_two_clones(gitenv):
    """merge=union is measured locally with a real git merge; the GitHub PR merge button is NOT measured."""
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("sync", "--push").code == 0
    other = gitenv / "other"
    git(gitenv, "clone", "-q", "--branch", "main", str(remote), str(other))
    git(other, "config", "user.name", "t")
    git(other, "config", "user.email", "t@users.noreply.github.com")
    git(other, "lfs", "install", "--local", "--skip-repo")
    assert e.add(2).code == 0
    assert e.run("sync", "--push").code == 0
    oe = conftest.Env(other)
    assert oe.add(3).code == 0
    assert oe.run("sync").code == 0
    r = git(other, "pull", "--no-rebase", "--no-edit", "-q", "origin", "main", check=False)
    assert r.returncode == 0, r.stderr
    n_other = len(oe.lines())
    assert n_other == 3                                       # the base line plus one line from each side
    code, doc = verify_doc(oe)
    assert gate(doc, "AR01")["status"] == "PASS"              # union merged lines are canonical and the fold is order independent


@needs_lfs
def test_a5_2_lfs_install_skip_repo_leaves_an_existing_hook_alone(gitenv):
    e = repo_env(gitenv, lfs=False)
    hook = e.base / ".git" / "hooks" / "pre-push"
    hook.write_text("#!/bin/sh\necho mine\n", encoding="utf-8", newline="\n")
    before = hashlib.sha256(hook.read_bytes()).hexdigest()
    r = subprocess.run(["git", "-C", str(e.base), "lfs", "install", "--local", "--skip-repo"], capture_output=True, text=True)
    assert r.returncode == 0
    assert hashlib.sha256(hook.read_bytes()).hexdigest() == before
    assert git(e.base, "config", "filter.lfs.clean").stdout.strip()


# ------------------------------------------------------------------------------------------------ A5.3 sync checks
@needs_lfs
def test_a5_3_sync_refuses_without_the_filter_and_stages_nothing(gitenv):
    e = repo_env(gitenv, lfs=False)
    assert e.add(1).code == 0
    r = e.run("sync")
    assert r.code == 1 and "LFS filter" in r.err
    assert git(e.base, "diff", "--cached", "--name-only").stdout.strip() == ""
    blobs = git(e.base, "ls-files", "-s").stdout
    assert "objects/" not in blobs                            # not even added: no plain blob can reach git


@needs_lfs
def test_a5_3_sync_refuses_objects_that_git_ignores(gitenv):
    e = repo_env(gitenv)
    assert e.add(1).code == 0
    (e.base / ".gitignore").write_text("*.npz\n", encoding="utf-8")        # the exception is gone
    r = e.run("sync")
    assert r.code == 1 and "ignores archive objects" in r.err
    assert len(git(e.base, "log", "--oneline").stdout.splitlines()) == 1        # only the setup commit


@needs_lfs
def test_a5_3_sync_looks_at_the_whole_index_not_only_new_files(gitenv):
    """A plain blob that an earlier commit holds must stop a later sync (the check is not 'newly staged only')."""
    e = repo_env(gitenv)
    assert e.add(1).code == 0
    ga = e.base / ".gitattributes"
    good = ga.read_text()
    ga.write_text(good.replace("filter=lfs diff=lfs merge=lfs -text", "-text"), encoding="utf-8")
    import time
    time.sleep(1.2)                                           # not racy: git must not re-clean the file on the next add
    git(e.base, "add", "-A")                                  # a plain blob enters the index outside sync
    git(e.base, "commit", "-qm", "plain")
    ga.write_text(good, encoding="utf-8")                     # routing is correct again
    assert e.add(2).code == 0
    r = e.run("sync")
    assert r.code == 1 and "not LFS pointers" in r.err
    assert git(e.base, "log", "--oneline").stdout.count("\n") == 2         # setup and the plain commit only


@needs_lfs
def test_a5_3_sync_refuses_when_ar13_is_fail(gitenv):
    e = repo_env(gitenv, config_extra="\n[budget]\nlfs_quota_gib = 0.000001\n")
    assert e.add(1).code == 0
    r = e.run("sync")
    assert r.code == 1 and "AR13 FAIL" in r.err
    assert git(e.base, "diff", "--cached", "--name-only").stdout.strip() == ""


@needs_lfs
def test_a5_4_hookless_clone_pushes_objects_and_the_drill_reads_them_back(gitenv):
    """The drill is the measured remote check: a stranger's clone gets every object. No pre-push hook is installed."""
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    mid = [e.add(i) or None for i in range(2)]
    assert not (e.base / ".git" / "hooks" / "pre-push").exists()
    r = e.run("sync", "--push")
    assert r.code == 0, r
    res = json.loads(r.out)
    assert res["pushed"] is True and res["remote_lfs_measured"] is True and res["lfs_missing_remote"] == 0
    assert res["remote_lfs_objects"] >= 2 and res["ar41"]["status"] == "INFO"
    arc = open_archive(e)
    doc = drillcmd.run_drill(arc, str(remote), entry_ids(e)[0], work=gitenv / "drillwork", export=False)
    steps = {s["step"]: s["status"] for s in doc["gates"][0]["detail"]["steps"]}
    assert steps["clone"] == steps["lfs_pull"] == steps["events_present"] == steps["lfs_bytes"] == "PASS"
    assert steps["verify_full"] == "PASS"
    assert steps["export"] == "NOTM"
    g = gate(doc, "AR30")
    assert g["status"] == "NOTM"                              # an unmeasured export is never a pass
    ev = [x for x in e.events() if x["event"] == "drill"]
    assert len(ev) == 1 and ev[0]["verdict"] == "NOTM"


@needs_lfs
def test_a5_5_pre_push_sample_reads_the_ref_list_once_for_every_step(gitenv):
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    sample = (MODULE / "examples" / "pre-push.sample").read_text(encoding="utf-8")
    log = gitenv / "refs.log"
    hook = sample.replace("# your checks go here, for example:",
                          f'printf "%s\\n" "$REFS" | wc -l >> "{log.as_posix()}"\n# your checks go here, for example:')
    hp = e.base / ".git" / "hooks" / "pre-push"
    hp.write_text(hook, encoding="utf-8", newline="\n")
    os.chmod(hp, 0o755)
    r = e.run("sync")                                          # commit only
    assert r.code == 0, r
    p = subprocess.run(["git", "-C", str(e.base), "push", "origin", "main"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert log.read_text().strip() == "1"                      # the custom step saw the one ref line
    lfs_dir = remote / "lfs" / "objects"
    assert any(x.is_file() for x in lfs_dir.rglob("*"))        # and git lfs pre-push, fed the same text, uploaded objects


# ------------------------------------------------------------------------------------------------ A5.6 quickstart
def _readme_block() -> list[str]:
    text = (MODULE / "README.md").read_text(encoding="utf-8")
    sec = text.split("## Set up your own archive", 1)[1].split("\n## ", 1)[0]
    block = re.search(r"```sh\n(.*?)```", sec, re.S).group(1)
    return [ln.split("#", 1)[0].rstrip() for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("#")]


@needs_lfs
def test_a5_6_a_stranger_follows_only_the_readme(gitenv):
    import synth
    base = gitenv / "stranger"
    base.mkdir()
    xml = synth.model_xml("q")
    (base / "model.xml").write_bytes(xml.encode("ascii"))
    ms = synth.sha(xml.encode())
    synth.make_l1(base / "clip.npz", ms, seed=1)
    synth.write_json(base / "l0.json", synth.l0_doc(ms, "q"))
    synth.write_json(base / "prov.json", synth.provenance())
    gc = gitenv / "gitconfig"
    env = dict(os.environ, PYTHONPATH=os.environ["PYTHONPATH"], GIT_CONFIG_GLOBAL=str(gc), GIT_CONFIG_NOSYSTEM="1",
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@users.noreply.github.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@users.noreply.github.com")
    ran = []
    for line in _readme_block():
        words = line.split()
        if words[0] == "motion-archive":
            cmd = [sys.executable, "-m", "motion_archive", *words[1:]]
        elif words[0] == "git":
            cmd = words
        else:
            pytest.fail("the quickstart runs only git and motion-archive: " + line)
        if cmd[:3] == [sys.executable, "-m", "motion_archive"] and "export" in cmd:
            continue                                           # needs Blender; covered separately
        r = subprocess.run(cmd, cwd=base, capture_output=True, text=True, env=env)
        ran.append((line, r.returncode))
        if words[:2] == ["motion-archive", "sync"]:
            assert r.returncode == 1 and "git push" not in r.stdout   # no remote in the quickstart: push is not run here
            continue
        assert r.returncode == 0, (line, r.stdout, r.stderr)
    assert any("verify" in ln for ln, _ in ran) and any("init" in ln for ln, _ in ran)


def test_a5_6_engine_module_names_no_channel_studio_or_sport():
    pat = re.compile(r"channel-studio|STUDIO_ASSETS|tennis|\b[A-Za-z]:[\\/](?!/)", re.I)
    bad = []
    for p in list((MODULE / "src").rglob("*.py")) + [MODULE / "README.md", *(MODULE / "examples").glob("*")]:
        for n, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if pat.search(ln):
                bad.append(f"{p.name}:{n}")
    assert bad == []


# ------------------------------------------------------------------------------------------------ A5.7 drill
@needs_lfs
def test_a5_7_drill_fails_when_the_remote_lacks_a_local_event(gitenv):
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("sync", "--push").code == 0
    assert e.add(2).code == 0                                  # in the catalog here, not pushed
    arc = open_archive(e)
    doc = drillcmd.run_drill(arc, str(remote), entry_ids(e)[0], work=gitenv / "w", export=False)
    steps = {s["step"]: s for s in doc["gates"][0]["detail"]["steps"]}
    assert steps["events_present"]["status"] == "FAIL" and steps["events_present"]["missing"] >= 1
    assert gate(doc, "AR30")["status"] == "FAIL"


@needs_lfs
def test_a5_7_drill_fails_when_an_lfs_object_is_damaged_on_the_remote(gitenv):
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("sync", "--push").code == 0
    victims = [p for p in (remote / "lfs" / "objects").rglob("*") if p.is_file()]
    assert victims
    for p in victims:
        p.write_bytes(p.read_bytes()[:-3])
    arc = open_archive(e)
    doc = drillcmd.run_drill(arc, str(remote), entry_ids(e)[0], work=gitenv / "w", export=False)
    assert gate(doc, "AR30")["status"] == "FAIL"


@needs_lfs
def test_a5_7_drill_usage_rules(gitenv):
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("drill", "--remote", str(remote), "--id", "m_" + "0" * 24, "--quick").code == 2      # no quick drill
    assert e.run("drill", "--remote", str(remote)).code == 2                                          # --id is required
    inside = e.base / "w"
    assert e.run("drill", "--remote", str(remote), "--id", "m_" + "0" * 24, "--work", str(inside)).code == 2
    full = gitenv / "full"
    full.mkdir()
    (full / "x").write_text("x")
    assert e.run("drill", "--remote", str(remote), "--id", "m_" + "0" * 24, "--work", str(full)).code == 2


@needs_lfs
def test_a5_7_drill_cli_without_blender_is_exit_1_never_0(gitenv, monkeypatch):
    monkeypatch.delenv("RENDER_QA_BLENDER", raising=False)
    monkeypatch.delenv("PHYSANIM_BLENDER", raising=False)
    monkeypatch.setenv("PATH", os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if "blender" not in p.lower()))
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("sync", "--push").code == 0
    r = e.run("drill", "--remote", str(remote), "--id", entry_ids(e)[0], "--work", str(gitenv / "w"))
    assert r.code == 1, r
    assert "export" in r.out and "AR30" in r.out


def test_a5_7_remote_label_never_carries_a_path_or_host():
    assert drillcmd.remote_label("https://github.com/some-owner/some-name.git") == "some-owner/some-name"
    lab = drillcmd.remote_label("../elsewhere/remote.git")
    assert re.fullmatch(r"remote-[0-9a-f]{8}", lab)


# ------------------------------------------------------------------------------------------------ A5.8 archive stage
def _stage_args(d: Path, *extra, gates: bool = True):
    if gates and "--gates" not in extra:
        import synth
        synth.write_json(d / "pass_gates.json", synth.gate_doc([("G01", "PASS", 0, {})]))
        extra = (*extra, "--gates", d / "pass_gates.json")
    return ["stage", "archive", "--l1", d / "clip.npz", "--model", d / "model.xml", "--l0", d / "l0.json",
            "--provenance", d / "prov.json", *extra]


def test_a5_8_archive_stage_receipt_carries_entry_id_and_is_idempotent(env):
    d = env.clip_files(1)
    p = env.work / "r.json"
    r = env.run(*_stage_args(d, "--json", p))
    assert r.code == 0, r
    doc = json.loads(p.read_text())
    st = gate(doc, "AS01")
    assert st["status"] == "PASS" and st["detail"]["result"] == "new" and st["detail"]["entry_id"].startswith("m_")
    n = len(env.lines())
    r = env.run(*_stage_args(d, "--json", p))
    assert r.code == 0 and gate(json.loads(p.read_text()), "AS01")["detail"]["result"] == "existing"
    assert gate(json.loads(p.read_text()), "AS01")["detail"]["entry_id"] == st["detail"]["entry_id"]
    assert len(env.lines()) == n + 1                           # every add is an observation, the entry stays one


@pytest.mark.parametrize("verdict", ["FAIL", "NOTM"])
def test_a5_8_a_run_that_failed_its_gates_does_not_enter(env, verdict):
    import synth
    d = env.clip_files(1)
    synth.write_json(d / "gates.json", synth.gate_doc([("G01", verdict, 1, {})]))
    p = env.work / "r.json"
    r = env.run(*_stage_args(d, "--gates", d / "gates.json", "--json", p))
    assert r.code == 1
    assert gate(json.loads(p.read_text()), "AS00")["status"] == verdict
    assert env.lines() == []                                   # nothing written


def test_a5_8_unreadable_gate_document_is_a_usage_error_not_a_pass(env):
    d = env.clip_files(1)
    (d / "g.json").write_text("not json", encoding="utf-8")
    assert env.run(*_stage_args(d, "--gates", d / "g.json")).code == 2
    assert env.lines() == []


# ------------------------------------------------------------------------------------------------ A5.10 AR13
def test_a5_10_ar13_thresholds_and_the_bandwidth_line_is_never_a_pass(tmp_path):
    for quota, want in (("0.000001", "FAIL"), ("1000", "PASS")):
        sub = tmp_path / ("q" + quota.replace(".", "_"))
        sub.mkdir()
        e = make_env(sub, config_extra=f"\n[budget]\nlfs_quota_gib = {quota}\n")
        assert e.add(1).code == 0
        code, doc = verify_doc(e)
        assert gate(doc, "AR13")["status"] == want
        assert gate(doc, "AR41")["status"] == "INFO"
        assert gate(doc, "AR13")["value"] == round(budget.measure(open_archive(e)).share, 6)    # the two computations agree
        if want == "FAIL":
            assert code == 1


def _warn_env(tmp_path):
    e = make_env(tmp_path)
    assert e.add(1).code == 0
    total = budget.measure(open_archive(e)).total_bytes
    quota_gib = total / 0.6 / (1 << 30)                         # the share is now 0.6: WARN
    p = e.base / "motion-archive.toml"
    p.write_text(p.read_text() + f"\n[budget]\nlfs_quota_gib = {quota_gib!r}\n", encoding="utf-8")
    return e


def test_a5_10_stage_at_warn_defers_objects_and_nothing_looks_backed_up(tmp_path):
    e = _warn_env(tmp_path)
    d = e.clip_files(2)
    out = e.work / "r.json"
    r = e.run(*_stage_args(d, "--json", out))
    assert r.code == 0, r                                       # WARN is exit 0 ...
    doc = json.loads(out.read_text())
    assert gate(doc, "AS01")["status"] == "WARN" and gate(doc, "AS01")["detail"]["objects"] == "deferred"
    assert gate(doc, "AR13")["status"] == "WARN"
    assert rq_overall(doc) == "WARN"                            # ... but the stage is not a PASS
    mid = gate(doc, "AS01")["detail"]["entry_id"]
    arc = open_archive(e)
    assert not any(ids.ref_hex(arc.fold().entries[mid].latest["entry"]["layers"]["L1"]["object"]) in str(p) for p in arc.store.all_objects())
    code, v = verify_doc(e)
    assert gate(v, "AR04")["status"] == "WARN" and "deferred" in json.dumps(gate(v, "AR04")["detail"])
    assert e.run("ls").out.count("deferred") == 1               # ls says so
    r = e.run("export", mid, "--blender", "--out", e.work / "x.blend")
    assert r.code == 1 and "AR04" in r.out and "NOTM" in r.out  # not measured, never exported


def test_a5_10_rerun_at_warn_keeps_a_stored_entry_stored(tmp_path):
    e = _warn_env(tmp_path)
    d = e.clip_files(1)                                          # the entry that is already stored
    out = e.work / "r.json"
    assert e.run(*_stage_args(d, "--json", out)).code == 0
    det = gate(json.loads(out.read_text()), "AS01")["detail"]
    assert det["result"] == "existing" and det["objects"] == "stored"
    assert "deferred" not in e.run("ls").out


def test_a5_10_stage_at_fail_adds_nothing(tmp_path):
    e = make_env(tmp_path, config_extra="\n[budget]\nlfs_quota_gib = 0.000001\n")
    d = e.clip_files(1)
    out = e.work / "r.json"
    r = e.run(*_stage_args(d, "--json", out))
    assert r.code == 0                                          # empty archive: share 0 -> PASS, entry goes in
    d2 = e.clip_files(2)
    r = e.run(*_stage_args(d2, "--json", out))
    assert r.code == 1 and gate(json.loads(out.read_text()), "AS01")["status"] == "FAIL"
    assert len(e.events()) == 1


def rq_overall(doc):
    from render_qa import gates as g
    return g.overall(doc)


# ------------------------------------------------------------------------------------------------ A5.9 bind
def test_a5_9_bind_without_a_recorded_choice_is_exit_1_and_writes_nothing(env):
    setup_preview(env, 2)                                       # entries and a preview, but no select
    out = env.work / "bound"
    p = env.work / "b.json"
    r = env.run("stage", "bind", "--video", "vid", "--out", out, "--no-blend", "--json", p)
    assert r.code == 1
    assert gate(json.loads(p.read_text()), "AR39")["status"] == "FAIL"
    assert not out.exists() or not any(out.iterdir())


def test_a5_9_bind_writes_the_chosen_file_and_its_hash_and_marks_a_skipped_blend(env):
    arc, mids, pv, sel = choose(env, 3, 1)
    out = env.work / "bound"
    p = env.work / "b.json"
    r = env.run("stage", "bind", "--video", "vid", "--out", out, "--no-blend", "--json", p)
    assert r.code == 0, r
    doc = json.loads(p.read_text())
    assert gate(doc, "AR39")["status"] == "PASS" and gate(doc, "AS03")["status"] == "SKIP"   # SKIP, not PASS
    inp = json.loads((out / "bind-inputs.json").read_text())
    assert [(i["id"], i["role"]) for i in inp["inputs"]] == [(mids[1], "l1")]
    assert inp["inputs"][0]["sha256"] == l1_sha(arc, mids[1])
    assert hashlib.sha256((out / inp["inputs"][0]["file"]).read_bytes()).hexdigest() == l1_sha(arc, mids[1])


def test_a5_9_a_slot_without_a_choice_is_refused_even_when_another_slot_has_one(env):
    choose(env, 2, 0)
    p = env.work / "b.json"
    r = env.run("stage", "bind", "--video", "vid", "--slot", "slot1", "--slot", "slot9", "--out", env.work / "o",
                "--no-blend", "--json", p)
    assert r.code == 1 and gate(json.loads(p.read_text()), "AR39")["status"] == "FAIL"


def test_a5_9_a_retracted_choice_does_not_bind(env):
    arc, mids, pv, sel = choose(env, 2, 0)
    from motion_archive import ops
    with arc.lock():
        arc.append("retract", {"target_event": sel["event_id"], "reason": "changed mind",
                               "confirmation": TERMINAL(sel["event_id"][:8])})
    r = env.run("stage", "bind", "--video", "vid", "--out", env.work / "o", "--no-blend")
    assert r.code == 1


def test_a5_9_bind_with_blend_never_takes_a_gpu_lock_unless_configured(env, monkeypatch):
    choose(env, 2, 0)
    seen = {}
    from motion_archive import exportcmd

    class R:
        doc = {"gates": [{"id": "AR20", "status": "PASS"}]}

    def fake(arc, ref, out_path, **kw):
        seen.update(kw)
        Path(out_path).write_bytes(b"blend")
        return R()
    monkeypatch.setattr(exportcmd, "export_blender", fake)
    monkeypatch.delenv("RENDER_QA_GPU_LOCK", raising=False)
    r = env.run("stage", "bind", "--video", "vid", "--out", env.work / "o")
    assert r.code == 0, r
    assert seen["lock"] is None and seen["for_video"] == "vid" and seen["slot"] == "slot1"
    inp = json.loads((env.work / "o" / "bind-inputs.json").read_text())
    assert sorted(i["role"] for i in inp["inputs"]) == ["blend", "l1"]


def test_a5_9_a_failed_blend_stops_the_bind(env, monkeypatch):
    choose(env, 2, 0)
    from motion_archive import exportcmd
    from motion_archive.errors import IOFailure

    def fake(arc, ref, out_path, **kw):
        raise IOFailure("Blender not found")
    monkeypatch.setattr(exportcmd, "export_blender", fake)
    p = env.work / "b.json"
    r = env.run("stage", "bind", "--video", "vid", "--out", env.work / "o", "--json", p)
    assert r.code == 1
    assert gate(json.loads(p.read_text()), "AS03")["status"] == "NOTM"
    assert not (env.work / "o" / "bind-inputs.json").exists()


# ------------------------------------------------------------------------------------------------ A5.11 AR40
def _run_json(path, inputs, basis="opened", **extra):
    doc = {"digest": "d" * 64, **extra}
    if basis:
        doc["inputs_basis"] = basis
    if inputs is not None:
        doc["inputs"] = inputs
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _render(env, mids, sha_of, inputs, name="r"):
    out = env.work / f"{name}.mp4"
    out.write_bytes(b"video" + name.encode())
    rj = _run_json(env.work / f"{name}.run.json", inputs)
    p = env.work / f"{name}.json"
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj, "--json", p)
    return r, json.loads(p.read_text()) if p.exists() else {}


def test_a5_11_ar40_pass_fail_notm(env):
    arc, mids, pv, sel = choose(env, 3, 1)
    good = [{"id": mids[1], "sha256": l1_sha(arc, mids[1])}]
    r, doc = _render(env, mids, None, None, "none")                       # the render recorded no inputs
    assert r.code == 1 and gate(doc, "AR40")["status"] == "NOTM"
    r, doc = _render(env, mids, None, [], "empty")
    assert r.code == 1 and gate(doc, "AR40")["status"] == "NOTM"
    other = [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}]             # rendered with a motion that was not chosen
    r, doc = _render(env, mids, None, other, "other")
    assert r.code == 1 and gate(doc, "AR40")["status"] == "FAIL"
    r, doc = _render(env, mids, None, good + other, "extra")              # one input too many
    assert r.code == 1 and gate(doc, "AR40")["status"] == "FAIL" and gate(doc, "AR40")["detail"]["extra"]
    r, doc = _render(env, mids, None, [{"id": mids[1], "sha256": "e" * 64}], "wronghash")
    assert r.code == 1 and gate(doc, "AR40")["detail"]["wrong_hash"]
    assert [x for x in env.events() if x["event"] == "render"] == []      # no failing render is recorded
    r, doc = _render(env, mids, None, good, "good")
    assert r.code == 0, (r, doc)
    assert gate(doc, "AR40")["status"] == "PASS" and gate(doc, "AS05")["status"] == "PASS"
    ev = [x for x in env.events() if x["event"] == "render"]
    assert len(ev) == 1 and ev[0]["inputs"] == good and ev[0]["run_digest"] == "d" * 64
    code, v = verify_doc(env)
    assert gate(v, "AR40")["status"] == "PASS"


def test_a5_11_a_missing_bound_entry_is_a_failure(env):
    arc, mids, pv, sel = choose(env, 3, 1)
    h = "a" * 64
    with arc.lock():                                            # a second slot is previewed and chosen too
        pv2 = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot2", "candidates": mids, "grid_sha256": h,
                                     "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                     "render_receipt_sha256": h})
        arc.append("select", {**select_fields(pv2, mids[2], [mids[0]], TERMINAL("3")), "slot": "slot2"})
    r, doc = _render(env, mids, None, [{"id": mids[1], "sha256": l1_sha(arc, mids[1])}], "half")
    assert r.code == 1 and gate(doc, "AR40")["detail"]["missing"]


def test_a5_11_verify_flags_a_forged_render_event_and_a_render_with_no_inputs(env):
    arc, mids, pv, sel = choose(env, 3, 1)
    conftest.forge(env, "render", {"video": "vid", "output_sha256": "a" * 64,
                                   "inputs": [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}], "run_digest": None})
    code, v = verify_doc(env)
    assert gate(v, "AR40")["status"] == "FAIL" and code == 1
    (env.base.parent.parent / "second").mkdir()
    e2 = make_env(env.base.parent.parent / "second")
    arc2, mids2, pv2, sel2 = choose(e2, 3, 1)
    conftest.forge(e2, "render", {"video": "vid", "output_sha256": "a" * 64, "inputs": [], "run_digest": None})
    code, v = verify_doc(e2)
    assert gate(v, "AR40")["status"] == "NOTM" and code == 1


def test_a5_11_no_render_events_is_skip_not_pass(env):
    env.add(1)
    code, v = verify_doc(env)
    assert gate(v, "AR40")["status"] == "SKIP"


def test_a5_11_bind_receipt_vouches_for_the_blend_hash_only_through_the_file(env):
    arc, mids, pv, sel = choose(env, 2, 0)
    bi = env.work / "bind-inputs.json"
    bi.write_text(json.dumps({"schema": "bind-inputs/1", "video": "vid", "inputs": [
        {"id": mids[0], "sha256": "b" * 64, "role": "blend", "file": "x.blend"}]}), encoding="utf-8")
    inputs = [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}, {"id": mids[0], "sha256": "b" * 64}]
    out = env.work / "o.mp4"
    out.write_bytes(b"v")
    rj = _run_json(env.work / "o.run.json", inputs)
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj)
    assert r.code == 1                                                   # without the receipt the blend hash is unknown
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj, "--bind-inputs", bi)
    assert r.code == 0, r


def test_a5_11_render_check_selects_nothing(env):
    """No stage here chooses a motion: with entries but no select, bind and render both refuse."""
    env.add(1)
    assert env.run("stage", "bind", "--video", "vid", "--out", env.work / "o", "--no-blend").code == 1
    out = env.work / "o.mp4"
    out.write_bytes(b"v")
    rj = _run_json(env.work / "o.run.json", [{"id": entry_ids(env)[0], "sha256": "c" * 64}])
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj)
    assert r.code == 1 and [x for x in env.events() if x["event"] == "render"] == []


def test_a5_10_ar13_band_edges_are_measured_not_assumed(tmp_path):
    e = make_env(tmp_path)
    assert e.add(1).code == 0
    total = budget.measure(open_archive(e)).total_bytes
    p = e.base / "motion-archive.toml"
    base_text = p.read_text()
    for share, want in ((0.49, "PASS"), (0.51, "WARN"), (0.89, "WARN"), (0.91, "FAIL")):
        quota_gib = total / share / (1 << 30)
        p.write_text(base_text + f"\n[budget]\nlfs_quota_gib = {quota_gib!r}\n", encoding="utf-8")
        code, doc = verify_doc(e)
        assert gate(doc, "AR13")["status"] == want, share
        assert budget.measure(open_archive(e)).status == want


def test_a5_11_the_chosen_object_itself_must_be_declared(env):
    """A render that declares only a hash the bind receipt vouches for (a blend) but not the chosen motion fails."""
    arc, mids, pv, sel = choose(env, 2, 0)
    bi = env.work / "bind-inputs.json"
    bi.write_text(json.dumps({"schema": "bind-inputs/1", "video": "vid", "inputs": [
        {"id": mids[0], "sha256": "b" * 64, "role": "blend", "file": "x.blend"}]}), encoding="utf-8")
    out = env.work / "o.mp4"
    out.write_bytes(b"v")
    rj = _run_json(env.work / "o.run.json", [{"id": mids[0], "sha256": "b" * 64}])
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj, "--bind-inputs", bi,
                "--json", env.work / "o.json")
    assert r.code == 1
    assert gate(json.loads((env.work / "o.json").read_text()), "AR40")["detail"]["chosen_object_not_declared"]


def test_a5_11_an_old_render_is_judged_by_the_choice_that_stood_at_its_time(env, monkeypatch):
    monkeypatch.setenv("MOTION_ARCHIVE_TEST_NOW", "2026-12-01T10:00:00Z")
    arc, mids, pv, sel = choose(env, 3, 1)
    r, doc = _render(env, mids, None, [{"id": mids[1], "sha256": l1_sha(arc, mids[1])}], "old")
    assert r.code == 0, (r, doc)
    monkeypatch.setenv("MOTION_ARCHIVE_TEST_NOW", "2026-12-02T10:00:00Z")
    with arc.lock():                                            # a later choice for the same slot
        arc.append("select", select_fields(pv, mids[0], [mids[1], mids[2]], TERMINAL("1")))
    code, v = verify_doc(env)
    assert gate(v, "AR40")["status"] == "PASS"                  # the old render is not blamed for a later decision
    r, doc = _render(env, mids, None, [{"id": mids[1], "sha256": l1_sha(arc, mids[1])}], "new")
    assert r.code == 1 and gate(doc, "AR40")["status"] == "FAIL"   # a render made now must follow the newest choice


@needs_lfs
def test_a5_1_init_notices_a_single_ignored_extension(gitenv):
    e = repo_env(gitenv, ignore="*.png\n")
    assert git(e.base, "check-ignore", "-q", f"archive/objects/sha256/aa/bb/{'a' * 64}.png", check=False).returncode == 1
    assert "!/archive/objects/**" in (e.base / ".gitignore").read_text()


@needs_lfs
def test_a5_7_drill_fails_when_a_restored_object_is_missing_or_has_the_wrong_size(gitenv, monkeypatch):
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("sync", "--push").code == 0
    monkeypatch.setattr(drillcmd, "_lfs_store", lambda top: {})
    doc = drillcmd.run_drill(open_archive(e), str(remote), entry_ids(e)[0], work=gitenv / "w", export=False)
    steps = {s["step"]: s for s in doc["gates"][0]["detail"]["steps"]}
    assert steps["lfs_bytes"]["status"] == "FAIL" and steps["lfs_bytes"]["wrong"] >= 1
    assert gate(doc, "AR30")["status"] == "FAIL"


# ------------------------------------------------------------------------------------------------ with a real Blender
needs_blender = pytest.mark.skipif(not HAVE_BLENDER, reason="no Blender configured (RENDER_QA_BLENDER and MJBX_BLENDER_BIN)")


@needs_lfs
@needs_blender
def test_a5_7_real_drill_passes_with_a_real_blender(gitenv):
    pytest.importorskip("mujoco")
    import a4_synth as S
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    mid = S.add_entry(e, "ev", events=S.EVENTS)
    assert e.run("sync", "--push").code == 0
    doc = drillcmd.run_drill(open_archive(e), str(remote), mid, work=gitenv / "w", timeout=300)
    steps = {s["step"]: s["status"] for s in doc["gates"][0]["detail"]["steps"]}
    assert steps == {"clone": "PASS", "lfs_pull": "PASS", "events_present": "PASS", "lfs_bytes": "PASS",
                     "verify_full": "PASS", "export": "PASS"}, steps
    assert gate(doc, "AR30")["status"] == "PASS"
    ev = [x for x in e.events() if x["event"] == "drill"]
    assert ev[-1]["verdict"] == "PASS"


@needs_blender
def test_a5_9_real_bind_builds_the_blend_and_a_real_render_check_passes(tmp_path):
    pytest.importorskip("mujoco")
    import a4_synth as S
    e = make_env(tmp_path)
    mid = S.add_entry(e, "ev", events=S.EVENTS)
    arc = open_archive(e)
    h = "a" * 64
    with arc.lock():
        pv = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot1", "candidates": [mid], "grid_sha256": h,
                                    "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                    "render_receipt_sha256": h})
        arc.append("select", select_fields(pv, mid, [], TERMINAL("1")))
    out = e.work / "bound"
    p = e.work / "b.json"
    r = e.run("stage", "bind", "--video", "vid", "--out", out, "--timeout", "300", "--json", p)
    assert r.code == 0, (r, p.read_text() if p.exists() else "")
    doc = json.loads(p.read_text())
    assert gate(doc, "AS03")["status"] == "PASS" and (out / f"{mid}.blend").is_file()
    inputs = json.loads((out / "bind-inputs.json").read_text())["inputs"]
    assert sorted(i["role"] for i in inputs) == ["blend", "l1"]
    video = e.work / "v.mp4"
    video.write_bytes(b"v")
    rj = _run_json(e.work / "v.run.json", [{"id": i["id"], "sha256": i["sha256"]} for i in inputs])
    r = e.run("stage", "render", "--video", "vid", "--output", video, "--run-json", rj,
              "--bind-inputs", out / "bind-inputs.json")
    assert r.code == 0, r
    code, v = verify_doc(e)                                      # the audited sequence: verify must stay clean
    assert gate(v, "AR40")["status"] == "PASS" and code == 0, gate(v, "AR40")
    assert e.run("delivery", "derive", "vid").code == 0


# ------------------------------------------------------------------------------------------------ audit round 1
STUDIO_TURKISH = "[\u00e7\u011f\u0131\u00f6\u015f\u00fc\u00c7\u011e\u0130\u00d6\u015e\u00dc]"


def test_r1_b2_turkish_letter_pattern_does_not_match_ascii_i(tmp_path):
    from motion_archive.lint import Rules
    cfg = tmp_path / "lg.json"
    cfg.write_text(json.dumps({"scopedPatterns": [{"pattern": STUDIO_TURKISH}]}), encoding="utf-8")
    r = Rules.load(base=tmp_path, leak_guard_config="lg.json", private_patterns="off")
    for ok in ("archive", "motion", "Index IiIi", "ascii only text", "KELVIN k"):
        assert r.check_text(ok, "t") == [], ok
    for bad in ("\u0131", "x\u0130y", "\u00e7a", "\u015fu", "\u00dcber", "\u011f"):
        assert [v.rule for v in r.check_text(bad, "t") if v.rule.startswith("scoped")] == ["scoped pattern #1"], bad


def test_r1_b2_folding_still_works_for_ordinary_letters_and_escapes(tmp_path):
    from motion_archive.lint import Rules
    cfg = tmp_path / "lg.json"
    cfg.write_text(json.dumps({"extraPatterns": ["secretword"],
                               "scopedPatterns": [{"pattern": "\\u0131x"}]}), encoding="utf-8")
    r = Rules.load(base=tmp_path, leak_guard_config="lg.json", private_patterns="off")
    assert len(r.check_text("a SecretWord b", "t")) == 1          # ordinary case folding is kept
    assert [v for v in r.check_text("\u0131x", "t") if v.rule.startswith("scoped")]   # a \\u escape names the same character
    assert r.check_text("ix", "t") == [] and r.check_text("Ix", "t") == []


def test_r1_b2_an_add_works_with_the_studio_style_lint_config(tmp_path):
    e = make_env(tmp_path, config_extra="\n[lint]\nleak_guard_config = \"lg.json\"\nprivate_patterns = \"off\"\n")
    (e.base / "lg.json").write_text(json.dumps({"scopedPatterns": [{"pattern": STUDIO_TURKISH}]}), encoding="utf-8")
    r = e.add(1)
    assert r.code == 0, r
    assert "lint rejected" not in r.err


def test_r1_b1_a_bound_render_with_a_blend_hash_keeps_verify_and_derive_clean(env):
    """The exact audited sequence: bind list with a .blend row -> stage render -> verify -> delivery derive."""
    arc, mids, pv, sel = choose(env, 2, 0)
    bi = env.work / "bind-inputs.json"
    bi.write_text(json.dumps({"schema": "bind-inputs/1", "video": "vid", "inputs": [
        {"id": mids[0], "sha256": l1_sha(arc, mids[0]), "role": "l1", "file": "a.npz"},
        {"id": mids[0], "sha256": "b" * 64, "role": "blend", "file": "x.blend"}]}), encoding="utf-8")
    inputs = [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}, {"id": mids[0], "sha256": "b" * 64}]
    out = env.work / "o.mp4"
    out.write_bytes(b"v")
    rj = _run_json(env.work / "o.run.json", inputs)
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj, "--bind-inputs", bi)
    assert r.code == 0, r
    ev = [x for x in env.events() if x["event"] == "render"][0]
    assert ev["inputs"] == [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}]       # no blend row in the catalog
    code, v = verify_doc(env)
    assert gate(v, "AR40")["status"] == "PASS" and code == 0
    r = env.run("delivery", "derive", "vid")
    assert r.code == 0, r
    code, v = verify_doc(env)
    assert gate(v, "AR32")["status"] == "PASS"
    from motion_archive import delivery
    d = delivery.derive_delivery(arc, "vid")
    doc = d.doc
    assert [u["evidence"]["class"] for u in doc["uses"]] == ["sha256"]


def test_r1_b1_derive_survives_a_render_event_that_lists_both_hashes(env):
    arc, mids, pv, sel = choose(env, 2, 0)
    with arc.lock():
        arc.append("render", {"video": "vid", "output_sha256": "c" * 64, "run_digest": None, "inputs_basis": "opened",
                              "inputs": [{"id": mids[0], "sha256": l1_sha(arc, mids[0])},
                                         {"id": mids[0], "sha256": "b" * 64}]})
    from motion_archive import delivery
    d = delivery.derive_delivery(arc, "vid")
    assert [u["evidence"]["class"] for u in d.doc["uses"]] == ["sha256"]


def test_r1_m3_declared_only_inputs_end_at_warn_never_pass(env):
    arc, mids, pv, sel = choose(env, 2, 0)
    good = [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}]
    out = env.work / "o.mp4"
    out.write_bytes(b"v")
    p = env.work / "o.json"
    rj = _run_json(env.work / "o.run.json", good, basis=None)               # what the studio render writes today
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj, "--json", p)
    assert r.code == 0 and gate(json.loads(p.read_text()), "AR40")["status"] == "WARN"
    assert "declared only" in json.dumps(gate(json.loads(p.read_text()), "AR40")["detail"])
    code, v = verify_doc(env)
    assert gate(v, "AR40")["status"] == "WARN" and code == 0
    ev = [x for x in env.events() if x["event"] == "render"][0]
    assert "inputs_basis" not in ev
    # a renderer that says it opened and hashed the bytes earns the PASS
    rj = _run_json(env.work / "o2.run.json", good)
    assert env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj, "--json", p).code == 0
    assert gate(json.loads(p.read_text()), "AR40")["status"] == "PASS"


def test_r1_m3_a_failed_render_is_not_recorded(env):
    arc, mids, pv, sel = choose(env, 2, 0)
    good = [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}]
    out = env.work / "o.mp4"
    out.write_bytes(b"stale")
    rj = _run_json(env.work / "o.run.json", good, error="render crashed")
    r = env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj)
    assert r.code == 1 and [x for x in env.events() if x["event"] == "render"] == []


def test_r1_m1_archive_stage_without_gates_is_notm_and_writes_nothing(env):
    d = env.clip_files(1)
    p = env.work / "r.json"
    r = env.run(*_stage_args(d, "--json", p, gates=False))
    assert r.code == 1, r
    assert gate(json.loads(p.read_text()), "AS00")["status"] == "NOTM"
    assert env.lines() == []


@needs_lfs
def test_r1_m2_sync_push_measures_the_remote_and_exits_1_when_an_object_is_gone(gitenv, monkeypatch):
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    r = e.run("sync", "--push")
    assert r.code == 0, r
    res = json.loads(r.out)
    assert res["remote_lfs_measured"] is True and res["lfs_missing_remote"] == 0
    assert res["ar41"]["status"] == "INFO"
    # damage the remote between the object upload and the check: one object this push added disappears
    assert e.add(2).code == 0
    real = repo.remote_lfs_check

    def damaging(top, remote_name, branch, rel, old_tip=None):
        objs = [p for p in (remote / "lfs").rglob("*") if p.is_file() and len(p.name) == 64]
        newest = max(objs, key=lambda p: p.stat().st_mtime)
        newest.unlink()
        return real(top, remote_name, branch, rel, old_tip)
    monkeypatch.setattr(repo, "remote_lfs_check", damaging)
    r = e.run("sync", "--push")
    assert r.code == 1 and "missing" in r.err
    assert json.loads(r.out)["lfs_missing_remote"] >= 1


@needs_lfs
def test_r1_m2_sync_push_that_cannot_measure_is_exit_1_not_0(gitenv, monkeypatch):
    e = repo_env(gitenv)
    add_remote(gitenv, e)
    assert e.add(1).code == 0
    monkeypatch.setattr(repo, "remote_lfs_check", lambda *a, **k: {"remote_lfs_measured": False, "lfs_missing_remote": None})
    r = e.run("sync", "--push")
    assert r.code == 1 and "not measured" in r.err


# ---- test gaps the audit found (ignored object of an unprobed extension, quota 0, LFS pointer at bind)
@needs_lfs
def test_r1_m10_sync_refuses_an_ignored_object_of_an_extension_the_probe_does_not_know(gitenv):
    e = repo_env(gitenv, ignore="*.jpg\n")
    assert e.add(1).code == 0
    h = "ab" * 32
    p = e.base / "archive" / "objects" / "sha256" / "ab" / "ab" / (h + ".jpg")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"not a real image")
    r = e.run("sync")
    assert r.code == 1 and "ignores archive objects" in r.err
    assert git(e.base, "diff", "--cached", "--name-only").stdout.strip() == ""


def test_r1_m10_a_zero_quota_is_a_failure_not_an_empty_share(tmp_path):
    e = make_env(tmp_path, config_extra="\n[budget]\nlfs_quota_gib = 0\n")
    assert e.add(1).code == 0
    s = budget.measure(open_archive(e))
    assert s.status == "FAIL" and s.share == 1.0


def test_r1_m10_bind_over_an_lfs_pointer_is_notm_and_writes_nothing(env):
    arc, mids, pv, sel = choose(env, 2, 0)
    src = arc.store.find_ref(arc.fold().entries[mids[0]].latest["entry"]["layers"]["L1"]["object"])
    oid = ids.sha256_file(src)
    src.write_bytes(("version https://git-lfs.github.com/spec/v1\noid sha256:" + oid + "\nsize 99999\n").encode("ascii"))
    out = env.work / "bound"
    p = env.work / "b.json"
    r = env.run("stage", "bind", "--video", "vid", "--out", out, "--no-blend", "--json", p)
    doc = json.loads(p.read_text())
    assert r.code == 1 and gate(doc, "AS02")["status"] == "NOTM"
    assert not out.exists() or not any(out.iterdir())


@needs_lfs
def test_r1_m2_an_unreadable_remote_is_not_measured(gitenv):
    e = repo_env(gitenv)
    add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("sync").code == 0
    git(e.base, "remote", "set-url", "origin", str(gitenv / "no-such-remote.git"))
    top = repo.toplevel(e.base)
    res = repo.remote_lfs_check(top, "origin", "main", "archive/objects")
    assert res["remote_lfs_measured"] is False and res["lfs_missing_remote"] is None


# ---- round 2
def test_r2_m2_a_declared_only_render_gives_weak_delivery_evidence(env):
    """The studio's real path: no inputs_basis. AR40 is WARN and the derived delivery is weak, never PASS."""
    arc, mids, pv, sel = choose(env, 2, 0)
    bi = env.work / "bind-inputs.json"
    bi.write_text(json.dumps({"schema": "bind-inputs/1", "video": "vid", "inputs": [
        {"id": mids[0], "sha256": "b" * 64, "role": "blend", "file": "x.blend"}]}), encoding="utf-8")
    inputs = [{"id": mids[0], "sha256": l1_sha(arc, mids[0])}, {"id": mids[0], "sha256": "b" * 64}]
    out = env.work / "o.mp4"
    out.write_bytes(b"v")
    rj = _run_json(env.work / "o.run.json", inputs, basis=None)
    p = env.work / "o.json"
    assert env.run("stage", "render", "--video", "vid", "--output", out, "--run-json", rj, "--bind-inputs", bi,
                   "--json", p).code == 0
    assert gate(json.loads(p.read_text()), "AR40")["status"] == "WARN"
    code, v = verify_doc(env)
    assert gate(v, "AR40")["status"] == "WARN" and code == 0
    from motion_archive import delivery
    d = delivery.derive_delivery(arc, "vid")
    assert [u["evidence"]["class"] for u in d.doc["uses"]] == ["path"]
    assert env.run("delivery", "derive", "vid").code == 0
    code, v = verify_doc(env)
    assert gate(v, "AR32")["status"] in ("WARN", "FAIL") and gate(v, "AR32")["status"] != "PASS"


@needs_lfs
def test_r2_m1_a_second_push_measures_only_its_own_objects(gitenv):
    e = repo_env(gitenv)
    add_remote(gitenv, e)
    for i in range(2):
        assert e.add(i).code == 0
    r1 = json.loads(e.run("sync", "--push").out)
    assert r1["remote_lfs_scope"] == "all" and r1["remote_lfs_objects"] >= 2
    n_first = r1["remote_lfs_objects"]
    for i in range(2, 5):
        assert e.add(i).code == 0
    r = e.run("sync", "--push")
    assert r.code == 0, r
    r2 = json.loads(r.out)
    assert r2["remote_lfs_scope"] == "new" and r2["lfs_missing_remote"] == 0
    assert 0 < r2["remote_lfs_objects"] < n_first + r2["remote_lfs_objects"]
    # a push that adds nothing measures nothing
    r3 = json.loads(e.run("sync", "--push").out)
    assert r3["remote_lfs_objects"] == 0 and r3["remote_lfs_measured"] is True


@needs_lfs
def test_r2_m1_only_new_objects_are_fetched_and_a_deleted_one_still_fails(gitenv, monkeypatch):
    e = repo_env(gitenv)
    remote = add_remote(gitenv, e)
    assert e.add(1).code == 0
    assert e.run("sync", "--push").code == 0
    assert e.add(2).code == 0
    seen = []
    real = subprocess.run

    def spy(cmd, *a, **k):
        if isinstance(cmd, list) and "lfs" in cmd and "fetch" in cmd:
            seen.append([c for c in cmd if c.startswith("--include=")])
        return real(cmd, *a, **k)
    monkeypatch.setattr(subprocess, "run", spy)
    r = e.run("sync", "--push")
    monkeypatch.setattr(subprocess, "run", real)
    assert r.code == 0, r
    n_new = json.loads(r.out)["remote_lfs_objects"]
    assert seen and sum(len(i[0].split(",")) for i in seen) == n_new          # only the new pointers were asked for
    total = len([p for p in (e.base / "archive" / "objects").rglob("*") if p.is_file()])
    assert n_new < total
    # an OLD remote object that went missing is not this push's business (the drill measures the whole archive)
    objs = [p for p in (remote / "lfs").rglob("*") if p.is_file() and len(p.name) == 64]
    objs[0].unlink()
    assert e.add(3).code == 0
    assert e.run("sync", "--push").code == 0
