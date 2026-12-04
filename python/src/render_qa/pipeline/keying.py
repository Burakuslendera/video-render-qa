"""What goes into a stage's cache key, and what makes a stage not cacheable (issues #46, #49).

The key itself is the ``digest`` of a ``render_qa.provenance`` record (inputs, command, tools, repositories,
platform) extended with:

* ``env_sha256`` (A2): an explicit allow set of the environment (the stage's declared env, ``env_allow``, and a
  small built-in list, see BUILTIN_ENV), hashed with the values (unset differs from empty). Only the hash is stored.
* ``implicit`` (A1): the program the command really starts (resolved the way the pipeline runs it), the
  installed distributions of a Python interpreter, and every undeclared file or directory whose content is
  hashed (``hash_undeclared``).
* the command is keyed verbatim (A3): ``-o`` / ``--out`` values are part of it.

A stage is NOT cacheable (it always runs, the table says why) when:

* a path-like command token is neither a declared input or output, nor a file git sees in a repository whose
  source-tree hash is in the key, nor hashed (``hash_undeclared``);
* a command token is a directory (git-ignored files inside would not be in the hash) and ``hash_undeclared`` is off;
* a ``PYTHONPATH`` entry is outside the repositories and ``hash_undeclared`` is off (module code is not keyed).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from .. import provenance
from .manifest import PLACEHOLDER_RE, Stage, norm_path

# The environment part of a key is an explicit ALLOW set, never "the whole environment": a process environment
# carries session ids, sockets, tokens, shell and terminal details that differ between two sessions or between
# Git Bash and PowerShell without changing what a command computes. Keying all of it would make every cache miss
# across sessions (and would hash secrets). The keyed variables are exactly:
#   1. the stage's own ``env`` table (declared in the manifest),
#   2. the names or ``PREFIX*`` patterns in ``env_allow`` of the manifest and of the stage,
#   3. BUILTIN_ENV: variables known to change what a command computes.
# ``env_ignore`` removes names from 2 and 3 (not from 1). PATH is not keyed as a value: what it selects is keyed
# through the resolved program, the declared ``tools`` and the installed packages of a Python interpreter.
#
# THE RULE: every input is either in the key, or observed and surfaced; nothing is silently ignored. The
# environment that is not keyed is OBSERVED (hash per variable, minus OBSERVE_SKIP): on a cache hit a change is
# reported as drift in the table and makes the run preliminary (``--strict-cache``: it re-runs the stage).
BUILTIN_ENV = ("OMP_*", "OPENBLAS_*", "MKL_*", "NUMEXPR_*", "VECLIB_*", "MUJOCO_*", "PYOPENGL_*", "CUDA_*", "CUBLAS_*",
               "NVIDIA_TF32_*", "WARP_*", "PYTHONHASHSEED", "PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "PYTHONUTF8",
               "AUDIT_*", "STUDIO_*", "RENDER_*", "SDL_VIDEODRIVER", "LIBGL_ALWAYS_SOFTWARE", "GALLIUM_DRIVER",
               "__GL_*", "VK_*", "TZ", "SOURCE_DATE_EPOCH", "PYTHONUSERBASE", "PYTHONNOUSERSITE", "FFMPEG", "BLENDER_*",
               "JAX_*", "XLA_*")
# Never keyed even when a pattern above matches (they change per run or hold local paths or secrets).
NEVER_KEYED = ("STUDIO_GPU_LOCK_HELD", "RENDER_QA_GPU_LOCK", "RENDER_QA_CONFIG", "RENDER_QA_WORK_DIR",
               "*TOKEN*", "*SECRET*", "*PASSWORD*", "*_API_KEY", "*CREDENTIAL*")
# Not observed either: ids of a session, pids, prompt and terminal variables, shell identity, temp locations and
# secrets. Kept minimal on purpose; everything else that is not keyed is observed.
OBSERVE_SKIP = ("CLAUDE*", "*SESSION*", "*_PID", "PID", "PPID", "PWD", "OLDPWD", "SHLVL", "_", "PROMPT", "PS1", "PS2",
                "LINES", "COLUMNS", "TERM", "TERM_*", "WT_*", "VSCODE_*", "SSH_*", "PYTEST_CURRENT_TEST",
                "STUDIO_GPU_LOCK_HELD", "RENDER_QA_GPU_LOCK", "MSYSTEM", "SHELL", "EXEPATH", "PSMODULEPATH",
                "ORIGINAL_PATH", "SESSIONNAME", "COMP_WORDBREAKS", "TMP", "TEMP", "TMPDIR", "GCM_INTERACTIVE", "GIT_ASKPASS", "GIT_TERMINAL_PROMPT", "NO_COLOR",
                "PATHEXT", "PLINK_PROTOCOL", "PSEXECUTIONPOLICYPREFERENCE",
                "*TOKEN*", "*SECRET*", "*PASSWORD*", "*_API_KEY", "*CREDENTIAL*")
# Every input category a verdict rests on; each one must be keyed, observed, or named as a reason not to cache.
# A category is set by the probe that looks at it, never pre-filled: ``keyed``, ``observed``, ``absent`` (probed:
# this stage has no such input) or ``uncacheable`` (with a reason). A probe that did not run leaves a hole.
CATEGORIES = ("command", "inputs", "source_tree", "tool_versions", "env_declared", "env_other", "program", "tools",
              "interpreter", "packages", "code_paths", "node_deps", "path_tokens")
COVERAGE = ("keyed", "observed", "absent", "uncacheable")
NODE_PROGRAMS = ("node", "nodejs", "npx", "npm", "bun", "deno", "tsx", "ts-node", "yarn", "pnpm")
NODE_SCRIPT_SUFFIXES = (".mjs", ".cjs", ".js", ".ts", ".mts", ".cts", ".jsx", ".tsx")
NODE_MAX_FILES = 400_000
MAX_HASH_BYTES = 64 * 1024 * 1024   # a larger executable is fingerprinted by size and mtime instead of content
PROBE_TIMEOUT = 60


def _upper(name: str) -> str:
    return name.upper() if sys.platform == "win32" else name  # Windows variable names are case-insensitive


def child_env(stage: Stage, parent: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment the stage command runs with: the parent's plus the stage's own ``env`` table."""
    env = dict(os.environ if parent is None else parent)
    if sys.platform == "win32":
        env = {k.upper(): v for k, v in env.items()}
    for k, v in stage.env.items():
        env[_upper(k)] = v
    return env


def _matches(name: str, pat: str) -> bool:
    n, p = _upper(name), _upper(pat)
    if p.startswith("*") and p.endswith("*") and len(p) > 2:
        return p[1:-1] in n
    if p.startswith("*"):
        return n.endswith(p[1:])
    if p.endswith("*"):
        return n.startswith(p[:-1])
    return n == p


def env_slice(env: Mapping[str, str], allow: Sequence[str] = (), ignore: Sequence[str] = (),
              declared: Sequence[str] = ()) -> dict[str, str]:
    """The keyed part of ``env``: the ``declared`` names (the stage's own env table), plus the ``allow`` and
    BUILTIN_ENV patterns minus ``ignore`` and NEVER_KEYED."""
    decl = {_upper(d) for d in declared}

    def keyed(name: str) -> bool:
        if _upper(name) in decl:
            return True
        if any(_matches(name, p) for p in ignore):
            return False
        if any(_matches(name, p) for p in allow):
            return True                      # asked for by name in the manifest, even a secret-looking one
        return (any(_matches(name, p) for p in BUILTIN_ENV)
                and not any(_matches(name, p) for p in NEVER_KEYED))
    return dict(sorted((_upper(k), v) for k, v in env.items() if keyed(k)))


def merged(manifest_names: Sequence[str], stage_names: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*manifest_names, *stage_names)))


def observed_env(env: Mapping[str, str], keyed_names: Sequence[str], ignore: Sequence[str] = (),
                 salt: str = "") -> dict[str, str]:
    """Per-variable hash (names are shown, values never; salted per work directory) of every variable that is
    neither keyed, nor in OBSERVE_SKIP, nor named by ``env_ignore`` (which silences the observation too)."""
    names = set(observable_names(env, keyed_names, ignore))
    return {_upper(k): hashlib.sha256((salt + "\0" + _upper(k) + "\0" + v).encode("utf-8", "surrogateescape")).hexdigest()[:16]
            for k, v in sorted(env.items()) if _upper(k) in names}


def observable_names(env: Mapping[str, str], keyed_names: Sequence[str], ignore: Sequence[str] = ()) -> list[str]:
    """Names of the variables that ought to be observed: neither keyed, nor volatile, nor ``env_ignore``d.
    ``assert_coverage`` uses it as the independent count of what ``observed_env`` has to return."""
    keyed = {_upper(k) for k in keyed_names}
    return sorted(_upper(k) for k in env
                  if _upper(k) not in keyed and not any(_matches(k, p) for p in (*OBSERVE_SKIP, *ignore)))


def drift(then: Mapping[str, str], now: Mapping[str, str]) -> list[str]:
    """Names (only) whose observed value changed, appeared or disappeared."""
    return sorted(k for k in {*then, *now} if then.get(k) != now.get(k))


def evidence(status: str, *, digest: str = "", items: int = 0, check: str = "", names: Sequence[str] = ()) -> dict:
    """What a probe found, next to its mark. ``keyed``: a digest and how many items went into it. ``absent``: the
    existence check that was made. ``observed``: the names captured. ``uncacheable``: the reason is in the list."""
    return {"status": status, "digest": digest, "items": items, "check": check, "names": list(names)}


def digest_of(*parts: object) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8", "surrogateescape") + b"\0")
    return h.hexdigest()[:24]


def assert_coverage(cov: Mapping[str, Mapping], reasons: Sequence[str], expect: Mapping | None = None,
                    bound: Mapping | None = None) -> None:
    """Invariant checked at the end of every key evaluation. Every category must carry the evidence of the work
    that was done (a keyed one: a digest and at least one item; an absent one: the existence check; an observed
    one: the names) and, with ``expect`` (facts computed independently of the probes), the evidence must fit
    the stage: a python program is never "absent", node dependencies that exist are never "keyed" with 0 files,
    observable variables are never "observed" as an empty list.

    With ``bound`` (what the key was really made of: ``implicit``, the provenance record ``rec``, the env slice,
    the declared inputs, the program, see ``bound_facts``) the evidence is also tied to the key material (#58):
    every keyed digest is recomputed from ``implicit`` and compared, the node file count and the input and
    environment hashes are recomputed without the helpers that made them, and the record's digest must really
    change when any part of the key changes. Evidence that is well formed but not the key's is an error.
    Raises AssertionError (exit 4)."""
    problems: list[str] = []
    for c in CATEGORIES:
        if c not in cov:
            problems.append(f"{c}: no probe set it")
    for c, e in cov.items():
        if c not in CATEGORIES:
            problems.append(f"{c}: unknown category")
            continue
        if not isinstance(e, Mapping) or e.get("status") not in COVERAGE:
            problems.append(f"{c}: invalid mark {e!r}")
            continue
        st = e["status"]
        if st == "keyed" and not (e.get("digest") and int(e.get("items") or 0) >= 1):
            problems.append(f"{c}: keyed without a digest and at least one hashed item")
        if st == "absent" and not e.get("check"):
            problems.append(f"{c}: absent without the existence check that was made")
        if st == "observed" and not e.get("names"):
            problems.append(f"{c}: observed without captured names")
    if any(isinstance(e, Mapping) and e.get("status") == "uncacheable" for e in cov.values()) and not reasons:
        problems.append("an uncacheable category without a reason")
    ex = expect or {}

    def st(c: str) -> str:
        e = cov.get(c)
        return e.get("status", "") if isinstance(e, Mapping) else ""

    def n(c: str) -> int:
        e = cov.get(c)
        return int(e.get("items") or 0) if isinstance(e, Mapping) else 0
    if ex.get("python") and (st("interpreter") == "absent" or st("packages") == "absent"):
        problems.append("interpreter/packages: a python program was marked absent")
    if ex.get("program") and st("program") == "absent":
        problems.append("program: the program resolved but was marked absent")
    if ex.get("node_dirs") and st("node_deps") in ("absent", "observed", "") or \
            (ex.get("node_dirs") and st("node_deps") == "keyed" and n("node_deps") < 1):
        problems.append("node_deps: node_modules exists but nothing was hashed")
    if ex.get("tools") and (st("tools") == "absent" or (st("tools") == "keyed" and n("tools") < ex["tools"])):
        problems.append("tools: declared tools were not all keyed")
    if ex.get("tokens") and st("path_tokens") == "absent":
        problems.append("path_tokens: the command has path-like arguments but none were examined")
    if ex.get("pythonpath") and st("code_paths") == "absent":
        problems.append("code_paths: PYTHONPATH is set but marked absent")
    if ex.get("inputs") and (st("inputs") != "keyed" or n("inputs") != ex["inputs"]):
        problems.append("inputs: not every declared input was hashed")
    if ex.get("argv") and (st("command") != "keyed" or n("command") != ex["argv"]):
        problems.append("command: the command was not hashed whole")
    if ex.get("repos") and (st("source_tree") not in ("keyed", "uncacheable") or
                            (st("source_tree") == "keyed" and n("source_tree") != ex["repos"])):
        problems.append("source_tree: a repository is missing from the key")
    if ex.get("declared_env") and (st("env_declared") != "keyed" or n("env_declared") < ex["declared_env"]):
        problems.append("env_declared: declared variables are missing from the key")
    if ex.get("observable") and (st("env_other") != "observed" or len(cov["env_other"].get("names") or []) < ex["observable"]):
        problems.append("env_other: observable variables exist but fewer were captured")
    if ex.get("tool_versions") and st("tool_versions") != "keyed":
        problems.append("tool_versions: the tool versions were not keyed")
    if ex.get("node_files") is not None and st("node_deps") == "keyed" and n("node_deps") != ex["node_files"]:
        problems.append(f"node_deps: {n('node_deps')} files hashed but {ex['node_files']} exist")
    if bound is not None:
        problems.extend(bound_problems(cov, bound, ex))
    if problems:
        raise AssertionError("input coverage broken: " + "; ".join(problems))


def record_evidence(rec: Mapping, stage: Stage, argv: Sequence[str], slice_: Mapping[str, str],
                    observed: Mapping[str, str]) -> dict[str, dict]:
    """The evidence of the categories that the provenance record itself covers, read from the record (not
    assigned): what ``collect`` actually hashed."""
    ev: dict[str, dict] = {}
    ev["command"] = evidence("keyed", digest=rec.get("command_sha256", ""), items=len(argv))
    ins = rec.get("inputs") or {}
    ev["inputs"] = evidence("keyed", digest=digest_of(sorted(ins.items())), items=len(ins)) if ins else \
        evidence("absent", check="the stage declares no input")
    repos = rec.get("repos") or {}
    ev["source_tree"] = evidence("keyed" if rec.get("cacheable") else "uncacheable",
                                 digest=digest_of(json.dumps(repos, sort_keys=True, default=str)), items=len(repos))
    tv = rec.get("tools") or {}
    ev["tool_versions"] = evidence("keyed", digest=digest_of(json.dumps(tv, sort_keys=True, default=str)), items=len(tv)) \
        if tv else evidence("absent", check="no tool versions were recorded")
    ev["env_declared"] = evidence("keyed", digest=str(rec.get("env_sha256") or ""), items=len(slice_)) if slice_ else \
        evidence("absent", check="no declared, allowed or built-in variable is set")
    ev["env_other"] = evidence("observed", names=sorted(observed)) if observed else \
        evidence("absent", check="every variable is keyed, volatile or ignored")
    return ev


def expectations(stage: Stage, argv: Sequence[str], exe: str | None, env: Mapping[str, str], base: Path,
                 keyed_names: Sequence[str], ignore: Sequence[str], tools: Sequence[str], repos: int) -> dict:
    """Facts about the stage that do not come from the probes, for ``assert_coverage`` to hold them to."""
    node = uses_node(exe, argv)
    dirs, files, sigs = node_modules_census(argv, base) if node else (0, 0, [])
    return {"python": exe is not None and is_python(exe), "program": exe is not None,
            "node_dirs": bool(node) and dirs > 0, "node_dir_count": dirs if node else None,
            "node_files": files if node else None, "node_sigs": sigs if node else None,
            "tools": len(set(tools)), "tokens": len(set(path_tokens(argv))),
            "pythonpath": len([e for e in env.get("PYTHONPATH", "").split(os.pathsep) if e]),
            "inputs": len(stage.inputs), "argv": len(argv), "repos": repos,
            "declared_env": len([k for k in stage.env if _upper(k) in {_upper(x) for x in env}]),
            "observable": len(observable_names(env, keyed_names, ignore)),
            "tool_versions": True}


def node_modules_census(argv: Sequence[str], base: Path) -> tuple[int, int, list[str]]:
    """``(directories, files, signatures)`` of the node_modules a node program would resolve, found and counted
    WITHOUT ``find_node_dirs`` and ``node_modules_stats``: upwards from the stage directory and from the
    directory of every script argument; a file is every entry that is not a directory (links are not followed);
    a signature is the sha256 over the sorted ``relative name|size|mtime_ns`` lines of one directory. This is the
    independent recount that ``assert_coverage`` holds the node probe to."""
    starts = [os.path.abspath(str(base))]
    for a in argv[1:]:
        a = str(a)
        if a.lower().endswith(NODE_SCRIPT_SUFFIXES):
            starts.append(os.path.dirname(os.path.abspath(os.path.join(str(base), os.path.expanduser(a)))))
    seen: set[str] = set()
    sigs: list[str] = []
    files = 0
    for cur in starts:
        while True:
            cand = os.path.join(cur, "node_modules")
            key = os.path.normcase(os.path.realpath(cand))
            if os.path.isdir(cand) and key not in seen:
                seen.add(key)
                lines: list[str] = []
                todo = [cand]
                while todo and files <= NODE_MAX_FILES:
                    d = todo.pop()
                    try:
                        with os.scandir(d) as it:
                            for e in it:
                                if e.is_dir(follow_symlinks=False):
                                    todo.append(e.path)
                                else:
                                    st = e.stat(follow_symlinks=False)
                                    lines.append(f"{os.path.relpath(e.path, cand)}|{st.st_size}|{st.st_mtime_ns}")
                                    files += 1
                    except OSError:
                        files = NODE_MAX_FILES + 1          # unreadable: the probe says uncacheable, not keyed
                lines.sort()
                sigs.append(hashlib.sha256("".join(x + "\n" for x in lines).encode("utf-8", "surrogateescape")).hexdigest())
            up = os.path.dirname(cur)
            if up == cur:
                break
            cur = up
    return len(seen), files, sigs


def plain_sha256(path: str | Path, limit: int = 32 * 1024 * 1024) -> str | None:
    """sha256 of a file read here with hashlib alone (not ``gates.sha256_file``); ``None`` when the file is
    larger than ``limit`` (then only the shape of its recorded hash can be checked)."""
    p = Path(path)
    if p.stat().st_size > limit:
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plain_env_hash(env: Mapping[str, str | None]) -> str:
    """The environment hash re-implemented from its definition (sorted JSON of ``{NAME: value or None}``)."""
    items = {str(k): (None if v is None else str(v)) for k, v in env.items()}
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode("ascii")).hexdigest()


_HEX64 = re.compile(r"[0-9a-f]{64}")


def bound_problems(cov: Mapping[str, Mapping], bound: Mapping, ex: Mapping) -> list[str]:
    """Tie the coverage evidence to the key material (see ``assert_coverage``). ``bound`` has ``implicit``
    (what went into the key), ``rec`` (the provenance record), ``slice`` (the env slice), ``inputs`` (record
    name -> file), ``exe``, ``roots``, ``tools`` (declared tool names) and ``tokens`` (path-like arguments)."""
    out: list[str] = []
    imp: Mapping[str, str] = bound["implicit"]
    rec: Mapping = bound["rec"]

    def e(c: str) -> Mapping:
        v = cov.get(c)
        return v if isinstance(v, Mapping) else {}

    def keyed(c: str) -> bool:
        return e(c).get("status") == "keyed"

    for k, v in imp.items():
        if not isinstance(v, str) or not v.strip():
            out.append(f"implicit[{k}]: an empty key value")
    # the record carries exactly the implicit key the probes made, and its digest depends on every part of it
    if {str(k): str(v) for k, v in imp.items()} != dict(rec.get("implicit") or {}):
        out.append("implicit: the record does not carry the implicit key the probes made")
    base = provenance.digest(rec)
    if base != rec.get("digest"):
        out.append("digest: the record's digest is not the digest of its content")
    for part, other in (("inputs", {**(rec.get("inputs") or {}), "~probe": "0"}),
                        ("command_sha256", "~probe"), ("env_sha256", "~probe"), ("tools", {**(rec.get("tools") or {}), "~probe": "0"}),
                        ("implicit", {**(rec.get("implicit") or {}), "~probe": "0"})):
        if provenance.digest({**rec, part: other}) == base:
            out.append(f"digest: changing {part} does not change the digest, so it is not part of the key")
    # python interpreter and installed packages
    exe = bound.get("exe")
    if exe is not None and ex.get("python"):
        name = "pydists/" + Path(exe).name.lower()
        for c in ("interpreter", "packages"):
            if keyed(c) and not (imp.get(name) and imp[name] == e(c).get("digest") and _HEX64.fullmatch(imp[name])):
                out.append(f"{c}: the implicit key {name} is missing, empty or not the evidence digest")
        fresh = bound.get("fresh_pydists")
        if fresh is not None and keyed("packages") and imp.get(name):
            now = fresh()
            if now is not None and now != imp[name]:
                out.append(f"packages: the implicit key {name} is not the hash of the installed packages now")
    # the program itself
    if exe is not None and keyed("program"):
        key = "exe/" + Path(exe).name.lower()
        if key in imp:
            real = plain_sha256(exe)
            if imp[key] != e("program").get("digest") or (real is not None and imp[key] != real):
                out.append("program: the implicit key does not match the evidence or the file's content")
        elif not any(provenance._rel_posix(r, Path(exe)) is not None for r in bound.get("roots", ())):
            out.append("program: neither hashed nor inside a repository's source tree")
    # declared tools
    if keyed("tools"):
        vals = [imp.get("tool/" + t) for t in dict.fromkeys(bound.get("tools", ()))]
        if any(not v for v in vals):
            out.append("tools: a declared tool has no implicit key")
        elif e("tools").get("digest") != digest_of(*vals) or int(e("tools").get("items") or 0) != len(vals):
            out.append("tools: the evidence is not the digest of the implicit tool keys")
    # node_modules
    if keyed("node_deps"):
        vals = [v for k, v in imp.items() if k.startswith("node/")]
        if (ex.get("node_dir_count") is not None and len(vals) != ex["node_dir_count"]) or not vals or any(not _HEX64.fullmatch(v) for v in vals):
            out.append("node_deps: the implicit node/ keys are missing, empty or not one per node_modules directory")
        elif e("node_deps").get("digest") != digest_of(*vals):
            out.append("node_deps: the evidence is not the digest of the implicit node/ keys")
        elif ex.get("node_sigs") is not None and sorted(vals) != sorted(ex["node_sigs"]):
            out.append("node_deps: the implicit node/ keys are not the hashes of the node_modules directories now")
    # path tokens and code paths: the digest is recomputed from the tokens and the implicit keys
    if keyed("path_tokens"):
        toks = list(dict.fromkeys(bound.get("tokens", ())))
        d = digest_of(*toks, *[v for k, v in sorted(imp.items()) if k.startswith(("dir/", "file/"))])
        if e("path_tokens").get("digest") != d or int(e("path_tokens").get("items") or 0) != len(toks):
            out.append("path_tokens: the evidence is not the digest of the tokens and the implicit dir/ file/ keys")
    # environment slice
    want = plain_env_hash(bound["slice"])
    if rec.get("env_sha256") != want:
        out.append("env_declared: the record's env_sha256 is not the hash of the keyed environment slice")
    if keyed("env_declared") and e("env_declared").get("digest") != want:
        out.append("env_declared: the evidence is not the hash of the keyed environment slice")
    if provenance.env_fingerprint({**bound["slice"], "~probe": "0"}) == rec.get("env_sha256"):
        out.append("env_declared: the environment hash does not depend on the environment")
    # declared inputs
    seen: dict[str, tuple[int, str]] = {}
    for nm, path in bound.get("inputs", {}).items():
        key = provenance.normalize_name(nm)
        got = (rec.get("inputs") or {}).get(key)
        try:
            real = plain_sha256(path)
            size = Path(path).stat().st_size
        except OSError:
            out.append(f"inputs: {key} cannot be read to check its hash")
            continue
        if not isinstance(got, str) or not _HEX64.fullmatch(got) or (real is not None and got != real):
            out.append(f"inputs: the recorded hash of {key} is not the hash of the file")
        if got in seen and seen[got][0] != size:
            out.append(f"inputs: {key} and another input differ in size but share one hash")
        seen[got] = (size, key)
    if keyed("inputs") and e("inputs").get("digest") != digest_of(sorted((rec.get("inputs") or {}).items())):
        out.append("inputs: the evidence is not the digest of the recorded input hashes")
    # command
    argv = bound.get("argv")
    if argv:
        if provenance.command_key([*argv, "--probe-token"], bound.get("root"), verbatim=True) == rec.get("command_sha256"):
            out.append("command: the command hash does not depend on the command")
    return out


def expand(stage: Stage, *, outputs: Mapping[str, Path]) -> list[str]:
    """The command with ``{in:NAME}`` replaced by the input's absolute path and ``{out:NAME}`` by ``outputs[NAME]``
    (the final path for the key, a temp path for running)."""
    def sub(m: re.Match) -> str:
        return str(stage.inputs[m.group(2)]) if m.group(1) == "in" else str(outputs[m.group(2)])
    return [PLACEHOLDER_RE.sub(sub, tok) for tok in stage.command]


def fingerprint_file(path: str | Path) -> str:
    """sha256 of the content, or ``stat:SIZE:MTIME_NS`` for a file above MAX_HASH_BYTES."""
    p = Path(path)
    st = p.stat()
    if st.st_size > MAX_HASH_BYTES:
        return f"stat:{st.st_size}:{st.st_mtime_ns}"
    return provenance.gates.sha256_file(p)


def hash_tree(root: str | Path) -> str:
    """sha256 over the relative names and contents of every file below ``root``, git-ignored ones included
    (``__pycache__`` directories are skipped). Raises OSError."""
    root = Path(root)
    h = hashlib.sha256()
    def fail(e: OSError):                     # an unreadable subdirectory must not be skipped silently
        try:
            where = Path(e.filename).relative_to(root).as_posix() if e.filename else "?"
        except ValueError:
            where = Path(str(e.filename)).name
        raise OSError(e.errno, f"subdirectory {where} cannot be read ({e.strerror})") from e
    for dirpath, dirnames, filenames in os.walk(root, onerror=fail):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for f in sorted(filenames):
            p = Path(dirpath) / f
            rel = p.relative_to(root).as_posix()
            h.update(f"{chr(0)}{rel}{chr(0)}{fingerprint_file(p)}\n".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


def resolve_program(argv0: str, env: Mapping[str, str], cwd: Path) -> str | None:
    """The file the command really starts, resolved with the CHILD's PATH from the stage working directory.
    The pipeline runs this absolute path, so what is measured is what runs (a bare ``python`` is not resolved
    by CreateProcess from the parent's own directory first)."""
    if os.path.dirname(argv0) or os.path.isabs(argv0):
        p = Path(argv0) if os.path.isabs(argv0) else cwd / argv0
        if p.is_file():
            return str(p)
        if sys.platform == "win32":
            for ext in os.environ.get("PATHEXT", ".EXE").split(os.pathsep):
                if ext and Path(str(p) + ext).is_file():
                    return str(p) + ext
        return None
    old = os.getcwd()
    try:
        os.chdir(cwd)
        return shutil.which(argv0, path=env.get("PATH"))
    finally:
        os.chdir(old)


def is_python(exe: str) -> bool:
    return re.fullmatch(r"pythonw?(\d+(\.\d+)*)?(\.exe)?", Path(exe).name.lower()) is not None


DIST_SCRIPT = r"""
import sys
sys.path[:] = [p for p in sys.path if p not in ("", ".")]   # the working directory must not shadow the standard library
import csv, hashlib, importlib.metadata as m, json, os, site
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
print("V", sys.version.split()[0])
print("S", os.path.normcase(os.path.realpath(sys.prefix)), os.path.normcase(os.path.realpath(sys.base_prefix)))
try:
    print("U", site.ENABLE_USER_SITE, os.path.normcase(site.getusersitepackages()) if site.ENABLE_USER_SITE else "")
except Exception:
    print("U", "unknown")
paths = set()


def tree_hash(d, h):
    found = False
    if os.path.isdir(d):
        for dp, dn, fn in os.walk(d):
            dn[:] = sorted(x for x in dn if x != "__pycache__")
            for f in sorted(fn):
                h.update(os.path.relpath(os.path.join(dp, f), d).encode("utf-8", "replace"))
                h.update(open(os.path.join(dp, f), "rb").read())
                found = True
    elif os.path.isfile(d):
        h.update(open(d, "rb").read())
        found = True
    return found


for d in sorted(m.distributions(), key=lambda x: ((x.metadata["Name"] or "").lower(), x.version)):
    name = (d.metadata["Name"] or "").lower() + "==" + d.version
    rec = ""
    try:
        t = d.read_text("RECORD")
        if t:
            # the RECORD file plus size and mtime of every file it lists: a file patched in place is a change too
            h, root = hashlib.sha256(t.encode("utf-8", "replace")), str(d.locate_file(""))
            for row in csv.reader(t.splitlines()):
                if row and not row[0].endswith(".pyc") and "__pycache__" not in row[0]:
                    try:
                        st = os.stat(os.path.join(root, row[0]))
                        h.update(f"{row[0]}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8", "replace"))
                    except OSError:
                        h.update(row[0].encode("utf-8", "replace") + b"?")
            rec = h.hexdigest()[:16]
    except Exception:
        pass
    if not rec:
        # no RECORD: hash the files of its top-level packages instead, or say that the files are not keyed
        h, found = hashlib.sha256(), False
        try:
            for tn in (d.read_text("top_level.txt") or "").split():
                for cand in (d.locate_file(tn), d.locate_file(tn + ".py")):
                    found = tree_hash(str(cand), h) or found
        except Exception:
            found = False
        if found:
            rec = "T" + h.hexdigest()[:16]
        else:
            print("N", name)
    print("D", name, rec)
    try:
        t = d.read_text("direct_url.json")
        j = json.loads(t) if t else {}
        if (j.get("dir_info") or {}).get("editable") and str(j.get("url", "")).startswith("file:"):
            paths.add(j["url"])
    except Exception:
        pass
for sp in sys.path:
    if not os.path.isdir(sp):
        continue
    for f in sorted(os.listdir(sp)):
        if not f.endswith(".pth"):
            continue
        try:
            lines = open(os.path.join(sp, f), encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        print("F", f)
        for ln in lines:
            ln = ln.strip()
            if ln and not ln.startswith(("#", "import ", "import\\t")):
                paths.add(os.path.normpath(os.path.join(sp, ln)))
for x in sorted(paths):
    print("P", x)
"""


def python_probe(exe: str, env: Mapping[str, str] | None = None) -> tuple[str, list[str], list[str]]:
    """Ask the interpreter ``exe`` what it can import, the way the stage will run it (same user-site settings,
    without ``PYTHONPATH``, which is keyed on its own): ``(hash, extra_code_paths, unkeyed_distributions)``.

    The hash covers the version, ``sys.prefix`` and ``sys.base_prefix`` (two venvs are two interpreters even when
    their launchers are byte-identical), the user site, every installed distribution as ``name==version`` plus the
    hash of its RECORD file (or of the files of its top-level packages when it has none), and the ``.pth`` files.
    ``extra_code_paths`` are directories outside site-packages that the interpreter imports code from: entries of
    ``.pth`` files and editable installs. ``unkeyed_distributions`` have neither RECORD nor readable top-level
    files: their code is not in the hash. Raises OSError / subprocess errors."""
    penv = {k: v for k, v in (os.environ if env is None else env).items() if k.upper() != "PYTHONPATH"}
    r = subprocess.run([exe, "-c", DIST_SCRIPT], capture_output=True, timeout=PROBE_TIMEOUT, env=penv,
                       cwd=tempfile.gettempdir())
    if r.returncode != 0:
        raise OSError(f"interpreter query failed (exit {r.returncode})")
    extra: list[str] = []
    unkeyed: list[str] = []
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("N "):
            unkeyed.append(line[2:].strip())
        if line.startswith("P "):
            v = line[2:].strip()
            if v.lower().startswith("file:"):
                from urllib.parse import unquote, urlparse
                from urllib.request import url2pathname
                u = urlparse(v)
                v = url2pathname(unquote(u.path)) if not u.netloc else v
            extra.append(v)
    return hashlib.sha256(r.stdout).hexdigest(), extra, unkeyed


def fresh_dist_hash(exe: str, env: Mapping[str, str] | None = None) -> str | None:
    """The hash ``python_probe`` returns, asked again here with its own subprocess call (not through
    ``python_probe``), for ``assert_coverage`` to compare against. ``None`` when the interpreter cannot be asked."""
    penv = {k: v for k, v in (os.environ if env is None else env).items() if k.upper() != "PYTHONPATH"}
    try:
        r = subprocess.run([exe, "-c", DIST_SCRIPT], capture_output=True, timeout=PROBE_TIMEOUT, env=penv,
                           cwd=tempfile.gettempdir())
    except (OSError, subprocess.SubprocessError):
        return None
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


def python_distributions(exe: str) -> str:
    """The hash part of ``python_probe``."""
    return python_probe(exe)[0]


def fingerprint_tool(name: str, env: Mapping[str, str], cwd: Path, versions: dict | None = None,
                     allow_run: bool = True) -> tuple[str | None, str | None]:
    """``(value, reason)`` for a declared tool: the file the child's PATH selects (path and sha256) and the hash
    of its ``--version`` output. The version is asked once per file content (``versions`` maps sha256 to it);
    with ``allow_run`` false (dry run) an unknown version is ``?`` and the tool is not started. A tool that is
    not found is a reason not to cache."""
    exe = resolve_program(name, env, cwd)
    if exe is None:
        return None, f"declared tool {name!r} is not on the stage's PATH"
    try:
        sha = fingerprint_file(exe)
    except OSError as e:
        return None, f"declared tool {name!r} cannot be read: {e}"
    vc = versions if versions is not None else {}
    if sha not in vc:
        if not allow_run:
            return f"{norm_path(Path(exe))}|{sha}|?", None
        ver = ""
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, timeout=10, env=dict(env), cwd=str(cwd),
                               stdin=subprocess.DEVNULL)
            ver = hashlib.sha256(r.stdout + r.stderr).hexdigest()[:16]
        except (OSError, subprocess.SubprocessError):
            pass                              # the file hash is enough
        vc[sha] = ver
    return f"{norm_path(Path(exe))}|{sha}|{vc[sha]}", None


def node_modules_signature(d: Path) -> str:
    """The hash part of ``node_modules_stats``."""
    return node_modules_stats(d)[0]


def node_modules_stats(d: Path) -> tuple[str, int]:
    """sha256 over relative name, size and mtime of every file below ``d`` (links are not followed). Cheap
    enough to run on every key (measured), and it sees an ignored dependency that was installed or patched.
    Returns ``(hash, number of files)``. Raises OSError (also for an unreadable subdirectory or more than
    NODE_MAX_FILES files)."""
    entries: list[str] = []
    stack = [d]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(Path(e.path))
                    else:
                        st = e.stat(follow_symlinks=False)
                        entries.append(f"{os.path.relpath(e.path, d)}|{st.st_size}|{st.st_mtime_ns}")
        except OSError as e:
            raise OSError(e.errno, f"subdirectory {os.path.relpath(cur, d)} cannot be read ({e.strerror})") from e
        if len(entries) > NODE_MAX_FILES:
            raise OSError(0, f"more than {NODE_MAX_FILES} files")
    entries.sort()
    h = hashlib.sha256()
    for x in entries:
        h.update(x.encode("utf-8", "surrogateescape") + b"\n")
    return h.hexdigest(), len(entries)


def _covered_by_repo(path: Path, roots: Sequence[Path]) -> bool:
    """The path is a FILE that git sees (tracked, or untracked and not ignored) in one of ``roots``: its content
    is inside the source-tree hash of the key."""
    if not path.is_file():
        return False
    for root in roots:
        rel = provenance._rel_posix(root, path)
        if rel is None:
            continue
        out = provenance._git(["ls-files", "--cached", "--others", "--exclude-standard", "-z", "--",
                               f":(literal){rel}"], root)
        if out and out.strip(b"\x00"):
            return True
    return False


def _inside_a_root(path: Path, roots: Sequence[Path]) -> bool:
    return any(provenance._rel_posix(r, path) is not None for r in roots)


def path_tokens(argv: Sequence[str]) -> list[str]:
    """Path-like values in the command arguments (not argv[0]): the same detection provenance uses to reduce
    paths in the displayed command, including glued ``-iPATH``, ``--opt=PATH`` and ``NAME=PATH``. Relative
    names are tested against the current directory, so call this with the stage's working directory current."""
    found: list[str] = []

    def see(v: str) -> str:
        if provenance._is_real_path(v):
            found.append(v)
        return v
    for a in argv[1:]:
        provenance._map_token(str(a), see)
    return found


def _token_path(v: str, base: Path) -> Path:
    v = re.sub(r"^file:/*", "", v, flags=re.I) if v.lower().startswith("file:") else v
    p = Path(os.path.expanduser(v))
    return p if p.is_absolute() else base / p


def _short(p: Path) -> str:
    return hashlib.sha256(norm_path(p).encode("utf-8", "surrogateescape")).hexdigest()[:16]


def _code_path(entry: str, what: str, base: Path, roots: Sequence[Path], hash_undeclared: bool,
               implicit: dict[str, str], reasons: list[str]) -> None:
    """A directory the program imports code from (PYTHONPATH, .pth, editable install): inside a repository it is
    in the source-tree hash; elsewhere its content must be hashed (``hash_undeclared``) or the stage is not
    cacheable."""
    p = _token_path(entry, base)
    if _inside_a_root(p, roots):
        return
    if hash_undeclared and p.is_dir():
        try:
            implicit["code/" + _short(p)] = hash_tree(p)
        except OSError as e:
            reasons.append(f"{what} {p.name} cannot be read: {e}")
    else:
        reasons.append(f"{what} {p.name or entry} is outside the repositories; its code is not keyed "
                       f"(set hash_undeclared to hash it)")


class _Probe:
    """What one analysis of a stage collects; every ``_probe_*`` sets its own category, with its evidence."""

    def __init__(self, stage, argv, exe, env, base, declared, roots, hash_undeclared, dist_cache, tools, versions,
                 allow_run):
        self.stage, self.argv, self.exe, self.env, self.base = stage, argv, exe, env, base
        self.declared, self.roots, self.hash_undeclared = declared, roots, hash_undeclared
        self.dist_cache = dist_cache if dist_cache is not None else {}
        self.tools, self.versions, self.allow_run = tools, versions, allow_run
        self.implicit: dict[str, str] = {}
        self.reasons: list[str] = []
        self.cov: dict[str, dict] = {}
        self.extra: list[str] = []          # code directories the interpreter reported (.pth, editable)

    def mark(self, cat: str, status: str, why: str | None = None, *, noted: bool = False, **ev) -> None:
        if status == "uncacheable" and not noted:
            self.reasons.append(why or f"{cat} cannot be keyed")
        old = self.cov.get(cat)
        if old is not None and old["status"] == "uncacheable":
            return
        self.cov[cat] = {**(old or {}), **evidence(status, **ev)} if status == "uncacheable" else evidence(status, **ev)


def _probe_program(pc: _Probe) -> None:
    if pc.exe is None:
        pc.mark("program", "absent", check="the command's program was not found on its PATH (the stage will not start)")
        return
    name = Path(pc.exe).name.lower()
    if _covered_by_repo(Path(pc.exe), pc.roots):
        pc.mark("program", "keyed", digest=digest_of("source-tree", norm_path(pc.exe)), items=1)
        return
    try:
        fp = fingerprint_file(pc.exe)
        pc.implicit["exe/" + name] = fp
        pc.mark("program", "keyed", digest=fp, items=1)
    except OSError as e:
        pc.mark("program", "uncacheable", f"program {name} cannot be read: {e}")


def _probe_python(pc: _Probe) -> None:
    if pc.exe is None or not is_python(pc.exe):
        why = "the program is not a python interpreter" if pc.exe else "no program"
        pc.mark("interpreter", "absent", check=why)
        pc.mark("packages", "absent", check=why)
        return
    name = Path(pc.exe).name.lower()
    env = pc.env
    ckey = (pc.exe, env.get("PYTHONUSERBASE", ""), env.get("PYTHONNOUSERSITE", ""), env.get("PYTHONHOME", ""))
    try:
        if ckey not in pc.dist_cache:
            pc.dist_cache[ckey] = python_probe(pc.exe, env)
        h, extra, unkeyed = pc.dist_cache[ckey]
    except (OSError, subprocess.SubprocessError) as e:
        why = f"the installed packages of {name} cannot be read ({e}); package changes are not keyed"
        pc.mark("interpreter", "uncacheable", why)
        pc.mark("packages", "uncacheable", why)
        return
    pc.implicit["pydists/" + name] = h
    pc.extra = list(extra)
    pc.mark("interpreter", "keyed", digest=h, items=1)
    pc.mark("packages", "keyed", digest=h, items=1)
    for u in unkeyed:
        pc.mark("packages", "uncacheable", f"distribution {u} of {name} has no RECORD and no readable top-level "
                                           f"files: its code is not keyed")


def _probe_code_paths(pc: _Probe) -> None:
    entries = [(e, "PYTHONPATH entry") for e in pc.env.get("PYTHONPATH", "").split(os.pathsep) if e]
    entries += [(e, "a .pth or editable-install path of the interpreter") for e in pc.extra]
    if not entries:
        pc.mark("code_paths", "absent", check="no PYTHONPATH entry, no .pth or editable path reported by the interpreter")
        return
    bad_before = len(pc.reasons)
    for entry, what in entries:
        _code_path(entry, what, pc.base, pc.roots, pc.hash_undeclared, pc.implicit, pc.reasons)
    d = digest_of(*[e for e, _ in entries], *[v for k, v in sorted(pc.implicit.items()) if k.startswith("code/")])
    if len(pc.reasons) > bad_before:
        pc.mark("code_paths", "uncacheable", noted=True, digest=d, items=len(entries))   # _code_path gave the reason
    else:
        pc.mark("code_paths", "keyed", digest=d, items=len(entries))


def _probe_tools(pc: _Probe) -> None:
    if not pc.tools:
        pc.mark("tools", "absent", check="the manifest declares no tools")
        return
    got = []
    for t in dict.fromkeys(pc.tools):
        val, why = fingerprint_tool(t, pc.env, pc.base, pc.versions, pc.allow_run)
        if val is not None:
            pc.implicit["tool/" + t] = val
            got.append(val)
        else:
            pc.mark("tools", "uncacheable", why or f"declared tool {t!r} cannot be fingerprinted")
    if got:
        pc.mark("tools", "keyed", digest=digest_of(*got), items=len(got))


def find_node_dirs(argv: Sequence[str], base: Path) -> list[Path]:
    """``node_modules`` directories a node program would resolve: upwards from the stage directory and from the
    directory of every script argument."""
    starts = [base]
    for a in argv[1:]:
        if str(a).lower().endswith(NODE_SCRIPT_SUFFIXES):
            starts.append(_token_path(str(a), base).parent)
    found: dict[str, Path] = {}
    for s in starts:
        for d in (s, *s.parents):
            nm = d / "node_modules"
            if nm.is_dir():
                found[norm_path(nm)] = nm
    return list(found.values())


def uses_node(exe: str | None, argv: Sequence[str]) -> bool:
    return (exe is not None and re.sub(r"\.(exe|cmd|bat)$", "", Path(exe).name.lower()) in NODE_PROGRAMS) \
        or any(str(a).lower().endswith(NODE_SCRIPT_SUFFIXES) for a in argv[1:])


def _probe_node(pc: _Probe) -> None:
    if not uses_node(pc.exe, pc.argv):
        pc.mark("node_deps", "absent", check="the command runs no node program and has no script argument")
        return
    dirs = find_node_dirs(pc.argv, pc.base)
    if not dirs:
        pc.mark("node_deps", "absent", check="no node_modules directory above the stage or script directory")
        return
    sigs, files = [], 0
    for d in dirs:
        try:
            h, n = node_modules_stats(d)
        except OSError as e:
            pc.mark("node_deps", "uncacheable", f"node_modules {d.parent.name}/node_modules cannot be keyed: {e}")
            continue
        pc.implicit["node/" + _short(d)] = h
        sigs.append(h)
        files += n
    if sigs:
        pc.mark("node_deps", "keyed", digest=digest_of(*sigs), items=files)


def _probe_tokens(pc: _Probe) -> None:
    argv, base, declared, roots = pc.argv, pc.base, pc.declared, pc.roots
    hash_undeclared, implicit, reasons = pc.hash_undeclared, pc.implicit, pc.reasons
    toks = list(dict.fromkeys(path_tokens(argv)))
    if not toks:
        pc.mark("path_tokens", "absent", check="the command has no path-like argument")
        return
    before = len(reasons)
    for tok in toks:
        p = _token_path(tok, base)
        shown = PurePosixPath(*Path(tok).parts[-2:]).as_posix() if Path(tok).parts else tok
        if norm_path(p) in declared:
            continue
        if p.is_dir():
            if hash_undeclared:
                try:
                    implicit["dir/" + _short(p)] = hash_tree(p)
                except OSError as e:
                    reasons.append(f"undeclared directory {shown} cannot be read: {e}")
            else:
                reasons.append(f"undeclared directory token {shown}: git-ignored files inside are not in the "
                               f"source-tree hash; set hash_undeclared to hash the whole tree")
            continue
        if _covered_by_repo(p, roots):
            continue
        if hash_undeclared and p.is_file():
            try:
                implicit["file/" + _short(p)] = fingerprint_file(p)
            except OSError as e:
                reasons.append(f"undeclared file {shown} cannot be read: {e}")
            continue
        why = "does not exist" if not p.exists() else "is not covered by the repository hash: outside it, or git-ignored"
        reasons.append(f"undeclared path-like token {shown} ({why}); declare it as an input or set hash_undeclared")
    d = digest_of(*toks, *[v for k, v in sorted(implicit.items()) if k.startswith(("dir/", "file/"))])
    if len(reasons) > before:
        pc.mark("path_tokens", "uncacheable", noted=True, digest=d, items=len(toks))
    else:
        pc.mark("path_tokens", "keyed", digest=d, items=len(toks))


PROBES = ("_probe_program", "_probe_python", "_probe_code_paths", "_probe_tools", "_probe_node", "_probe_tokens")


def analyze(stage: Stage, argv: Sequence[str], *, exe: str | None, env: Mapping[str, str], base: Path,
            declared: set[str], roots: Sequence[Path], hash_undeclared: bool, dist_cache: dict | None = None,
            tools: Sequence[str] = (), versions: dict | None = None,
            allow_run: bool = True) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """Return ``(implicit, reasons, coverage)``: hashes of what the command reads without declaring them, the
    reasons (possibly none) why the stage cannot be cached, and for every input category the probe that looked
    at it: keyed, absent or uncacheable. Run with the stage's working directory current. The probes are looked
    up by name at call time so that a test can remove one and watch ``assert_coverage`` fail."""
    pc = _Probe(stage, argv, exe, env, base, declared, roots, hash_undeclared, dist_cache, tools, versions, allow_run)
    g = globals()
    for name in PROBES:
        g[name](pc)
    return pc.implicit, pc.reasons, pc.cov
