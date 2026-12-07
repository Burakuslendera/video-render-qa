"""Meta-tests enforcing threshold-source provenance tags across all four modules.

Scope of the scan (what it can and cannot see):

- Python (`render_qa`, `physanim`): module-level UPPER_CASE numeric constants and numeric tuples, numeric fields of
  `*Thresholds` dataclasses, `DEFAULT_LIMITS`, **numeric literal defaults of function parameters** and **numeric
  literal `default=` values of `argparse` `add_argument` calls**. A parameter or flag is only checked when its name
  carries a threshold token (`_is_threshold_name`, for example `spike_min`, `--max-gap-s`); `fps=30`, `timeout=600`
  or `tile=30` style names without a token are not seen.
- A default that is a name (for example `default=DEFAULT_TARGET_LUFS`) is not re-checked: the constant it points to is.
  Only numeric literals, signed numerics and numeric tuples are checked.
- TypeScript and Rust: only top-level `const NAME = <number>;` / `const NAME: f64 = <number>;` lines. Function
  parameter defaults (`tol = 2`), object literal fields, struct fields and numbers inside expressions are NOT scanned.
- Hard limits of the whole approach: a number that is not named like a threshold, a threshold computed from other
  values, a threshold passed through a config file, and the correctness of the tag text itself (the tag says where a
  number came from; the test cannot judge whether that is true). The class of a tag (M or S) is not checked either.
- Provenance honesty is checked separately: no tag may claim an owner confirmation (`S (owner, <date>, ...)`) because
  no such confirmation is recorded in the repository, see `docs/THRESHOLDS.md`.
- Files listed in `TEMPORARY_ALLOWLIST` are excluded for a stated reason and a stated removal condition; the allowlist
  must shrink to empty, and a stale entry (the file no longer has a finding) fails the test.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

TAG_RE = re.compile(r"threshold-source:\s*(M|S)\s*\([^)]+\)")

# Only target genuine threshold/tolerance identifiers so non-threshold constants
# such as EXIT_OK = 0 or VERSION = 1 never produce false positives.
THRESHOLD_TOKENS = frozenset({
    "TOL",
    "ATOL",
    "RTOL",
    "EPS",
    "LIMIT",
    "LIMITS",
    "MIN",
    "MAX",
    "FLOOR",
    "WARN",
    "FAIL",
    "MARGIN",
    "RATIO",
    "THRESHOLD",
    "THRESHOLDS",
    "SPIKE",
    "SKIP",
    "MAD",
    "LOAD",
    "WINDOW",
    "MOTION",
    "FLAT",
    "GAP",
    "EXPOSURE",
    "CUT",
    "SCORE",
    "RADIUS",
    "SPEED",
    "STEP",
    "OPACITY",
    "FRACTION",
    "SECONDS",
    "SAMPLES",
    "INTERVAL",
    "RANGE",
    "COVERAGE",
    "DIFF",
    "LUFS",
    "PEAK",
    "REL",
    "ABOVE",
    "SLIDE",
})

NON_THRESHOLD_PREFIXES = (
    "EXIT_",
    "RC_",
    "JOB_OBJECT_",
    "PDH_",
    "DXGI_",
)

# Infrastructure, OS, or parser safety caps that are not QA/gate thresholds.
NON_THRESHOLD_NAMES = frozenset({
    "MAX_DEPTH",
    "GHOST_LIMIT",
    "NODE_MAX_FILES",
    "MAX_HASH_BYTES",
    "LOCK_FILE_MAX_AGE_S",
    "MAX_SHUTTER_FRAMES",
    "MIN_OPEN_FRAMES",
    "MAX_SURFACE_SIDE",
})

# Function parameters and argparse flags that carry a threshold token in their name but are infrastructure knobs,
# not QA gate thresholds (wait and lock timeouts, sampling cadence, iteration and size caps, array-shape checks).
# Compared after normalising `--lock-max-wait` to `lock_max_wait`.
NON_THRESHOLD_PARAMS = frozenset({
    "max_wait",       # --max-wait: seconds to wait for the GPU lock (blender-run, gpu-run)
    "lock_max_wait",  # --lock-max-wait: same for pipeline-run
    "max_s",          # gpu_lock(max_s=): lock wait cap in seconds
    "max_frames",     # gray_frames(max_frames=): decode cap, 0 = no cap
    "max_iter",       # centroidal plan iteration cap
    "min_feet",       # _flags_problem(min_feet=): array shape check
    "interval",       # sampling cadence in seconds (machine, resource-sampler)
    "samples",        # number of machine readings
    "limit",          # plain_sha256(limit=): byte cap on hashing
})

# Temporary, reported exclusions. Each entry names the reason and the condition that removes it; a stale entry
# (the file no longer has a finding) fails `test_temporary_allowlist_has_no_stale_entries`.
TEMPORARY_ALLOWLIST = {
    "python/src/render_qa/flicker_scan.py": (
        "scan() and the flicker-scan flags (spike_min, spike_ratio, gspike_min, pop_fraction, max_flash_frames, "
        "max_events) are untagged; the file is owned by the flicker-scan fix PR (#167 and its follow-ups). Remove "
        "this entry when those defaults carry threshold-source tags."
    ),
}

# Files that still claim an owner confirmation in a tag although none is recorded. They are owned by other
# change sets; remove each entry when its tags read `S (provisional, agent-set ...)`.
TEMPORARY_OWNER_CLAIM_ALLOWLIST = {
    "python/src/render_qa/flicker_scan.py": "owned by the flicker-scan fix PR",
    "modules/remotion-kit/src/guards/CollisionGuard.tsx": "guards are owned by the guard-mode PR",
    "modules/remotion-kit/src/guards/EdgeGuard.tsx": "guards are owned by the guard-mode PR",
    "modules/remotion-kit/src/guards/OverflowGuard.tsx": "guards are owned by the guard-mode PR",
    "modules/remotion-kit/src/guards/TextFloorGuard.tsx": "guards are owned by the guard-mode PR",
    "modules/remotion-kit/src/guards/dom.ts": "guards are owned by the guard-mode PR",
}

OWNER_CLAIM_RE = re.compile(r"threshold-source:\s*S\s*\(\s*owner\b")

TS_CONST_RE = re.compile(
    r"^\s*(?:export\s+)?const\s+([A-Z][A-Z0-9_]*)\s*(?::\s*number\s*)?=\s*"
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*;"
)

RS_CONST_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*(?:f64|f32)\s*=\s*"
    r"[-+]?(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][-+]?\d+)?(?:f64|f32)?\s*;"
)

SKIP_DIR_PARTS = frozenset({
    "tests",
    "test",
    "examples",
    "benches",
    "fuzz",
    "node_modules",
    "target",
    "__pycache__",
    "dist",
    "build",
})


def _is_threshold_name(name: str) -> bool:
    if name in NON_THRESHOLD_NAMES:
        return False
    if any(name.startswith(prefix) for prefix in NON_THRESHOLD_PREFIXES):
        return False
    if name == "DEFAULT_LIMITS" or "R_FLOOR" in name:
        return True
    parts = set(name.strip("_").split("_"))
    return bool(parts & THRESHOLD_TOKENS)


def _is_numeric_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_expr(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)
    ):
        return _is_numeric_expr(node.left) and _is_numeric_expr(node.right)
    return False


def _is_numeric_or_num_tuple(node: ast.AST) -> bool:
    if _is_numeric_expr(node):
        return True
    if isinstance(node, ast.Tuple) and node.elts:
        return all(_is_numeric_expr(elt) for elt in node.elts)
    return False


def _has_source_tag(lines: list[str], lineno: int, comment_prefix: str) -> bool:
    idx = lineno - 1
    if idx < 0 or idx >= len(lines):
        return False
    line = lines[idx]
    cpos = line.find(comment_prefix)
    if cpos != -1 and TAG_RE.search(line[cpos:]):
        return True
    checked = 0
    j = idx - 1
    while j >= 0 and checked < 2:
        stripped = lines[j].strip()
        if not stripped.startswith(comment_prefix):
            break
        if TAG_RE.search(stripped):
            return True
        checked += 1
        j -= 1
    return False


def _param_threshold_name(name: str) -> bool:
    """`spike_min` / `--max-gap-s` style names: normalise to UPPER_SNAKE and apply the constant rule."""
    norm = name.lstrip("-").replace("-", "_")
    if norm.lower() in NON_THRESHOLD_PARAMS:
        return False
    return _is_threshold_name(norm.upper())


def _argparse_flag_name(call: ast.Call) -> str | None:
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
            return arg.value
    for kw in call.keywords:
        if kw.arg == "dest" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _function_default_findings(tree: ast.AST, lines: list[str]) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            pos = a.posonlyargs + a.args
            pairs = list(zip(pos[len(pos) - len(a.defaults):], a.defaults))
            pairs += [(arg, d) for arg, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
            for arg, default in pairs:
                if not _is_numeric_or_num_tuple(default) or not _param_threshold_name(arg.arg):
                    continue
                if not _has_source_tag(lines, arg.lineno, "#"):
                    found.append((arg.lineno, f"{node.name}({arg.arg}=)"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            default = next((kw.value for kw in node.keywords if kw.arg == "default"), None)
            flag = _argparse_flag_name(node)
            if default is None or flag is None:
                continue
            if not _is_numeric_or_num_tuple(default) or not _param_threshold_name(flag):
                continue
            # the tag may sit on the flag's own line, the default's line, or the comment lines above the call
            if not any(_has_source_tag(lines, ln, "#") for ln in {node.lineno, default.lineno}):
                found.append((default.lineno, f"add_argument({flag}, default=)"))
    return found


def find_untagged_thresholds(text: str, suffix: str) -> list[tuple[int, str]]:
    """Return sorted (lineno, symbol) pairs for threshold constants lacking a source tag."""
    ext = suffix.lower()
    lines = text.splitlines()
    untagged: list[tuple[int, str]] = []

    if ext == ".py":
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    name = target.id
                    if not name.strip("_").isupper():
                        continue
                    if name == "DEFAULT_LIMITS" and isinstance(node.value, ast.Dict):
                        if not _has_source_tag(lines, node.lineno, "#"):
                            untagged.append((node.lineno, name))
                    elif _is_numeric_or_num_tuple(node.value) and _is_threshold_name(name):
                        if not _has_source_tag(lines, node.lineno, "#"):
                            untagged.append((node.lineno, name))
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
            ):
                name = node.target.id
                if not name.strip("_").isupper():
                    continue
                if name == "DEFAULT_LIMITS" and isinstance(node.value, ast.Dict):
                    if not _has_source_tag(lines, node.lineno, "#"):
                        untagged.append((node.lineno, name))
                elif _is_numeric_or_num_tuple(node.value) and _is_threshold_name(name):
                    if not _has_source_tag(lines, node.lineno, "#"):
                        untagged.append((node.lineno, name))
            elif isinstance(node, ast.ClassDef) and node.name.endswith("Thresholds"):
                for item in node.body:
                    if (
                        isinstance(item, ast.AnnAssign)
                        and isinstance(item.target, ast.Name)
                        and item.value is not None
                        and _is_numeric_expr(item.value)
                    ):
                        if not _has_source_tag(lines, item.lineno, "#"):
                            untagged.append((item.lineno, f"{node.name}.{item.target.id}"))
        untagged.extend(_function_default_findings(tree, lines))
    elif ext in (".ts", ".tsx"):
        for lineno, line in enumerate(lines, 1):
            match = TS_CONST_RE.match(line)
            if match:
                name = match.group(1)
                if _is_threshold_name(name) and not _has_source_tag(lines, lineno, "//"):
                    untagged.append((lineno, name))
    elif ext == ".rs":
        for lineno, line in enumerate(lines, 1):
            match = RS_CONST_RE.match(line)
            if match:
                name = match.group(1)
                if _is_threshold_name(name) and not _has_source_tag(lines, lineno, "//"):
                    untagged.append((lineno, name))

    return sorted(untagged)


def _iter_repo_source_files() -> list[Path]:
    roots: list[tuple[Path, tuple[str, ...]]] = [
        (REPO_ROOT / "python" / "src" / "render_qa", (".py",)),
        (REPO_ROOT / "modules" / "remotion-kit" / "src", (".ts", ".tsx")),
        (REPO_ROOT / "modules" / "physanim" / "src" / "physanim", (".py",)),
        (REPO_ROOT / "modules" / "mjbx" / "crates", (".rs",)),
    ]
    files: list[Path] = []
    for base, suffixes in roots:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            rel_parts = set(path.relative_to(base).parts[:-1])
            if rel_parts & SKIP_DIR_PARTS:
                continue
            files.append(path)
    return files


def _scan_repo() -> dict[str, list[tuple[int, str]]]:
    found: dict[str, list[tuple[int, str]]] = {}
    for path in _iter_repo_source_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        hits = find_untagged_thresholds(text, path.suffix)
        if hits:
            found[rel] = hits
    return found


def test_temporary_allowlist_has_no_stale_entries() -> None:
    found = _scan_repo()
    stale = [rel for rel in TEMPORARY_ALLOWLIST if rel not in found]
    assert not stale, f"allowlist entries without a finding (remove them): {stale}"
    for rel, reason in TEMPORARY_ALLOWLIST.items():
        assert (REPO_ROOT / rel).is_file() and reason.strip(), rel


def test_no_tag_claims_an_unrecorded_owner_confirmation() -> None:
    claims: dict[str, list[int]] = {}
    for path in _iter_repo_source_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if OWNER_CLAIM_RE.search(line):
                claims.setdefault(rel, []).append(lineno)
    stale = [rel for rel in TEMPORARY_OWNER_CLAIM_ALLOWLIST if rel not in claims]
    assert not stale, f"owner-claim allowlist entries without a finding (remove them): {stale}"
    offenders = {rel: lines for rel, lines in claims.items() if rel not in TEMPORARY_OWNER_CLAIM_ALLOWLIST}
    assert not offenders, (
        "tags claim `S (owner, ...)` but no owner confirmation is recorded; use "
        f"`S (provisional, agent-set <date>, pending owner label; ...)`: {offenders}"
    )


def test_all_repo_thresholds_have_source_tags() -> None:
    missing: list[str] = []
    for rel, hits in _scan_repo().items():
        if rel in TEMPORARY_ALLOWLIST:
            continue
        for lineno, symbol in hits:
            missing.append(f"{rel}:{lineno}:{symbol}")
    if missing:
        detail = "\n".join(missing)
        pytest.fail(
            f"Found {len(missing)} threshold constant(s) missing a valid "
            f"'threshold-source: (M|S) (...)' tag:\n{detail}"
        )


def test_untagged_threshold_triggers_meta_test() -> None:
    # Python: untagged threshold is caught; non-thresholds are ignored.
    py_bad = (
        "EXIT_OK = 0\n"
        "VERSION = 1\n"
        "MAX_DRIFT_PX = 4.0\n"
    )
    assert find_untagged_thresholds(py_bad, ".py") == [(3, "MAX_DRIFT_PX")]

    py_good_inline = (
        "EXIT_OK = 0\n"
        "MAX_DRIFT_PX = 4.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional drift bound)\n"
    )
    assert find_untagged_thresholds(py_good_inline, ".py") == []

    py_good_above = (
        "# threshold-source: M (measured drift floor)\n"
        "MAX_DRIFT_PX = 4.0\n"
    )
    assert find_untagged_thresholds(py_good_above, ".py") == []

    # Python: Thresholds dataclass numeric fields and DEFAULT_LIMITS dict.
    py_cls_bad = (
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Thresholds:\n"
        "    max_gap_s: float = 0.5\n"
        "    strict_style: bool = False\n"
        "DEFAULT_LIMITS = {'torque_ratio_max': 1.0}\n"
    )
    assert find_untagged_thresholds(py_cls_bad, ".py") == [
        (4, "Thresholds.max_gap_s"),
        (6, "DEFAULT_LIMITS"),
    ]

    py_cls_good = (
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Thresholds:\n"
        "    max_gap_s: float = 0.5  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; gap bound)\n"
        "    strict_style: bool = False\n"
        "# threshold-source: M (physical bound)\n"
        "DEFAULT_LIMITS = {'torque_ratio_max': 1.0}\n"
    )
    assert find_untagged_thresholds(py_cls_good, ".py") == []

    # TypeScript: untagged const is caught; tagged clears; non-threshold ignored.
    ts_bad = (
        "export const VERSION = 1;\n"
        "const NEW_TOL = 2;\n"
    )
    assert find_untagged_thresholds(ts_bad, ".ts") == [(2, "NEW_TOL")]

    ts_good = (
        "// threshold-source: M (pixel rounding tolerance)\n"
        "const NEW_TOL = 2;\n"
    )
    assert find_untagged_thresholds(ts_good, ".ts") == []

    # Rust: untagged pub const f64 is caught; tagged (even 2 lines above doc comment) clears.
    rs_bad = (
        "pub const REV_1: u32 = 1;\n"
        "pub const NEW_TOL_MM: f64 = 1.0;\n"
    )
    assert find_untagged_thresholds(rs_bad, ".rs") == [(2, "NEW_TOL_MM")]

    rs_good = (
        "// threshold-source: M (1 mm world-space contract)\n"
        "/// Doc comment between tag and constant.\n"
        "pub const NEW_TOL_MM: f64 = 1.0;\n"
    )
    assert find_untagged_thresholds(rs_good, ".rs") == []


def test_function_defaults_and_argparse_defaults_are_scanned() -> None:
    bad = (
        "import argparse\n"
        "def scan(x, spike_min: float = 6.0, *, max_gap_s=0.5, fps=30, timeout=600, tol: float | None = None):\n"
        "    pass\n"
        "def other(limit=100, max_iter=40, margin_px=2):\n"
        "    pass\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--spike-ratio', type=float, default=0.5)\n"
        "ap.add_argument('--max-wait', type=float, default=30.0)\n"
        "ap.add_argument('--threshold', type=float, default=TUNED)\n"
        "ap.add_argument('--out', default=0)\n"
    )
    assert find_untagged_thresholds(bad, ".py") == [
        (2, "scan(max_gap_s=)"),
        (2, "scan(spike_min=)"),
        (4, "other(margin_px=)"),
        (7, "add_argument(--spike-ratio, default=)"),
    ]
    good = (
        "import argparse\n"
        "def scan(x, spike_min: float = 6.0):  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; pop bound)\n"
        "    pass\n"
        "def multi(\n"
        "    *,\n"
        "    # threshold-source: M (frozen calibration)\n"
        "    max_gap_s=0.5,\n"
        "):\n"
        "    pass\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--spike-ratio', type=float, default=0.5)  # threshold-source: M (measured)\n"
    )
    assert find_untagged_thresholds(good, ".py") == []


def test_owner_claim_pattern_matches_only_owner_attribution() -> None:
    assert OWNER_CLAIM_RE.search("X = 1  # threshold-source: S (owner, 2026-12-06, bound)")
    assert not OWNER_CLAIM_RE.search(
        "X = 1  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; bound)"
    )
    assert not OWNER_CLAIM_RE.search("X = 1  # threshold-source: M (standard)")


def test_docs_thresholds_exists_and_ascii() -> None:
    doc = REPO_ROOT / "docs" / "THRESHOLDS.md"
    assert doc.is_file(), "docs/THRESHOLDS.md must exist"
    text = doc.read_text(encoding="utf-8")
    assert text.strip(), "docs/THRESHOLDS.md must not be empty"
    assert text.isascii(), "docs/THRESHOLDS.md must be pure ASCII"
    for required in (
        "threshold-source:",
        "python/src/render_qa",
        "modules/remotion-kit",
        "modules/physanim",
        "modules/mjbx",
        "flicker-scan",
        "11.8",
    ):
        assert required in text, f"docs/THRESHOLDS.md missing required content: {required}"
