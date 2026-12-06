"""Meta-tests enforcing threshold-source provenance tags across all four modules."""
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


def test_all_repo_thresholds_have_source_tags() -> None:
    missing: list[str] = []
    for path in _iter_repo_source_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, symbol in find_untagged_thresholds(text, path.suffix):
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
        "MAX_DRIFT_PX = 4.0  # threshold-source: S (owner, 2026-12-06, provisional drift bound)\n"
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
        "    max_gap_s: float = 0.5  # threshold-source: S (owner, 2026-12-06, gap bound)\n"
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
