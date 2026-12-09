"""Repo-wide lint: every ffmpeg `drawtext` filter built in a Python source names `fontfile=`.

Without it ffmpeg scans every system font through fontconfig in each process (seconds per call) and the face can
differ from one machine to the next (docs/REMOTION_RENDER_RULES.md, 11.7). The motion_archive test
`test_a6_font_every_drawtext_names_a_font_file` checks the real argv of one tool; this test covers the source text
of every tracked Python file under `python/` and `modules/`.

What is a filter string: a string literal or f-string containing `drawtext=` (or `drawtext@name=`) followed by
options. It passes when

* the same literal contains `fontfile=`, or
* the options start with an f-string placeholder (`drawtext={fo}:...`) and that name is assigned, in the enclosing
  function or the module, from a string containing `fontfile=` or from a call of a function of the same file whose
  body contains a string with `fontfile=`.

A bare `drawtext=` with nothing after it (a probe such as `"drawtext=" in arg`) is not a filter. Files that
violate on purpose (mutant tables, this file's own snippets) are excluded by name.
Limits: a filter assembled from pieces in different literals is judged piece by piece; a placeholder that comes
from another module is not followed and fails (name the option in the same file).
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOTS = ("python", "modules")
SKIP_DIRS = {".venv", "node_modules", "__pycache__", ".git", "target", "dist", "build"}
# files that contain violating filter strings on purpose
EXCLUDED_NAMES = {"test_drawtext_fontfile.py"}
EXCLUDED_PREFIXES = ("mutants",)

FILTER_RE = re.compile(r"drawtext(?:@[\w-]+)?=(?P<opts>.*)", re.S)


def _is_excluded(path: Path) -> bool:
    return path.name in EXCLUDED_NAMES or path.name.startswith(EXCLUDED_PREFIXES)


def _tracked_python_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", "*.py"], capture_output=True,
                             check=True).stdout.decode("utf-8")
        files = [REPO_ROOT / p for p in out.split("\0") if p]
    except (OSError, subprocess.CalledProcessError):     # not a git checkout: walk the same roots
        files = [p for root in SCAN_ROOTS for p in (REPO_ROOT / root).rglob("*.py")]
    keep = []
    for p in files:
        rel = p.relative_to(REPO_ROOT).parts
        if rel[0] in SCAN_ROOTS and not (set(rel) & SKIP_DIRS) and p.is_file() and not _is_excluded(p):
            keep.append(p)
    return sorted(keep)


def _literal_text(node: ast.AST) -> str | None:
    """Text of a str constant or f-string; a placeholder is written as `{name}` (or `{...}` for an expression)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(str(v.value))
            elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name):
                parts.append("{" + v.value.id + "}")
            else:
                parts.append("{...}")
        return "".join(parts)
    return None


def _strings_with_fontfile(node: ast.AST) -> bool:
    for n in ast.walk(node):
        t = _literal_text(n) if isinstance(n, (ast.Constant, ast.JoinedStr)) else None
        if t and "fontfile=" in t:
            return True
    return False


class _Scope:
    def __init__(self, tree: ast.Module):
        self.tree = tree
        self.funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    def name_names_fontfile(self, name: str, scope: ast.AST) -> bool:
        """Is `name` assigned (inside `scope`, else anywhere in the module) from something that carries fontfile=?"""
        for root in (scope, self.tree):
            for n in ast.walk(root):
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                    v = n.value
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == name and n.value:
                    v = n.value
                else:
                    continue
                if _strings_with_fontfile(v):
                    return True
                for c in ast.walk(v):
                    if isinstance(c, ast.Call):
                        fn = c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", None)
                        if fn in self.funcs and _strings_with_fontfile(self.funcs[fn]):
                            return True
            if root is self.tree:
                break
        return False


def drawtext_violations(source: str) -> list[int]:
    """Line numbers of drawtext filter strings in `source` that do not name a font file."""
    tree = ast.parse(source)
    scope = _Scope(tree)
    bad: list[int] = []

    def visit(node: ast.AST, enclosing: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            enclosing = node
        if isinstance(node, (ast.Constant, ast.JoinedStr)):
            text = _literal_text(node)
            if text:
                m = FILTER_RE.search(text)
                if m and m.group("opts").strip():
                    opts = m.group("opts")
                    if "fontfile=" in opts or "fontfile=" in text:
                        pass
                    else:
                        ph = re.match(r"\{(\w+)\}", opts)
                        if not (ph and scope.name_names_fontfile(ph.group(1), enclosing)):
                            bad.append(node.lineno)
            if isinstance(node, ast.JoinedStr):
                return                   # the parts of an f-string were judged as one literal
        for child in ast.iter_child_nodes(node):
            visit(child, enclosing)

    visit(tree, tree)
    return sorted(set(bad))


# ---------------------------------------------------------------- the lint over the repository

def test_every_drawtext_filter_in_the_repo_names_a_font_file():
    files = _tracked_python_files()
    assert files, "no Python sources found: the scan roots moved"
    offenders = {}
    seen = 0
    for p in files:
        src = p.read_text(encoding="utf-8")
        if "drawtext" not in src:
            continue
        seen += 1
        bad = drawtext_violations(src)
        if bad:
            offenders[p.relative_to(REPO_ROOT).as_posix()] = bad
    assert seen >= 1, "the scan saw no drawtext user (motion_archive preview.py is expected): the scan is blind"
    assert not offenders, f"drawtext filter without fontfile= (file: line numbers): {offenders}"


def test_the_scan_sees_the_known_drawtext_user():
    names = [p.name for p in _tracked_python_files() if "drawtext" in p.read_text(encoding="utf-8")]
    assert "preview.py" in names


# ---------------------------------------------------------------- the checker on synthetic snippets

def test_literal_with_fontfile_passes():
    assert drawtext_violations("f = \"drawtext=fontfile='x.ttf':text=1\"\n") == []
    assert drawtext_violations("f = \"drawtext=text=1:fontfile=/a/b.ttf\"\n") == []


def test_literal_without_fontfile_fails():
    assert drawtext_violations("f = \"drawtext=text=1:fontsize=20\"\n") == [1]
    assert drawtext_violations("f = f\"drawtext=textfile={p}:x=8\"\n") == [1]
    assert drawtext_violations("cmd = ['-vf', 'drawtext@lbl=text=hi']\n") == [1]


def test_placeholder_resolved_through_a_fontfile_helper_passes():
    ok = (
        "def _fo():\n    return \"fontfile='x'\"\n"
        "def build(i):\n    fo = _fo()\n    return f\"drawtext={fo}:text={i}\"\n"
    )
    assert drawtext_violations(ok) == []
    direct = "def build():\n    fo = \"fontfile=x.ttf\"\n    return f\"drawtext={fo}:text=1\"\n"
    assert drawtext_violations(direct) == []


def test_placeholder_without_a_fontfile_source_fails():
    bad = "def build(i):\n    fo = 'fontsize=3'\n    return f\"drawtext={fo}:text={i}\"\n"
    assert drawtext_violations(bad) == [3]
    unknown = "def build(fo):\n    return f\"drawtext={fo}:text=1\"\n"
    assert drawtext_violations(unknown) == [2]


def test_probe_and_prose_are_not_filters():
    assert drawtext_violations("assert a.count('drawtext=') == 1\n") == []
    assert drawtext_violations('"""drawtext without an explicit font is slow."""\n') == []
    assert drawtext_violations("x = 'drawbox=x=0'\n") == []


def test_mutated_preview_source_is_caught():
    p = REPO_ROOT / "modules" / "motion_archive" / "src" / "motion_archive" / "preview.py"
    src = p.read_text(encoding="utf-8")
    assert drawtext_violations(src) == []
    assert drawtext_violations(src.replace('f"drawtext={fo}:textfile=cap_id_', 'f"drawtext=textfile=cap_id_')) != []
