"""Repo-wide lint: every ffmpeg `drawtext` filter built in a Python source names `fontfile=`.

Without it ffmpeg scans every system font through fontconfig in each process (seconds per call) and the face can
differ from one machine to the next (docs/REMOTION_RENDER_RULES.md, 11.7). The motion_archive test
`test_a6_font_every_drawtext_names_a_font_file` checks the real argv of one tool; this test covers the source text
of every tracked Python file under `python/` and `modules/`.

What is a filter string: any string literal or f-string containing `drawtext=` (or `drawtext@name=`). Each filter in
a literal is judged on its own options, up to the next unescaped, unquoted `,` or `;`, and passes when

* those options contain `fontfile=`, or
* they hold a placeholder (`drawtext={fo}:...`, an argument of `.format()` or `%`) that provably carries `fontfile=`
  in EVERY branch: a constant, an `a if c else b` with both branches, or a call of a function of the same file whose
  `return` expressions all carry it (docstrings do not count). Names are resolved in the enclosing function (module
  scope only for names the function does not bind); a parameter, an attribute of another object or anything else
  unresolved fails.

A bare `drawtext=` that is not extended (`"drawtext=" in arg`, `.count("drawtext=")`) is a probe; `"drawtext=" + x`
is not. Docstrings and bare string statements are prose and skipped. Files that violate on purpose (mutant tables,
this file's own snippets) are excluded by name.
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

FILTER_RE = re.compile(r"(?<![\w])drawtext(?:@[\w-]+)?=")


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


_MARK = "\x00"          # placeholder marker inside the text of an f-string (index into the placeholder list)


def _own_nodes(fn: ast.AST):
    """Nodes of a function body without the bodies of nested functions and classes."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(n))


def _params(fn: ast.AST) -> set[str]:
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return set()
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    names += [x.arg for x in (a.vararg, a.kwarg) if x]
    return set(names)


class _Lint:
    """Judges every drawtext filter string of one module. See the module docstring for the rules; everything it
    cannot prove is a violation (fail-safe)."""

    def __init__(self, tree: ast.Module):
        self.tree = tree
        self.funcs: dict[str, list[ast.AST]] = {}
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.funcs.setdefault(n.name, []).append(n)
        self.bad: list[int] = []
        self.parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}

    # ---- name resolution (function scope first, module scope only for names the function does not bind)
    def _assignments(self, name: str, scope: ast.AST) -> list[ast.AST]:
        out = []
        for n in _own_nodes(scope):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                out.append(n.value)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == name and n.value:
                out.append(n.value)
            elif isinstance(n, (ast.AugAssign, ast.For, ast.With, ast.NamedExpr)):
                tgt = getattr(n, "target", None)
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    out.append(ast.Constant(value=None))      # a binding we cannot evaluate: poisons the name
        return out

    def _values(self, name: str, scope: ast.AST) -> list[ast.AST] | None:
        """Assigned values of `name` visible from `scope`, or None when it is a parameter or unbound."""
        if name in _params(scope):
            return None
        local = self._assignments(name, scope)
        if local:
            return local
        if scope is not self.tree:
            if any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store) for n in _own_nodes(scope)):
                return None
            mod = self._assignments(name, self.tree)
            return mod or None
        return None

    def _const_str(self, name: str, scope: ast.AST) -> str | None:
        vals = self._values(name, scope)
        if vals and all(isinstance(v, ast.Constant) and isinstance(v.value, str) for v in vals) \
                and len({v.value for v in vals}) == 1:
            return vals[0].value
        return None

    def carries(self, node: ast.AST, scope: ast.AST, depth: int = 0) -> bool:
        """Does this expression always contain a `fontfile=` option (every branch, every assignment)?"""
        if depth > 8:
            return False
        if isinstance(node, ast.Constant):
            v = node.value
            return isinstance(v, (str, bytes)) and ("fontfile=" in v if isinstance(v, str) else b"fontfile=" in v)
        if isinstance(node, ast.JoinedStr):
            return any(self.carries(v, scope, depth + 1) for v in node.values)
        if isinstance(node, ast.FormattedValue):
            return self.carries(node.value, scope, depth + 1)
        if isinstance(node, ast.IfExp):
            return self.carries(node.body, scope, depth + 1) and self.carries(node.orelse, scope, depth + 1)
        if isinstance(node, ast.BoolOp):
            return all(self.carries(v, scope, depth + 1) for v in node.values)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            return self.carries(node.left, scope, depth + 1) or self.carries(node.right, scope, depth + 1)
        if isinstance(node, ast.Name):
            vals = self._values(node.id, scope)
            return bool(vals) and all(self.carries(v, scope, depth + 1) for v in vals)
        if isinstance(node, ast.Attribute):          # self.opt / Cls.opt: every assignment of that attribute
            vals = [n.value for n in ast.walk(self.tree)
                    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == node.attr for t in n.targets)]
            for c in ast.walk(self.tree):            # class-body constants
                if isinstance(c, ast.ClassDef):
                    for st in c.body:
                        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == node.attr for t in st.targets):
                            vals.append(st.value)
            return bool(vals) and all(self.carries(v, self.tree, depth + 1) for v in vals)
        if isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            if fn == "format" and isinstance(node.func, ast.Attribute):
                return self.carries(node.func.value, scope, depth + 1) or any(
                    self.carries(a, scope, depth + 1) for a in list(node.args) + [k.value for k in node.keywords])
            defs = self.funcs.get(fn or "", [])
            if not defs:
                return False
            for d in defs:      # only the Return expressions count, not docstrings or comments
                rets = [n.value for n in _own_nodes(d) if isinstance(n, ast.Return) and n.value is not None]
                if not rets or not all(self.carries(r, d, depth + 1) for r in rets):
                    return False
            return True
        return False

    # ---- one literal
    def _text(self, node: ast.AST, scope: ast.AST) -> tuple[str, list[ast.AST]] | None:
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bytes):
                v = v.decode("latin-1")
            return (v, []) if isinstance(v, str) else None
        if isinstance(node, ast.JoinedStr):
            parts, ph = [], []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue):
                    const = self._const_str(v.value.id, scope) if isinstance(v.value, ast.Name) and v.format_spec is None else None
                    if const is not None:
                        parts.append(const)
                    else:
                        parts.append(f"{_MARK}{len(ph)}{_MARK}")
                        ph.append(v.value)
            return "".join(parts), ph
        return None

    @staticmethod
    def _segment(text: str, start: int) -> str:
        """Options of one filter: from `start` to the next ',' or ';' that is not escaped or quoted."""
        i, quote = start, False
        while i < len(text):
            c = text[i]
            if c == "\\":
                i += 2
                continue
            if c == "'":
                quote = not quote
            elif c in ",;" and not quote:
                break
            i += 1
        return text[start:i]

    def check(self, node: ast.AST, parent: ast.AST | None, scope: ast.AST) -> None:
        got = self._text(node, scope)
        if got is None:
            return
        text, ph = got
        hits = list(FILTER_RE.finditer(text))
        if not hits:
            return
        args: list[ast.AST] = []          # values given to a %s / .format() template
        call = self.parents.get(parent) if isinstance(parent, ast.Attribute) and parent.value is node else None
        if isinstance(call, ast.Call) and call.func is parent and parent.attr == "format":
            args = list(call.args) + [k.value for k in call.keywords]
        elif isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Mod) and parent.left is node:
            args = list(parent.right.elts) if isinstance(parent.right, ast.Tuple) else [parent.right]
        for m in hits:
            seg = self._segment(text, m.end())
            if seg.strip() == "":
                # a bare `drawtext=`: a probe (`"drawtext=" in a`, `.count(...)`) unless options are appended
                if isinstance(parent, ast.BinOp) and parent.left is node and isinstance(parent.op, ast.Add):
                    self.bad.append(node.lineno)
                elif m.end() >= len(text) and isinstance(parent, (ast.List, ast.Tuple)):
                    pass
                continue
            if "fontfile=" in seg:
                continue
            if any(self.carries(ph[int(i)], scope) for i in re.findall(f"{_MARK}(\\d+){_MARK}", seg)):
                continue
            if args and any(self.carries(a, scope) for a in args):
                continue
            self.bad.append(node.lineno)

    def run(self) -> list[int]:
        def visit(node: ast.AST, parent: ast.AST | None, scope: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = node
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return                                    # a docstring or a bare string statement: prose
            if isinstance(node, (ast.Constant, ast.JoinedStr)):
                self.check(node, parent, scope)
                if isinstance(node, ast.JoinedStr):
                    return                                # the parts of an f-string were judged as one literal
            for child in ast.iter_child_nodes(node):
                visit(child, node, scope)

        visit(self.tree, None, self.tree)
        return sorted(set(self.bad))


def drawtext_violations(source: str) -> list[int]:
    """Line numbers of drawtext filter strings in `source` that do not provably name a font file."""
    return _Lint(ast.parse(source)).run()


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
    assert drawtext_violations("fo = 'fontfile=x'\nvf = 'drawtext={}:text=1'.format(fo)\n") == []
    assert drawtext_violations("fo = 'fontfile=x'\nvf = 'drawtext=%s:text=1' % fo\n") == []
    assert drawtext_violations(
        "class A(object):\n    fo = 'fontfile=x'\n    def b(self):\n        return f'drawtext={self.fo}:text=1'\n") == []


def test_placeholder_without_a_fontfile_source_fails():
    bad = "def build(i):\n    fo = 'fontsize=3'\n    return f\"drawtext={fo}:text={i}\"\n"
    assert drawtext_violations(bad) == [3]
    unknown = "def build(fo):\n    return f\"drawtext={fo}:text=1\"\n"
    assert drawtext_violations(unknown) == [2]


def test_two_filters_in_one_literal_are_judged_separately():
    # the second filter names a font, the first does not: used to pass because the literal contained fontfile=
    assert drawtext_violations('vf = "drawtext=text=a:x=1,drawtext=fontfile=f.ttf:text=b"\n') == [1]
    assert drawtext_violations('vf = "drawtext=fontfile=f.ttf:text=a,drawtext=fontfile=g.ttf:text=b"\n') == []
    assert drawtext_violations("vf = \"drawtext=fontfile=f.ttf:text='a,b'\"\n") == []     # a quoted comma does not split


def test_helper_docstring_does_not_count():
    src = ('def _fo():\n    """Return the fontfile= option."""\n    return "fontsize=3"\n'
           'def b():\n    fo = _fo()\n    return f"drawtext={fo}:text=1"\n')
    assert drawtext_violations(src) == [6]


def test_names_resolve_in_their_own_function_only():
    src = 'def a():\n    fo = "fontfile=x"\ndef b(fo):\n    return f"drawtext={fo}:text=1"\n'
    assert drawtext_violations(src) == [4]
    other = 'def a():\n    fo = "fontfile=x"\ndef b():\n    fo = "fontsize=1"\n    return f"drawtext={fo}:text=1"\n'
    assert drawtext_violations(other) == [5]


def test_conditional_option_must_carry_in_every_branch():
    src = 'def b(c):\n    fo = "fontfile=x" if c else ""\n    return f"drawtext={fo}:text=1"\n'
    assert drawtext_violations(src) == [3]
    both = 'def b(c):\n    fo = "fontfile=x" if c else "fontfile=y"\n    return f"drawtext={fo}:text=1"\n'
    assert drawtext_violations(both) == []
    two = 'def b(c):\n    fo = "fontfile=x"\n    if (c):\n        fo = "fontsize=1"\n    return f"drawtext={fo}:text=1"\n'
    assert drawtext_violations(two) == [5]


def test_non_literal_continuations_fail():
    assert drawtext_violations('opts = "text=1:x=2"\nvf = "drawtext=" + opts\n') == [2]
    assert drawtext_violations('vf = "drawtext=" + ":".join(["text=a", "x=1"])\n') == [1]
    assert drawtext_violations('N = "drawtext"\ndef b():\n    return f"{N}=text=1:x=1"\n') == [3]
    assert drawtext_violations('def b(n):\n    return f"drawtext=text={n:03d}:x=1"\n') == [2]
    assert drawtext_violations('vf = b"drawtext=text=1"\n') == [1]


def test_probes_and_prose_are_not_filters():
    assert drawtext_violations("assert a.count('drawtext=') == 1\n") == []
    assert drawtext_violations("assert 'drawtext=' in arg\n") == []
    assert drawtext_violations('"""drawtext without an explicit font is slow."""\n') == []
    assert drawtext_violations('def f():\n    """Use drawtext=text=... with care."""\n    return 1\n') == []
    assert drawtext_violations("x = 'drawbox=x=0'\n") == []
    assert drawtext_violations("x = 'mydrawtext=1'\n") == []


def test_mutated_preview_source_is_caught():
    p = REPO_ROOT / "modules" / "motion_archive" / "src" / "motion_archive" / "preview.py"
    src = p.read_text(encoding="utf-8")
    assert drawtext_violations(src) == []
    assert drawtext_violations(src.replace('f"drawtext={fo}:textfile=cap_id_', 'f"drawtext=textfile=cap_id_')) != []
