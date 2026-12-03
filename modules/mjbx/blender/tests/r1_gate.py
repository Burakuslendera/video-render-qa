"""The R1 one-source gate as an ``ast`` scan (issue 43, package B6 item 2 of issue 71).

R1: all F-curve creation, the runtime enum lookup and the keyframe write order live only in
``modules/mjbx/blender/mjbx_blender/fcurves.py``; ``apply_clip`` and ``export_clip`` are defined once.

The earlier gate was a set of regular expressions over the text. Text patterns are bypassed by an alias
(``fcs = bag.fcurves; fcs.new(...)``), by a spelling the pattern did not list, by ``getattr`` with a string, and they
fire on comments and strings. This scan reads the syntax tree instead, so:

* comments, docstrings and string contents are never code and never hit;
* line breaks, spacing and parentheses do not matter;
* a name bound (assignment, annotated assignment, tuple unpacking, walrus, ``for`` target, ``with ... as``) to an
  ``.fcurves`` or ``.keyframe_points`` collection, or to the ``.action`` of something, is followed through the file
  (to a fixed point), so ``fcs = bag.fcurves`` makes ``fcs.new`` a creation;
* an attribute *reference* counts, not only a call: ``mk = bag.fcurves.new`` is a creation although nothing is called;
* ``getattr(x, "fcurves")`` and friends with a constant string are the attribute; ``eval``/``exec`` of anything and
  ``getattr`` with a computed name whose result is called or has an attribute taken are reported as ``dynamic`` (they could be anything: unknown is never a pass);
* a file that does not parse is reported (``unparsed``), never skipped.

``scan(text)`` returns a dict of findings; ``hits(text)`` is the older flat shape used by the tests.
"""
import ast

NAMES = ("apply_clip", "export_clip")
#: collection attributes whose ``new`` / ``ensure`` / ``insert`` / ``add`` / ``foreach_set`` create or write animation data
COLLECTIONS = ("fcurves", "keyframe_points")
CREATORS = {"new", "ensure", "insert", "add", "foreach_set"}
#: attributes of the legacy (pre-layered-action) API
LEGACY_SUBSCRIPT = ("channelbags",)
CREATE_PREFIXES = ("keyframe_insert", "fcurve_ensure")


def _attr_chain_ends_with(node, name):
    return isinstance(node, ast.Attribute) and node.attr == name


def _is_action_expr(node, action_names):
    """``something.action``, a name called ``action`` or a name bound to such an expression."""
    if isinstance(node, ast.Name):
        return node.id == "action" or node.id in action_names
    return _attr_chain_ends_with(node, "action")


def _is_collection_expr(node, coll_names):
    """``x.fcurves`` / ``x.keyframe_points`` or a name bound to one (``getattr(x, "fcurves")`` included)."""
    if isinstance(node, ast.Name):
        return node.id in coll_names
    if isinstance(node, ast.Attribute):
        return node.attr in COLLECTIONS
    if isinstance(node, ast.Call) and _is_getattr(node):
        s = _const_str(node.args[1]) if len(node.args) >= 2 else None
        return s in COLLECTIONS
    return False


def _is_getattr(call):
    return isinstance(call.func, ast.Name) and call.func.id == "getattr"


def _is_computed_getattr(node):
    """``getattr(x, <anything but a constant string>)``."""
    return (isinstance(node, ast.Call) and _is_getattr(node) and len(node.args) >= 2
            and _const_str(node.args[1]) is None)


def _const_str(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _target_names(target):
    """Every plain name an assignment target binds (tuples, lists and starred included)."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for e in target.elts:
            yield from _target_names(e)
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)


def _bindings(tree):
    """``(target, value, element)`` of every binding construct in the tree. ``element`` is true when the target
    receives an element of the value (a ``for`` target, ``with ... as``), not the value itself."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                yield t, n.value, False
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
            yield n.target, n.value, False
        elif isinstance(n, ast.NamedExpr):
            yield n.target, n.value, False
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            yield n.target, n.iter, True
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            for item in n.items:
                if item.optional_vars is not None:
                    yield item.optional_vars, item.context_expr, True


def _pairs(target, value):
    """Pair tuple targets with tuple values where both are literal tuples; else every name gets the whole value."""
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
            and len(target.elts) == len(value.elts):
        for t, v in zip(target.elts, value.elts):
            yield from _pairs(t, v)
    else:
        for name in _target_names(target):
            yield name, value


def _followed_names(tree):
    """``(action_names, coll_names)``: names bound to an action expression / to an fcurves-like collection."""
    action_names, coll_names = set(), set()
    changed = True
    while changed:
        changed = False
        for target, value, element in _bindings(tree):
            if value is None:
                continue
            for name, v in _pairs(target, value):
                if v is None:
                    continue
                if name not in action_names and not element and _is_action_expr(v, action_names):
                    action_names.add(name)
                    changed = True
                if name not in coll_names and not element and _is_collection_expr(v, coll_names):
                    coll_names.add(name)
                    changed = True
    return action_names, coll_names


def _name_hits_target(t, names):
    """Does an assignment target (any depth) bind or store one of ``names``?"""
    if isinstance(t, ast.Name):
        return t.id in names
    if isinstance(t, ast.Attribute):
        return t.attr in names
    if isinstance(t, ast.Subscript):
        return _const_str(t.slice) in names or _name_hits_target(t.value, names)
    if isinstance(t, (ast.Tuple, ast.List)):
        return any(_name_hits_target(e, names) for e in t.elts)
    if isinstance(t, ast.Starred):
        return _name_hits_target(t.value, names)
    return False


def scan(text):
    """Findings of the one-source gate in one file: a dict of lists / booleans (see the module docstring)."""
    out = {"defs": [], "alias": False, "legacy": False, "create": False, "dynamic": False, "unparsed": False}
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        out["unparsed"] = True
        return out
    action_names, coll_names = _followed_names(tree)
    # A computed attribute name (``getattr(x, name)``) is dynamic only when the result is then *used to act*: called, or
    # one of its attributes taken (``.new``). A plain read (``len(getattr(bpy.data, name))``, ``float(getattr(c, f"min_{a}"))``)
    # creates nothing. Only a file that imports ``bpy`` can reach animation data, so only there is it reported
    # (physanim and motion_archive call run-time named methods all the time); ``eval`` / ``exec`` are reported
    # wherever they are: they can import anything.
    uses_bpy = any((isinstance(n, ast.Import) and any(a.name.split(".")[0] == "bpy" for a in n.names))
                   or (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "bpy")
                   for n in ast.walk(tree))
    computed = {name for target, value, element in _bindings(tree) if value is not None and not element
                for name, v in _pairs(target, value) if _is_computed_getattr(v)}
    for n in ast.walk(tree):
        # --- definitions, anywhere (nested functions and methods too)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in NAMES:
            out["defs"].append(n.name)
        # --- aliases: any binding of the two names (``x = ...``, ``x: T = ...``, ``x += ``, ``:=``, tuple targets,
        #     ``globals()["x"] = ...``, ``obj.x = ...``), ``import y as x``, ``setattr(o, "x", ...)``
        if isinstance(n, ast.Assign) and any(_name_hits_target(t, NAMES) for t in n.targets):
            out["alias"] = True
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and _name_hits_target(n.target, NAMES):
            out["alias"] = True
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)) and _name_hits_target(n.target, NAMES):
            out["alias"] = True
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if a.asname in NAMES and a.name.split(".")[-1] != a.asname:
                    out["alias"] = True
                if a.name.startswith(CREATE_PREFIXES):
                    out["create"] = True
        elif isinstance(n, ast.ClassDef) and n.name in NAMES:
            out["alias"] = True
        if isinstance(n, ast.Call):
            f = n.func
            if _is_getattr(n):
                s = _const_str(n.args[1]) if len(n.args) >= 2 else None
                if s is None:
                    pass                            # judged where the result is used (below)
                elif s in COLLECTIONS or s.startswith(CREATE_PREFIXES):
                    out["create"] = True
            if isinstance(f, ast.Name) and f.id in ("eval", "exec"):
                out["dynamic"] = True
            if _is_computed_getattr(f) or (isinstance(f, ast.Name) and f.id in computed):
                out["dynamic"] = out["dynamic"] or uses_bpy   # ``getattr(x, name)(...)``: any method, named at run time
            if isinstance(f, ast.Name) and f.id == "setattr" and len(n.args) >= 2 and _const_str(n.args[1]) in NAMES:
                out["alias"] = True
            # keyframe_insert(...), obj.keyframe_insert(...), bpy.ops.anim.keyframe_insert_by_name(...), fcurve_ensure*
            callee = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if callee.startswith(CREATE_PREFIXES) or callee == "foreach_set":
                out["create"] = True
        if isinstance(n, ast.Attribute):
            if _is_computed_getattr(n.value) or (isinstance(n.value, ast.Name) and n.value.id in computed):
                out["dynamic"] = out["dynamic"] or uses_bpy   # ``getattr(x, name).new``: an attribute of a run-time named attribute
            if n.attr in CREATORS and _is_collection_expr(n.value, coll_names):
                out["create"] = True
            if n.attr.startswith(CREATE_PREFIXES) or n.attr == "foreach_set":
                out["create"] = True
            # legacy API: ``<action>.fcurves``
            if n.attr == "fcurves" and _is_action_expr(n.value, action_names):
                out["legacy"] = True
        if isinstance(n, ast.Subscript) and (_attr_chain_ends_with(n.value, "channelbags") or (
                isinstance(n.value, ast.Name) and n.value.id in LEGACY_SUBSCRIPT)):
            out["legacy"] = True
        if isinstance(n, ast.Call) and _is_getattr(n) and len(n.args) >= 2:
            if _const_str(n.args[1]) == "fcurves" and _is_action_expr(n.args[0], action_names):
                out["legacy"] = True
            if _const_str(n.args[1]) in LEGACY_SUBSCRIPT:
                out["legacy"] = True
        # ``x.fcurves = ...`` / ``x.fcurves[...] = ...`` style stores of an F-curve into a collection
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Subscript) and _is_collection_expr(t.value, coll_names):
                    out["create"] = True
    out["defs"] = sorted(set(out["defs"]))
    return out


def hits(text):
    """The flat shape the tests and the repository scan use: ``defs``, ``alias``, ``legacy``, ``create``, ``dynamic``,
    ``unparsed``. ``dynamic`` and ``unparsed`` are findings too: unknown is never a pass."""
    return scan(text)
