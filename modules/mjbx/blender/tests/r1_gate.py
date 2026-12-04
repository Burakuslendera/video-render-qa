"""The R1 one-source lint as an ``ast`` scan (issue 43; package B6 item 2 and audit round 1 of issue 71).

R1: all F-curve creation, the runtime enum lookup and the keyframe write order live only in
``modules/mjbx/blender/mjbx_blender/fcurves.py``; ``apply_clip`` and ``export_clip`` are defined once.

What this is, and is not. It is a *lint against an accidental second writer*, not a proof: Python can build any call at
run time, so no static scan is complete. The earlier gate was a set of regular expressions; this one reads the syntax
tree, follows what is cheap to follow, and **reports what it cannot follow instead of passing it** (unknown is never a
pass): ``dynamic``, ``unverifiable`` and ``unparsed`` are findings too.

Followed (a creation or a write is seen through these):

* comments, docstrings and string contents are never code; line breaks, spacing and parentheses do not matter;
* ``getattr(x, "c")``, ``x.__getattribute__("c")``, ``operator.attrgetter("a.b")(x)``, ``operator.methodcaller("m")(x)``,
  ``functools.partial(getattr, x)("c")``, an alias of ``getattr`` (``ga = getattr``, ``builtins.getattr``) and ``type(x)``
  are rewritten to the plain attribute / call they stand for before anything else is looked at;
* a name bound (assignment, annotation, unpacking, walrus, ``for`` / ``with`` / comprehension target, ``self.x = ...``) to
  an ``.fcurves`` / ``.keyframe_points`` / ``.drivers`` collection is followed to a fixed point, through conditional
  expressions, ``or``, subscripts, dict / list / tuple elements, ``.get`` / ``.values`` and friends;
* a function or lambda parameter is a collection when any call site passes one (to a fixed point);
* creation: ``new`` ``ensure`` ``insert`` ``add`` ``foreach_set`` ``new_from_fcurve`` ``from_existing`` on such a
  collection, ``keyframe_insert*``, ``fcurve_ensure*``, ``driver_add*``, ``bake_action*``, ``nla.bake``, ``Action.copy()``;
* writes to a keyframe (``kp.co[1] = ..``, ``kp.handle_left``, ``.interpolation``, ``.easing`` ... on an element of a
  ``keyframe_points`` collection) and stores into a collection (``bag.fcurves[0] = x``);
* the legacy (pre-layered-action) API: ``<action>.fcurves`` where the action is ``.action``, a name ``action`` / ``act``,
  an element or item of ``bpy.data.actions``, or a name bound to one; any ``.channelbags``.

Not followed, and reported as findings (``dynamic`` / ``unverifiable``): ``eval`` / ``exec`` (called or merely
referenced, also ``builtins.exec``), ``compile``, ``__import__``, ``importlib`` and ``runpy``, ``from x import *``, a
computed ``getattr`` name whose result is called (in a file that imports ``bpy``), a ``setattr`` or ``globals()[...]`` /
``__dict__[...]`` / ``vars(...).update(...)`` with a computed name.

Not followed either (audit round 2, listed for the follow-up): keyframe writes through ``enumerate`` / ``zip`` /
``reversed`` / ``list(...)[i]`` / ``next(iter(...))`` over ``keyframe_points``; a collection returned by a local function,
built in a comprehension, passed as a default argument or through ``**kwargs``; key-writing operators
(``bpy.ops.graph.paste``, ``bpy.ops.action.paste``, ``bpy.ops.graph.bake_keys``, ``bpy.ops.graph.interpolation_type``,
``bpy.ops.pose.paste``), ``FCurve.convert_to_keyframes``, ``fc.modifiers.new``; ``from operator import attrgetter as x``.

Not covered at all, said plainly: objects handed in from another module (a function that only receives ``bag`` and calls
``bag.fcurves.new`` *is* seen, one that receives ``fcs`` from a file that is not scanned is not), run-time reflection that
never spells the names (``dir()``, ``vars()`` iteration), and in-place changes that are not creation or a keyframe-field
write (``remove`` / ``clear`` / ``sort`` / ``update``). The scanned set is the one the repository test names.

``scan(text)`` returns a dict of findings; ``hits(text)`` is the same dict, the shape the tests use.
"""
import ast

NAMES = ("apply_clip", "export_clip")
#: collection attributes whose creators create or write animation data
COLLECTIONS = ("fcurves", "keyframe_points", "drivers")
CREATORS = {"new", "ensure", "insert", "add", "foreach_set", "new_from_fcurve", "from_existing"}
#: attributes of the legacy (pre-layered-action) API
LEGACY = ("channelbags",)
CREATE_PREFIXES = ("keyframe_insert", "fcurve_ensure", "driver_add", "bake_action")
#: fields of a keyframe point: assigning one writes the curve
KEYFRAME_FIELDS = {"co", "co_ui", "handle_left", "handle_right", "handle_left_type", "handle_right_type",
                   "interpolation", "easing", "amplitude", "back", "period"}
ACTION_NAMES = {"action", "act"}
#: methods that hand out an element of a container
ELEMENT_METHODS = {"get", "pop", "values", "items", "setdefault", "copy", "popitem", "keys"}
ELEMENT_FUNCS = {"list", "tuple", "set", "dict", "iter", "next", "sorted", "reversed", "enumerate", "zip", "frozenset"}
NAMESPACE_CALLS = {"globals", "vars", "locals"}


def _const_str(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _callee_name(f):
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


# ---------------------------------------------------------------------------------------------------------------------
# normalisation: spellings of an attribute access are rewritten to the attribute

class _Normalise(ast.NodeTransformer):
    def __init__(self, getattr_names):
        self.ga = getattr_names | {"getattr"}

    def _is_getattr_ref(self, f):
        return (isinstance(f, ast.Name) and f.id in self.ga) or (isinstance(f, ast.Attribute) and f.attr == "getattr")

    @staticmethod
    def _attr(value, name, like):
        return ast.copy_location(ast.Attribute(value=value, attr=name, ctx=ast.Load()), like)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        f, a = node.func, node.args
        if self._is_getattr_ref(f) and len(a) >= 2 and _const_str(a[1]) is not None and not node.keywords:
            return self._attr(a[0], _const_str(a[1]), node)
        if isinstance(f, ast.Attribute) and f.attr == "__getattribute__" and len(a) == 1 and _const_str(a[0]):
            return self._attr(f.value, _const_str(a[0]), node)
        if isinstance(f, ast.Name) and f.id == "type" and len(a) == 1 and not node.keywords:
            return a[0]
        if isinstance(f, ast.Call) and len(a) == 1 and not node.keywords:
            g, ga = f.func, f.args
            name = _callee_name(g)
            if name == "attrgetter" and len(ga) == 1 and _const_str(ga[0]) is not None:
                out = a[0]
                for part in _const_str(ga[0]).split("."):
                    out = self._attr(out, part, node)
                return out
            if name == "methodcaller" and ga and _const_str(ga[0]) is not None:
                return ast.copy_location(ast.Call(func=self._attr(a[0], _const_str(ga[0]), node), args=ga[1:],
                                                  keywords=f.keywords), node)
            if name == "partial" and len(ga) == 2 and self._is_getattr_ref(ga[0]) and _const_str(a[0]) is not None:
                return self._attr(ga[1], _const_str(a[0]), node)
        return node


def _getattr_aliases(tree):
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and ((isinstance(n.value, ast.Name) and n.value.id == "getattr") or (
                isinstance(n.value, ast.Attribute) and n.value.attr == "getattr")):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(n, ast.ImportFrom) and n.module == "builtins":
            names |= {a.asname or a.name for a in n.names if a.name == "getattr"}
    return names


# ---------------------------------------------------------------------------------------------------------------------
# what a name stands for

class _Model:
    """Names bound to collections, keyframe points, keyframes, actions and ``bpy.data.actions``-like collections."""

    def __init__(self, tree):
        self.tree = tree
        self.coll, self.kfp, self.kf, self.act, self.acts = set(), set(), set(), set(), set()
        self.funcs = {}                                   # name -> [(params, drop_first)]
        self.binds = list(self._bindings())
        self._collect_funcs()
        self._fixed_point()

    # -- expressions
    def is_coll(self, n):
        c = self.coll
        if isinstance(n, ast.Name):
            return n.id in c
        if isinstance(n, ast.Attribute):
            return n.attr in COLLECTIONS or n.attr in c
        if isinstance(n, (ast.Subscript, ast.Starred)):
            return self.is_coll(n.value)
        if isinstance(n, ast.IfExp):
            return self.is_coll(n.body) or self.is_coll(n.orelse)
        if isinstance(n, ast.BoolOp):
            return any(self.is_coll(v) for v in n.values)
        if isinstance(n, ast.Dict):
            return any(v is not None and self.is_coll(v) for v in n.values)
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return any(self.is_coll(e) for e in n.elts)
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Attribute) and n.func.attr in ELEMENT_METHODS:
                return self.is_coll(n.func.value)
            if isinstance(n.func, ast.Name) and n.func.id in ELEMENT_FUNCS and n.args:
                return any(self.is_container(x) for x in n.args)
        return False

    def is_container(self, n):
        """Something that holds collections (so iterating it yields collections), not a collection itself."""
        if isinstance(n, ast.Name):
            return n.id in self.coll
        if isinstance(n, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
            return self.is_coll(n)
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Attribute) and n.func.attr in ELEMENT_METHODS:
                return self.is_container(n.func.value)
            if isinstance(n.func, ast.Name) and n.func.id in ELEMENT_FUNCS and n.args:
                return any(self.is_container(x) for x in n.args)
        if isinstance(n, ast.Subscript):
            return self.is_container(n.value)
        return False

    def is_kfp(self, n):
        if isinstance(n, ast.Name):
            return n.id in self.kfp
        if isinstance(n, ast.Attribute):
            return n.attr == "keyframe_points" or n.attr in self.kfp
        if isinstance(n, ast.IfExp):
            return self.is_kfp(n.body) or self.is_kfp(n.orelse)
        if isinstance(n, ast.BoolOp):
            return any(self.is_kfp(v) for v in n.values)
        return False

    def is_kf(self, n):
        if isinstance(n, ast.Name):
            return n.id in self.kf
        if isinstance(n, ast.Attribute):
            return n.attr in self.kf
        if isinstance(n, ast.Subscript):
            return self.is_kfp(n.value) or self.is_kf(n.value)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ELEMENT_METHODS:
            return self.is_kfp(n.func.value)
        if isinstance(n, ast.IfExp):
            return self.is_kf(n.body) or self.is_kf(n.orelse)
        return False

    def is_acts(self, n):
        if isinstance(n, ast.Name):
            return n.id in self.acts
        return isinstance(n, ast.Attribute) and (n.attr == "actions" or n.attr in self.acts)

    def is_action(self, n):
        if isinstance(n, ast.Name):
            return n.id in ACTION_NAMES or n.id in self.act
        if isinstance(n, ast.Attribute):
            return n.attr == "action" or n.attr in self.act
        if isinstance(n, ast.Subscript):
            return self.is_acts(n.value)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "new", "copy"):
            return self.is_acts(n.func.value) or (n.func.attr == "copy" and self.is_action(n.func.value))
        if isinstance(n, ast.IfExp):
            return self.is_action(n.body) or self.is_action(n.orelse)
        if isinstance(n, ast.BoolOp):
            return any(self.is_action(v) for v in n.values)
        return False

    # -- bindings
    def _bindings(self):
        """``(target, value, element)``; ``element`` is true when the target receives an element of the value."""
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    yield t, n.value, False
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and n.value is not None:
                yield n.target, n.value, False
            elif isinstance(n, ast.NamedExpr):
                yield n.target, n.value, False
            elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
                yield n.target, n.iter, True
            elif isinstance(n, (ast.With, ast.AsyncWith)):
                for item in n.items:
                    if item.optional_vars is not None:
                        yield item.optional_vars, item.context_expr, False

    @staticmethod
    def _names(t):
        if isinstance(t, ast.Name):
            yield t.id
        elif isinstance(t, ast.Attribute):
            yield t.attr                                    # ``self.fcs = ...``
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                yield from _Model._names(e)
        elif isinstance(t, ast.Starred):
            yield from _Model._names(t.value)

    def _pairs(self, t, v):
        if isinstance(t, (ast.Tuple, ast.List)) and isinstance(v, (ast.Tuple, ast.List)) and len(t.elts) == len(v.elts):
            for a, b in zip(t.elts, v.elts):
                yield from self._pairs(a, b)
        else:
            for name in self._names(t):
                yield name, v

    def _collect_funcs(self):
        for n in ast.walk(self.tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                params = [a.arg for a in n.args.posonlyargs + n.args.args] + [a.arg for a in n.args.kwonlyargs]
                drop = bool(params) and params[0] in ("self", "cls")
                self.funcs.setdefault(n.name, []).append((params, drop))
            elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Lambda):
                lam = n.value
                params = [a.arg for a in lam.args.posonlyargs + lam.args.args] + [a.arg for a in lam.args.kwonlyargs]
                for t in n.targets:
                    for name in self._names(t):
                        self.funcs.setdefault(name, []).append((params, False))

    def _call_targets(self, call):
        """``[(params, False)]`` of the function a call goes to, when it is known by name or is a lambda."""
        f = call.func
        if isinstance(f, ast.Lambda):
            params = [a.arg for a in f.args.posonlyargs + f.args.args] + [a.arg for a in f.args.kwonlyargs]
            return [(params, False)]
        name = _callee_name(f)
        out = list(self.funcs.get(name, ()))
        if isinstance(f, ast.Name):
            return [(p, False) for p, _ in out]
        return [(p[1:] if drop else p, False) for p, drop in out]

    def _fixed_point(self):
        calls = [n for n in ast.walk(self.tree) if isinstance(n, ast.Call)]
        changed = True
        while changed:
            changed = False

            def add(s, name):
                nonlocal changed
                if name not in s:
                    s.add(name)
                    changed = True
            for target, value, element in self.binds:
                for name, v in self._pairs(target, value):
                    if element:
                        if self.is_container(v):
                            add(self.coll, name)
                        if self.is_kfp(v):
                            add(self.kf, name)
                        if self.is_acts(v):
                            add(self.act, name)
                        continue
                    if self.is_coll(v):
                        add(self.coll, name)
                    if self.is_kfp(v):
                        add(self.kfp, name)
                    if self.is_kf(v):
                        add(self.kf, name)
                    if self.is_action(v):
                        add(self.act, name)
                    if self.is_acts(v):
                        add(self.acts, name)
            for call in calls:
                for params, _ in self._call_targets(call):
                    pairs = list(zip(params, call.args)) + [(k.arg, k.value) for k in call.keywords if k.arg in params]
                    for p, arg in pairs:
                        if self.is_coll(arg):
                            add(self.coll, p)
                        if self.is_kfp(arg):
                            add(self.kfp, p)
                        if self.is_kf(arg):
                            add(self.kf, p)
                        if self.is_action(arg):
                            add(self.act, p)

    # -- stores
    def stores_keyframe(self, t):
        """Does assigning to ``t`` write a field of a keyframe point?"""
        while True:
            if isinstance(t, ast.Attribute):
                if t.attr in KEYFRAME_FIELDS and self.is_kf(t.value):
                    return True
                t = t.value
            elif isinstance(t, ast.Subscript):
                t = t.value
            elif isinstance(t, (ast.Tuple, ast.List)):
                return any(self.stores_keyframe(e) for e in t.elts)
            elif isinstance(t, ast.Starred):
                t = t.value
            else:
                return False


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


def _is_namespace(n):
    """``globals()`` / ``vars(x)`` / ``locals()`` or ``<x>.__dict__``."""
    return (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in NAMESPACE_CALLS) or (
        isinstance(n, ast.Attribute) and n.attr == "__dict__")


def scan(text):
    """Findings of the one-source lint in one file: ``defs`` (sorted names), ``alias``, ``legacy``, ``create``,
    ``dynamic``, ``unparsed`` (booleans), ``unverifiable`` (sorted list of what could not be followed) and
    ``create_lines`` / ``create_counts`` (line numbers of the creations and keyframe writes and how many on each line) and
    ``unverifiable_counts`` (how many of each kind), for explicit allowlists that pin exactly what was reviewed."""
    out = {"defs": [], "alias": False, "legacy": False, "create": False, "dynamic": False, "unparsed": False,
           "unverifiable": [], "create_lines": [],
           "unverifiable_counts": {}, "create_counts": {}}
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        out["unparsed"] = True
        return out
    ga = _getattr_aliases(tree)
    tree = ast.fix_missing_locations(_Normalise(ga).visit(tree))
    m = _Model(tree)
    unv = []
    uses_bpy = any((isinstance(n, ast.Import) and any(a.name.split(".")[0] == "bpy" for a in n.names))
                   or (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "bpy")
                   for n in ast.walk(tree))

    def is_getattr_ref(f):
        return (isinstance(f, ast.Name) and f.id in ga | {"getattr"}) or (isinstance(f, ast.Attribute) and f.attr == "getattr")

    def computed_getattr(n):
        return isinstance(n, ast.Call) and is_getattr_ref(n.func) and len(n.args) >= 2 and _const_str(n.args[1]) is None

    # a computed attribute name is dynamic only when the result is then *used to act* (called, or an attribute taken)
    computed = {name for target, value, element in m.binds if not element
                for name, v in m._pairs(target, value) if computed_getattr(v)}
    lines = []

    def create(node):
        out["create"] = True
        lines.append(getattr(node, "lineno", 0))

    call_funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in NAMES:
            out["defs"].append(n.name)
        # --- aliases of the protected names
        if isinstance(n, ast.Assign) and any(_name_hits_target(t, NAMES) for t in n.targets):
            out["alias"] = True
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and _name_hits_target(n.target, NAMES):
            out["alias"] = True
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)) and _name_hits_target(n.target, NAMES):
            out["alias"] = True
        elif isinstance(n, ast.ClassDef) and n.name in NAMES:
            out["alias"] = True
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
                unv.append("star import")
            for a in n.names:
                if a.asname in NAMES and a.name.split(".")[-1] != a.asname:
                    out["alias"] = True
                if a.name.startswith(CREATE_PREFIXES):
                    create(n)
            roots = ([a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import)
                     else [(n.module or "").split(".")[0]])
            # ``from importlib import metadata`` only reads package metadata; everything else of importlib loads code
            only_metadata = isinstance(n, ast.ImportFrom) and all(a.name in ("metadata", "resources") for a in n.names)
            for r in roots:
                if r in ("importlib", "runpy") and not only_metadata:
                    unv.append(f"import {r}")
        # --- stores
        targets = (n.targets if isinstance(n, ast.Assign)
                   else [n.target] if isinstance(n, (ast.AnnAssign, ast.AugAssign)) else [])
        for t in targets:
            if isinstance(t, ast.Subscript) and m.is_coll(t.value):
                create(n)                               # ``bag.fcurves[0] = x``
            if m.stores_keyframe(t):
                create(n)                               # ``kp.co[1] = y``
            if isinstance(t, ast.Subscript) and _is_namespace(t.value) and _const_str(t.slice) is None:
                unv.append("namespace write with a computed name")
        # --- names that stand for exec / eval
        if isinstance(n, ast.Name) and n.id in ("exec", "eval") and id(n) not in call_funcs:
            unv.append(f"reference to {n.id}")
        if isinstance(n, ast.Attribute) and n.attr in ("exec", "eval") and isinstance(n.value, ast.Name) \
                and n.value.id in ("builtins", "__builtins__"):
            unv.append(f"builtins.{n.attr}")
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in ("eval", "exec"):
                out["dynamic"] = True
            if isinstance(f, ast.Name) and f.id == "compile":
                unv.append("compile")
            if isinstance(f, ast.Name) and f.id == "__import__":
                unv.append("__import__")
            if computed_getattr(f) or (isinstance(f, ast.Name) and f.id in computed):
                out["dynamic"] = out["dynamic"] or uses_bpy      # ``getattr(x, name)(...)``: any method, named at run time
            if isinstance(f, ast.Name) and f.id == "setattr" and len(n.args) >= 2:
                s = _const_str(n.args[1])
                if s in NAMES:
                    out["alias"] = True
                elif s is None:
                    unv.append("setattr with a computed name")
                elif s in KEYFRAME_FIELDS and m.is_kf(n.args[0]):
                    create(n)
            if isinstance(f, ast.Attribute) and f.attr == "update" and _is_namespace(f.value):
                keys = [k.arg for k in n.keywords]
                literal = all(isinstance(a, ast.Dict) and all(_const_str(k) for k in a.keys) for a in n.args)
                keys += [_const_str(k) for a in n.args if isinstance(a, ast.Dict) for k in a.keys]
                if any(k in NAMES for k in keys):
                    out["alias"] = True
                elif not literal or any(k.arg is None for k in n.keywords):
                    unv.append("namespace update with computed names")
            callee = _callee_name(f)
            if callee.startswith(CREATE_PREFIXES) or callee == "foreach_set":
                create(n)
            if isinstance(f, ast.Attribute) and f.attr == "copy" and m.is_action(f.value):
                create(n)                                # Action.copy() duplicates every F-curve
            if isinstance(f, ast.Attribute) and f.attr == "bake" and isinstance(f.value, ast.Attribute) \
                    and f.value.attr == "nla":
                create(n)
        if isinstance(n, ast.Attribute):
            if computed_getattr(n.value) or (isinstance(n.value, ast.Name) and n.value.id in computed):
                out["dynamic"] = out["dynamic"] or uses_bpy      # ``getattr(x, name).new``
            if n.attr in CREATORS and m.is_coll(n.value):
                create(n)
            if n.attr.startswith(CREATE_PREFIXES) or n.attr == "foreach_set":
                create(n)
            if n.attr in LEGACY:
                out["legacy"] = True
            if n.attr == "fcurves" and m.is_action(n.value):
                out["legacy"] = True                                # ``<action>.fcurves``: the pre-layered API
    out["defs"] = sorted(set(out["defs"]))
    out["unverifiable"] = sorted(set(unv))
    out["unverifiable_counts"] = {k: unv.count(k) for k in sorted(set(unv))}
    out["create_lines"] = sorted(set(lines))                    # where creations / keyframe writes were found
    out["create_counts"] = {ln: lines.count(ln) for ln in sorted(set(lines))}   # how many on each line
    return out


def hits(text):
    """The flat shape the tests and the repository scan use (see ``scan``). ``dynamic``, ``unverifiable`` and
    ``unparsed`` are findings too: unknown is never a pass."""
    return scan(text)
