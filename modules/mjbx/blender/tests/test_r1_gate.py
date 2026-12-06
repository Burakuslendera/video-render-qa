"""R1 one-source gate (issue 43), as an ``ast`` scan (``r1_gate.py``; package B6, item 2 of issue 71).

No Blender and no MuJoCo are needed: the scan reads the syntax tree of the bridge sources. The gate itself is tested
first (every bypass the audits found, and new ones, must be seen; code that only mentions the names must not be), then
it is run over the repository.
"""
from pathlib import Path

import pytest

from conftest import REPO, record
from r1_gate import hits

WRAP = REPO / "modules" / "physanim" / "blender"


FCURVES_PY = "modules/mjbx/blender/mjbx_blender/fcurves.py"
#: (repo path, line) of keyframe writes outside fcurves.py that are allowed: the exact (stripped) text of that line, how
#: many creations or writes it holds, and why. The audit archive export injects a deliberate fault into a copy of the
#: animation to prove the QA gate fails on it (not an importer or exporter write). Changing the line, or adding a second
#: creation to it, is a finding again.
ALLOWED_WRITES_WHY = {
    ("modules/mjbx/blender/mjbx_blender/archive_export.py", 150): (
        'kp.co[1] = kp.co[1] + float(f["amplitude"]) * float(rng.choice([-1.0, 1.0]))', 1,
        "fault injection: kp.co[1] shifted on purpose"),
    ("modules/mjbx/blender/mjbx_blender/archive_export.py", 161): (
        'fc.keyframe_points[int(f.get("key", 1))].co[1] += float(f["delta"])', 1,
        "fault injection: keyframe value shifted on purpose"),
}
ALLOWED_WRITES = set(ALLOWED_WRITES_WHY)

#: files outside the Blender bridge that use a construct the lint cannot follow, reviewed one by one:
#: path -> ({kind: how many}, why). None of them touches animation data or the protected names; a new entry, or one more
#: instance of an allowed kind, needs the same review.
ALLOWED_UNVERIFIABLE = {
    "modules/physanim/src/physanim/feasibility.py": ({"setattr with a computed name": 1},
                                                     "copies override keys onto a config dataclass"),
    "modules/motion_archive/src/motion_archive/adapters/__init__.py": ({"import importlib": 1},
                                                                       "loads the archive adapter plugins by file path"),
    "modules/motion_archive/src/motion_archive/generate/run.py": (
        {"import importlib": 2, "setattr with a computed name": 1}, "loads the generator plugins; sets run attributes"),
    "modules/mjbx/tools/pyo3_rss_gate.py": ({"import importlib": 1},
                                            "imports the built mjbx PyO3 module by name to measure its memory; no bpy"),
    "modules/motion_archive/src/motion_archive/normalise.py": ({"setattr with a computed name": 1},
                                                               "adds the fields of a statistics dataclass"),
}


def _py_files(*roots):
    for r in roots:
        yield from (p for p in Path(r).rglob("*.py") if "__pycache__" not in p.parts)


# the six bypasses of the round-2 audit, kept as they were
ROUND2_CREATE = ("fcs = bag.fcurves\nfcs.new('a')", "act.fcurve_ensure_for_datablock(x)",
                 "bpy.ops.anim.keyframe_insert_by_name(a)", "getattr(fc,'keyframe_points').insert(1, 2)",
                 "getattr(bag,'fcurves').new('a')")
ROUND2_DEF = "def apply_clip (a):\n  pass\n"

# new bypasses: spellings and constructions a text pattern misses
NEW_CREATE = (
    "mk = bag.fcurves.new\nmk('a')",                                  # a method reference, never called here
    "a, b = bag.fcurves, 1\na.new('x')",                              # tuple unpacking
    "if (fcs := bag.fcurves):\n  fcs.new('x')",                       # walrus
    "fcs: object = bag.fcurves\nfcs.ensure('x')",                     # annotated
    "fcs = bag.fcurves\nalso = fcs\nalso.new('x')",                   # a chain of aliases
    "bag . fcurves . new ( 'a' )",                                    # spacing
    "bag.fcurves\\\n    .new('a')",                                   # a line continuation
    "(bag\n .fcurves\n .new)('a')",                                    # parentheses and newlines
    "getattr(obj, 'keyframe_insert')('location')",                    # the method by name
    "getattr(getattr(bpy.ops, 'anim'), 'keyframe_insert_by_name')(x)",
    "from bpy.ops.anim import keyframe_insert",                       # imported by name
    "kp = fc.keyframe_points\nkp.add(3)",
    "kp = fc.keyframe_points\nkp.foreach_set('co', v)",
    "x.keyframe_points.add(count=2)",
    "fc.keyframe_points.insert(frame=1.0, value=2.0)",
    "for t in targets:\n  t.fcurves.new('a')",
    "def f(b):\n  return b.fcurves.new('a')",
    "lambda b: b.fcurves.ensure('a')",
)
NEW_LEGACY = (
    "act = obj.animation_data.action\nfor fc in act.fcurves:\n  pass",       # through a name
    "a = b = obj.animation_data.action\nb.fcurves",
    "getattr(obj.animation_data.action, 'fcurves')",
    "x = getattr(action, 'fcurves')",
    "ly.channelbags[3]",
    "getattr(ly, 'channelbags')",
    "self.action.fcurves.find('a')",
    "action.fcurves",
)
NEW_DYNAMIC = ("eval('bag.fcurves.new(1)')", "exec(code)", "import bpy\ngetattr(bag, name)('a')",
               "import bpy\ngetattr(bag, 'f' + 'curves').new('a')", "from bpy import data\nm = getattr(bag, name)\nm('a')",
               "import bpy.ops\nm = getattr(bag, f'{kind}s')\nm.new('a')")
NEW_ALIAS = (
    "apply_clip = apply_clip_v2",
    "if flag:\n  export_clip = other",
    "apply_clip: object = f",
    "export_clip += 1",
    "(apply_clip := f)",
    "apply_clip, other = f, g",
    "globals()['export_clip'] = f",
    "mod.apply_clip = f",
    "from elsewhere import thing as export_clip",
    "import elsewhere as apply_clip",
    "setattr(mod, 'export_clip', f)",
    "class apply_clip:\n  pass",
    "for apply_clip in fns:\n  pass",
)
NEW_DEF = ("async def export_clip():\n  pass", "class Box:\n  def apply_clip(self):\n    pass",
           "def outer():\n  def export_clip():\n    pass", "def\\\napply_clip(a):\n  pass")

# code that must NOT be flagged: the names and calls are in comments, strings or are plain, allowed uses
CLEAN = (
    "from mjbx_blender import apply_clip\nx = apply_clip.main()\n",
    "import mjbx_blender.apply_clip\n",
    "from mjbx_blender import apply_clip as apply_clip\n",
    "# bag.fcurves.new('a') is the creation fcurves.py owns\nx = 1\n",
    '"""Docstring: obj.keyframe_insert(), act.fcurves, def apply_clip(a): and apply_clip = f."""\nx = 1\n',
    "s = \"bag.fcurves.new('a')\"\nt = 'ly.channelbags[0]'\n",
    "for fc in bag.fcurves:\n  n = len(fc.keyframe_points)\n  v = fc.evaluate(1.0)\n",     # reading is allowed
    "d = {f: 1 for f in bag.fcurves}\n",
    "kp = fc.keyframe_points\nn = len(kp)\nco = kp[0].co\n",
    "x = plan.new('a')\nlist_.insert(0, 1)\nitems.add(3)\nitems.clear()\n",                  # other collections
    "apply = apply_clip\nrun_export_clip = 3\nexport_clips = []\nmy_apply_clip = f\n",    # similar names are not the name
    "bag = strip.channelbag(slot)\nfc = bag.fcurves.find('a')\n",
    "def apply_clip_plan(a):\n  pass\ndef _export_clip(a):\n  pass\n",
    "regex = re.compile('x')\ngetattr(obj, 'location')\n",
    "import bpy\nn = len(getattr(bpy.data, name))\nv = float(getattr(c, f'min_{ax}'))\n",   # a computed name only read
    "getattr(obj, name)(1)\ngetattr(obj, name).method\nm = getattr(obj, name)\nm(2)\n",    # no bpy in reach: not a finding
)


@pytest.mark.parametrize("src", ROUND2_CREATE + NEW_CREATE)
def test_creation_bypasses_are_seen(src):
    assert hits(src)["create"], src


def test_the_round2_definition_with_a_space_is_seen():
    assert hits(ROUND2_DEF)["defs"] == ["apply_clip"]


@pytest.mark.parametrize("src", NEW_DEF)
def test_definitions_anywhere_are_seen(src):
    assert hits(src)["defs"], src


@pytest.mark.parametrize("src", NEW_ALIAS)
def test_alias_constructions_are_seen(src):
    assert hits(src)["alias"], src


@pytest.mark.parametrize("src", NEW_LEGACY)
def test_the_legacy_api_is_seen_through_names_and_getattr(src):
    assert hits(src)["legacy"], src


@pytest.mark.parametrize("src", NEW_DYNAMIC)
def test_dynamic_access_is_a_finding_because_unknown_is_never_a_pass(src):
    assert hits(src)["dynamic"], src


def test_a_file_that_does_not_parse_is_reported_not_skipped():
    r = hits("def apply_clip(:\n")
    assert r["unparsed"] and r["defs"] == []


@pytest.mark.parametrize("src", CLEAN)
def test_clean_code_and_mentions_in_comments_and_strings_are_not_flagged(src):
    r = hits(src)
    assert r == {"defs": [], "alias": False, "legacy": False, "create": False, "dynamic": False,
                 "unparsed": False, "unverifiable": [], "create_lines": [], "unverifiable_counts": {},
                 "create_counts": {}}, (src, r)


def _classify(files):
    """The findings of the repository scan over ``[(repo-relative path, text)]``."""
    r = {"defs": {"apply_clip": [], "export_clip": []}, "legacy": [], "direct_new": [], "alias": [], "dynamic": [],
         "unparsed": [], "unverifiable": [], "allowed": [], "allowed_unv": []}
    for rel, text in files:
        h = hits(text)
        for name in h["defs"]:
            r["defs"][name].append(rel)
        if h["legacy"]:
            r["legacy"].append(rel)
        if h["create"] and rel != FCURVES_PY:
            # an explicit allowlist entry (path + line + exact line text + count, reason in ALLOWED_WRITES_WHY)
            lines = text.splitlines()
            rest = []
            for ln in h["create_lines"]:
                want = ALLOWED_WRITES_WHY.get((rel, ln))
                if want and lines[ln - 1].strip() == want[0] and h["create_counts"][ln] == want[1]:
                    r["allowed"].append((rel, ln))
                else:
                    rest.append(ln)
            if rest:
                r["direct_new"].append(f"{rel}:{rest}")
        if h["unverifiable"] and ALLOWED_UNVERIFIABLE.get(rel, ({}, ""))[0] != h["unverifiable_counts"]:
            r["unverifiable"].append(f"{rel}: {h['unverifiable_counts']}")
        elif h["unverifiable"]:
            r["allowed_unv"].append(rel)
        for key in ("alias", "dynamic", "unparsed"):
            if h[key]:
                r[key].append(rel)
    return r


def test_one_source_of_apply_and_export_and_no_legacy_fcurves_api():
    sources = [p for p in _py_files(REPO / "modules", REPO / "python")
               if "tests" not in p.parts and "regress" not in p.parts]
    r = _classify((str(p.relative_to(REPO)).replace("\\", "/"), p.read_text(encoding="utf-8")) for p in sources)
    defs = r["defs"]
    record("r1_ast_gate", {"scanned_files": len(sources), "defs": defs, "legacy_api_hits": r["legacy"],
                           "fcurve_creation_outside_fcurves_py": r["direct_new"], "aliases": r["alias"],
                           "dynamic": r["dynamic"], "unverifiable": r["unverifiable"],
                           "allowed_writes": r["allowed"], "unparsed": r["unparsed"]})
    assert [len(v) for v in defs.values()] == [1, 1], defs
    for key in ("legacy", "direct_new", "alias", "dynamic", "unverifiable", "unparsed"):
        assert r[key] == [], (key, r[key])
    assert sorted(r["allowed_unv"]) == sorted(ALLOWED_UNVERIFIABLE), (r["allowed_unv"], "a stale or missing review entry")
    assert sorted(r["allowed"]) == sorted(ALLOWED_WRITES), (r["allowed"], "an allowlist entry that no longer matches is stale")
    # the gate sees the real definitions: it is not blind (a scan that finds nothing anywhere proves nothing)
    assert defs["apply_clip"] == ["modules/mjbx/blender/mjbx_blender/apply_clip.py"], defs
    assert defs["export_clip"] == ["modules/mjbx/blender/mjbx_blender/export_clip.py"], defs
    assert hits((REPO / FCURVES_PY).read_text(encoding="utf-8"))["create"]


# --- audit round 1: constructions the first ast gate did not follow ---------------------------------------------------

NL = chr(10)
ROUND1_CREATE = (
    # the alias is used before the binding it follows in walk order: needs the fixed point, not one pass (mutant MR1)
    "def f():" + NL + "  also.new('a')" + NL + "also = fcs" + NL + "fcs = bag.fcurves",
    "bag.fcurves[0] = x",                                                       # a store into the collection (MR4)
    "bag.fcurves[i] = other",
    "def mk(fcs):" + NL + "  fcs.new('a')" + NL + "mk(bag.fcurves)",             # a collection passed as a parameter
    "(lambda c: c.new('a'))(bag.fcurves)",
    "def mk(*, fcs):" + NL + "  fcs.new('a')" + NL + "mk(fcs=bag.fcurves)",
    "class Box:" + NL + "  def go(self, c):" + NL + "    c.new('a')" + NL + "  def run(self, bag):" + NL
    + "    self.go(bag.fcurves)",
    "self.fcs = bag.fcurves" + NL + "self.fcs.new('a')",                        # an attribute target
    "d = {'c': bag.fcurves}" + NL + "d['c'].new('a')",                          # a container element
    "l = [bag.fcurves]" + NL + "l[0].new('a')",
    "for c in [bag.fcurves, other.fcurves]:" + NL + "  c.new('a')",
    "fcs = bag.fcurves if ok else None" + NL + "fcs.new('a')",                  # a conditional / boolean alias
    "fcs = other or bag.fcurves" + NL + "fcs.new('a')",
    "import operator" + NL + "operator.attrgetter('fcurves')(bag).new('a')",
    "import operator" + NL + "operator.attrgetter('fcurves.new')(bag)('a')",
    "import operator" + NL + "operator.methodcaller('new', 'a')(bag.fcurves)",
    "import functools" + NL + "functools.partial(getattr, bag)('fcurves').new('a')",
    "ga = getattr" + NL + "ga(bag, 'fcurves').new('a')",
    "import builtins" + NL + "builtins.getattr(bag, 'fcurves').new('a')",
    "bag.fcurves.__getattribute__('new')('a')",
    "type(bag.fcurves).new(bag.fcurves, 'a')",
    "bag.fcurves.new_from_fcurve(src)",                                         # Blender 5.3 creators
    "obj.animation_data.drivers.from_existing(src_driver=d)",
    "obj.driver_add('location', 0)",
    "obj.animation_data.drivers.new('location')",
    "import bpy" + NL + "bpy.ops.nla.bake(frame_start=1, frame_end=9)",
    "from bpy_extras import anim_utils" + NL + "anim_utils.bake_action(obj, action=None, frames=range(9), bake_options=o)",
    "import bpy" + NL + "a2 = bpy.data.actions['x'].copy()",
    "action.copy()",
    "fc.keyframe_points[0].co = (1.0, 2.0)",                                    # keyframe value writes
    "for kp in fc.keyframe_points:" + NL + "  kp.co.y = 0.0",
    "kp = fc.keyframe_points" + NL + "kp[3].co[1] = 2.0",
    "for kp in fc.keyframe_points:" + NL + "  kp.co[1] += 1.0",
    "for kp in fc.keyframe_points:" + NL + "  kp.interpolation = 'LINEAR'",
    "for kp in fc.keyframe_points:" + NL + "  kp.handle_left_type = 'AUTO'",
    "def bump(k):" + NL + "  k.co[1] = 0" + NL + "bump(fc.keyframe_points[0])",
    "setattr(fc.keyframe_points[0], 'co', (1, 2))",
    "d = {'c': bag.fcurves}" + NL + "d.get('c').new('a')",                      # an element method of a container (RF)
    "colls = [bag.fcurves]" + NL + "list(colls)[0].new('a')",                    # an element function (RF)
    "kp = fc.keyframe_points if ok else other" + NL + "kp[0].co[1] = 1",         # a conditional over keyframe points (RI)
)
ROUND1_LEGACY = (
    "import bpy" + NL + "act = bpy.data.actions['x']" + NL + "n = len(act.fcurves)",
    "import bpy" + NL + "for a in bpy.data.actions:" + NL + "  n = len(a.fcurves)",
    "def f(act):" + NL + "  return act.fcurves",
    "acts = bpy.data.actions" + NL + "x = acts.get('n')" + NL + "x.fcurves",
    "cb = ly.strips[0].channelbags" + NL + "cb[0]",
    "n = len(strip.channelbags)",
)
ROUND1_UNVERIFIABLE = (
    ("bpy = __import__('bpy')", "__import__"),
    ("import importlib", "import importlib"),
    ("from importlib import import_module", "import importlib"),
    ("import runpy", "import runpy"),
    ("c = compile(src, 'x', 'exec')", "compile"),
    ("import builtins" + NL + "builtins.exec(code)", "builtins.exec"),
    ("e = exec" + NL + "e(code)", "reference to exec"),
    ("f = eval", "reference to eval"),
    ("globals()['apply_' + suffix] = f", "namespace write with a computed name"),
    ("vars(mod)[name] = f", "namespace write with a computed name"),
    ("setattr(mod, 'apply_' + suffix, f)", "setattr with a computed name"),
    ("vars(mod).update(table)", "namespace update with computed names"),
    ("mod.__dict__.update(**table)", "namespace update with computed names"),
    ("from elsewhere import *", "star import"),
    ("from importlib import metadata, import_module", "import importlib"),      # metadata only means ALL names (RD)
)
ROUND1_CLEAN = (
    "for fc in bag.fcurves:" + NL + "  fc.evaluate(1.0)" + NL + "  names.add(fc.data_path)",   # reading; a set of paths
    "kp = fc.keyframe_points[0]" + NL + "v = kp.co[1]" + NL + "w = list(kp.co)",
    "for v in mesh.vertices:" + NL + "  v.co = (0, 0, 0)",                                      # a mesh vertex, not a key
    "pts = []" + NL + "pts.insert(0, 1)" + NL + "seen = set()" + NL + "seen.add(1)",
    "def f(a):" + NL + "  a.new('x')" + NL + "f(plan)",                                         # a parameter, but not a curve
    "d = {'k': 1}" + NL + "d['k'] = 2" + NL + "n = d.get('k')",
    "import operator" + NL + "k = operator.attrgetter('name')(obj)",
    "vars(mod).update({'x': 1})",
    "globals()['other'] = 1",
    "setattr(obj, 'location', v)",
    "x = type(obj)" + NL + "y = getattr(obj, 'name', None)",
    "copy = something.copy()",
    "for fc in bag.fcurves:" + NL + "  fc.insert(0, 1)",                  # the elements of a collection are curves
    "from importlib import metadata as _md",                                                  # package metadata only
)


@pytest.mark.parametrize("src", ROUND1_CREATE)
def test_round1_creation_and_keyframe_writes_are_seen(src):
    assert hits(src)["create"], src


@pytest.mark.parametrize("src", ROUND1_LEGACY)
def test_round1_legacy_api_is_seen(src):
    assert hits(src)["legacy"], src


@pytest.mark.parametrize("src,what", ROUND1_UNVERIFIABLE)
def test_round1_what_cannot_be_followed_is_reported_not_passed(src, what):
    assert what in hits(src)["unverifiable"], (src, hits(src))


@pytest.mark.parametrize("src", ROUND1_CLEAN)
def test_round1_reads_and_unrelated_code_are_not_flagged(src):
    r = hits(src)
    assert not (r["create"] or r["legacy"] or r["alias"] or r["dynamic"] or r["unverifiable"]), (src, r)


def test_the_round1_names_of_the_fixed_point_need_more_than_one_pass():
    """MR1: the alias chain is only resolved when the loop runs to a fixed point (3 hops, opposite walk order)."""
    src = "def f():" + NL + "  c.new('a')" + NL + "c = b" + NL + "b = a" + NL + "a = bag.fcurves"
    assert hits(src)["create"]


def test_create_lines_name_the_line_of_a_write():
    r = hits("x = 1" + NL + "fc.keyframe_points[0].co[1] += 1" + NL + "y = 2")
    assert r["create_lines"] == [2]


def test_the_repo_exemption_is_one_exact_path_not_every_file_called_fcurves_py():
    """A ``fcurves.py`` anywhere else is scanned like any other file (the first ast gate exempted by basename)."""
    create = "bag.fcurves.new('a')"
    assert FCURVES_PY == "modules/mjbx/blender/mjbx_blender/fcurves.py"
    assert _classify([(FCURVES_PY, create)])["direct_new"] == []
    assert _classify([("modules/other/fcurves.py", create)])["direct_new"] != []
    assert _classify([("modules/mjbx/blender/mjbx_blender/fcurves.py.bak.py", create)])["direct_new"] != []


def test_an_allowed_write_is_allowed_only_at_its_own_path_line_text_and_count():
    path, line = "modules/mjbx/blender/mjbx_blender/archive_export.py", 161     # a self-contained statement
    text, count, _ = ALLOWED_WRITES_WHY[(path, line)]
    src = NL * (line - 1) + text
    assert hits(src)["create_lines"] == [line]                                    # the statement is really seen
    assert _classify([(path, src)])["direct_new"] == []
    assert _classify([(path, NL + src)])["direct_new"] != []                    # another line of the same file
    assert _classify([("modules/other/x.py", src)])["direct_new"] != []         # the same line of another file
    # a second creation appended to the allowed line (the auditor's repro), or a changed statement, is a finding
    assert _classify([(path, src + "; bag.fcurves.new('x', index=0)")])["direct_new"] != []
    assert _classify([(path, src + "; fc.keyframe_points[0].co[0] = 0.0")])["direct_new"] != []
    assert _classify([(path, NL * (line - 1) + text.replace("[1]", "[0]", 1))])["direct_new"] != []


def test_a_review_entry_for_unverifiable_constructs_pins_the_count_per_kind():
    path = "modules/physanim/src/physanim/feasibility.py"
    assert ALLOWED_UNVERIFIABLE[path][0] == {"setattr with a computed name": 1}
    one = "setattr(o, name, 1)"
    assert _classify([(path, one)])["unverifiable"] == []
    assert _classify([(path, one + NL + one)])["unverifiable"] != []                              # one more of the same kind
    assert _classify([(path, one + NL + "m = __import__('x')")])["unverifiable"] != []            # one more kind
    assert _classify([("modules/other/x.py", one)])["unverifiable"] != []                         # another file
    run = "modules/motion_archive/src/motion_archive/generate/run.py"
    assert ALLOWED_UNVERIFIABLE[run][0] == {"import importlib": 2, "setattr with a computed name": 1}
    two = "import importlib" + NL + "import importlib.util" + NL + one
    assert _classify([(run, two)])["unverifiable"] == []
    assert _classify([(run, two + NL + "import runpy")])["unverifiable"] != []
    assert _classify([(run, two + NL + "import importlib.abc")])["unverifiable"] != []            # a third importlib import


def test_every_allowed_write_is_a_real_line_of_the_named_file_and_is_a_write():
    for (rel, ln), (text, count, why) in ALLOWED_WRITES_WHY.items():
        assert why
        src = (REPO / rel).read_text(encoding="utf-8")
        assert ln in hits(src)["create_lines"], (rel, ln)
        assert src.splitlines()[ln - 1].strip() == text and hits(src)["create_counts"][ln] == count, (rel, ln)
