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
                 "unparsed": False}, (src, r)


def test_one_source_of_apply_and_export_and_no_legacy_fcurves_api():
    sources = [p for p in _py_files(REPO / "modules", REPO / "python")
               if "tests" not in p.parts and "regress" not in p.parts]
    defs = {"apply_clip": [], "export_clip": []}
    legacy, direct_new, alias, dynamic, unparsed = [], [], [], [], []
    for p in sources:
        h = hits(p.read_text(encoding="utf-8"))
        rel = str(p.relative_to(REPO)).replace("\\", "/")
        for name in h["defs"]:
            defs[name].append(rel)
        if h["legacy"]:
            legacy.append(rel)
        if h["create"] and p.name != "fcurves.py":
            direct_new.append(rel)
        if h["alias"]:
            alias.append(rel)
        if h["dynamic"]:
            dynamic.append(rel)
        if h["unparsed"]:
            unparsed.append(rel)
    record("r1_ast_gate", {"scanned_files": len(sources), "defs": defs, "legacy_api_hits": legacy,
                           "fcurve_creation_outside_fcurves_py": direct_new, "aliases": alias, "dynamic": dynamic,
                           "unparsed": unparsed})
    assert [len(v) for v in defs.values()] == [1, 1], defs
    assert legacy == [], legacy
    assert direct_new == [], direct_new
    assert alias == [], alias
    assert dynamic == [], dynamic
    assert unparsed == [], unparsed
    # the gate sees the real definitions: it is not blind (a scan that finds nothing anywhere proves nothing)
    assert defs["apply_clip"] == ["modules/mjbx/blender/mjbx_blender/apply_clip.py"], defs
    assert defs["export_clip"] == ["modules/mjbx/blender/mjbx_blender/export_clip.py"], defs
    assert hits((REPO / "modules/mjbx/blender/mjbx_blender/fcurves.py").read_text(encoding="utf-8"))["create"]
