"""insert_export: render a Blender scene as a Remotion insert (PNG RGBA frames + insert.json). Run inside Blender 5.x.

Always start it through `blender-run` (it adds `-b --factory-startup` and a non-zero exit code on a script error):

    blender-run [--blend scene.blend] -- --python insert_export.py -- --out DIR
        [--first N --last M] [--width W --height H] [--hide name,name] [--emission]
        [--fit front|side] [--margin 0.1] [--note TEXT]

The script sets the whole colour and determinism contract of `schema/insert-contract.json` itself (Cycles on the CPU
with fixed samples and seed, no denoise, no dither, output colour management Follow Scene, view transform Standard,
look None, exposure 0, gamma 1, display sRGB, transparent film, 8-bit straight-alpha PNG), reads every value back
from the live scene and stops when a value deviates. Nothing is taken from the constants of this script into the
manifest: `insert.json` holds what the scene reports after the render.

`--fit` adds a static orthographic camera that frames the union of the visible meshes over the whole frame range
(front: looking along +Y with X to the right, Z up; side: looking along -X). `--emission` replaces every material of
the visible meshes by a flat emission of its base colour: the scene has no light, the colour on screen is the colour
written in code. `--hide` sets hide_render and hide_viewport on the named objects (a bound is never drawn).

Frame i of the insert is scene frame `first + i`; file names are `f000.png`, `f001.png`, ... counted from 0.
Besides the manifest the script records, per frame, the covered area (share of pixels with alpha > 0) and the
bounding box of those pixels (information only, plan item X8).
"""
import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from manifest_text import write_manifest  # noqa: E402
DEFAULT_CONTRACT = os.path.join(os.path.dirname(HERE), "schema", "insert-contract.json")


def load_contract():
    """The pinned contract of schema/insert-contract.json. There is no way to point the tool at another contract: an
    insert is measured against the one the component and `insert-check` enforce."""
    with open(DEFAULT_CONTRACT, encoding="utf-8") as f:
        return json.load(f)


def apply_contract(sc, contract):
    """Set every pinned value on the scene."""
    p = contract["pinned"]
    sc.render.engine = p["engine"]
    sc.cycles.device = p["device"]
    sc.cycles.samples = p["samples"]
    sc.cycles.seed = p["seed"]
    sc.cycles.use_adaptive_sampling = p["adaptiveSampling"]
    sc.cycles.use_animated_seed = p["animatedSeed"]
    sc.cycles.use_denoising = p["denoise"]
    sc.render.dither_intensity = float(p["dither"])
    sc.render.use_motion_blur = not p["temporalBlurOff"]
    sc.render.film_transparent = p["filmTransparent"]
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = p["fileFormat"]
    sc.render.image_settings.color_mode = p["colorMode"]
    sc.render.image_settings.color_depth = str(p["colorDepth"])
    sc.render.image_settings.compression = 15
    sc.render.image_settings.color_management = p["outputColorManagement"]
    sc.view_settings.view_transform = p["viewTransform"]
    sc.view_settings.look = p["look"]
    sc.view_settings.exposure = float(p["exposure"])
    sc.view_settings.gamma = float(p["gamma"])
    sc.view_settings.use_curve_mapping = p["curveMapping"]
    sc.display_settings.display_device = p["displayDevice"]


def read_back(sc):
    """The pinned values as the live scene reports them (same keys as contract['pinned'])."""
    r = sc.render
    return {
        "alpha": "straight" if r.image_settings.color_mode == "RGBA" else "none",
        "fileFormat": r.image_settings.file_format,
        "colorMode": r.image_settings.color_mode,
        "colorDepth": int(r.image_settings.color_depth),
        "filmTransparent": bool(r.film_transparent),
        "engine": r.engine,
        "device": sc.cycles.device,
        "samples": int(sc.cycles.samples),
        "seed": int(sc.cycles.seed),
        "adaptiveSampling": bool(sc.cycles.use_adaptive_sampling),
        "animatedSeed": bool(sc.cycles.use_animated_seed),
        "denoise": bool(sc.cycles.use_denoising),
        "dither": float(r.dither_intensity),
        "temporalBlurOff": not r.use_motion_blur,
        "outputColorManagement": r.image_settings.color_management,
        "viewTransform": sc.view_settings.view_transform,
        "look": sc.view_settings.look,
        "exposure": float(sc.view_settings.exposure),
        "gamma": float(sc.view_settings.gamma),
        "curveMapping": bool(sc.view_settings.use_curve_mapping),
        "displayDevice": sc.display_settings.display_device,
    }


def require_pinned(read, contract):
    bad = [f"{k}: scene has {read.get(k)!r}, contract says {v!r}" for k, v in contract["pinned"].items()
           if read.get(k) != v]
    if bad:
        raise SystemExit("insert_export: the scene deviates from the pinned contract:\n  " + "\n  ".join(bad))


def _fps(sc):
    if sc.render.fps_base != 1.0:
        raise SystemExit(f"insert_export: fps_base {sc.render.fps_base} is not 1; a fractional scene rate is not supported")
    return int(sc.render.fps)


def _visible_meshes():
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]


def _to_emission(objs):
    done = {}
    for ob in objs:
        base = (0.7, 0.7, 0.7)
        if ob.data.materials and ob.data.materials[0] is not None:
            m0 = ob.data.materials[0]
            if m0.use_nodes:
                for n in m0.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        base = tuple(n.inputs["Base Color"].default_value[:3])
                        break
            else:
                base = tuple(m0.diffuse_color[:3])
        key = tuple(round(c, 6) for c in base)
        if key not in done:
            m = bpy.data.materials.new("emit_%d" % len(done))
            m.use_nodes = True
            nt = m.node_tree
            nt.nodes.clear()
            em = nt.nodes.new("ShaderNodeEmission")
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(em.outputs[0], out.inputs[0])
            em.inputs["Color"].default_value = (*base, 1.0)
            em.inputs["Strength"].default_value = 1.0
            done[key] = m
        ob.data.materials.clear()
        ob.data.materials.append(done[key])


def _fit_camera(sc, objs, first, last, view, margin):
    from mathutils import Vector
    lo = [1e18] * 3
    hi = [-1e18] * 3
    for f in range(first, last + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        for ob in objs:
            ev = ob.evaluated_get(dg)
            for c in ev.bound_box:
                w = ev.matrix_world @ Vector(c)
                for i in range(3):
                    lo[i] = min(lo[i], w[i])
                    hi[i] = max(hi[i], w[i])
    cam = bpy.data.objects.new("insert_cam", bpy.data.cameras.new("insert_cam"))
    sc.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cx, cy, cz = [(lo[i] + hi[i]) / 2 for i in range(3)]
    if view == "front":      # looking along +Y, X to the right
        bw, bh = hi[0] - lo[0], hi[2] - lo[2]
        cam.location = (cx, lo[1] - 10.0, cz)
        cam.rotation_euler = (1.5707963267948966, 0.0, 0.0)
    else:                    # side: looking along -X, +Y to the right
        bw, bh = hi[1] - lo[1], hi[2] - lo[2]
        cam.location = (hi[0] + 10.0, cy, cz)
        cam.rotation_euler = (1.5707963267948966, 0.0, 1.5707963267948966)
    rw, rh = sc.render.resolution_x, sc.render.resolution_y
    longer = float(max(rw, rh))
    # ortho_scale spans the longer image side; both extents must fit
    cam.data.ortho_scale = max(bw * longer / rw, bh * longer / rh) * (1.0 + margin)
    cam.data.clip_start, cam.data.clip_end = 0.1, 100.0
    sc.camera = cam
    return {"min": lo, "max": hi}


#: PNG chunks kept: pixels, and the colour description Blender writes (K3I measured the carrier with them).
#: Everything else is dropped: Blender writes the scene file path, the date and render times as text chunks.
PNG_SIGNATURE = bytes([137, 80, 78, 71, 13, 10, 26, 10])
KEEP_CHUNKS = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"cICP", b"iCCP", b"sRGB", b"gAMA", b"cHRM", b"pHYs"}


def scrub_png(path):
    """Rewrite a PNG without its text, EXIF and time chunks (no machine path, no date: the bytes are reproducible)."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != PNG_SIGNATURE:
        raise SystemExit(f"insert_export: {path} is not a PNG")
    out, off = [raw[:8]], 8
    while off < len(raw):
        n = int.from_bytes(raw[off:off + 4], "big")
        kind = raw[off + 4:off + 8]
        if kind in KEEP_CHUNKS:
            out.append(raw[off:off + 12 + n])
        off += 12 + n
    with open(path, "wb") as f:
        f.write(b"".join(out))


def _coverage(path):
    import numpy as np
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        a = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
        alpha = a.reshape(h, w, 4)[:, :, 3]
        on = alpha > 0.0
        n = int(on.sum())
        if n == 0:
            return {"alphaShare": 0.0, "bboxPx": None}
        ys, xs = np.nonzero(on)       # image rows are bottom-up in Blender
        y0, y1 = h - 1 - int(ys.max()), h - 1 - int(ys.min())
        return {"alphaShare": n / float(w * h), "bboxPx": [int(xs.min()), y0, int(xs.max()), y1]}
    finally:
        bpy.data.images.remove(img)


def render_insert(sc, out_dir, first, last, contract, note=None, extra=None, enforce=True):
    """Render scene frames first..last as f000.png ... and write insert.json. Returns the manifest.

    `enforce=False` is for the negative-control fixtures of the tests only (a scene that deviates on purpose): the
    manifest then reports the deviating values honestly."""
    if enforce:
        apply_contract(sc, contract)
        require_pinned(read_back(sc), contract)
    os.makedirs(out_dir, exist_ok=True)
    n = last - first + 1
    cov = []
    for i in range(n):
        sc.frame_set(first + i)
        path = os.path.join(out_dir, f"{contract['framePrefix']}{i:0{contract['frameDigits']}d}{contract['frameExtension']}")
        bpy.ops.render.render()
        bpy.data.images["Render Result"].save_render(path, scene=sc)
        scrub_png(path)
        cov.append(_coverage(path))
    read2 = read_back(sc)       # nothing may drift while rendering
    if enforce:
        require_pinned(read2, contract)
    shares = [c["alphaShare"] for c in cov]
    manifest = {
        "schema": contract["schema"],
        "fps": _fps(sc),
        "frames": n,
        "width": sc.render.resolution_x,
        "height": sc.render.resolution_y,
        "framePrefix": contract["framePrefix"],
        "frameDigits": contract["frameDigits"],
        "frameExtension": contract["frameExtension"],
        **read2,
        "blender": {"version": bpy.app.version_string, "buildDate": bpy.app.build_date.decode("ascii", "replace"),
                    "buildHash": bpy.app.build_hash.decode("ascii", "replace")},
        "coverage": {"perFrame": cov, "maxShare": max(shares), "meanShare": sum(shares) / len(shares)},
    }
    if note:
        manifest["note"] = note
    if extra:
        manifest["extra"] = extra
    write_manifest(os.path.join(out_dir, "insert.json"), manifest)
    return manifest


OPTIONS = {"out", "first", "last", "width", "height", "hide", "fit", "margin", "note"}
FLAGS = {"emission"}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opt, flg, i = {}, set(), 0
    while i < len(argv):
        a = argv[i]
        if not a.startswith("--"):
            raise SystemExit(f"insert_export: unexpected argument {a!r}")
        k = a[2:]
        if k in FLAGS:
            flg.add(k)
            i += 1
        else:
            if k not in OPTIONS:
                raise SystemExit(f"insert_export: unknown option --{k}")
            if i + 1 >= len(argv):
                raise SystemExit(f"insert_export: --{k} needs a value")
            opt[k] = argv[i + 1]
            i += 2
    return opt, flg


FIT_VIEWS = ("front", "side")


def _int_option(opt, key):
    try:
        return int(opt[key])
    except ValueError:
        raise SystemExit(f"insert_export: --{key} needs a whole number, got {opt[key]!r}") from None


def validate_options(opt, scene_first, scene_last):
    """Check the parsed options before any scene change; returns (first, last, margin).

    A usage mistake is a clear message and a stop, never a silent fallback: `--fit` takes `front` or `side` only (any
    other word used to frame the side view), `--last` must not be below `--first`, sizes are positive whole numbers,
    and `--margin` is a finite number >= 0."""
    first = _int_option(opt, "first") if "first" in opt else int(scene_first)
    last = _int_option(opt, "last") if "last" in opt else int(scene_last)
    if last < first:
        raise SystemExit(f"insert_export: --last {last} is below --first {first}; the range needs at least one frame")
    for key in ("width", "height"):
        if key in opt and _int_option(opt, key) <= 0:
            raise SystemExit(f"insert_export: --{key} must be a positive whole number, got {opt[key]!r}")
    if "fit" in opt and opt["fit"] not in FIT_VIEWS:
        raise SystemExit(f"insert_export: --fit must be one of {'|'.join(FIT_VIEWS)}, got {opt['fit']!r}")
    margin = 0.1
    if "margin" in opt:
        try:
            margin = float(opt["margin"])
        except ValueError:
            raise SystemExit(f"insert_export: --margin needs a number, got {opt['margin']!r}") from None
        if not (margin >= 0.0 and margin != float("inf")):
            raise SystemExit(f"insert_export: --margin must be a finite number >= 0, got {opt['margin']!r}")
    return first, last, margin


def main():
    opt, flg = _args()
    if "out" not in opt:
        raise SystemExit("usage: insert_export.py -- --out DIR [--first N --last M] [--width W --height H] "
                         "[--hide a,b] [--emission] [--fit front|side] [--margin 0.1] [--note TEXT]")
    contract = load_contract()
    sc = bpy.context.scene
    first, last, margin = validate_options(opt, sc.frame_start, sc.frame_end)
    if "width" in opt:
        sc.render.resolution_x = int(opt["width"])
    if "height" in opt:
        sc.render.resolution_y = int(opt["height"])
    for name in filter(None, opt.get("hide", "").split(",")):
        ob = bpy.data.objects.get(name)
        if ob is None:
            raise SystemExit(f"insert_export: --hide names no object: {name!r}")
        ob.hide_render = True
        ob.hide_viewport = True
    meshes = _visible_meshes()
    if "emission" in flg:
        _to_emission(meshes)
    if "fit" in opt:
        _fit_camera(sc, meshes, first, last, opt["fit"], margin)
    if sc.camera is None:
        raise SystemExit("insert_export: the scene has no camera (pass --fit front|side or add one)")
    m = render_insert(sc, opt["out"], first, last, contract, note=opt.get("note"))
    print("INSERT_OK", m["frames"], "frames", m["width"], "x", m["height"], "max coverage", round(m["coverage"]["maxShare"], 4))


if __name__ == "__main__":
    main()
