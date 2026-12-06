"""make_fixture: the unit fixture of the Insert3D tests, built in code (no .blend). Run through blender-run:

    blender-run -- --python make_fixture.py -- --out DIR [--frames 48] [--size 256] [--agx]

A 256x256 clip (default 48 frames, 30 fps) with a frame-index code (8 black or white blocks, bit i of the frame
number, bit 0 at the left), a constant colour patch (sRGB 200, 100, 50: an emission shader, no light, the linear value
written in code), a moving disc with an anti-aliased edge, a sharp triangle and a transparent background. It is rendered
through insert_export.render_insert, so the manifest is the one the contract produces.

`--agx` renders the same scene with the AgX view transform and writes an honest manifest: the negative control of the
colour test (a tone-mapped look must land outside the patch tolerance). Use few frames with it.
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import insert_export as ie  # noqa: E402

PATCH = (200, 100, 50)
DISC = (255, 64, 0)


def s2l(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def build(size, frames):
    sc = bpy.context.scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    W = H = size
    k = size / 256.0
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.fps, sc.render.fps_base = 30, 1.0
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = float(max(W, H))      # 1 unit = 1 pixel
    cam.location = (0, 0, 10)
    sc.camera = cam

    def mat(name, rgb):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs[0], out.inputs[0])
        em.inputs["Strength"].default_value = 1.0
        em.inputs["Color"].default_value = (*[s2l(c) for c in rgb], 1.0)
        return m, em

    def rect(name, px, py, w, h, m):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(px + w / 2 - W / 2, H / 2 - (py + h / 2), 0.0))
        ob = bpy.context.object
        ob.name = name
        ob.scale = (w, h, 1)
        ob.data.materials.append(m)

    bit_em = []
    for i in range(8):
        m, em = mat(f"bit{i}", (0, 0, 0))
        rect(f"bit{i}", (16 + i * 28) * k, 8 * k, 24 * k, 24 * k, m)
        bit_em.append(em)
    m, _ = mat("patch", PATCH)
    rect("patch", 16 * k, 180 * k, 64 * k, 64 * k, m)
    m, _ = mat("disc", DISC)
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=30 * k, fill_type="NGON", location=(0, 0, 1))
    disc = bpy.context.object
    disc.data.materials.append(m)
    bpy.ops.mesh.primitive_circle_add(vertices=3, radius=40 * k, fill_type="NGON",
                                      location=(188 * k - W / 2, H / 2 - 198 * k, 1))
    bpy.context.object.data.materials.append(m)

    def at_frame(scene, depsgraph=None):
        f = scene.frame_current - scene.frame_start
        for i, em in enumerate(bit_em):
            v = 1.0 if (f >> i) & 1 else 0.0
            em.inputs["Color"].default_value = (v, v, v, 1.0)
        cx = (60 + 136 * f / max(frames - 1, 1)) * k
        disc.location = (cx - W / 2, H / 2 - 110 * k, 1)

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(at_frame)
    sc.frame_start, sc.frame_end = 0, frames - 1
    return sc


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    opt = dict(zip(argv[0::2], argv[1::2])) if "--agx" not in argv else None
    if opt is None:
        argv = [a for a in argv if a != "--agx"]
        opt = dict(zip(argv[0::2], argv[1::2]))
        agx = True
    else:
        agx = False
    out = opt["--out"]
    frames, size = int(opt.get("--frames", 48)), int(opt.get("--size", 256))
    contract = ie.load_contract()
    sc = build(size, frames)
    ie.apply_contract(sc, contract)
    if agx:
        sc.view_settings.view_transform = "AgX"
    m = ie.render_insert(sc, out, 0, frames - 1, contract, note="unit fixture" + (" (AgX control)" if agx else ""),
                         enforce=not agx)
    print("FIXTURE_OK", m["frames"], m["viewTransform"])


if __name__ == "__main__":
    main()
