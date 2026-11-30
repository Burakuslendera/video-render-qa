"""Interoperability and measurement script for `mjbx-io` (package D2).

What it proves against NumPy, `zipfile`, the physanim clip code and the repository's `gate-result/1`
validator (all independent of the Rust code):

1. a rev 1 clip written by NumPy and `physanim.clip.save_clip` is read, upgraded to rev 2 and written;
2. NumPy loads the written file (no pickles) and every array is bit-identical to the input except whole
   quaternion sign flips;
3. every `.npy` member is byte-identical to what `numpy.lib.format` writes for the same array;
4. the canonical content hash of `mjbx inspect` equals the hash computed here from NumPy arrays;
5. NumPy -> mjbx -> NumPy -> mjbx round trip: the content hash is identical at every hop and the second
   mjbx write is byte-identical to the first;
6. the stdlib `zipfile` reads the output, entries are stored with the fixed time stamp;
7. `physanim.clip.load_clip` and `physanim.clip.validate` accept the rev 2 output (the format is additive);
8. the output of `mjbx verify` and `mjbx selftest` passes `render_qa.gates.loads` and its exit code equals
   `render_qa.gates.exit_code`;
9. optional: timings and sizes on a real 600 Hz record (`--rec`).

Run with `python -I` (NumPy needed):

    python -I tools/npz_interop.py --mjbx <path to mjbx.exe> --work <empty dir> [--rec rec.npz --label A --model model.xml]

It prints one JSON object with the measured numbers and exits 1 if any check fails.
"""
import argparse
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import time
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "modules", "physanim", "src"))
sys.path.insert(0, os.path.join(ROOT, "python", "src"))

from physanim import clip as pclip  # noqa: E402
from render_qa import gates  # noqa: E402

CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    return ok


def content_sha(arrays):
    """The canonical content hash of `mjbx_io::npz::content_sha256`."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.asarray(arrays[name], order="C")
        h.update(struct.pack("<I", len(name)) + name.encode())
        d = a.dtype.str if a.dtype.kind != "b" else "|b1"
        h.update(struct.pack("<I", len(d)) + d.encode())
        h.update(struct.pack("<I", a.ndim))
        for s in a.shape:
            h.update(struct.pack("<Q", s))
        raw = a.tobytes()
        h.update(struct.pack("<Q", len(raw)) + raw)
    return h.hexdigest()


def run(exe, args, cwd):
    t0 = time.perf_counter()
    p = subprocess.run([exe] + args, cwd=cwd, capture_output=True)
    return p, time.perf_counter() - t0


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def npy_bytes(a):
    b = io.BytesIO()
    np.lib.format.write_array(b, np.asarray(a, order="C"), version=(1, 0), allow_pickle=False)
    return b.getvalue()


def sign_only(key, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if key == "root_quat":
        cols = slice(0, 4)
    elif key == "qpos":
        cols = slice(3, 7)
    else:
        return False
    for i in range(len(a)):
        if a[i].tobytes() == b[i].tobytes():
            continue
        rest = np.concatenate([a[i][:cols.start], a[i][cols.stop:]]).tobytes() == np.concatenate([b[i][:cols.start], b[i][cols.stop:]]).tobytes()
        if not (rest and (-a[i][cols]).tobytes() == b[i][cols].tobytes()):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjbx", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--rec")
    ap.add_argument("--label", default="A")
    ap.add_argument("--model")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    if os.listdir(a.work):
        sys.exit("--work must be an empty directory")
    exe, w = a.mjbx, a.work
    out = {}

    # ---- a rev 1 clip with quaternion sign changes, written by NumPy + physanim
    n, fps = 90, 30.0
    ang = np.linspace(0.0, 5.0, n)
    quat = np.stack([np.cos(ang / 2), np.zeros(n), np.zeros(n), np.sin(ang / 2)], axis=1)
    quat[7::9] *= -1.0
    pos = np.stack([0.01 * np.arange(n), 0.02 * np.sin(ang), 0.9 + 0 * ang], axis=1)
    names = ["elbow", "hip", "knee"]
    joints = {k: 0.3 * np.sin(ang * (i + 1)) for i, k in enumerate(names)}
    qpos = np.concatenate([pos, quat, np.stack([joints[k] for k in names], axis=1)], axis=1)
    clip = pclip.make_clip(fps, pos, quat, joints, foot_contact_left=np.arange(n) % 30 < 15, foot_contact_right=np.arange(n) % 30 >= 15,
                           contact_frame=40, site_pos=[0.1, 0.2, 0.3], qpos=qpos, joint_names=np.array(names))
    in_npz = os.path.join(w, "in.npz")
    pclip.save_clip(in_npz, clip, {"site": "tip"})
    in_arrays = load(in_npz)
    flips_in = int(sum(1 for i in range(1, n) if quat[i] @ quat[i - 1] < 0))

    p, t_up = run(exe, ["upgrade", in_npz, os.path.join(w, "out.npz")], w)
    check("upgrade exits 0", p.returncode == 0, p.stderr.decode()[:200])
    rep = json.loads(p.stdout)
    out_npz = os.path.join(w, "out.npz")
    out_arrays = load(out_npz)
    check("same set of arrays", sorted(in_arrays) == sorted(out_arrays), [sorted(set(in_arrays) ^ set(out_arrays))])
    bad = [k for k in in_arrays if in_arrays[k].dtype != out_arrays[k].dtype or in_arrays[k].shape != out_arrays[k].shape]
    check("dtypes and shapes unchanged", not bad, bad)
    diff = [k for k in in_arrays if in_arrays[k].tobytes() != out_arrays[k].tobytes() and not sign_only(k, in_arrays[k], out_arrays[k])]
    check("every array bit-identical except whole-quaternion sign flips", not diff, diff)
    changed = [k for k in in_arrays if in_arrays[k].tobytes() != out_arrays[k].tobytes()]
    check("only root_quat and qpos changed", sorted(changed) == ["qpos", "root_quat"], changed)
    check("output quaternion track is sign-continuous", all(out_arrays["root_quat"][i] @ out_arrays["root_quat"][i - 1] >= 0 for i in range(1, n)))
    check("flips reported equals frames changed", rep["quat_flips"] == int(sum(1 for i in range(n) if in_arrays["root_quat"][i].tobytes() != out_arrays["root_quat"][i].tobytes())), rep["quat_flips"])
    out["flips_reported"] = rep["quat_flips"]
    out["sign_transitions_in_input"] = flips_in

    # ---- npy members byte-identical to NumPy's own writer
    with zipfile.ZipFile(out_npz) as z:
        bad_members = []
        for info in z.infolist():
            key = info.filename[:-4]
            if z.read(info.filename) != npy_bytes(out_arrays[key]):
                bad_members.append(key)
        check("each .npy member equals numpy.lib.format output byte for byte", not bad_members, bad_members)
        check("zipfile.testzip finds no bad member", z.testzip() is None)
        check("all members stored with the 1980-01-01 time stamp", all(i.compress_type == 0 and i.date_time == (1980, 1, 1, 0, 0, 0) for i in z.infolist()))
        check("members sorted by name", [i.filename for i in z.infolist()] == sorted(i.filename for i in z.infolist()))

    # ---- content hash agrees across languages
    p, _ = run(exe, ["inspect", in_npz], w)
    ins = json.loads(p.stdout)
    check("content hash of the rev 1 file: rust == python", ins["content_sha256"] == content_sha(in_arrays), ins["content_sha256"])
    p, _ = run(exe, ["inspect", out_npz], w)
    ins2 = json.loads(p.stdout)
    check("content hash of the rev 2 file: rust == python", ins2["content_sha256"] == content_sha(out_arrays), ins2["content_sha256"])
    out["content_sha_rev1"], out["content_sha_rev2"] = ins["content_sha256"], ins2["content_sha256"]

    # ---- NumPy -> mjbx -> NumPy -> mjbx
    np.savez(os.path.join(w, "hop_numpy.npz"), **dict(sorted(out_arrays.items())))
    np.savez_compressed(os.path.join(w, "hop_deflate.npz"), **dict(sorted(out_arrays.items())))
    for f in ("hop_numpy", "hop_deflate"):
        with open(os.path.join(w, "out.json"), "rb") as src, open(os.path.join(w, f + ".json"), "wb") as dst:
            dst.write(src.read())
    hashes = [ins2["content_sha256"]]
    for f in ("hop_numpy", "hop_deflate"):
        p, _ = run(exe, ["inspect", os.path.join(w, f + ".npz")], w)
        hashes.append(json.loads(p.stdout)["content_sha256"])
    check("content hash identical across mjbx-write, numpy savez, numpy savez_compressed", len(set(hashes)) == 1, hashes)
    for f in ("hop_numpy", "hop_deflate"):
        p, _ = run(exe, ["upgrade", os.path.join(w, f + ".npz"), os.path.join(w, f + "_again.npz")], w)
        check(f"mjbx rewrite of {f} is byte-identical to the first mjbx output", p.returncode == 0 and sha_file(os.path.join(w, f + "_again.npz")) == sha_file(out_npz), p.stderr.decode()[:200])
        check(f"sidecar rewrite of {f} is byte-identical", sha_file(os.path.join(w, f + "_again.json")) == sha_file(os.path.join(w, "out.json")))
    out["npz_sha256"] = sha_file(out_npz)

    # ---- physanim reads the rev 2 output
    loaded = pclip.load_clip(out_npz)
    problems = pclip.validate(pclip.arrays_of(loaded))
    check("physanim.clip.validate accepts the rev 2 file", problems == [], problems)
    meta = json.load(open(os.path.join(w, "out.json"), encoding="utf-8"))
    check("sidecar is rev 2, ASCII, sorted keys", meta["rev"] == 2 and list(meta) == sorted(meta) and open(os.path.join(w, "out.json"), "rb").read().isascii())

    # ---- gate-result/1 from the repository validator
    for cmd, argv in (("verify", ["verify", out_npz]), ("verify_rev1", ["verify", in_npz]), ("verify_nosidecar", ["verify", out_npz, "--no-sidecar"]), ("selftest", ["selftest"])):
        p, _ = run(exe, argv, w)
        try:
            doc = gates.loads(p.stdout.decode("utf-8"))
            ok = True
            why = None
        except Exception as e:  # noqa: BLE001
            doc, ok, why = None, False, repr(e)
        check(f"{cmd}: output passes render_qa.gates.loads", ok, why)
        if doc is not None:
            check(f"{cmd}: process exit code == gates.exit_code", p.returncode == gates.exit_code(doc), [p.returncode, gates.exit_code(doc), gates.overall(doc)])
            out[f"{cmd}_overall"] = gates.overall(doc)
            out[f"{cmd}_exit"] = p.returncode

    # ---- a NumPy-written pickled array is refused
    np.savez(os.path.join(w, "pickled.npz"), good=np.arange(3.0), bad=np.array([{"a": 1}], dtype=object))
    p, _ = run(exe, ["inspect", os.path.join(w, "pickled.npz")], w)
    check("a pickled object array is refused (exit 1)", p.returncode == 1 and b"object" in p.stdout, p.stdout.decode()[:160])

    # ---- real record, optional
    if a.rec:
        rec = os.path.abspath(a.rec)
        args = ["import-rec", "--rec", rec, "--label", a.label, "--foot-flags", "none", "--stride", "20", "--out", os.path.join(w, "real30.npz")]
        args += ["--model", a.model] if a.model else []
        p, t30 = run(exe, args, w)
        check("import-rec (stride 20) exits 0", p.returncode == 0, p.stderr.decode()[:300])
        if p.returncode == 0:
            out["import_rec_30hz"] = json.loads(p.stdout)
            out["import_rec_30hz_seconds"] = round(t30, 3)
            p, tv = run(exe, ["verify", os.path.join(w, "real30.npz")], w)
            check("verify of the imported 30 Hz clip exits 0", p.returncode == 0, p.stdout.decode()[:400])
            full = ["import-rec", "--rec", rec, "--label", a.label, "--foot-flags", "none", "--out", os.path.join(w, "real600.npz")] + (["--model", a.model] if a.model else [])
            p, t600 = run(exe, full, w)
            check("import-rec (stride 1, 600 Hz) exits 0", p.returncode == 0, p.stderr.decode()[:300])
            if p.returncode == 0:
                out["import_rec_600hz"] = json.loads(p.stdout)
                out["import_rec_600hz_seconds"] = round(t600, 3)
                out["real600_bytes"] = os.path.getsize(os.path.join(w, "real600.npz"))
                p, tv = run(exe, ["verify", os.path.join(w, "real600.npz")], w)
                out["verify_real600_seconds"] = round(tv, 3)
                out["verify_real600_exit"] = p.returncode
                check("verify of the imported 600 Hz clip exits 0", p.returncode == 0, p.stdout.decode()[:400])
                z = load(os.path.join(w, "real600.npz"))
                src = load(rec)
                q = src["qpos_" + a.label]
                check("real record: root_pos is the record's qpos[:, :3], bit for bit", z["root_pos"].tobytes() == np.ascontiguousarray(q[:, :3]).tobytes())
                check("real record: hinge arrays equal the record's columns", all(z[f"q_{nm}"].tobytes() == np.ascontiguousarray(q[:, 7 + i]).tobytes() for i, nm in enumerate(load_names(os.path.join(w, "real600.npz")))))
                hs = []
                for k in range(3):
                    f = os.path.join(w, f"real600_{k}.npz")
                    run(exe, [f if x == os.path.join(w, "real600.npz") else x for x in full], w)
                    hs.append(sha_file(f))
                check("real record: three imports are byte-identical", len(set(hs + [sha_file(os.path.join(w, 'real600.npz'))])) == 1, hs)
                np.savez(os.path.join(w, "real600_np.npz"), **dict(sorted(z.items())))
                p, _ = run(exe, ["inspect", os.path.join(w, "real600_np.npz"), "--no-sidecar"], w)
                p2, _ = run(exe, ["inspect", os.path.join(w, "real600.npz")], w)
                check("real record: content hash survives a NumPy round trip", json.loads(p.stdout)["content_sha256"] == json.loads(p2.stdout)["content_sha256"] == content_sha(z))
                out["real600_content_sha"] = json.loads(p2.stdout)["content_sha256"]

    out["checks"] = CHECKS
    out["failed"] = [c["check"] for c in CHECKS if not c["ok"]]
    out["passed"] = sum(1 for c in CHECKS if c["ok"])
    print(json.dumps(out, indent=1, sort_keys=True))
    sys.exit(1 if out["failed"] else 0)


def load_names(npz):
    with np.load(npz, allow_pickle=False) as z:
        return [str(x) for x in z["joint_names"]]


if __name__ == "__main__":
    main()
