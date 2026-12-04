"""Generate crates/mjbx-core/tests/golden/physanim_golden.json from the physanim Python reference.

Run (from the repository root, any Python with numpy):
    python modules/mjbx/tools/gen_golden.py

physanim functions used as the reference, imported from this checkout:
  physanim.clip.continuous_quats, physanim.reference.hemisphere_fix, physanim.reference.frame_sub_of,
  physanim.reference.Reference600.t (t0 + arange(n) / 600), physanim.spline.qmul.
log / exp / slerp / angle have no physanim function; they are written here with numpy from the textbook
formulas (arctan2 form) and are an independent check of the Rust code. The file records which is which.
Seeded, deterministic. The output is ASCII JSON; floats use Python repr (shortest round-trip).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "modules" / "physanim" / "src"))
from physanim.clip import continuous_quats  # noqa: E402
from physanim.reference import hemisphere_fix, frame_sub_of  # noqa: E402
from physanim.spline import qmul  # noqa: E402

OUT = ROOT / "modules" / "mjbx" / "crates" / "mjbx-core" / "tests" / "golden" / "physanim_golden.json"
rng = np.random.default_rng(20261129)


def rand_unit(n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def smooth_track(n, step):
    """A slowly turning unit-quaternion track (consecutive rotations differ by about `step` rad)."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.cumsum(rng.uniform(0.2, 1.0, n) * step)
    return np.column_stack([np.cos(ang / 2)] + [np.sin(ang / 2) * a for a in axis])


def flip_some(q, p):
    q = q.copy()
    m = rng.random(len(q)) < p
    q[m] *= -1
    return q


def lst(a):
    return np.asarray(a, dtype=np.float64).tolist()


cases = {}
# --- continuous_quats / hemisphere_fix: sign-only operations, compared exactly
tracks = []
for n, step, p in [(2, 0.5, 0.5), (50, 0.05, 0.3), (199, 0.03, 0.2), (300, 0.9, 0.5), (64, 2.9, 0.5)]:
    base = smooth_track(n, step)
    tracks.append(flip_some(base, p))
tracks.append(rand_unit(100))                                   # unrelated rotations
# special leads: w == 0 first sample, zeros, negative zero
sp = np.array([[0.0, -0.6, 0.0, 0.8], [0.0, 0.6, 0.0, -0.8], [0.0, 0.0, -1.0, 0.0], [-0.5, 0.5, 0.5, 0.5],
               [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
tracks.append(sp)
tracks.append(np.array([[-0.0, -0.0, -0.0, -1.0], [0.0, 0.0, 1.0, 0.0]]))
# the D1 flip scenario: axis (0.3, 0.5, 0.8), 200 keys, sign flipped on every 17th starting at 8
n = 200
th = np.sin(np.arange(n) / 40.0 * 2 * np.pi) * np.radians(120)
ax = np.array([0.3, 0.5, 0.8])
ax /= np.linalg.norm(ax)
d1 = np.column_stack([np.cos(th / 2)] + [np.sin(th / 2) * a for a in ax])
d1_flip = d1.copy()
d1_flip[np.arange(n) % 17 == 8] *= -1
tracks.append(d1_flip)
cases["tracks"] = [
    {"input": lst(t), "continuous": lst(continuous_quats(t)), "hemisphere_fix": lst(hemisphere_fix(t))}
    for t in tracks
]
cases["d1_scenario"] = {"unflipped": lst(d1), "flipped": lst(d1_flip)}

# --- frame_sub_of
ts = [0.0, 1.0 / 600, 2.0 / 600 - 1e-9, 0.5, 0.5 + 1e-7, 1.0 / 30, 2.0 / 30, 1001 / 30000, 25 * 1001 / 30000,
      10.0 - 1e-6, -0.5, -0.5 + 1.0 / 600, 3.14159]
t0s = [0.0, -0.5, 0.25]
cases["frame_sub"] = [{"t_sim": t, "t0": t0, "frame_sub": int(frame_sub_of(t, t0))} for t0 in t0s for t in ts]
cases["grid_t"] = [{"t0": t0, "n": 40, "t": lst(t0 + np.arange(40) / 600)} for t0 in (0.0, -0.5, 0.123456789)]

# --- quaternion product (physanim.spline.qmul, row-wise)
a, b = rand_unit(40), rand_unit(40)
cases["qmul"] = {"a": lst(a), "b": lst(b), "ab": lst(qmul(a, b))}


# --- log / exp / angle / slerp: numpy reference
def np_log(q):
    q = np.where(q[:, :1] < 0, -q, q)
    v = q[:, 1:]
    n = np.linalg.norm(v, axis=1)
    f = np.where(n > 0, np.arctan2(n, q[:, 0]) / np.where(n > 0, n, 1), 0.0)
    return v * f[:, None]


def np_exp(v):
    n = np.linalg.norm(v, axis=1)
    f = np.where(n > 0, np.sin(n) / np.where(n > 0, n, 1), 1.0)
    return np.column_stack([np.cos(n), v * f[:, None]])


def np_angle(a, b):
    d = np.einsum("ij,ij->i", a, b)
    b = np.where(d[:, None] < 0, -b, b)
    return 4.0 * np.arctan2(np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1))


def np_slerp(a, b, t):
    d = np.einsum("ij,ij->i", a, b)
    b = np.where(d[:, None] < 0, -b, b)
    phi = 2.0 * np.arctan2(np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1))
    s = np.sin(phi)
    ca = np.sin((1 - t) * phi) / s
    cb = np.sin(t * phi) / s
    return ca[:, None] * a + cb[:, None] * b


q = rand_unit(60)
# near identity and near pi rotations
q = np.vstack([q, np.array([[1.0, 0, 0, 0], [0.0, 1.0, 0, 0], [1e-9 ** 0.5, 0.6, 0.0, 0.8]]) / 1.0])
q = q / np.linalg.norm(q, axis=1, keepdims=True)
cases["log"] = {"q": lst(q), "log": lst(np_log(q))}
v = rng.uniform(-1.5, 1.5, size=(60, 3))
cases["exp"] = {"v": lst(v), "q": lst(np_exp(v))}
a, b = rand_unit(60), rand_unit(60)
tt = rng.uniform(0, 1, 60)
cases["angle"] = {"a": lst(a), "b": lst(b), "angle": lst(np_angle(a, b))}
cases["slerp"] = {"a": lst(a), "b": lst(b), "t": lst(tt), "q": lst(np_slerp(a, b, tt))}

try:
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
except OSError:
    sha = "unknown"
doc = {"format": "mjbx-core-golden", "rev": 1, "numpy": np.__version__,
       "physanim_functions": ["physanim.clip.continuous_quats", "physanim.reference.hemisphere_fix",
                              "physanim.reference.frame_sub_of", "Reference600.t formula", "physanim.spline.qmul"],
       "numpy_reference": ["log", "exp", "angle", "slerp"], "repo_head_when_generated": sha, "cases": cases}


def keep_head_when_unchanged(path, d):
    """Regeneration must be idempotent: `repo_head_when_generated` moves with every commit, so when the file on
    disk has the same content apart from that field, keep its recorded head instead of the current one."""
    try:
        old = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return d
    if isinstance(old, dict) and {**old, "repo_head_when_generated": None} == {**d, "repo_head_when_generated": None}:
        return {**d, "repo_head_when_generated": old["repo_head_when_generated"]}
    return d


def write(path, d):
    d = keep_head_when_unchanged(path, d)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(d, indent=None, separators=(",", ":"), ensure_ascii=True) + "\n"
    path.write_text(text, encoding="ascii", newline="\n")
    print("wrote", path, path.stat().st_size, "bytes")


def small(c):
    """A cut-down copy for Miri (the interpreter is about 1000 times slower): short tracks, few rows."""
    out = dict(c)
    out["tracks"] = [t for t in c["tracks"] if len(t["input"]) <= 64]
    out["frame_sub"] = c["frame_sub"][:14]
    for k in ("qmul", "log", "exp", "angle", "slerp"):
        out[k] = {kk: vv[:6] for kk, vv in c[k].items()}
    return out


write(OUT, doc)
write(OUT.with_name("physanim_golden_small.json"), {**doc, "cases": small(cases)})
