import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, scipy, platform
import ref_default_probe as P
d = P.dense()
ref = np.load(Path(__file__).parent / "golden" / "ref_default_dense.npz")
print("DIAG", platform.platform(), "numpy", np.__version__, "scipy", scipy.__version__)
try:
    np.show_config()
except Exception as e:
    print(e)
for k in ("ts", "q", "v", "a", "key_index"):
    x, r = np.asarray(getattr(d, k)), ref[k]
    diff = np.abs(x - r)
    scale = np.maximum(np.abs(r), 1e-300)
    print("DIAG", k, "bit_equal", bool((x == r).all()), "n_diff", int((x != r).sum()), "of", x.size,
          "max_abs", float(diff.max()), "max_rel", float((diff / scale).max()),
          "max_abs_ref", float(np.abs(r).max()), "max_abs_over_scale", float(diff.max() / max(np.abs(r).max(), 1e-300)))
print("DIAG report", json.dumps(P.report(), sort_keys=True, default=str))
print("DIAG hashes", json.dumps(P.probe()))
