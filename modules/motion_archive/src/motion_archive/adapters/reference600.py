"""``Reference600`` files (``physanim-reference600`` npz, rev 1) as legacy records.

The format is documented in ``physanim/docs/REFERENCE600.md``; it is read here directly so the engine's archive
does not import the physanim package. The sample grid is exactly 600 Hz, so no resampling happens: ``t_tick =
round(t0 * 600) + k``. ``t0`` must lie on the grid. Events and metadata (stored as JSON text inside the npz) are
written to a scratch folder as JSON documents so AR16 can account for every leaf of them. The model file must
sit beside the file (``<stem>.model.xml`` or ``model.xml``)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from ..normalise import auto_key_map
from . import AdapterError, Candidate, LegacyRecord, MotionPart
from ._common import alias_of, find_model

FORMAT = "physanim-reference600"


class Reference600Adapter:
    name = "reference600"
    rules = None

    def __init__(self):
        self._root: Path | None = None
        self._tmp = tempfile.TemporaryDirectory(prefix="ma-ref600-")

    def scan(self, root: Path) -> list:
        self._root = Path(root)
        out = []
        for p in sorted(self._root.rglob("*.npz")):
            try:
                with np.load(p, allow_pickle=False) as z:
                    if "format" in z.files and str(z["format"]) == FORMAT:
                        out.append(Candidate(p.relative_to(self._root).as_posix(), "reference"))
            except Exception:                         # not an npz or unreadable: not a candidate of this adapter
                continue
        return out

    def load(self, c: Candidate) -> LegacyRecord:
        if self._root is None:
            raise AdapterError("scan must run before load")
        p = self._root / c.rel_path
        try:
            with np.load(p, allow_pickle=False) as z:
                if int(z["rev"]) != 1 or int(z["rate_hz"]) != 600:
                    raise AdapterError("unsupported Reference600 revision or rate")
                t0 = float(z["t0"])
                q, qv = z["q"], z["qvel"]
                cf, cn = z["contact_flags"], [str(s) for s in z["contact_names"]]
                events = json.loads(str(z["events_json"]))
                meta = json.loads(str(z["meta_json"]))
        except AdapterError:
            raise
        except (OSError, KeyError, ValueError):
            raise AdapterError("the Reference600 file cannot be read") from None
        x = t0 * 600
        if abs(x - round(x)) > 1e-6:
            raise AdapterError("t0 is not on the 600 Hz grid")
        n = q.shape[0]
        arrays = {"t_tick": int(round(x)) + np.arange(n, dtype=np.int64), "qpos": q, "qvel": qv,
                  "contact_flags": np.asarray(cf, bool), "contact_names": np.array(cn, dtype="<U32")}
        names = [str(s) for s in meta.get("joint_names", [])]
        if len(names) != q.shape[1] - 7:
            raise AdapterError("meta.joint_names does not list the hinges")
        stem = p.stem
        mdoc = {"meta": meta, "events": events, "t0": repr(t0)}
        mpath = Path(self._tmp.name) / (stem + ".meta.json")
        mpath.write_text(json.dumps(mdoc, sort_keys=True), encoding="utf-8")
        km = auto_key_map(mpath, mdoc, rules=self.rules, location="reference metadata")
        l0 = {"seed": {"entropy": None, "match": None, "spawn_key": []},
              "controller": {"name": "reference600", "params": {"source": str(meta.get("source", "unknown"))}},
              "sim": {"dt_ticks": 1, "substeps": None, "integrator": None, "solver_iterations": None},
              "synthetic": False}
        ev = [{"kind": e["kind"], "t_tick": int(round(float(e["t_sim"]) * 600)), "fields": {"frame_sub": int(e["frame_sub"])}}
              for e in events]
        return LegacyRecord(take_file=None, motions=[MotionPart("main", arrays, names)], l0=l0, events=ev,
                            originals=[p], key_map={mpath: km}, value_map={}, alias=alias_of(stem),
                            provenance={"source": "legacy"}, model_xml=find_model(p))
