"""``physanim-clip`` rev 1 files (``<name>.npz`` + ``<name>.json``) as legacy records.

Samples keep their own frame grid: ``t_tick = round(t * 600)`` and the frame rate must divide 600 (a clip at a rate
that does not is an adapter error, because placing it on the grid would be resampling). ``qvel`` is the central
difference of the keys (rev 1 stores none); L0 says so. A sidecar with ``type == "reference"`` is a ``reference``
candidate, anything else a ``motion``. The model file must sit beside the clip (``<stem>.model.xml`` or
``model.xml``)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..l1 import fix_quaternion_hemisphere
from ..normalise import auto_key_map
from . import AdapterError, Candidate, LegacyRecord, MotionPart
from ._common import alias_of, find_model, qvel_from_keys, ticks_of


class PhysanimClipAdapter:
    name = "physanim-clip"
    rules = None                                      # set by the importer so lint-failing strings are redacted

    def __init__(self):
        self._root: Path | None = None

    def scan(self, root: Path) -> list:
        self._root = Path(root)
        out = []
        for p in sorted(self._root.rglob("*.npz")):
            js = p.with_suffix(".json")
            if not js.is_file():
                continue
            try:
                meta = json.loads(js.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(meta, dict) and meta.get("format") == "physanim-clip":
                kind = "reference" if meta.get("type") == "reference" else "motion"
                out.append(Candidate(p.relative_to(self._root).as_posix(), kind))
        return out

    def load(self, c: Candidate) -> LegacyRecord:
        if self._root is None:
            raise AdapterError("scan must run before load")
        npz = self._root / c.rel_path
        js = npz.with_suffix(".json")
        try:
            meta = json.loads(js.read_text(encoding="utf-8-sig"))
            with np.load(npz, allow_pickle=False) as z:
                clip = {k: z[k] for k in z.files}
        except (OSError, ValueError):
            raise AdapterError("the clip or its sidecar cannot be read") from None
        for k in ("fps", "t", "root_pos", "root_quat"):
            if k not in clip:
                raise AdapterError("the clip lacks a required array")
        t = np.asarray(clip["t"], dtype=np.float64)
        names = self._joint_names(clip, meta)
        n = len(t)
        shapes_ok = (t.ndim == 1 and n >= 2 and clip["root_pos"].shape == (n, 3) and clip["root_quat"].shape == (n, 4)
                     and all(np.asarray(clip["q_" + nm]).shape == (n,) for nm in names))
        if not shapes_ok:
            raise AdapterError("the clip arrays do not have matching lengths")
        qpos = np.zeros((n, 7 + len(names)))
        qpos[:, 0:3] = clip["root_pos"]
        qpos[:, 3:7] = clip["root_quat"]
        for i, nm in enumerate(names):
            qpos[:, 7 + i] = clip["q_" + nm]
        qpos, _flips = fix_quaternion_hemisphere(qpos)
        qvel = qvel_from_keys(qpos, t)
        arrays = {"t_tick": ticks_of(t), "qpos": qpos, "qvel": qvel}
        if "foot_contact_right" in clip and "foot_contact_left" in clip:
            arrays["contact_flags"] = np.stack([np.asarray(clip["foot_contact_right"], bool),
                                                np.asarray(clip["foot_contact_left"], bool)], axis=1)
            arrays["contact_names"] = np.array(["foot_right", "foot_left"], dtype="<U32")
        fps = int(round(float(clip["fps"])))
        l0 = {"seed": {"entropy": None, "match": None, "spawn_key": []},
              "controller": {"name": "physanim-clip-keys", "params": {"fps": str(fps), "qvel": "central-difference-of-keys"}},
              "sim": {"dt_ticks": 600 // fps if fps and 600 % fps == 0 else None, "substeps": None,
                      "integrator": None, "solver_iterations": None},
              "synthetic": False}
        km = auto_key_map(js, meta, rules=self.rules, location="sidecar")
        prov = {"source": "legacy", "tool_notes": {"qvel": "central difference of the stored keys"}}
        return LegacyRecord(take_file=None, motions=[MotionPart("main", arrays, list(names))], l0=l0, events=[],
                            originals=[npz, js], key_map={js: km}, value_map={}, alias=alias_of(npz.stem),
                            provenance=prov, model_xml=find_model(npz))

    @staticmethod
    def _joint_names(clip, meta) -> list:
        joints = meta.get("joints")
        if isinstance(joints, dict) and joints and all(isinstance(v, dict) and "qposadr" in v for v in joints.values()):
            names = [k for k, _ in sorted(joints.items(), key=lambda kv: kv[1]["qposadr"])]
        elif isinstance(joints, list) and joints and all(isinstance(x, str) for x in joints):
            names = list(joints)
        elif "joint_names" in clip:
            names = [str(x) for x in clip["joint_names"]]
        else:
            names = sorted(k[2:] for k in clip if k.startswith("q_"))
        if not names or any(("q_" + nm) not in clip for nm in names):
            raise AdapterError("the joint list does not match the q_<joint> arrays")
        return names
