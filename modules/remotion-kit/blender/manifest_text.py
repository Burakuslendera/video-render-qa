"""manifest_text: the one text layout of insert.json (pure Python, no Blender import).

The file is written with LF line ends on every platform (its sha256 is recorded in a provenance table, and the
repository stores text with LF) and with one line per frame in `coverage.perFrame`, so a long insert stays a short file.
The JSON content is the same as `json.dump(m, indent=1)`.
"""
import json

_ROWS = "@@PER_FRAME_ROWS@@"


def dumps_manifest(m):
    cov = m.get("coverage")
    rows = None
    if isinstance(cov, dict) and isinstance(cov.get("perFrame"), list) and cov["perFrame"]:
        rows = cov["perFrame"]
        m = {**m, "coverage": {**cov, "perFrame": _ROWS}}
    text = json.dumps(m, indent=1)
    if rows is not None:
        body = ",\n".join("   " + json.dumps(r) for r in rows)
        text = text.replace(json.dumps(_ROWS), "[\n" + body + "\n  ]")
    return text + "\n"


def write_manifest(path, m):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps_manifest(m))
