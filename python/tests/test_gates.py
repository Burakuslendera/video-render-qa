"""gate-result/1: validator fixtures, audit Report mapping, legacy status handling."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from render_qa import gates

# Legacy verdict words, as unicode escapes (the repository accepts ASCII text only).
LEGACY_PASS = "GE\u00c7T\u0130"
LEGACY_FAIL = "KALDI"
LEGACY_NOTM = "\u00d6L\u00c7\u00dcLMED\u0130"


def good() -> dict:
    return {"schema": "gate-result/1", "tool": "mjbx check", "tool_version": "0.1.0",
            "inputs": {"clip.npz": "ab" * 32},
            "gates": [{"id": "X03", "name": "model digest matches", "status": "FAIL", "value": 1.0e-6,
                       "threshold": "<= 1e-9", "lesson": "R7,B12", "detail": {}}]}


def _mut(fn):
    d = good()
    fn(d)
    return d


def _minimal(d):
    d["gates"][0] = {"id": "X03", "name": "n", "status": "PASS"}


VALID = {
    "full_row": good(),
    "no_gates": _mut(lambda d: d.update(gates=[])),
    "no_inputs": _mut(lambda d: d.update(inputs={})),
    "optional_keys_absent": _mut(_minimal),
    "all_statuses": _mut(lambda d: d.update(gates=[
        {"id": f"S{i + 1:02d}", "name": s.lower(), "status": s} for i, s in enumerate(gates.STATUSES)])),
    "structured_value": _mut(lambda d: d["gates"][0].update(value={"p95": 1.5, "frames": [3, 7]})),
}

INVALID = {
    "wrong_schema": (_mut(lambda d: d.update(schema="gate-result/2")), "schema must be"),
    "missing_tool": (_mut(lambda d: d.pop("tool")), "tool must be"),
    "unknown_status": (_mut(lambda d: d["gates"][0].update(status="PASSED")), "status"),
    "bad_id": (_mut(lambda d: d["gates"][0].update(id="gate-3")), "does not match"),
    "duplicate_id": (_mut(lambda d: d["gates"].append(copy.deepcopy(d["gates"][0]))), "duplicate id"),
    "nan_value": (_mut(lambda d: d["gates"][0].update(value=float("nan"))), "non-finite"),
    "numeric_threshold": (_mut(lambda d: d["gates"][0].update(threshold=0.1)), "threshold must be"),
    "unknown_gate_key": (_mut(lambda d: d["gates"][0].update(rule="x")), "unknown key"),
    "gates_not_list": (_mut(lambda d: d.update(gates={})), "gates must be an array"),
    "legacy_status_not_writable": (_mut(lambda d: d["gates"][0].update(status=LEGACY_PASS)), "status"),
}


@pytest.mark.parametrize("name", sorted(VALID))
def test_valid_documents(name):
    assert gates.validation_errors(VALID[name]) == []
    gates.loads(gates.dumps(VALID[name]))


@pytest.mark.parametrize("name", sorted(INVALID))
def test_invalid_documents(name):
    doc, fragment = INVALID[name]
    errs = gates.validation_errors(doc)
    assert errs and any(fragment in e for e in errs), errs
    with pytest.raises(gates.GateError):
        gates.dumps(doc)


def test_fixture_count():
    assert len(VALID) + len(INVALID) >= 10


def test_writer_is_ascii_and_english(tmp_path):
    p = tmp_path / "r.json"
    gates.write(p, good())
    raw = p.read_bytes()
    raw.decode("ascii")
    assert json.loads(raw)["gates"][0]["status"] == "FAIL"
    assert not (tmp_path / "r.json.tmp").exists()


def test_legacy_values_are_read_not_written():
    doc = good()
    doc["gates"] = [
        {"id": "C01", "name": "a", "status": LEGACY_PASS},
        {"id": "C02", "name": "b", "status": LEGACY_FAIL},
        {"id": "C03", "name": "c", "status": LEGACY_NOTM},
    ]
    with pytest.raises(gates.GateError):
        gates.dumps(doc)                      # the writer refuses legacy values
    back = gates.loads(json.dumps(doc))       # the reader maps an old producer's file
    assert [g["status"] for g in back["gates"]] == ["PASS", "FAIL", "NOTM"]
    gates.dumps(back).encode("ascii")         # and what is written is English
    assert LEGACY_FAIL not in gates.dumps(back)
    for word in (LEGACY_PASS, LEGACY_FAIL, LEGACY_NOTM):
        assert gates.normalize_status(word) in gates.STATUSES
    with pytest.raises(gates.GateError):
        gates.normalize_status("maybe")


def test_loads_rejects_bad_json_and_nan():
    with pytest.raises(gates.GateError):
        gates.loads("{not json")
    with pytest.raises(gates.GateError):
        gates.loads('{"schema": "gate-result/1", "gates": [{"value": NaN}]}')


# ---- mapping from a studio audit Report (channel-studio physics/audit.py, Report.add / .rows) ----

class FakeReport:
    """Same shape as audit.Report: rows are dicts with id, check, status, value, threshold, lesson, note."""

    def __init__(self):
        self.rows = []

    def add(self, cid, name, status, value, threshold, lesson, note=""):
        self.rows.append(dict(id=cid, check=name, status=status, value=value, threshold=threshold,
                              lesson=lesson, note=note))


def test_audit_report_mapping():
    R = FakeReport()
    R.add("C06", "root continuity", "PASS", np.float64(2.5e-5), "<= 1e-4", "R7", "")
    R.add("C09", "hold time", "FAIL", np.int64(2), ">= 2.5 s", "lesson text, with comma", "short by 0.5 s")
    R.add("C24", "spans exact", "NOTM", "no reference", "exact", None)
    R.add("C12", "tilt", "WARN", (1.5, 2.5), 10.0, "R9")           # tuple value, numeric threshold
    R.add("C13", "ratio", "INFO", float("nan"), "", "")
    R.add("C14", "old row", LEGACY_PASS, 1, "x", "y")
    R.add("C15", "old fail", LEGACY_FAIL, 0, "x", "y")
    R.add("C16", "old unmeasured", LEGACY_NOTM, None, "x", "y")
    doc = gates.from_audit_report(R, tool="audit", tool_version="1", inputs={"rec.npz": "cd" * 32})
    g = {x["id"]: x for x in doc["gates"]}
    assert g["C06"]["name"] == "root continuity"                  # check -> name
    assert g["C06"]["threshold"] == "<= 1e-4"                     # rule/threshold kept
    assert g["C06"]["lesson"] == "R7"                             # lesson/tag kept
    assert type(g["C06"]["value"]) is float and type(g["C09"]["value"]) is int
    assert g["C06"]["detail"] == {}
    assert g["C09"]["detail"] == {"note": "short by 0.5 s"}
    assert g["C24"]["lesson"] is None
    assert g["C12"]["value"] == [1.5, 2.5] and g["C12"]["threshold"] == "10.0"
    assert g["C13"]["value"] is None and g["C13"]["detail"] == {"nonfinite": {"value": "NaN"}}   # #17: null + detail
    assert [g[i]["status"] for i in ("C14", "C15", "C16")] == ["PASS", "FAIL", "NOTM"]
    assert gates.exit_code(doc) == gates.EXIT_FAIL
    gates.loads(gates.dumps(doc))                                 # still valid after a round trip


def test_audit_round_trip_equal(tmp_path):
    R = FakeReport()
    R.add("C01", "a", "PASS", 1.0, "<= 2", "R1", "")
    R.add("C02", "b", "WARN", [1, 2], ">= 0", "R2", "n")
    doc = gates.from_audit_report(R, inputs={"x": "ef" * 32})
    p = tmp_path / "g.json"
    gates.write(p, doc)
    assert gates.read(p) == doc


def test_audit_row_with_unknown_status_fails():
    with pytest.raises(gates.GateError):
        gates.from_audit_row(dict(id="C01", check="a", status="maybe", value=1, threshold="", lesson=""))


def test_overall_and_exit_codes():
    def mk(*st):
        return gates.make_result("t", "1", [gates.make_gate(f"S{i + 1:02d}", "n", s) for i, s in enumerate(st)])
    assert gates.overall(mk("PASS", "PASS")) == "PASS"
    assert gates.overall(mk("PASS", "WARN")) == "WARN"
    assert gates.overall(mk("PASS", "NOTM")) == "NOTM"
    assert gates.overall(mk("PASS", "NOTM", "FAIL")) == "FAIL"
    assert gates.overall(mk()) == "NOTM"
    assert gates.overall(mk("SKIP", "INFO")) == "NOTM"
    assert gates.exit_code(mk("PASS", "WARN")) == gates.EXIT_OK == 0
    assert gates.exit_code(mk("PASS", "WARN", "NOTM")) == gates.EXIT_FAIL == 1   # not measured is never a pass
    assert gates.exit_code(mk()) == 1 and gates.exit_code(mk("SKIP", "INFO")) == 1
    assert gates.exit_code(mk("PASS", "SKIP", "INFO")) == 0
    assert gates.exit_code(mk("FAIL")) == 1
    legacy = {"gates": [{"status": LEGACY_FAIL}]}
    assert gates.exit_code(legacy) == 1 and gates.overall(legacy) == "FAIL"
    assert (gates.EXIT_USAGE, gates.EXIT_IO, gates.EXIT_INTERNAL) == (2, 3, 4)


def test_sha256_file(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert gates.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_id_with_trailing_newline_rejected():
    doc = good()
    doc["gates"][0]["id"] = "X03\n"
    assert any("does not match" in e for e in gates.validation_errors(doc))


def test_write_uses_lf_and_leaves_no_tmp(tmp_path):
    p = tmp_path / "g.json"
    gates.write(p, good())
    assert b"\r" not in p.read_bytes()
    assert sorted(x.name for x in tmp_path.iterdir() if x.name != ".git") == ["g.json"]


def test_read_accepts_bom(tmp_path):
    p = tmp_path / "g.json"
    p.write_bytes(b"\xef\xbb\xbf" + gates.dumps(good()).encode("ascii"))
    assert gates.read(p) == good()


def test_audit_json_dict_and_bad_rows():
    row = dict(id="C01", check="a", status="PASS", value="1", threshold="x", lesson="y", note="")
    doc = gates.from_audit_report({"run": "r", "checks": [row]})
    assert doc["gates"][0]["id"] == "C01"
    for bad in ({"no": "checks"}, [{"id": "C01"}], 5):
        with pytest.raises(gates.GateError):
            gates.from_audit_report(bad)
