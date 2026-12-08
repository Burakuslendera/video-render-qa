"""gate-result/1 hardening: unknown status is NOTM, malformed input fails loud, field rules, schema, CLI, audit add-ons."""
from __future__ import annotations

import copy
import itertools
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import unicodedata

import numpy as np
import pytest

from render_qa import gates
from render_qa.pipeline.runner import summarize_gates
from test_gates import INVALID, VALID, good

SCHEMA_PATH = pathlib.Path(__file__).resolve().parents[2] / "docs" / "gate-result-1.schema.json"

# Legacy verdict words as unicode escapes (the repository accepts ASCII text only).
LEG_PASS = "GE\u00c7T\u0130"
LEG_FAIL = "KALDI"
LEG_NOTM = "\u00d6L\u00c7\u00dcLMED\u0130"


def doc_of(*statuses, extra=None):
    gs = [{"id": f"S{i + 1:02d}", "name": "n", "status": s} for i, s in enumerate(statuses)]
    d = {"schema": "gate-result/1", "gates": gs}
    d.update(extra or {})
    return d


# ------------------------------------------------------------------ (a) unknown status is NOTM (#15)

def test_unknown_status_with_pass_is_notm_exit_1():
    d = {"schema": "gate-result/1", "gates": [{"id": "X01", "status": "maybe"}, {"id": "X02", "status": "PASS"}]}
    assert gates.overall(d) == "NOTM"
    assert gates.exit_code(d) == 1


@pytest.mark.parametrize("bad", ["maybe", "", "pass", None, 5, ["PASS"], {"s": 1}, b"PASS", float("nan")])
def test_unreadable_status_never_passes(bad):
    for others in (["PASS"], ["PASS", "WARN"], ["WARN"]):
        d = doc_of(*others, bad)
        assert gates.overall(d) == "NOTM" and gates.exit_code(d) == 1, (bad, others)


def test_missing_status_key_is_notm():
    d = {"gates": [{"id": "X01"}, {"id": "X02", "status": "PASS"}]}
    assert gates.overall(d) == "NOTM" and gates.exit_code(d) == 1


def test_unknown_status_alone_and_with_skip_is_notm():
    assert gates.overall(doc_of("maybe")) == "NOTM"
    assert gates.overall(doc_of("SKIP", "maybe")) == "NOTM"
    assert gates.overall(doc_of("INFO", "maybe")) == "NOTM"


def test_fail_still_wins_over_unknown_status():
    assert gates.overall(doc_of("maybe", "FAIL")) == "FAIL"
    assert gates.overall(doc_of("FAIL", "maybe", "PASS")) == "FAIL"


@pytest.mark.parametrize("doc", [
    {"gates": [None]}, {"gates": ["PASS"]}, {"gates": [["PASS"]]}, {"gates": "PASS"}, {"gates": None},
    {"gates": {"status": "PASS"}}, None, [], "PASS", 3,
])
def test_malformed_document_shapes_are_notm_not_a_crash(doc):
    assert gates.overall(doc) == "NOTM"
    assert gates.exit_code(doc) == 1


def test_malformed_gate_next_to_passes_is_notm():
    assert gates.overall({"gates": [{"status": "PASS"}, "PASS", {"status": "PASS"}]}) == "NOTM"


def test_known_statuses_and_legacy_words_unchanged():
    assert gates.overall(doc_of("PASS", "PASS")) == "PASS"
    assert gates.overall(doc_of("PASS", "WARN", "SKIP", "INFO")) == "WARN"
    assert gates.overall({"gates": [{"status": LEG_PASS}, {"status": " PASS "}]}) == "PASS"
    assert gates.overall({"gates": [{"status": LEG_PASS}, {"status": LEG_NOTM}]}) == "NOTM"
    assert gates.overall({"gates": [{"status": LEG_PASS}, {"status": "NOT MEASURED"}]}) == "NOTM"
    assert gates.overall({"gates": [{"status": "PASS (warnings)"}, {"status": "PASS"}]}) == "WARN"
    assert gates.exit_code(doc_of("PASS", "WARN")) == 0


# ------------------------------------------------------------------ (d) NFC / legacy words (#14)

def _nfd(s):
    return unicodedata.normalize("NFD", s)


@pytest.mark.parametrize("word,want", [(LEG_PASS, "PASS"), (LEG_FAIL, "FAIL"), (LEG_NOTM, "NOTM")])
def test_nfd_legacy_words_map(word, want):
    d = _nfd(word)
    if word != LEG_FAIL:
        assert d != word                                  # really a different code point sequence
    assert gates.normalize_status(d) == want
    assert gates.normalize_status(word) == want
    assert gates.overall({"gates": [{"status": d}, {"status": "PASS"}]}) == ("PASS" if want == "PASS" else want)


def test_nfd_words_read_through_loads():
    doc = good()
    doc["gates"] = [{"id": "C01", "name": "a", "status": _nfd(LEG_PASS)},
                    {"id": "C02", "name": "b", "status": _nfd(LEG_NOTM)}]
    back = gates.loads(json.dumps(doc))
    assert [g["status"] for g in back["gates"]] == ["PASS", "NOTM"]


MIXED = [
    "GE\u00c7TI",              # cedilla letter with an ASCII dotless-I style upper-casing
    "GECT\u0130",              # ASCII C with a dotted capital I
    "ge\u00e7ti", "Ge\u00c7T\u0130", "kaldi", "Kaldi", "\u00f6l\u00e7\u00fclmedi",
    "\u00d6L\u00c7\u00dcLMEDI", "GE\u00c7T\u0130X", "GE\u00c7 T\u0130", "pass", "Pass",
    "\uff30\uff21\uff33\uff33",                          # full-width PASS: no compatibility folding
]


@pytest.mark.parametrize("word", MIXED)
def test_mixed_and_wrongly_cased_forms_raise(word):
    with pytest.raises(gates.GateError):
        gates.normalize_status(word)
    with pytest.raises(gates.GateError):
        gates.loads(json.dumps(dict(good(), gates=[{"id": "C01", "name": "a", "status": word}])))
    assert gates.overall({"gates": [{"status": word}, {"status": "PASS"}]}) == "NOTM"


def test_nfd_of_a_mixed_word_still_raises():
    with pytest.raises(gates.GateError):
        gates.normalize_status(_nfd("GE\u00c7TI"))


# ------------------------------------------------------------------ (b) malformed input fails loud (#15)

def _deep(n):
    return "[" * n + "]" * n


def _doc_text_with_value(value_text):
    return ('{"schema": "gate-result/1", "tool": "t", "tool_version": "1", "inputs": {}, "gates": '
            '[{"id": "X01", "name": "n", "status": "PASS", "value": ' + value_text + '}]}')


def test_5000_level_nesting_in_loads_is_a_gate_error():
    with pytest.raises(gates.GateError) as e:
        gates.loads(_doc_text_with_value(_deep(5000)))
    assert "deep" in str(e.value)
    with pytest.raises(gates.GateError):
        gates.loads(_deep(5000))
    with pytest.raises(gates.GateError):
        gates.loads('{"a":' * 5000 + "1" + "}" * 5000)


def test_recursion_error_from_the_json_module_is_wrapped(monkeypatch):
    def boom(*a, **k):
        raise RecursionError("simulated")
    monkeypatch.setattr(gates.json, "loads", boom)
    with pytest.raises(gates.GateError):
        gates.loads("{}")


def test_nesting_over_the_cap_is_a_validation_error_not_a_crash():
    v = 1
    for _ in range(gates.MAX_DEPTH + 1):
        v = [v]
    d = good()
    d["gates"][0]["value"] = v
    errs = gates.validation_errors(d)
    assert any("nested deeper" in e for e in errs)
    with pytest.raises(gates.GateError):
        gates.dumps(d)
    d["gates"][0]["value"] = None
    d["gates"][0]["detail"] = {"x": v}
    assert any("nested deeper" in e for e in gates.validation_errors(d))


def test_in_memory_5000_level_value_is_a_gate_error():
    v = 1
    for _ in range(5000):
        v = {"a": v}
    d = good()
    d["gates"][0]["value"] = v
    with pytest.raises(gates.GateError):
        gates.dumps(d)
    with pytest.raises(gates.GateError):
        gates.from_audit_report([dict(id="C01", check="a", status="PASS", value=v, threshold="", lesson="")])


def test_nesting_at_the_cap_is_still_valid():
    v = 1
    for _ in range(gates.MAX_DEPTH):
        v = [v]
    d = good()
    d["gates"][0]["value"] = v
    assert gates.validation_errors(d) == []
    gates.loads(gates.dumps(d))


def test_duplicate_keys_are_rejected():
    text = ('{"schema": "gate-result/1", "tool": "t", "tool_version": "1", "inputs": {}, "gates": '
            '[{"id": "X01", "name": "n", "status": "FAIL", "status": "PASS"}]}')
    with pytest.raises(gates.GateError) as e:
        gates.loads(text)
    assert "duplicate key" in str(e.value)
    with pytest.raises(gates.GateError):
        gates.loads('{"schema": "gate-result/1", "schema": "gate-result/1", "gates": []}')


def test_read_of_bad_utf8_is_a_gate_error(tmp_path):
    p = tmp_path / "bad.json"
    p.write_bytes(b'{"schema": "\xff\xfe"}')
    with pytest.raises(gates.GateError):
        gates.read(p)
    with pytest.raises(OSError):
        gates.read(tmp_path / "missing.json")


# ------------------------------------------------------------------ (c) concurrent writes (#15)

def test_two_threads_write_one_path_both_succeed(tmp_path):
    p = tmp_path / "g.json"
    errors: list[BaseException] = []
    start = threading.Barrier(2)

    def run(tag):
        d = good()
        d["tool"] = tag
        try:
            start.wait()
            for _ in range(60):
                gates.write(p, d)
        except BaseException as e:      # noqa: BLE001 - the test reports whatever happened
            errors.append(e)

    ts = [threading.Thread(target=run, args=(t,)) for t in ("a", "b")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert gates.read(p)["tool"] in ("a", "b")
    assert list(tmp_path.glob("*.tmp")) == []


def test_many_threads_write_one_path(tmp_path):
    p = tmp_path / "g.json"
    errors: list[BaseException] = []

    def run():
        try:
            for _ in range(15):
                gates.write(p, good())
        except BaseException as e:      # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=run) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert gates.read(p) == good()
    assert list(tmp_path.glob("*.tmp")) == []


def test_temp_name_is_unique_per_call(tmp_path, monkeypatch):
    seen: list[str] = []
    real = pathlib.Path.replace

    def spy(self, target):
        seen.append(self.name)
        return real(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", spy)
    for _ in range(12):
        gates.write(tmp_path / "g.json", good())
    assert len(seen) == 12 and len(set(seen)) == 12, seen
    assert all(n.endswith(".tmp") and n.startswith("g.json.") for n in seen)


def test_temp_name_differs_between_threads(tmp_path, monkeypatch):
    seen: dict[int, str] = {}
    real = pathlib.Path.replace

    def spy(self, target):
        seen[threading.get_ident()] = self.name
        return real(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", spy)
    t = threading.Thread(target=lambda: gates.write(tmp_path / "g.json", good()))
    t.start()
    t.join()
    gates.write(tmp_path / "g.json", good())
    assert len(seen) == 2 and len(set(seen.values())) == 2


def test_failed_replace_leaves_no_temp_file(tmp_path, monkeypatch):
    def refuse(self, target):
        raise OSError("disk says no")
    monkeypatch.setattr(pathlib.Path, "replace", refuse)
    with pytest.raises(OSError):
        gates.write(tmp_path / "g.json", good())
    assert list(tmp_path.glob("*.tmp")) == [] and not (tmp_path / "g.json").exists()


def test_permission_error_on_replace_is_retried(tmp_path, monkeypatch):
    real = pathlib.Path.replace
    calls = {"n": 0}

    def flaky(self, target):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("target busy")
        return real(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", flaky)
    gates.write(tmp_path / "g.json", good())
    assert calls["n"] == 3 and gates.read(tmp_path / "g.json") == good()


# ------------------------------------------------------------------ (#16) field rules

def test_default_rules_accept_a_non_sha_input_and_an_english_name():
    d = good()
    d["inputs"] = {"l1": "clip_a.npz", "params": "ab" * 32}
    assert gates.validation_errors(d) == []


def test_strict_inputs_must_be_sha256_hex():
    d = good()
    assert gates.validation_errors(d, strict=True) == []
    for bad in ("clip_a.npz", "AB" * 32, "ab" * 31, "ab" * 33, "g" * 64, "ab" * 32 + " "):
        d["inputs"] = {"x": bad}
        assert any("sha256" in e for e in gates.validation_errors(d, strict=True)), bad
        assert not any("sha256" in e for e in gates.validation_errors(d)), bad or "empty"
    with pytest.raises(gates.GateError):
        gates.validate(d, strict=True)
    assert gates.validate(d) is d


def test_strict_names_must_be_printable_ascii():
    d = good()
    d["gates"][0]["name"] = "model digest matches"
    assert gates.validation_errors(d, strict=True) == []
    for bad in ("modell\u00e7", "tab\there", "caf\u00e9", "line\nbreak"):
        d["gates"][0]["name"] = bad
        assert gates.validation_errors(d, strict=True), bad
    d["gates"][0]["name"] = "caf\u00e9"
    assert gates.validation_errors(d) == []          # default: not enforced, documented


def test_control_characters_in_names_and_input_hashes_are_rejected_by_default():
    d = good()
    d["gates"][0]["name"] = "a\x00b"
    assert any("control" in e for e in gates.validation_errors(d))
    d = good()
    d["inputs"] = {"x": "ab\x07cd"}
    assert gates.validation_errors(d)


# ------------------------------------------------------------------ (#17) non-finite values

@pytest.mark.parametrize("raw,token", [(float("nan"), "NaN"), (float("inf"), "Infinity"), (float("-inf"), "-Infinity"),
                                       (np.float64("nan"), "NaN"), (np.float32("inf"), "Infinity")])
def test_nonfinite_scalar_is_null_plus_detail(raw, token):
    g = gates.from_audit_row(dict(id="C13", check="ratio", status="INFO", value=raw, threshold="", lesson=""))
    assert g["value"] is None
    assert g["detail"]["nonfinite"] == {"value": token}


def test_nonfinite_inside_a_list_or_dict_is_located():
    g = gates.from_audit_row(dict(id="C13", check="r", status="INFO", value=[1.5, float("nan"), float("-inf")],
                                  threshold="", lesson="", note="n"))
    assert g["value"] == [1.5, None, None]
    assert g["detail"] == {"note": "n", "nonfinite": {"value[1]": "NaN", "value[2]": "-Infinity"}}
    g = gates.from_audit_row(dict(id="C13", check="r", status="INFO", value={"p95": float("inf"), "n": 3},
                                  threshold="", lesson=""))
    assert g["value"] == {"p95": None, "n": 3} and g["detail"]["nonfinite"] == {"value.p95": "Infinity"}
    g = gates.from_audit_row(dict(id="C13", check="r", status="INFO", value=np.array([[1.0, np.nan]]),
                                  threshold="", lesson=""))
    assert g["detail"]["nonfinite"] == {"value[0][1]": "NaN"}


def test_finite_values_get_no_nonfinite_detail():
    g = gates.from_audit_row(dict(id="C01", check="a", status="PASS", value=np.float64(2.5), threshold="", lesson=""))
    assert g["value"] == 2.5 and g["detail"] == {}


def test_nonfinite_row_round_trips_and_pipeline_summary_renders_it():
    rows = [dict(id="C13", check="ratio", status="FAIL", value=float("nan"), threshold="<= 2", lesson="R1"),
            dict(id="C14", check="peak", status="NOTM", value=[float("inf"), float("nan")], threshold="", lesson="")]
    doc = gates.from_audit_report(rows)
    back = gates.loads(gates.dumps(doc))
    assert back == doc
    s = summarize_gates(back)
    assert s["overall"] == "FAIL"
    assert s["worst"][0] == "C13 FAIL value=NaN (<= 2)"
    assert s["worst"][1] == "C14 NOTM value=[None, None] nonfinite value[0]=Infinity,value[1]=NaN"
    json.dumps(s)                                      # renders without crashing


# ------------------------------------------------------------------ (e) schema parity (#18)

def _schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _typed(v, t):
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    if t == "string":
        return isinstance(v, str)
    if t == "null":
        return v is None
    raise AssertionError(t)


def schema_errors(inst, sch, root, path="$"):
    """Minimal JSON Schema evaluator for exactly the keywords the schema file uses (no jsonschema package here)."""
    if "$ref" in sch:
        node = root
        for part in sch["$ref"].lstrip("#/").split("/"):
            node = node[part]
        return schema_errors(inst, node, root, path)
    errs = []
    if "const" in sch and inst != sch["const"]:
        errs.append(f"{path}: const")
    if "enum" in sch and inst not in sch["enum"]:
        errs.append(f"{path}: enum")
    if "type" in sch:
        ts = sch["type"] if isinstance(sch["type"], list) else [sch["type"]]
        if not any(_typed(inst, t) for t in ts):
            return errs + [f"{path}: type"]
    if isinstance(inst, str):
        if len(inst) < sch.get("minLength", 0):
            errs.append(f"{path}: minLength")
        if "pattern" in sch and not re.search(sch["pattern"].replace("$", r"\Z"), inst):   # ECMA: $ is the end
            errs.append(f"{path}: pattern")
    if isinstance(inst, dict):
        for k in sch.get("required", []):
            if k not in inst:
                errs.append(f"{path}: required {k}")
        props = sch.get("properties", {})
        for k, v in inst.items():
            if k in props:
                errs += schema_errors(v, props[k], root, f"{path}.{k}")
            elif sch.get("additionalProperties") is False:
                errs.append(f"{path}: additional {k}")
            elif isinstance(sch.get("additionalProperties"), dict):
                errs += schema_errors(v, sch["additionalProperties"], root, f"{path}.{k}")
    if isinstance(inst, list) and "items" in sch:
        for i, v in enumerate(inst):
            errs += schema_errors(v, sch["items"], root, f"{path}[{i}]")
    return errs


def _m(fn):
    d = good()
    fn(d)
    return d


PARITY_VALID = dict(VALID)
PARITY_VALID.update({
    "null_optional_fields": _m(lambda d: d["gates"][0].update(threshold=None, lesson=None, detail=None)),
    "null_value": _m(lambda d: d["gates"][0].update(value=None)),
    "non_sha_input": _m(lambda d: d.update(inputs={"l1": "clip_a.npz"})),
    "three_letter_id": _m(lambda d: d["gates"][0].update(id="WK03")),
    "three_digit_id": _m(lambda d: d["gates"][0].update(id="AR101")),
    "nonfinite_row": _m(lambda d: d["gates"][0].update(value=None, detail={"nonfinite": {"value": "NaN"}})),
})

PARITY_INVALID = {k: v[0] for k, v in INVALID.items() if k not in ("duplicate_id", "nan_value")}
PARITY_INVALID.update({
    "extra_top_key": _m(lambda d: d.update(overall="PASS")),
    "inputs_empty_hash": _m(lambda d: d.update(inputs={"x": ""})),
    "inputs_not_string": _m(lambda d: d.update(inputs={"x": 5})),
    "inputs_not_object": _m(lambda d: d.update(inputs=[])),
    "missing_gates": _m(lambda d: d.pop("gates")),
    "missing_inputs": _m(lambda d: d.pop("inputs")),
    "empty_name": _m(lambda d: d["gates"][0].update(name="")),
    "name_control_char": _m(lambda d: d["gates"][0].update(name="a\x00b")),
    "missing_status": _m(lambda d: d["gates"][0].pop("status")),
    "lowercase_status": _m(lambda d: d["gates"][0].update(status="pass")),
    "lesson_not_string": _m(lambda d: d["gates"][0].update(lesson=3)),
    "detail_is_list": _m(lambda d: d["gates"][0].update(detail=[])),
    "id_trailing_newline": _m(lambda d: d["gates"][0].update(id="X03\n")),
    "id_lowercase": _m(lambda d: d["gates"][0].update(id="x03")),
    "id_one_digit": _m(lambda d: d["gates"][0].update(id="X3")),
    "id_four_digits": _m(lambda d: d["gates"][0].update(id="X0301")),
    "id_four_letters": _m(lambda d: d["gates"][0].update(id="ABCD01")),
    "gate_not_object": _m(lambda d: d.update(gates=["PASS"])),
    "tool_empty": _m(lambda d: d.update(tool="")),
    "tool_version_missing": _m(lambda d: d.pop("tool_version")),
    "document_is_a_list": [],
})


@pytest.mark.parametrize("name", sorted(PARITY_VALID))
def test_schema_and_validator_both_accept(name):
    doc = PARITY_VALID[name]
    assert gates.validation_errors(doc) == []
    assert schema_errors(doc, _schema(), _schema()) == []


@pytest.mark.parametrize("name", sorted(PARITY_INVALID))
def test_schema_and_validator_both_reject(name):
    doc = PARITY_INVALID[name]
    assert gates.validation_errors(doc) != []
    assert schema_errors(doc, _schema(), _schema()) != []


def test_schema_parity_with_the_jsonschema_package_when_installed():
    jsonschema = pytest.importorskip("jsonschema")
    v = jsonschema.Draft202012Validator(_schema())
    for name, doc in PARITY_VALID.items():
        assert not list(v.iter_errors(doc)), name
    for name, doc in PARITY_INVALID.items():
        if name != "id_trailing_newline":            # Python re: $ matches before a final newline (see the schema note)
            assert list(v.iter_errors(doc)), name


def test_schema_file_is_ascii_json_with_the_documented_statuses():
    raw = SCHEMA_PATH.read_bytes()
    raw.decode("ascii")
    assert _schema()["$defs"]["gate"]["properties"]["status"]["enum"] == list(gates.STATUSES)
    assert _schema()["$defs"]["gate"]["properties"]["id"]["pattern"] == "^" + gates.ID_RE.pattern + "$"


# ------------------------------------------------------------------ (#18) CLI

def _write(tmp_path, doc, name="g.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return str(p)


def test_cli_exit_codes(tmp_path, capsys):
    assert gates.main(["validate", _write(tmp_path, good())]) == 0
    assert capsys.readouterr().out.strip() == "valid"
    bad = good()
    bad["gates"][0]["status"] = "maybe"
    assert gates.main(["validate", _write(tmp_path, bad, "bad.json")]) == 1
    assert "status" in capsys.readouterr().err
    assert gates.main(["validate", str(tmp_path / "missing.json")]) == 3
    p = tmp_path / "junk.json"
    p.write_text("{not json", encoding="utf-8")
    assert gates.main(["validate", str(p)]) == 3
    p.write_text('{"schema": "gate-result/1", "gates": [{"value": NaN}]}', encoding="utf-8")
    assert gates.main(["validate", str(p)]) == 3
    p.write_bytes(b"\xff\xfe\x00")
    assert gates.main(["validate", str(p)]) == 3
    p.write_text(_deep(5000), encoding="utf-8")
    assert gates.main(["validate", str(p)]) == 3                      # exit 3, not 4
    p.write_text(_deep(200), encoding="utf-8")   # parses on every platform (no RecursionError), still far too deep
    assert gates.main(["validate", str(p)]) == 3
    p.write_text('{"status": "FAIL", "status": "PASS"}', encoding="utf-8")
    assert gates.main(["validate", str(p)]) == 3
    p.write_text("[]", encoding="utf-8")
    assert gates.main(["validate", str(p)]) == 1                      # readable, but not a gate-result document
    assert gates.main(["validate", str(tmp_path)]) == 3               # a directory is unreadable


def test_cli_usage_error_is_2():
    with pytest.raises(SystemExit) as e:
        gates.main([])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        gates.main(["validate"])
    assert e.value.code == 2


def test_cli_strict_and_legacy_flags(tmp_path):
    d = good()
    d["inputs"] = {"l1": "clip_a.npz"}
    p = _write(tmp_path, d)
    assert gates.main(["validate", p]) == 0
    assert gates.main(["validate", p, "--strict"]) == 1
    old = good()
    old["gates"][0]["status"] = LEG_FAIL
    q = _write(tmp_path, old, "old.json")
    assert gates.main(["validate", q]) == 1
    assert gates.main(["validate", q, "--legacy"]) == 0
    old["gates"][0]["status"] = "maybe"
    assert gates.main(["validate", _write(tmp_path, old, "old2.json"), "--legacy"]) == 1


def test_cli_accepts_a_bom(tmp_path):
    p = tmp_path / "bom.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps(good()).encode("ascii"))
    assert gates.main(["validate", str(p)]) == 0


def test_cli_runs_as_a_module(tmp_path):
    src = pathlib.Path(gates.__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(src))
    ok = _write(tmp_path, good())
    r = subprocess.run([sys.executable, "-m", "render_qa.gates", "validate", ok], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "valid", r.stderr
    r = subprocess.run([sys.executable, "-m", "render_qa.gates", "validate", str(tmp_path / "none.json")], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 3


def test_every_python_fixture_validates_through_the_cli(tmp_path):
    for name, doc in PARITY_VALID.items():
        assert gates.main(["validate", _write(tmp_path, doc, f"{name}.json")]) == 0, name
    for name, doc in PARITY_INVALID.items():
        assert gates.main(["validate", _write(tmp_path, doc, f"{name}.json")]) == 1, name


# ------------------------------------------------------------------ (f) audit.json and add-on rows (#50)

def _verdict_of(rows):
    st = [r["status"] for r in rows]
    if "FAIL" in st:
        return "FAIL"
    if "NOTM" in st:
        return "NOT MEASURED"
    return "PASS (warnings)" if "WARN" in st else "PASS"


def audit_exit_code(js):
    """Copy of channel-studio physics/audit.py audit_exit_code (the rule the gate result has to agree with)."""
    rows = js.get("checks")
    if not rows:
        return 0 if str(js.get("verdict", "")).startswith("PASS") else 1
    enforce = (js.get("addons") or {}).get("mode") == "enforce"
    return 0 if _verdict_of([r for r in rows if enforce or not r.get("addon")]).startswith("PASS") else 1


def mk_audit(mode, base, addon):
    rows = [dict(id=f"C{i + 1:02d}", check=f"check {i}", status=s, value=float(i), threshold="<= 1", lesson="R1", note="")
            for i, s in enumerate(base)]
    rows += [dict(id=f"C{33 + i}", check=f"addon {i}", status=s, value=None, threshold="-", lesson="", note="n",
                  addon="flight") for i, s in enumerate(addon)]
    return {"verdict": "x", "checks": rows, "addons": {"mode": mode}}


ALL = ("PASS", "FAIL", "WARN", "SKIP", "NOTM", "INFO")


@pytest.mark.parametrize("mode", ["report-only", "enforce", "off"])
def test_overall_equals_audit_exit_code_for_every_status_combination(mode):
    checked = 0
    for base in itertools.product(ALL, repeat=2):
        for addon in itertools.product(ALL, repeat=2):
            js = mk_audit(mode, base, addon)
            counted = [r["status"] for r in js["checks"] if mode == "enforce" or not r.get("addon")]
            doc = gates.from_audit_report(js)
            want = audit_exit_code(js)
            if any(s in ("PASS", "WARN", "FAIL", "NOTM") for s in counted):
                assert gates.exit_code(doc) == want, (mode, base, addon)
                assert (gates.overall(doc) in ("PASS", "WARN")) == (want == 0)
            else:                                    # nothing counted was measured: the documented stricter case
                assert want == 0 and gates.exit_code(doc) == 1, (mode, base, addon)
            checked += 1
    assert checked == 1296


def test_report_only_addon_fail_does_not_fail_the_gate_result():
    js = mk_audit("report-only", ["PASS", "PASS"], ["FAIL", "NOTM"])
    assert audit_exit_code(js) == 0
    doc = gates.from_audit_report(js)
    assert gates.overall(doc) == "PASS" and gates.exit_code(doc) == 0
    g = {x["id"]: x for x in doc["gates"]}
    assert g["C33"]["status"] == "INFO" and g["C33"]["detail"]["report_only_status"] == "FAIL"
    assert g["C34"]["detail"]["report_only_status"] == "NOTM" and g["C34"]["detail"]["addon"] == "flight"
    assert g["C01"]["status"] == "PASS" and "addon" not in g["C01"]["detail"]


def test_enforce_counts_the_addon_rows():
    js = mk_audit("enforce", ["PASS", "PASS"], ["FAIL", "PASS"])
    doc = gates.from_audit_report(js)
    assert audit_exit_code(js) == 1 and gates.exit_code(doc) == 1 and gates.overall(doc) == "FAIL"
    g = {x["id"]: x for x in doc["gates"]}
    assert g["C33"]["status"] == "FAIL" and g["C33"]["detail"]["addon"] == "flight"


def test_base_rows_always_count_in_every_mode():
    for mode in ("report-only", "enforce", "off"):
        js = mk_audit(mode, ["PASS", "FAIL"], ["PASS", "PASS"])
        assert gates.exit_code(gates.from_audit_report(js)) == 1 == audit_exit_code(js)


def test_unknown_addon_mode_is_a_gate_error():
    js = mk_audit("report_only", ["PASS"], ["FAIL"])
    with pytest.raises(gates.GateError):
        gates.from_audit_report(js)
    with pytest.raises(gates.GateError):
        gates.from_audit_report(mk_audit("enforce", ["PASS"], []), addons_mode="sometimes")


def test_without_a_mode_tagged_rows_count():
    js = mk_audit("enforce", ["PASS"], ["FAIL"])
    del js["addons"]
    doc = gates.from_audit_report(js)
    assert gates.exit_code(doc) == 1                           # stricter than the audit, never looser
    js["addons"] = {"errors": {}}
    assert gates.exit_code(gates.from_audit_report(js)) == 1
    doc = gates.from_audit_report(js["checks"])               # a bare row list
    assert gates.exit_code(doc) == 1


def test_explicit_mode_argument_and_report_object():
    js = mk_audit("enforce", ["PASS"], ["FAIL"])
    assert gates.exit_code(gates.from_audit_report(js["checks"], addons_mode="report-only")) == 0
    assert gates.exit_code(gates.from_audit_report(js, addons_mode="enforce")) == 1       # same as recorded: fine
    with pytest.raises(gates.GateError):                                                  # a conflict never loosens
        gates.from_audit_report(js, addons_mode="report-only")

    class Rep:
        def __init__(self, enforce):
            self.rows, self.enforce_addons = js["checks"], enforce
    assert gates.exit_code(gates.from_audit_report(Rep(False))) == 0
    assert gates.exit_code(gates.from_audit_report(Rep(True))) == 1


def test_report_only_row_with_an_unknown_status_still_raises():
    js = mk_audit("report-only", ["PASS"], ["maybe"])
    with pytest.raises(gates.GateError):
        gates.from_audit_report(js)


def test_audit_json_with_legacy_words_and_no_checks_is_a_gate_error():
    with pytest.raises(gates.GateError):
        gates.from_audit_report({"verdict": "PASS"})
    js = mk_audit("report-only", ["PASS"], [])
    js["checks"][0]["status"] = LEG_FAIL
    assert gates.exit_code(gates.from_audit_report(js)) == 1


def test_gate_result_of_an_audit_survives_a_write_read_round_trip(tmp_path):
    js = mk_audit("report-only", ["PASS", "WARN"], ["FAIL", "PASS"])
    doc = gates.from_audit_report(js, inputs={"rec.npz": "ab" * 32})
    p = tmp_path / "g.json"
    gates.write(p, doc)
    assert gates.read(p) == doc and gates.exit_code(gates.read(p)) == audit_exit_code(js) == 0


# ------------------------------------------------------------------ callers: the stricter core in the other tools

def test_pipeline_summary_counts_an_unreadable_status_as_notm():
    doc = {"gates": [{"id": "S01", "name": "n", "status": "PASS"}, {"id": "S02", "name": "n", "status": "maybe"}]}
    assert summarize_gates(doc)["overall"] == "NOTM"


def test_a_validated_document_never_contains_what_overall_would_reject():
    """What the writer and the reader let through is exactly the set of statuses ``overall`` understands."""
    for s in gates.STATUSES:
        doc = good()
        doc["gates"][0]["status"] = s
        gates.validate(doc)
        assert gates._status_or_notm(s) == s
    assert copy.deepcopy(gates.STATUSES) == gates.STATUSES


# ------------------------------------------------------------------ round 1 review (PR 106)

@pytest.mark.parametrize("status", ["PASS", "WARN"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), [1.0, float("-inf")], {"p": float("nan")}])
def test_counted_row_with_a_nonfinite_value_is_notm_never_pass(status, value):
    row = dict(id="C13", check="x", status=status, value=value, threshold="<= 1", lesson="R1", note="")
    doc = gates.from_audit_report([row], addons_mode="enforce")
    g = doc["gates"][0]
    assert g["status"] == "NOTM" and g["detail"]["audit_status"] == status and g["detail"]["nonfinite"]
    assert gates.overall(doc) == "NOTM" and gates.exit_code(doc) == 1
    assert summarize_gates(doc)["worst"], "the row must be listed in the pipeline summary"


def test_nonfinite_does_not_change_fail_info_skip_or_report_only_rows():
    for st in ("FAIL", "INFO", "SKIP", "NOTM"):
        g = gates.from_audit_row(dict(id="C13", check="x", status=st, value=float("nan"), threshold="", lesson=""))
        assert g["status"] == st and "audit_status" not in g["detail"]
    g = gates.from_audit_row(dict(id="C33", check="x", status="PASS", value=float("nan"), threshold="", lesson="",
                                  addon="flight"), report_only=True)
    assert g["status"] == "INFO" and g["detail"]["report_only_status"] == "PASS"


@pytest.mark.parametrize("key", ["nonfinite", "non_finite_value"])
@pytest.mark.parametrize("status", ["PASS", "WARN"])
def test_overall_counts_a_pass_with_a_nonfinite_record_as_notm(key, status):
    d = {"gates": [{"id": "X01", "name": "n", "status": status, "detail": {key: {"value": "NaN"} if key == "nonfinite" else "NaN"}}]}
    assert gates.overall(d) == "NOTM" and gates.exit_code(d) == 1
    d["gates"][0]["detail"] = {key: {}} if key == "nonfinite" else {}
    assert gates.overall(d) == status


def test_addons_mode_argument_that_conflicts_with_the_recorded_mode_raises():
    js = mk_audit("enforce", ["PASS"], ["FAIL"])
    with pytest.raises(gates.GateError):
        gates.from_audit_report(js, addons_mode="report-only")
    with pytest.raises(gates.GateError):
        gates.from_audit_report(mk_audit("report-only", ["PASS"], ["FAIL"]), addons_mode="enforce")
    assert gates.exit_code(gates.from_audit_report(js, addons_mode="enforce")) == 1 == audit_exit_code(js)

    class Rep:
        rows, enforce_addons = js["checks"], True
    with pytest.raises(gates.GateError):
        gates.from_audit_report(Rep(), addons_mode="report-only")
    del js["addons"]
    assert gates.exit_code(gates.from_audit_report(js, addons_mode="report-only")) == 0     # no recorded mode: argument used


@pytest.mark.parametrize("block", ["enforce", ["enforce"], 1, True])
def test_non_object_addons_block_is_a_gate_error(block):
    js = mk_audit("enforce", ["PASS"], ["FAIL"])
    js["addons"] = block
    with pytest.raises(gates.GateError):
        gates.from_audit_report(js)


@pytest.mark.parametrize("tag", ["", None, 0, False])
def test_falsy_addon_tag_row_is_counted_like_the_audit_counts_it(tag):
    js = mk_audit("report-only", ["PASS"], [])
    js["checks"].append(dict(id="C40", check="x", status="FAIL", value=1.0, threshold="", lesson="", note="", addon=tag))
    assert audit_exit_code(js) == 1
    assert gates.exit_code(gates.from_audit_report(js)) == 1


UNI_WS = ["\x1f", "\x1c", "\u00a0", "\u3000", "\u2028", "\u0085", "\u2003", "\x0b", "\x0c", "\ufeff", "\u200b"]


@pytest.mark.parametrize("pad", UNI_WS)
def test_unicode_padding_around_a_status_is_notm(pad):
    for word in ("PASS", "WARN"):
        for s in (pad + word, word + pad, pad + word + pad):
            d = {"gates": [{"status": s}, {"status": "PASS"}]}
            assert gates.overall(d) == "NOTM" and gates.exit_code(d) == 1, repr(s)
            with pytest.raises(gates.GateError):
                gates.normalize_status(s)
            with pytest.raises(gates.GateError):
                gates.loads(json.dumps(dict(good(), gates=[{"id": "C01", "name": "a", "status": s}])))


def test_ascii_padding_around_a_status_is_still_read():
    assert gates.normalize_status(" PASS\t\r\n") == "PASS"
    assert gates.overall({"gates": [{"status": "\tPASS\n"}]}) == "PASS"


@pytest.mark.parametrize("text", [
    '{"schema": "gate-result/1", "tool": "t", "tool_version": "1", "inputs": {}, "gates": [], "gates": []}',
    '{"schema": "gate-result/1", "tool": "t", "tool_version": "1", "inputs": {"a": "x", "a": "y"}, "gates": []}',
    _doc_text_with_value('{"a": 1, "a": 2}'),
    _doc_text_with_value("1").replace('"value": 1', '"value": 1, "value": 2'),
    _doc_text_with_value("1").replace('"value": 1}', '"detail": {"k": 1, "k": 2}}'),
    _doc_text_with_value("1").replace('"id": "X01"', '"id": "X01", "id": "X02"'),
    _doc_text_with_value("1").replace('"name": "n"', '"name": "n", "name": "m"'),
])
def test_duplicate_keys_are_rejected_at_every_level(text):
    with pytest.raises(gates.GateError) as e:
        gates.loads(text)
    assert "duplicate key" in str(e.value)


def test_summarize_gates_survives_non_string_nonfinite_tokens():
    for nf in ({"value": 5}, {"value": None}, {"value": {"a": 1}}, {"value[0]": 3.5}):
        doc = {"gates": [{"id": "C01", "name": "n", "status": "FAIL", "value": None, "detail": {"nonfinite": nf}}]}
        assert "C01 FAIL" in summarize_gates(doc)["worst"][0]


def test_unknown_addons_mode_argument_without_a_recorded_mode_raises():
    rows = mk_audit("enforce", ["PASS"], ["FAIL"])["checks"]
    for bad in ("sometimes", "Enforce", "", "report_only"):
        with pytest.raises(gates.GateError):
            gates.from_audit_report(rows, addons_mode=bad)
