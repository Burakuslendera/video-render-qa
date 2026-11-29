# gate-result/1

One JSON format for the result of every gate-style check (studio audit, `mjbx check`, `render_qa` screen
gates, physanim feasibility). Code: `python/src/render_qa/gates.py` (standard library only).

## Document

```json
{"schema": "gate-result/1", "tool": "mjbx check", "tool_version": "0.1.0",
 "inputs": {"clip.npz": "<sha256>"},
 "gates": [{"id": "X03", "name": "model digest matches", "status": "FAIL",
            "value": 1.0e-6, "threshold": "<= 1e-9", "lesson": "R7,B12", "detail": {}}]}
```

| Field | Type | Rule |
| --- | --- | --- |
| `schema` | string | exactly `gate-result/1` |
| `tool`, `tool_version` | string | non-empty |
| `inputs` | object | file name to hash string (sha256 hex; `gates.sha256_file`) |
| `gates[].id` | string | `^[A-Z]{1,3}[0-9]{2,3}$`, unique inside the document |
| `gates[].name` | string | non-empty, English |
| `gates[].status` | string | `PASS`, `FAIL`, `WARN`, `SKIP`, `NOTM`, `INFO` |
| `gates[].value` | any JSON | measured value; no NaN or Infinity (strict JSON) |
| `gates[].threshold` | string or null | the rule as text, for example `<= 1e-9` |
| `gates[].lesson` | string or null | free tag, for example `R7,B12` |
| `gates[].detail` | object | extra data; optional |

`id`, `name` and `status` are required; the other gate keys may be absent. Unknown keys are rejected so a
typo cannot hide a field.

`NOTM` means the gate applies but could not be measured. It is never a pass.

## Identifier namespaces

| Prefix | Owner |
| --- | --- |
| `C01`-`C32` | studio `audit.py` (existing, unchanged) |
| `C33`-`C36` | studio, registered checks (flight, profile, CoM kink, racket) |
| `X01`-`X10` | `mjbx check` |
| `S01`-`S07` | `render_qa.screen_gates` |

The validator checks the id shape only; it does not enforce the namespace table.

## Exit codes (all tools)

| Code | Meaning |
| --- | --- |
| 0 | every gate PASS, WARN, SKIP, NOTM or INFO |
| 1 | at least one gate FAIL |
| 2 | usage error |
| 3 | I/O error |
| 4 | internal error |

`gates.exit_code(doc)` returns 0 or 1; the other codes belong to each tool's own error handling.
`gates.overall(doc)` gives one verdict: FAIL, else NOTM (any NOTM, or nothing measured), else WARN, else PASS.

## Reading and writing

- Writer (`gates.dumps`, `gates.write`): validates first, emits ASCII-only JSON, English statuses only.
  Writing is atomic (temp file, then rename).
- Reader (`gates.loads`, `gates.read`): first maps legacy verdict strings to English, then validates.
- Legacy strings are read and never written. They are the Turkish words for passed / failed / not measured
  (`GE\u00c7T\u0130`, `KALDI`, `\u00d6L\u00c7\u00dcLMED\u0130` in unicode escapes), their ASCII-folded forms, and the audit
  report verdict wordings `NOT MEASURED` and `PASS (warnings)`. The table is `gates.LEGACY_STATUS`; the
  source and tests use unicode escapes so the files stay ASCII.

## Studio audit mapping

`gates.from_audit_report(report)` accepts an `audit.Report` (anything with `.rows`) or a list of row dicts
(`id, check, status, value, threshold, lesson, note`):

| audit row | gate-result/1 |
| --- | --- |
| `id` | `id` |
| `check` | `name` |
| `status` | `status` (legacy strings mapped) |
| `value` | `value` (numpy values become plain numbers; NaN or Infinity become the strings `"NaN"`, `"Infinity"`, `"-Infinity"`) |
| `threshold` (the `rule` argument of `Report.add`) | `threshold` as text |
| `lesson` (the `tag` argument, after the lesson-table lookup) | `lesson` as text |
| `note` | `detail.note` when non-empty |

The audit itself is not changed by this module.
