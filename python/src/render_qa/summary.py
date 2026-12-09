"""summary: collect measurement JSON files (common envelope) into one Markdown table, grouped by `groups`.
Optional PNG rendering of the table."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import RESULT_FAIL, RESULT_INFO, RESULT_NOTM, RESULT_PASS, RESULT_WARN, font, utf8_stdout
from .pathscrub import safe_name, scrub_text
from .config import guard as _config_guard

NOT_MEASURED = "not measured"


def _stored_name(f: Path, root: Path | None) -> str:
    """How a file is stored in a result: the summarised folder's name plus the path relative to it (forward
    slashes, so same-named files in different sub-folders or in two summarised folders stay distinguishable) when
    it lies under it, else its file name. Never an absolute path; the account name is scrubbed."""
    if root is not None:
        try:
            rel = f.relative_to(root).as_posix()
            return scrub_text(f"{root.name or root.resolve().name}/{rel}")
        except ValueError:
            pass
    return safe_name(f)


def collect(paths: list[str], skipped: list[dict] | None = None) -> list[dict]:
    """Measurement records from JSON files/directories. Files that are not measurements are appended to
    `skipped` as {file, reason} (a missing input path too). `file` is stored relative to the summarised folder
    (the file name for a file given directly or a missing path), never absolute."""
    records = []
    skipped = skipped if skipped is not None else []
    for y in paths:
        p = Path(y)
        if not p.exists():
            skipped.append({"file": _stored_name(p, None), "reason": "not found"})
            continue
        root = p if p.is_dir() else None
        files = sorted(p.rglob("*.json")) if root is not None else [p]
        for f in files:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:
                skipped.append({"file": _stored_name(f, root), "reason": f"unreadable JSON ({type(e).__name__})"})
                continue
            if not isinstance(d, dict) or "tool" not in d or "result" not in d:
                skipped.append({"file": _stored_name(f, root), "reason": "not a measurement envelope (no tool/result)"})
                continue
            m = d.get("machine") or {}
            records.append({"file": _stored_name(f, root), "tool": d["tool"], "groups": [str(g) for g in d.get("groups") or []],
                            "result": d["result"], "summary": d.get("summary", ""),
                            "criterion": d.get("criterion", ""), "time": d.get("measured_at", ""),
                            "machine_idle": None if (not m or m.get("skipped")) else m.get("idle"),
                            "gpu_watch": ((d.get("data") or {}).get("machine_load") or {}).get("gpu")})
    return records


COUNTED = (RESULT_PASS, RESULT_FAIL, RESULT_NOTM, RESULT_WARN)


def group_status(records: list[dict], expected: list[str] | None = None) -> dict[str, dict]:
    """Per group: FAIL > NOTM > WARN > PASS (a NOTM or WARN record is never hidden by a PASS next to it);
    'not measured' when the group has no counted record at all."""
    names = list(dict.fromkeys(list(expected or []) + sorted({g for r in records for g in r["groups"]})))
    out = {}
    for g in names:
        rel = [r for r in records if g in r["groups"] and r["result"] in COUNTED]
        n = {k: sum(1 for r in rel if r["result"] == k) for k in COUNTED}
        if not rel:
            s = NOT_MEASURED
        elif n[RESULT_FAIL]:
            s = RESULT_FAIL
        elif n[RESULT_NOTM]:
            s = RESULT_NOTM
        elif n[RESULT_WARN]:
            s = RESULT_WARN
        else:
            s = RESULT_PASS
        out[g] = {"status": s, "measurements": len(rel), "failed": n[RESULT_FAIL], "notm": n[RESULT_NOTM],
                  "warn": n[RESULT_WARN]}
    return out


def md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def _order(r):
    return (r["groups"][0] if r["groups"] else "~", r["tool"], r["file"])


def markdown(records: list[dict], title: str, include_info: bool, expected: list[str] | None = None,
             skipped: list[dict] | None = None) -> str:
    st = group_status(records, expected)
    lines = [f"# {title}", ""]
    if skipped:
        lines += [f"Skipped {len(skipped)} file(s) that are not measurements:", ""]
        lines += [f"- `{md_escape(k['file'])}`: {md_escape(k['reason'])}" for k in skipped] + [""]
    if st:
        lines += ["## Groups", "", "| Group | Status | Measurements | FAIL | NOTM | WARN |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for g, v in st.items():
            lines.append(f"| {md_escape(g)} | **{v['status']}** | {v['measurements']} | {v['failed']} | "
                         f"{v['notm']} | {v['warn']} |")
        lines.append("")
    lines += ["## Measurements", "", "| Groups | Tool | Result | Summary | Criterion | Machine idle | GPU watch | File |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(records, key=_order):
        if not include_info and r["result"] == RESULT_INFO:
            continue
        mi = {True: "yes", False: "NO", None: "-"}[r["machine_idle"]]
        lines.append(f"| {md_escape(','.join(r['groups'])) or '-'} | {r['tool']} | **{r['result']}** | "
                     f"{md_escape(r['summary'])} | {md_escape(r['criterion'])} | {mi} | {r.get('gpu_watch') or '-'} | "
                     f"`{Path(r['file']).name}` |")
    return "\n".join(lines) + "\n"


def draw_png(records: list[dict], title: str, path: str, include_info: bool, expected: list[str] | None = None) -> None:
    from PIL import Image, ImageDraw
    BG, INK, ACCENT, STRIPE, MUTED = (255, 255, 255), (32, 32, 32), (204, 0, 0), (240, 240, 240), (112, 112, 112)
    f_b, f, f_s = font(34, True), font(19), font(17)
    shown = sorted([r for r in records if include_info or r["result"] != RESULT_INFO], key=_order)
    W = 2200
    cols = [("Groups", 200), ("Tool", 300), ("Result", 120), ("Summary", 1500)]
    wrap_chars = 110

    def wrap(text: str, n: int) -> list[str]:
        words, out, cur = text.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > n:
                out.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            out.append(cur)
        return out[:3] or [""]

    st = group_status(records, expected)
    row_h = 26
    height = 130 + 60 + len(st) * 30 + 60 + sum(max(2, len(wrap(r["summary"], wrap_chars))) * row_h + 14
                                                for r in shown) + 60
    im = Image.new("RGB", (W, height), BG)
    dr = ImageDraw.Draw(im)
    dr.text((60, 40), title, font=f_b, fill=INK)
    y = 110
    dr.text((60, y), "Groups", font=font(24, True), fill=INK)
    y += 44
    for g, v in st.items():
        color = ACCENT if v["status"] in (RESULT_FAIL, RESULT_NOTM) else INK
        dr.text((60, y), f"{g[:34]:<36} {v['status']:<14} {v['measurements']} measurement(s)", font=f, fill=color)
        y += 30
    y += 30
    x = 60
    for name, width in cols:
        dr.text((x, y), name, font=font(20, True), fill=INK)
        x += width
    y += 34
    dr.line([60, y - 6, W - 60, y - 6], fill=INK, width=2)
    for i, r in enumerate(shown):
        rows = wrap(r["summary"], wrap_chars)
        h = max(2, len(rows)) * row_h + 14
        if i % 2 == 0:
            dr.rectangle([60, y - 4, W - 60, y + h - 6], fill=STRIPE)
        color = ACCENT if r["result"] in (RESULT_FAIL, RESULT_NOTM) else INK
        x = 60
        dr.text((x, y), ",".join(r["groups"])[:16] or "-", font=f, fill=INK)
        x += cols[0][1]
        dr.text((x, y), r["tool"][:24], font=f_s, fill=INK)
        dr.text((x, y + row_h), Path(r["file"]).stem[:26], font=font(15), fill=MUTED)
        x += cols[1][1]
        dr.text((x, y), r["result"], font=font(19, True), fill=color)
        x += cols[2][1]
        for j, s in enumerate(rows):
            dr.text((x, y + j * row_h), s, font=f_s, fill=INK)
        y += h
    im.save(path)


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(prog="summary",
                                 description="Collects measurement JSON files into one Markdown table "
                                             "(status per group, FAIL > NOTM > WARN > PASS).")
    ap.add_argument("inputs", nargs="+", help="JSON files or directories (recursive)")
    ap.add_argument("--output", "-o", help="Markdown output (stdout if omitted)")
    ap.add_argument("--png", help="also render the table as PNG")
    ap.add_argument("--title", default="Measurement summary")
    ap.add_argument("--info", action="store_true", help="also list INFO records (hashes etc.)")
    ap.add_argument("--expect", action="append", default=[],
                    help="group that must appear (listed as 'not measured' if missing); repeatable")
    ap.add_argument("--json", help="combined JSON (records + group status + skipped files)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any group is FAIL or not measured, if no measurement was found, "
                         "or if an input file was skipped")
    a = ap.parse_args(argv)
    skipped: list[dict] = []
    recs = collect(a.inputs, skipped)
    if skipped:
        print(f"[summary] skipped {len(skipped)} file(s) that are not measurements", file=sys.stderr)
    md = markdown(recs, a.title, a.info, a.expect, skipped)
    if a.output:
        Path(a.output).write_text(md, encoding="utf-8")
    else:
        print(md)
    if a.png:
        draw_png(recs, a.title, a.png, a.info, a.expect)
    if a.json:
        Path(a.json).write_text(json.dumps({"records": recs, "groups": group_status(recs, a.expect),
                                            "skipped": skipped}, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.strict:
        st = group_status(recs, a.expect)
        # same convention as gate-result/1: WARN passes the stage (exit 0) but is named; FAIL, NOTM and
        # "not measured" do not pass
        bad = [g for g, v in st.items() if v["status"] not in (RESULT_PASS, RESULT_WARN)]
        warned = [g for g, v in st.items() if v["status"] == RESULT_WARN]
        if warned:
            print(f"[summary] strict: WARN (measured with a caveat, exit 0): {', '.join(warned)}", file=sys.stderr)
        problems = [f"group(s) not PASS: {', '.join(bad)}"] if bad else []
        if not recs:
            problems.append("no measurement found")
        if skipped:
            problems.append(f"{len(skipped)} file(s) skipped")
        if problems:
            print("[summary] strict: " + "; ".join(problems), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
