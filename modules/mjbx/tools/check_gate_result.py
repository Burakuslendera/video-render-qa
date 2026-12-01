"""Check that `mjbx check` documents are valid `gate-result/1` and that their exit codes follow the Python rule.

The Rust test `ten_of_ten_negative_fixtures_fail_and_the_positive_fixture_passes` writes one document and one
`.exit` file per fixture into the directory named by the environment variable MJBX_CHECK_DUMP. This script
reads each document with `render_qa.gates.loads` (the reference reader, which rejects unknown keys) and
compares `gates.exit_code(doc)` and `gates.overall(doc)` with what the Rust code said.

    MJBX_CHECK_DUMP=<empty dir> cargo test -p mjbx-io --test check ten_of_ten
    python -I modules/mjbx/tools/check_gate_result.py <that dir>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python" / "src"))
from render_qa import gates  # noqa: E402


def main(d):
    files = sorted(Path(d).glob("*.json"))
    if not files:
        print("no documents found")
        return 2
    bad = 0
    for f in files:
        doc = gates.loads(f.read_text(encoding="utf-8"))
        want = int(f.with_suffix(".exit").read_text())
        got = gates.exit_code(doc)
        ok = want == got
        status = {g["id"]: g["status"] for g in doc["gates"]}
        lessons = all(g.get("lesson") for g in doc["gates"])
        print(f"{f.name}: overall={gates.overall(doc)} exit rust={want} python={got} gates={len(status)} "
              f"lessons={lessons} {'OK' if ok and lessons else 'MISMATCH'}")
        if f.name.startswith("negative_") and status[f.stem.split("_")[1]] != "FAIL":
            print("  negative fixture did not FAIL its own gate")
            ok = False
        bad += not (ok and lessons)
    print("documents:", len(files), "mismatches:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
