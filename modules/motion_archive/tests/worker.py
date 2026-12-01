"""Subprocess worker for the concurrency tests: runs `add` for each prepared clip folder in-process."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src"), str(HERE.parents[2] / "python" / "src")]

from motion_archive import cli  # noqa: E402


def main():
    base = sys.argv[1]
    bad = 0
    for d in sys.argv[2:]:
        d = Path(d)
        code = cli.main(["--archive", base, "add", "--l1", str(d / "clip.npz"), "--model", str(d / "model.xml"),
                         "--l0", str(d / "l0.json"), "--provenance", str(d / "prov.json"), "--lock-wait", "120"])
        bad += code != 0
    raise SystemExit(1 if bad else 0)


main()
