"""pipeline-run: run the stages of a manifest with a provenance cache, the GPU lock and atomic outputs.

Usage: pipeline-run MANIFEST.toml [--work DIR] [--cache | --resume | --no-cache] [--from STAGE | --only STAGE]
                    [--dry-run] [--format md|json] [--lock-wait S] [--lock-max-wait S] [--gpu-lock DIR]

Exit codes (same as every render_qa tool): 0 every stage PASS, WARN or CACHE (a cache hit is reported as WARN, never PASS); 1 a stage FAIL or NOTM (or nothing
measured); 2 bad command line or manifest; 3 unreadable or missing file, tool or input; 4 internal error;
130 interrupted by Ctrl+C. A stage that was not measured never counts as a pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .. import gates, provenance
from . import manifest as mf
from . import report
from .mask import mask
from .runner import IoProblem, Options, Runner, UsageProblem
from ..config import guard as _config_guard

EXIT_INTERRUPTED = 130


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pipeline-run", description="Run the stages of a pipeline manifest.",
                                 epilog="Exit codes: 0 pass/warn/cache, 1 FAIL or NOTM, 2 usage or manifest error, "
                                        "3 I/O error, 4 internal error, 130 interrupted.")
    ap.add_argument("manifest", help="pipeline manifest (TOML)")
    ap.add_argument("--work", help="directory for .pipeline/ (state, logs, table); default: the manifest directory")
    ap.add_argument("--resume", action="store_true",
                    help="continue a run in this work directory: like --cache, a stage whose key (recomputed now) "
                         "matches a recorded PASS is reused, so the run is preliminary, never final. Cannot be "
                         "combined with --no-cache, --from or --only")
    ap.add_argument("--cache", action="store_true",
                    help="opt in: reuse a stage whose key matches a recorded PASS (best-effort, not proof; a run with a "
                         "cache hit is never final). Default: every stage runs")
    ap.add_argument("--no-cache", action="store_true", help="run every stage (this is the default); cannot be combined with --cache or --resume")
    ap.add_argument("--strict-cache", action="store_true",
                    help="a cached stage whose observed (not keyed) inputs changed runs again instead of being "
                         "reported as CACHE (drift: ...)")
    ap.add_argument("--from", dest="from_stage", metavar="STAGE", help="run this stage and every later one")
    ap.add_argument("--only", metavar="STAGE", help="run only this stage (its upstream stages must have good results)")
    ap.add_argument("--dry-run", action="store_true", help="show which stages would be cached or run; run nothing")
    ap.add_argument("--format", choices=("md", "json"), default="md", help="how the table is printed (default: md)")
    ap.add_argument("--lock-wait", type=float, default=30.0, metavar="S",
                    help="seconds between attempts while the GPU lock is busy (default 30)")
    ap.add_argument("--lock-max-wait", type=float, default=3600.0, metavar="S",
                    help="give up on the GPU lock after this many seconds; the stage is then NOTM (default 3600)")
    ap.add_argument("--gpu-lock", metavar="DIR", help="opt in to the GPU lock in this directory (default: RENDER_QA_GPU_LOCK or paths.gpu_lock; if none is set, lock = \"gpu\" stages run unlocked)")
    return ap


def _dry_run_text(res) -> str:
    lines = [f"pipeline-run --dry-run: {res.manifest.name}", ""]  # made ASCII below: a cp1252 pipe must not crash
    for i, r in enumerate(res.stages, 1):
        extra = "; ".join(x for x in [r.detail, *r.notes] if x)
        lines.append(f"{i}. {r.name}: {r.status}" + (f" ({extra})" if extra else ""))
    return report._ascii(mask("\n".join(lines))) + "\n"


@_config_guard
def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        x = build_parser().parse_args(args)
    except SystemExit as e:
        return gates.EXIT_USAGE if e.code not in (0, None) else gates.EXIT_OK
    if x.no_cache and (x.cache or x.resume):
        print("pipeline-run: --no-cache cannot be combined with --cache or --resume", file=sys.stderr)
        return gates.EXIT_USAGE
    if x.gpu_lock is not None and not x.gpu_lock.strip():
        print("pipeline-run: --gpu-lock needs a folder (a blank value is not a lock setting)", file=sys.stderr)
        return gates.EXIT_USAGE
    if x.lock_wait < 0 or x.lock_max_wait < 0:
        print("pipeline-run: --lock-wait and --lock-max-wait must not be negative", file=sys.stderr)
        return gates.EXIT_USAGE
    try:
        m = mf.load(x.manifest)
        opts = Options(work=Path(x.work) if x.work else None, resume=x.resume, from_stage=x.from_stage, only=x.only,
                       no_cache=x.no_cache, cache=x.cache, strict_cache=x.strict_cache, dry_run=x.dry_run, lock_wait_s=x.lock_wait, lock_max_wait_s=x.lock_max_wait,
                       gpu_lock_path=Path(x.gpu_lock.strip()) if x.gpu_lock else None)
        res = Runner(m, opts).run()
        if x.dry_run:
            sys.stdout.write(_dry_run_text(res))
            return gates.EXIT_FAIL if any(r.status in ("NOTM", "WOULD-NOTM") for r in res.stages) else gates.EXIT_OK
        if x.format == "json":
            sys.stdout.write(json.dumps(report.table_dict(res), indent=2, ensure_ascii=True) + "\n")
        else:
            sys.stdout.write(report.markdown(res))
        return res.exit_code()
    except mf.ManifestError as e:
        print("pipeline-run: bad manifest:\n  " + "\n  ".join(e.errors), file=sys.stderr)
        return gates.EXIT_USAGE
    except UsageProblem as e:
        print(f"pipeline-run: {e}", file=sys.stderr)
        return gates.EXIT_USAGE
    except (IoProblem, provenance.ToolProbeError) as e:
        print(f"pipeline-run: {e}", file=sys.stderr)
        return gates.EXIT_IO
    except OSError as e:
        print(f"pipeline-run: {e}", file=sys.stderr)
        return gates.EXIT_IO
    except KeyboardInterrupt:
        print("pipeline-run: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except SystemExit as e:
        if isinstance(e.code, int):
            print(f"pipeline-run: terminated (signal {e.code - 128 if e.code > 128 else e.code})", file=sys.stderr)
            return e.code
        raise
    except Exception as e:  # noqa: BLE001  internal error: never mixed with FAIL (1)
        print(f"pipeline-run: internal error: {type(e).__name__}: {e}", file=sys.stderr)
        return gates.EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
