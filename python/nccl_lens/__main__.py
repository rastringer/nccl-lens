"""Command-line entry point: ``nccl-lens diagnose trace.jsonl``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .diagnose import diagnose, format_report
from .trace import TraceError, load_trace, validate_trace


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nccl-lens",
        description="Diagnose stragglers in distributed GPU collectives.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("diagnose", help="attribute excess collective latency from a v2 trace")
    p.add_argument("trace", type=Path, help="path to a trace.jsonl file")
    p.add_argument(
        "--baseline-ms",
        type=float,
        default=None,
        help="known-healthy duration for the op/size in ms (default: fastest observed iteration)",
    )
    p.add_argument(
        "--tolerance-ms",
        type=float,
        default=None,
        help="noise threshold in ms (default: max(2*clock residual, 10%% of baseline))",
    )
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command != "diagnose":
        return 1

    if args.baseline_ms is not None and args.baseline_ms <= 0:
        parser.error("--baseline-ms must be positive")
    if args.tolerance_ms is not None and args.tolerance_ms < 0:
        parser.error("--tolerance-ms must be >= 0")

    try:
        records = load_trace(args.trace)
        validate_trace(records)
    except TraceError as exc:
        print(f"nccl-lens: {exc}", file=sys.stderr)
        return 2

    summaries = diagnose(
        records,
        baseline_us=None if args.baseline_ms is None else args.baseline_ms * 1000.0,
        tolerance_us=None if args.tolerance_ms is None else args.tolerance_ms * 1000.0,
    )
    if not summaries:
        print("nccl-lens: no non-warmup records in trace", file=sys.stderr)
        return 1

    if args.json:
        json.dump([summary.to_dict() for summary in summaries], sys.stdout, indent=2)
        print()
    else:
        print(format_report(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
