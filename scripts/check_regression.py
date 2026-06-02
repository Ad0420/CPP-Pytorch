#!/usr/bin/env python3
"""Compare a Google Benchmark JSON run against a stored baseline.

Flags any benchmark whose median got slower than the baseline by more than the
threshold. Use --update to write the current run as the new baseline.

  python scripts/check_regression.py --results build/bench_results/latest.json \
      --baseline bench/baselines/cpu.json
  python scripts/check_regression.py --results build/bench_results/latest.json \
      --baseline bench/baselines/cpu.json --update
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys


def load_medians(path: str) -> dict[str, float]:
    """Map benchmark name -> median real_time (ns). Falls back to single runs."""
    with open(path) as fh:
        data = json.load(fh)

    medians: dict[str, float] = {}
    for b in data.get("benchmarks", []):
        agg = b.get("aggregate_name")
        # When run with --benchmark_repetitions, prefer the median aggregate.
        if agg == "median":
            medians[b["run_name"]] = b["real_time"]
        elif agg is None and b["run_name"] not in medians:
            medians[b["run_name"]] = b["real_time"]
    return medians


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="fractional slowdown that counts as a regression (default 5%%)")
    ap.add_argument("--update", action="store_true",
                    help="overwrite the baseline with the current results")
    args = ap.parse_args()

    if args.update:
        shutil.copyfile(args.results, args.baseline)
        print(f"baseline updated: {args.baseline}")
        return 0

    try:
        base = load_medians(args.baseline)
    except FileNotFoundError:
        print(f"no baseline at {args.baseline} — run with --update to create one")
        return 0

    cur = load_medians(args.results)

    regressions = []
    print(f"{'benchmark':<28} {'baseline':>12} {'current':>12} {'delta':>9}")
    print("-" * 63)
    for name in sorted(cur):
        c = cur[name]
        b = base.get(name)
        if b is None:
            print(f"{name:<28} {'(new)':>12} {c:>10.1f}ns {'--':>9}")
            continue
        delta = (c - b) / b
        mark = "  REGRESS" if delta > args.threshold else ""
        if delta > args.threshold:
            regressions.append((name, b, c, delta))
        print(f"{name:<28} {b:>10.1f}ns {c:>10.1f}ns {delta:>+8.1%}{mark}")

    if regressions:
        print(f"\nFAIL: {len(regressions)} benchmark(s) regressed > {args.threshold:.0%}")
        return 1
    print("\nOK: no regressions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
