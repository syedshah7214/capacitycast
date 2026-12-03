"""CapacityCast command line.

    python -m capacitycast forecast usage.csv
    python -m capacitycast forecast usage.csv --horizon 180 --format json

CSV columns: timestamp, resource, used_gb, capacity_gb (hourly or finer, at least 7 days).
Exit codes: 0 = all OK, 1 = something is WARNING/CRITICAL/FULL, 2 = invalid input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .forecast import ForecastError, analyze


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="capacitycast", description="Forecast when disks and volumes run out of space")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("csv")
    f.add_argument("--horizon", type=int, default=120, help="days to forecast (7-365)")
    f.add_argument("--format", choices=["text", "json"], default="text")
    args = p.parse_args(argv)
    try:
        res = analyze(Path(args.csv).read_text(encoding="utf-8"), args.horizon)
    except (OSError, ForecastError) as exc:
        print(f"capacitycast: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        for r in res["resources"]:
            r.pop("history")
            r.pop("forecast")
        print(json.dumps(res, indent=2))
    else:
        print(f"CapacityCast: {len(res['resources'])} volumes, horizon {res['horizon_days']} days")
        for r in res["resources"]:
            when = (
                f"full in {r['days_left']} d (worst {r['days_left_worst']} d)"
                if r["days_left"] is not None
                else (
                    f"worst case {r['days_left_worst']} d"
                    if r["days_left_worst"] is not None
                    else "not full within horizon"
                )
            )
            resize = f"  -> resize to {r['resize_to_gb']} GB" if r["resize_to_gb"] else ""
            print(
                f"  {r['status']:<8} {r['resource']:<24} {r['used_pct']:>5}%  {r['growth_gb_per_day']:>+7} GB/d  {when}{resize}"
            )
            for x in r["findings"]:
                print(f"           ! {x}")
    return 0 if all(r["status"] == "OK" for r in res["resources"]) else 1
