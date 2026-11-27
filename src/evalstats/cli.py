from __future__ import annotations

import argparse
import json
import sys

from .metrics import (bootstrap_ci, difficulty_bands, mean_pass_at_k, mean_pass_hat_k,
                      pass_at_k, per_task_rates, wilson_interval)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalstats", description="pass@k, pass^k and CIs from attempt logs.")
    ap.add_argument("results", help='JSON file: {"task": [true, false, ...], ...}')
    ap.add_argument("-k", type=int, default=1)
    args = ap.parse_args(argv)
    with open(args.results, encoding="utf-8") as f:
        results = json.load(f)

    rates = list(per_task_rates(results).values())
    mean, lo, hi = bootstrap_ci(rates)
    out = {
        "tasks": len(results),
        "k": args.k,
        f"pass@{args.k}": round(mean_pass_at_k(results, args.k), 4),
        f"pass^{args.k}": round(mean_pass_hat_k(results, args.k), 4),
        "mean_solve_rate": round(mean, 4),
        "solve_rate_ci95": [round(lo, 4), round(hi, 4)],
        "bands": difficulty_bands(results),
    }
    json.dump(out, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
