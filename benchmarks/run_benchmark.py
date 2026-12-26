"""Compare compact MILP, Benders (with and without in-out stabilisation) and the Lagrangian heuristic.

    python benchmarks/run_benchmark.py            # default instance set
    python benchmarks/run_benchmark.py --quick    # small instances for CI
"""

import argparse
import csv
from pathlib import Path

from flb import cpp_available, lagrangian_bound, random_euclidean, random_uniform, solve_benders, solve_compact

p = argparse.ArgumentParser()
p.add_argument("--quick", action="store_true")
p.add_argument("--out", type=Path, default=Path("benchmarks/results.csv"))
args = p.parse_args()

if args.quick:
    instances = [random_euclidean(30, 60, seed=1), random_uniform(25, 50, seed=1)]
else:
    instances = [random_euclidean(80, 150, seed=1), random_euclidean(120, 200, seed=2),
                 random_uniform(40, 80, seed=1), random_uniform(50, 100, seed=3), random_uniform(60, 100, seed=4)]

methods = [
    ("compact MILP", lambda i: solve_compact(i)),
    ("Benders", lambda i: solve_benders(i, in_out=False)),
    ("Benders + in-out", lambda i: solve_benders(i, in_out=True)),
    ("Lagrangian + LS", lambda i: lagrangian_bound(i)),
]

print(f"C++ cut separation available: {cpp_available()}")
rows = []
print(f"{'instance':22s} {'method':18s} {'objective':>11s} {'gap %':>7s} {'seconds':>8s} {'cuts':>6s}")
for inst in instances:
    for name, solve in methods:
        r = solve(inst)
        rows.append({"instance": inst.name, "method": name, "objective": round(r.objective, 2),
                     "lower_bound": round(r.lower_bound, 2), "gap_pct": round(100 * r.gap, 3),
                     "seconds": round(r.seconds, 2), "iterations": r.iterations, "cuts": r.cuts})
        print(f"{inst.name:22s} {name:18s} {r.objective:11.1f} {100 * r.gap:7.3f} {r.seconds:8.2f} {r.cuts:6d}")

args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"saved {args.out}")
