# facility-location-benders

Exact and heuristic algorithms for the uncapacitated facility location problem
(UFL), with a focus on Benders decomposition.

```
min  sum_i f_i y_i + sum_ij c_ij x_ij
s.t. sum_i x_ij = 1   for all customers j
     x_ij <= y_i       for all facilities i, customers j
     y_i in {0,1},  x_ij >= 0
```

| Method | Module | Idea |
|---|---|---|
| Compact MILP | `flb.solve_compact` | strong formulation with all `n·m` assignment variables, solved with HiGHS |
| Benders decomposition | `flb.solve_benders` | master over `y` and one variable `w_j` per customer; cuts are separated in closed form, no LP subproblems |
| In-out stabilisation | `solve_benders(in_out=True)` | cuts separated between the master solution and a stability centre (Ben-Ameur and Neto) |
| Lagrangian relaxation | `flb.lagrangian_bound` | assignment constraints relaxed, subgradient optimisation, lower bound plus local search for upper bounds |
| C++ separation | `cpp/ufl_cuts.cpp` | the cut separation routine in C++, loaded through `ctypes` when built |

## Closed-form Benders cuts

For fixed `y` the subproblem splits by customer. Customer `j` is served by
filling the cheapest facilities up to their capacity `y_i` until one unit is
assigned; the facility `k` where this happens defines the cut

```
w_j >= c_kj - sum_i max(c_kj - c_ij, 0) · y_i
```

which is valid for every `y` and tight at the current point. Because the cut
comes from a sort instead of an LP, separation is fast enough to generate
thousands of cuts. This follows the idea behind the Benders approach for large
facility location problems of Fischetti, Ljubić and Sinnl (Management Science, 2017).
The two-phase scheme first solves the LP relaxation of the master with
stabilised cutting planes and then switches to the integer master.

## Benchmark

`python benchmarks/run_benchmark.py` (HiGHS through SciPy, C++ separation, standard laptop CPU):

| Instance | Compact MILP | Benders | Benders + in-out | Lagrangian + LS (gap) |
|---|---|---|---|---|
| Euclidean 80 × 150 | 2.99 s | 1.35 s | **0.69 s** | 0.17 s (0.94 %) |
| Euclidean 120 × 200 | 0.49 s | **0.25 s** | 0.36 s | 0.03 s (0.00 %) |
| Uniform 40 × 80 | 3.75 s | **1.35 s** | 1.73 s | 0.08 s (0.80 %) |
| Uniform 50 × 100 | 11.39 s | 7.81 s | **3.66 s** | 0.12 s (0.88 %) |
| Uniform 60 × 100 | 32.95 s | 21.58 s | **17.89 s** | 0.22 s (1.29 %) |

All exact methods prove optimality. Euclidean instances have an almost
integral LP relaxation and are easy; the non-metric uniform instances, in the
spirit of Körkel and Ghosh, have an LP gap of around one percent and show the
advantage of decomposition. Stabilisation pays off most on the harder
instances. The Lagrangian heuristic finds the optimal solution in all cases
within a fraction of a second, and its bound gap shows how much an exact method
has to close.

## Run

```bash
pip install -e ".[dev]"
make            # builds cpp/libufl_cuts.so (optional, Python fallback otherwise)
pytest
python benchmarks/run_benchmark.py
```

OR-Library `cap` files can be read with `flb.read_orlib(path)`; capacities are ignored.

## Possible extensions

* capacitated facility location with combinatorial and feasibility cuts
* branch-and-Benders-cut with lazy constraints in a single search tree
* Pareto-optimal cuts and partial decomposition
* large-scale instances from the literature (Koerkel–Ghosh, Kochetov)

## Licence

MIT
