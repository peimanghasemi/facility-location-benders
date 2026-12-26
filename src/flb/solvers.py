"""Exact methods for UFL.

* ``solve_compact``      the full MILP with n*m assignment variables (strong formulation)
* ``solve_benders``      Benders decomposition: master over (y, w) with closed-form cuts,
                         first on the LP relaxation with in-out stabilisation, then on the
                         integer master until the optimality gap closes
* ``lagrangian_bound``   Lagrangian relaxation of the assignment constraints with
                         subgradient optimisation, giving a lower bound and a heuristic solution
* ``local_search``       add/drop/swap heuristic used for upper bounds

All MILPs and LPs are solved with HiGHS through ``scipy.optimize.milp``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, identity, vstack

from .cuts import cut_coefficients, separate
from .instance import UFLInstance


@dataclass
class Result:
    method: str
    objective: float
    lower_bound: float
    open_facilities: np.ndarray
    seconds: float
    iterations: int = 0
    cuts: int = 0
    log: list = field(default_factory=list)

    @property
    def gap(self) -> float:
        return max(0.0, (self.objective - self.lower_bound) / max(abs(self.objective), 1e-9))


# ---------------------------------------------------------------------------
# heuristics
# ---------------------------------------------------------------------------

def greedy(inst: UFLInstance) -> np.ndarray:
    """Open facilities one by one while the cost decreases."""
    y = np.zeros(inst.n, dtype=bool)
    best = float("inf")
    while True:
        cand = [(inst.cost(np.where(np.arange(inst.n) == i, True, y)), i) for i in np.flatnonzero(~y)]
        if not cand:
            return y
        cost, i = min(cand)
        if cost >= best - 1e-9:
            return y
        y[i], best = True, cost


def local_search(inst: UFLInstance, y: np.ndarray | None = None, max_iter: int = 200) -> np.ndarray:
    """First-improvement add / drop / swap moves."""
    y = greedy(inst) if y is None else np.asarray(y, dtype=bool).copy()
    best = inst.cost(y)
    for _ in range(max_iter):
        improved = False
        for i in range(inst.n):  # add or drop
            z = y.copy()
            z[i] = ~z[i]
            cz = inst.cost(z)
            if cz < best - 1e-9:
                y, best, improved = z, cz, True
        for i in np.flatnonzero(y):  # swap
            for k in np.flatnonzero(~y):
                z = y.copy()
                z[i], z[k] = False, True
                cz = inst.cost(z)
                if cz < best - 1e-9:
                    y, best, improved = z, cz, True
                    break
        if not improved:
            break
    return y


# ---------------------------------------------------------------------------
# compact formulation
# ---------------------------------------------------------------------------

def solve_compact(inst: UFLInstance, time_limit: float = 600.0) -> Result:
    t0 = time.perf_counter()
    n, m = inst.n, inst.m
    nx = n * m  # x_ij at index i*m + j, then y_i
    cost = np.concatenate([inst.c.ravel(), inst.f])
    rows_assign = coo_matrix((np.ones(nx), (np.tile(np.arange(m), n), np.arange(nx))), shape=(m, nx))
    a_assign = hstack([rows_assign, csr_matrix((m, n))])
    link_y = coo_matrix((-np.ones(nx), (np.arange(nx), np.repeat(np.arange(n), m))), shape=(nx, n))
    a_link = hstack([identity(nx), link_y])
    cons = [LinearConstraint(a_assign, 1, 1), LinearConstraint(a_link, -np.inf, 0)]
    integrality = np.concatenate([np.zeros(nx), np.ones(n)])
    res = milp(cost, constraints=cons, integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 1e-9})
    y = res.x[nx:] > 0.5
    lb = getattr(res, "mip_dual_bound", None)
    lb = res.fun if lb is None or not np.isfinite(lb) else lb
    return Result("compact MILP", inst.cost(y), float(lb), y, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Benders decomposition
# ---------------------------------------------------------------------------

class _Master:
    """Master problem over (y, w) with an explicit pool of Benders cuts."""

    def __init__(self, inst: UFLInstance):
        self.inst = inst
        self.rows: list = []
        self.rhs: list[float] = []
        self.keys: set = set()

    def add_cuts(self, ck: np.ndarray, only: np.ndarray | None = None) -> int:
        inst = self.inst
        a = cut_coefficients(inst.c, ck)
        added = 0
        for j in (range(inst.m) if only is None else only):
            key = (j, round(float(ck[j]), 9))
            if key in self.keys:
                continue
            self.keys.add(key)
            row = np.zeros(inst.n + inst.m)
            row[: inst.n] = a[:, j]
            row[inst.n + j] = 1.0
            self.rows.append(row)
            self.rhs.append(float(ck[j]))
            added += 1
        return added

    def solve(self, integer: bool, time_limit: float) -> tuple[np.ndarray, np.ndarray, float]:
        inst = self.inst
        n, m = inst.n, inst.m
        cost = np.concatenate([inst.f, np.ones(m)])
        cons = [LinearConstraint(np.concatenate([np.ones(n), np.zeros(m)])[None, :], 1, np.inf)]
        if self.rows:
            cons.append(LinearConstraint(csr_matrix(np.vstack(self.rows)), np.array(self.rhs), np.inf))
        lb = np.concatenate([np.zeros(n), inst.c.min(axis=0)])  # w_j >= cheapest assignment
        ub = np.concatenate([np.ones(n), np.full(m, np.inf)])
        integrality = np.concatenate([np.ones(n) if integer else np.zeros(n), np.zeros(m)])
        res = milp(cost, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
                   options={"time_limit": time_limit, "mip_rel_gap": 1e-9})
        if res.x is None:
            raise RuntimeError(f"master problem failed: {res.message}")
        return res.x[:n], res.x[n:], float(res.fun)


def solve_benders(inst: UFLInstance, tol: float = 1e-6, max_iter: int = 500, in_out: bool = True,
                  use_cpp: bool = True, time_limit: float = 600.0) -> Result:
    """Two-phase Benders decomposition.

    Phase 1 solves the LP relaxation of the master with Kelley cuts, stabilised
    by the in-out method of Ben-Ameur and Neto: cuts are separated at a point
    between the current master solution and a stability centre, which avoids
    the zig-zagging of plain cutting planes. Phase 2 re-solves the master with
    integer y and adds cuts at integer points until the bounds meet.
    """
    t0 = time.perf_counter()
    master = _Master(inst)
    log = []
    y_best = local_search(inst)
    ub = inst.cost(y_best)

    # phase 1: LP relaxation with in-out stabilisation
    center = np.full(inst.n, 1.0)  # all open is in the interior of the feasible y region
    lam = 0.5
    it = 0
    stall = 0
    lb_lp = -np.inf
    while it < max_iter:
        it += 1
        y, w, val = master.solve(integer=False, time_limit=time_limit)
        lb_lp = max(lb_lp, val)
        sep = lam * y + (1 - lam) * center if in_out else y
        ck, phi = separate(inst.c, sep, use_cpp)
        added = master.add_cuts(ck)
        ck2, phi2 = separate(inst.c, y, use_cpp)
        viol = phi2 - w
        added += master.add_cuts(ck2, np.flatnonzero(viol > tol))
        log.append(("lp", it, lb_lp, float(inst.f @ y + phi2.sum())))
        center = 0.5 * center + 0.5 * y
        if viol.max(initial=0.0) <= tol * max(1.0, abs(val)):
            stall += 1
            lam = 1.0  # converge on the true point
            if stall >= 2 or not in_out:
                break
        if added == 0:
            break

    # phase 2: integer master
    lb = lb_lp
    while it < max_iter and time.perf_counter() - t0 < time_limit:
        it += 1
        y, w, val = master.solve(integer=True, time_limit=time_limit)
        lb = max(lb, val)
        yi = y > 0.5
        cost_y = inst.cost(yi)
        if cost_y < ub - 1e-9:
            ub, y_best = cost_y, yi
        log.append(("mip", it, lb, ub))
        if (ub - lb) <= tol * max(1.0, abs(ub)):
            break
        ck, phi = separate(inst.c, yi.astype(float), use_cpp)
        if master.add_cuts(ck, np.flatnonzero(phi - w > tol)) == 0:
            break
    return Result("Benders", ub, lb, y_best, time.perf_counter() - t0, it, len(master.rows), log)


# ---------------------------------------------------------------------------
# Lagrangian relaxation
# ---------------------------------------------------------------------------

def lagrangian_bound(inst: UFLInstance, iters: int = 300, seed: int = 0) -> Result:
    """Relax sum_i x_ij = 1 with multipliers u_j.

    L(u) = sum_j u_j + sum_i min(0, f_i + sum_j min(0, c_ij - u_j)), solved in closed form.
    Multipliers are updated by subgradient steps with the Polyak rule.
    """
    t0 = time.perf_counter()
    y_best = local_search(inst)
    ub = inst.cost(y_best)
    u = inst.c.min(axis=0).copy()
    best_lb, step = -np.inf, 2.0
    no_improve = 0
    for k in range(iters):
        red = np.minimum(0.0, inst.c - u[None, :])
        open_val = inst.f + red.sum(axis=1)
        y = open_val < 0
        if not y.any():
            y[np.argmin(open_val)] = True
        lval = u.sum() + np.minimum(0.0, open_val).sum()
        if lval > best_lb + 1e-9:
            best_lb, no_improve = lval, 0
        else:
            no_improve += 1
            if no_improve >= 20:
                step, no_improve = step / 2, 0
        x = (inst.c - u[None, :] < 0) & y[:, None]
        g = 1.0 - x.sum(axis=0)
        if k % 10 == 0 and y.any():
            cand = local_search(inst, y, max_iter=20)
            cc = inst.cost(cand)
            if cc < ub:
                ub, y_best = cc, cand
        gg = float(g @ g)
        if gg == 0 or step < 1e-6:
            break
        u = u + step * (ub - lval) / gg * g
    return Result("Lagrangian + local search", ub, best_lb, y_best, time.perf_counter() - t0, k + 1)


# LP relaxation of the compact formulation, used to measure the integrality gap
def lp_relaxation_value(inst: UFLInstance) -> float:
    n, m = inst.n, inst.m
    nx = n * m
    cost = np.concatenate([inst.c.ravel(), inst.f])
    rows_assign = coo_matrix((np.ones(nx), (np.tile(np.arange(m), n), np.arange(nx))), shape=(m, nx))
    a = vstack([hstack([rows_assign, csr_matrix((m, n))]),
                hstack([identity(nx), coo_matrix((-np.ones(nx), (np.arange(nx), np.repeat(np.arange(n), m))),
                                                 shape=(nx, n))])])
    lo = np.concatenate([np.ones(m), np.full(nx, -np.inf)])
    hi = np.concatenate([np.ones(m), np.zeros(nx)])
    res = milp(cost, constraints=[LinearConstraint(a, lo, hi)], bounds=Bounds(0, 1))
    return float(res.fun)
