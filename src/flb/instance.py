"""Uncapacitated facility location (UFL) instances.

    min  sum_i f_i y_i + sum_{i,j} c_ij x_ij
    s.t. sum_i x_ij = 1            for every customer j
         x_ij <= y_i               for every facility i and customer j
         y_i in {0, 1}, x_ij >= 0
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class UFLInstance:
    f: np.ndarray   # opening costs, shape (n,)
    c: np.ndarray   # assignment costs, shape (n, m): facility x customer
    name: str = "ufl"

    def __post_init__(self):
        f = np.asarray(self.f, dtype=float)
        c = np.asarray(self.c, dtype=float)
        if c.ndim != 2 or c.shape[0] != f.size:
            raise ValueError("c must have shape (n_facilities, n_customers)")
        if (f < 0).any() or (c < 0).any():
            raise ValueError("costs must be non-negative")
        object.__setattr__(self, "f", f)
        object.__setattr__(self, "c", c)

    @property
    def n(self) -> int:
        return self.f.size

    @property
    def m(self) -> int:
        return self.c.shape[1]

    def cost(self, open_mask: np.ndarray) -> float:
        """Cost of a solution given by its set of open facilities."""
        y = np.asarray(open_mask, dtype=bool)
        if not y.any():
            return float("inf")
        return float(self.f[y].sum() + self.c[y].min(axis=0).sum())


def random_euclidean(n: int, m: int, open_cost: float | tuple[float, float] = (2000.0, 4000.0),
                     seed: int = 0) -> UFLInstance:
    """Facilities and customers uniform in a 1000 x 1000 square, cost = distance x demand."""
    rng = np.random.default_rng(seed)
    fac = rng.uniform(0, 1000, size=(n, 2))
    cus = rng.uniform(0, 1000, size=(m, 2))
    demand = rng.integers(1, 10, size=m)
    dist = np.linalg.norm(fac[:, None, :] - cus[None, :, :], axis=2)
    if isinstance(open_cost, tuple):
        f = rng.uniform(*open_cost, size=n)
    else:
        f = np.full(n, float(open_cost))
    return UFLInstance(f=f, c=dist * demand[None, :] / 10.0, name=f"euclid_{n}x{m}_s{seed}")


def read_orlib(path: str | Path) -> UFLInstance:
    """Read an uncapacitated instance in OR-Library ``cap`` format (capacities ignored)."""
    tok = Path(path).read_text().split()
    n, m = int(tok[0]), int(tok[1])
    pos = 2
    f = []
    for _ in range(n):
        pos += 1  # capacity (or the word 'capacity')
        f.append(float(tok[pos]))
        pos += 1
    c = np.zeros((n, m))
    for j in range(m):
        pos += 1  # demand
        for i in range(n):
            c[i, j] = float(tok[pos])
            pos += 1
    return UFLInstance(np.array(f), c, name=Path(path).stem)


def random_uniform(n: int, m: int, f_range: tuple[float, float] = (1000.0, 2000.0),
                   c_range: tuple[float, float] = (1000.0, 2000.0), seed: int = 0) -> UFLInstance:
    """Non-metric instances with uniform costs, in the spirit of Koerkel and Ghosh.

    With opening and assignment costs in the same range these instances have a
    clear LP gap and are much harder than Euclidean ones.
    """
    rng = np.random.default_rng(seed)
    return UFLInstance(rng.uniform(*f_range, size=n), rng.uniform(*c_range, size=(n, m)),
                       name=f"uniform_{n}x{m}_s{seed}")
