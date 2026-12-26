"""Benders cuts for UFL in closed form.

For a fixed (possibly fractional) vector y the subproblem decomposes by
customer j into

    min sum_i c_ij x_ij  s.t.  sum_i x_ij = 1,  0 <= x_ij <= y_i,

which is solved by sorting facilities by c_ij and filling them greedily until
the assigned amount reaches 1. Let k be the facility at which this happens
(the critical facility). An optimal dual solution gives the cut

    w_j >= c_kj - sum_i max(c_kj - c_ij, 0) y_i,

which is valid for all y and tight at the current point. No LP has to be
solved, which is what makes Benders decomposition efficient for UFL (see
Fischetti, Ljubić and Sinnl, Management Science 2017). A C++ implementation of
the same routine is used automatically when the shared library is available.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_TOL = 1e-9


def separate_py(c: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (critical cost c_kj, subproblem value phi_j) for every customer."""
    n, m = c.shape
    ck = np.empty(m)
    phi = np.empty(m)
    order = np.argsort(c, axis=0, kind="stable")
    for j in range(m):
        acc, val = 0.0, 0.0
        for i in order[:, j]:
            take = min(y[i], 1.0 - acc)
            if take > _TOL:
                val += take * c[i, j]
                acc += take
            if acc >= 1.0 - _TOL:
                ck[j] = c[i, j]
                break
        else:  # sum(y) < 1: subproblem infeasible, use the largest cost (feasibility handled by master)
            ck[j] = c[order[-1, j], j]
        phi[j] = val
    return ck, phi


def _load_lib():
    here = Path(__file__).resolve()
    candidates = [Path(os.environ["FLB_CUTS_LIB"])] if "FLB_CUTS_LIB" in os.environ else []
    candidates += [here.parents[2] / "cpp" / "libufl_cuts.so", here.parent / "libufl_cuts.so"]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            lib.ufl_separate.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2 + [ctypes.c_int, ctypes.c_int] + \
                [ctypes.POINTER(ctypes.c_double)] * 2
            lib.ufl_separate.restype = None
            return lib
    return None


_LIB = _load_lib()


def cpp_available() -> bool:
    return _LIB is not None


def separate(c: np.ndarray, y: np.ndarray, use_cpp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    if use_cpp and _LIB is not None:
        cc = np.ascontiguousarray(c, dtype=np.float64)
        yy = np.ascontiguousarray(y, dtype=np.float64)
        n, m = cc.shape
        ck, phi = np.empty(m), np.empty(m)
        dp = ctypes.POINTER(ctypes.c_double)
        _LIB.ufl_separate(cc.ctypes.data_as(dp), yy.ctypes.data_as(dp), n, m,
                          ck.ctypes.data_as(dp), phi.ctypes.data_as(dp))
        return ck, phi
    return separate_py(c, y)


def cut_coefficients(c: np.ndarray, ck: np.ndarray) -> np.ndarray:
    """Coefficients a_ij = max(c_kj - c_ij, 0) so that the cut reads w_j + sum_i a_ij y_i >= c_kj."""
    return np.maximum(ck[None, :] - c, 0.0)
