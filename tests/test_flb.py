import itertools

import numpy as np
import pytest

from flb import (
    UFLInstance,
    cpp_available,
    lagrangian_bound,
    local_search,
    lp_relaxation_value,
    random_euclidean,
    random_uniform,
    read_orlib,
    separate,
    separate_py,
    solve_benders,
    solve_compact,
)
from flb.cuts import cut_coefficients


def brute_force(inst):
    best = float("inf")
    for mask in itertools.product([False, True], repeat=inst.n):
        if any(mask):
            best = min(best, inst.cost(np.array(mask)))
    return best


@pytest.fixture(params=[0, 1, 2])
def tiny(request):
    return random_uniform(8, 12, seed=request.param)


def test_compact_matches_brute_force(tiny):
    assert solve_compact(tiny).objective == pytest.approx(brute_force(tiny))


@pytest.mark.parametrize("in_out", [True, False])
def test_benders_matches_brute_force(tiny, in_out):
    r = solve_benders(tiny, in_out=in_out)
    assert r.objective == pytest.approx(brute_force(tiny))
    assert r.gap < 1e-6


def test_benders_equals_compact_on_harder_instance():
    inst = random_uniform(20, 40, seed=5)
    assert solve_benders(inst).objective == pytest.approx(solve_compact(inst).objective, rel=1e-9)


def test_lagrangian_bound_is_valid_and_close():
    inst = random_uniform(20, 40, seed=6)
    opt = solve_compact(inst).objective
    r = lagrangian_bound(inst)
    assert r.lower_bound <= opt + 1e-6
    assert r.objective >= opt - 1e-6
    assert r.lower_bound >= 0.97 * opt


def test_lp_relaxation_is_lower_bound():
    inst = random_uniform(15, 30, seed=7)
    assert lp_relaxation_value(inst) <= solve_compact(inst).objective + 1e-6


def test_cut_is_tight_at_separation_point_and_valid_everywhere():
    rng = np.random.default_rng(0)
    inst = random_uniform(10, 15, seed=8)
    y = rng.random(inst.n)
    y /= max(y.sum(), 1.0) / 1.5  # make sum(y) >= 1
    ck, phi = separate_py(inst.c, y)
    a = cut_coefficients(inst.c, ck)
    assert np.allclose(ck - a.T @ y, phi)  # tight
    for _ in range(50):  # valid for random integer points
        z = rng.random(inst.n) < 0.4
        if not z.any():
            continue
        _, phi_z = separate_py(inst.c, z.astype(float))
        assert np.all(ck - a.T @ z.astype(float) <= phi_z + 1e-7)


@pytest.mark.skipif(not cpp_available(), reason="C++ library not built")
def test_cpp_and_python_separation_agree():
    inst = random_euclidean(40, 60, seed=9)
    y = np.random.default_rng(1).random(inst.n) * 0.1
    for a, b in zip(separate(inst.c, y, use_cpp=True), separate_py(inst.c, y), strict=True):
        assert np.allclose(a, b)


def test_local_search_never_worse_than_greedy_start():
    inst = random_euclidean(25, 40, seed=10)
    y = local_search(inst)
    assert inst.cost(y) <= inst.cost(np.ones(inst.n, bool))


def test_read_orlib(tmp_path):
    p = tmp_path / "cap_small.txt"
    p.write_text("2 3\n10 7.5\n10 3.0\n5\n1.0 2.0\n5\n4.0 1.0\n5\n2.0 2.5\n")
    inst = read_orlib(p)
    assert inst.n == 2 and inst.m == 3
    assert inst.f.tolist() == [7.5, 3.0]
    assert inst.c[:, 1].tolist() == [4.0, 1.0]
    assert solve_benders(inst).objective == pytest.approx(brute_force(inst))


def test_invalid_instance():
    with pytest.raises(ValueError):
        UFLInstance(np.ones(3), np.ones((2, 4)))
