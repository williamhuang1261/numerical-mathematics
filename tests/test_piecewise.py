import numpy as np
import pytest

from nummath import nodes
from nummath.errors import max_norm_error
from nummath.interpolation import (
    BarycentricInterpolator,
    PiecewisePolynomialInterpolator,
    piecewise_nodes,
)


def runge(x):
    return 1.0 / (x**2 + 1.0)


def observed_order(f, a, b, n, Ks, kind="equidistant"):
    """log2 of the error ratio when the number of subintervals doubles."""
    errs = []
    for K in Ks:
        x = piecewise_nodes(K, n, a, b, kind)
        errs.append(max_norm_error(f, PiecewisePolynomialInterpolator(x, f(x), n), a, b, 4001))
    return np.log2(np.array(errs[:-1]) / np.array(errs[1:]))


@pytest.mark.parametrize("kind", ["equidistant", "chebyshev_extrema"])
def test_piecewise_nodes_layout(kind):
    x = piecewise_nodes(3, 4, -1, 2, kind)
    assert x.size == 3 * 4 + 1
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(x[::4], [-1, 0, 1, 2])


def test_piecewise_nodes_rejects_nodes_without_endpoints():
    with pytest.raises(ValueError):
        piecewise_nodes(3, 2, kind="chebyshev_roots")


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_convergence_order_is_degree_plus_one(n):
    # error O(h^(n+1)) as the number of subintervals K doubles
    orders = observed_order(np.exp, 0, 1, n, [4, 8, 16])
    assert orders[-1] == pytest.approx(n + 1, abs=0.3)


def test_no_runge_phenomenon():
    # the course report: global equidistant n=30 on [-5, 5] has error ~2388,
    # piecewise quadratics with the same 31 nodes converge
    x = piecewise_nodes(15, 2, -5, 5)
    err_piecewise = max_norm_error(runge, PiecewisePolynomialInterpolator(x, runge(x), 2), -5, 5)
    err_global = max_norm_error(runge, BarycentricInterpolator(x, runge(x)), -5, 5)
    assert err_piecewise < 1e-2
    assert err_global > 1e3


def test_interpolates_and_is_continuous():
    x = piecewise_nodes(5, 3, 0, 2)
    p = PiecewisePolynomialInterpolator(x, np.sin(x), 3)
    np.testing.assert_allclose(p(x), np.sin(x), atol=1e-14)
    eps = 1e-10
    for v in x[3:-1:3]:  # interior breakpoints
        assert p(v - eps) == pytest.approx(p(v + eps), abs=1e-8)


def test_reproduces_polynomials_of_piece_degree():
    q = np.polynomial.Polynomial([1, -2, 0.5, 3])
    x = piecewise_nodes(4, 3, -2, 2)
    t = np.linspace(-2.5, 2.5, 201)  # including extrapolation
    np.testing.assert_allclose(PiecewisePolynomialInterpolator(x, q(x), 3)(t), q(t), atol=1e-11)


def test_unsorted_nodes():
    x = piecewise_nodes(3, 2, 0, 1)
    perm = np.random.default_rng(0).permutation(x.size)
    p = PiecewisePolynomialInterpolator(x[perm], np.cos(x[perm]), 2)
    q = PiecewisePolynomialInterpolator(x, np.cos(x), 2)
    t = np.linspace(0, 1, 51)
    np.testing.assert_allclose(p(t), q(t))
    assert p.degree == 2


@pytest.mark.parametrize(
    "x,degree", [(nodes.equidistant(5), 2), ([0.0], 1), (nodes.equidistant(4), 0), ([0, 1], 1.5)]
)
def test_invalid_layout(x, degree):
    with pytest.raises(ValueError):
        PiecewisePolynomialInterpolator(x, np.ones(len(x)), degree)
