from math import factorial

import numpy as np
import pytest

from nummath import nodes
from nummath.errors import interpolation_error_bound, l2_error, max_norm_error, nodal_polynomial
from nummath.interpolation import BarycentricInterpolator, LagrangeInterpolator


def runge(x):
    return 1.0 / (x**2 + 1.0)


def test_norms_of_known_difference():
    zero = lambda x: np.zeros_like(x)
    assert max_norm_error(np.sin, zero, 0, np.pi) == pytest.approx(1.0, abs=1e-6)
    # int_0^pi sin^2 = pi/2
    assert l2_error(np.sin, zero, 0, np.pi) == pytest.approx(np.sqrt(np.pi / 2), rel=1e-6)


def test_nodal_polynomial():
    assert nodal_polynomial(3.0, [1, 2]) == pytest.approx(2.0)
    np.testing.assert_allclose(nodal_polynomial([1.0, 2.0], [1, 2]), [0, 0])


@pytest.mark.parametrize("bad", [{"a": 1, "b": 1}, {"a": 0, "b": 1, "num": 1}])
def test_invalid_grid(bad):
    with pytest.raises(ValueError):
        max_norm_error(np.sin, np.sin, **bad)


# Numbers reported in the course project (Problem 1a, Runge function on [-5, 5]),
# checked to the precision they were printed with.
@pytest.mark.parametrize(
    "n,node_type,expected",
    [
        (10, "equidistant", "1.92"),
        (15, "equidistant", "2.11"),
        (20, "equidistant", "59.8"),
        (30, "equidistant", "2388"),
        (10, "chebyshev_extrema", "0.132"),
        (15, "chebyshev_extrema", "0.0993"),
        (20, "chebyshev_extrema", "0.0177"),
        (30, "chebyshev_extrema", "0.0024"),
    ],
)
def test_reproduces_runge_results_from_report(n, node_type, expected):
    x = nodes.NODE_TYPES[node_type](n, -5, 5)
    for method in (LagrangeInterpolator, BarycentricInterpolator):
        err = max_norm_error(runge, method(x, runge(x)), -5, 5, num=2001)
        decimals = len(expected.partition(".")[2])
        assert err == pytest.approx(float(expected), abs=0.5 * 10.0**-decimals)


@pytest.mark.parametrize("node_type", ["equidistant", "chebyshev_extrema", "chebyshev_roots"])
@pytest.mark.parametrize("n", [4, 8, 12])
def test_error_bound_holds_for_cos(node_type, n):
    # |d^k/dx^k cos(2 pi x)| <= (2 pi)^k on [0, 1]
    f = lambda x: np.cos(2 * np.pi * x)
    x = nodes.NODE_TYPES[node_type](n, 0, 1)
    err = max_norm_error(f, BarycentricInterpolator(x, f(x)), 0, 1)
    bound = interpolation_error_bound((2 * np.pi) ** (n + 1), x, 0, 1)
    assert err <= bound


def test_chebyshev_roots_bound_matches_theory():
    # max |omega| = 2 ((b - a)/4)^(n+1) for Chebyshev roots
    n, a, b = 9, 0.0, 1.0
    x = nodes.chebyshev_roots(n, a, b)
    bound = interpolation_error_bound(1.0, x, a, b, num=20001)
    expected = 2 * ((b - a) / 4) ** (n + 1) / factorial(n + 1)
    assert bound == pytest.approx(expected, rel=1e-4)


def test_bound_survives_large_n():
    # (n+1)! overflows a float at n = 170; the log-space bound must not
    tiny = interpolation_error_bound(1.0, nodes.equidistant(170, 0, 1), 0, 1)
    assert 0 < tiny < 1e-300
    huge = interpolation_error_bound(1e300, nodes.equidistant(300, -100, 100), -100, 100)
    assert np.isfinite(huge) and huge > 1e200
    overflow = interpolation_error_bound(1e308, nodes.equidistant(400, -100, 100), -100, 100)
    assert overflow == np.inf
    assert interpolation_error_bound(0.0, [0, 1], 0, 1) == 0.0
    with pytest.raises(ValueError):
        interpolation_error_bound(-1.0, [0, 1], 0, 1)


def test_nodal_polynomial_overflows_to_inf_not_nan():
    x = nodes.equidistant(300, -100, 100)
    assert np.isinf(nodal_polynomial(0.5, x))
    assert nodal_polynomial(x[3], x) == 0.0


@pytest.mark.parametrize("a,b", [(0, np.inf), (np.nan, 1), (-1e308, 1e308)])
def test_non_finite_interval_rejected(a, b):
    with pytest.raises(ValueError):
        l2_error(np.sin, np.sin, a, b)
