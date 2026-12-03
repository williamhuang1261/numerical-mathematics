import numpy as np
import pytest
from scipy.interpolate import KroghInterpolator

from nummath import nodes
from nummath.errors import max_norm_error
from nummath.interpolation import HermiteInterpolator, hermite_divided_differences


def test_matches_values_and_derivatives():
    x = nodes.chebyshev_extrema(8, -1, 2)
    p = HermiteInterpolator(x, np.sin(x), np.cos(x))
    np.testing.assert_allclose(p(x), np.sin(x), atol=1e-13)
    np.testing.assert_allclose(p.derivative(x), np.cos(x), atol=1e-12)
    assert p.degree == 17


@pytest.mark.parametrize("deg", [1, 3, 7])
def test_reproduces_polynomials_of_degree_2n_plus_1(deg):
    rng = np.random.default_rng(deg)
    q = np.polynomial.Polynomial(rng.standard_normal(deg + 1))
    x = nodes.equidistant((deg + 1) // 2 - 1 or 1, -1, 1)  # 2 * len(x) >= deg + 1
    p = HermiteInterpolator(x, q(x), q.deriv()(x))
    t = np.linspace(-1, 1, 101)
    np.testing.assert_allclose(p(t), q(t), atol=1e-12)
    np.testing.assert_allclose(p.derivative(t), q.deriv()(t), atol=1e-11)


def test_matches_scipy_krogh():
    x = nodes.chebyshev_roots(6, 0, 3)
    y, dy = np.exp(-x) * np.cos(2 * x), -np.exp(-x) * (np.cos(2 * x) + 2 * np.sin(2 * x))
    ref = KroghInterpolator(np.repeat(x, 2), np.ravel(np.column_stack([y, dy])))
    t = np.linspace(0, 3, 301)
    np.testing.assert_allclose(HermiteInterpolator(x, y, dy)(t), ref(t), atol=1e-12)


def test_divided_differences_cubic():
    # f = x^3 on nodes 0, 1: z = 0,0,1,1; f[0]=0, f[0,0]=0, f[0,0,1]=1, f[0,0,1,1]=1,
    # i.e. p = x^2 + x^2 (x - 1) = x^3
    z, c = hermite_divided_differences([0, 1], [0, 1], [0, 3])
    np.testing.assert_allclose(z, [0, 0, 1, 1])
    np.testing.assert_allclose(c, [0, 0, 1, 1])


def test_single_node_is_tangent_line():
    p = HermiteInterpolator([1.0], [2.0], [3.0])
    assert p(3.0) == pytest.approx(8.0)
    assert p.derivative(0.0) == pytest.approx(3.0)


def test_beats_lagrange_with_same_nodes():
    # derivative data halves the number of nodes needed for a given accuracy
    f, df = np.exp, np.exp
    x = nodes.chebyshev_extrema(5, 0, 1)
    from nummath.interpolation import BarycentricInterpolator

    err_h = max_norm_error(f, HermiteInterpolator(x, f(x), df(x)), 0, 1)
    err_l = max_norm_error(f, BarycentricInterpolator(x, f(x)), 0, 1)
    assert err_h < 1e-3 * err_l


@pytest.mark.parametrize("a,b", [(-1e6, 1e6), (0, 1e-8)])
def test_stable_on_extreme_intervals(a, b):
    def f(x):
        return np.sin(3 * (x - a) / (b - a))

    def df(x):
        return 3 / (b - a) * np.cos(3 * (x - a) / (b - a))

    x = nodes.chebyshev_extrema(15, a, b)
    assert max_norm_error(f, HermiteInterpolator(x, f(x), df(x)), a, b) < 1e-12


def test_non_finite_and_shapes():
    p = HermiteInterpolator([0.0, 1.0], [0.0, 1.0], [0.0, 0.0])
    assert np.isnan(p(np.inf)) and np.isnan(p.derivative(np.nan))
    assert p.derivative(np.zeros((2, 3))).shape == (2, 3)


@pytest.mark.parametrize("dy", [[1.0], [1.0, np.nan], [[1.0, 2.0]]])
def test_invalid_derivatives(dy):
    with pytest.raises(ValueError):
        HermiteInterpolator([0.0, 1.0], [0.0, 1.0], dy)
