import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.interpolate import BarycentricInterpolator as ScipyBarycentric

from nummath import nodes
from nummath.errors import max_norm_error
from nummath.interpolation import (
    METHODS,
    BarycentricInterpolator,
    NewtonInterpolator,
    divided_differences,
    leja_order,
)

ALL = list(METHODS.values())


@pytest.mark.parametrize("method", ALL)
def test_interpolates_the_data(method):
    x = nodes.chebyshev_extrema(12, -2, 3)
    y = np.sin(x) + x**2
    p = method(x, y)
    np.testing.assert_allclose(p(x), y, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ALL)
@pytest.mark.parametrize("deg", [0, 1, 4, 8])
def test_reproduces_polynomials_exactly(method, deg):
    rng = np.random.default_rng(deg)
    coeffs = rng.standard_normal(deg + 1)
    q = np.polynomial.Polynomial(coeffs)
    x = nodes.chebyshev_extrema(max(deg, 1) + 2)  # more nodes than needed
    t = np.linspace(-1, 1, 101)
    np.testing.assert_allclose(method(x, q(x))(t), q(t), atol=1e-11)


@pytest.mark.parametrize("method", ALL)
def test_single_node_is_constant(method):
    p = method([0.3], [2.5])
    assert p(-10.0) == pytest.approx(2.5)
    assert p.degree == 0


@pytest.mark.parametrize("method", ALL)
def test_output_shape_follows_input(method):
    p = method([0, 1, 2], [1, 3, 2])
    assert isinstance(p(0.5), float)
    assert p(np.zeros((2, 3))).shape == (2, 3)
    assert p([0.5]).shape == (1,)


@pytest.mark.parametrize("method", ALL)
def test_matches_scipy(method):
    x = nodes.chebyshev_roots(20, 0, np.pi / 4)
    y = np.exp(3 * x) * np.sin(2 * x)
    t = np.linspace(0, np.pi / 4, 333)
    np.testing.assert_allclose(method(x, y)(t), ScipyBarycentric(x, y)(t), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "nodes_, values",
    [
        ([0, 1, 1], [1, 2, 3]),
        ([0, 1], [1]),
        ([[0, 1]], [[1, 2]]),
        ([], []),
        ([0, np.nan], [1, 2]),
        ([0, 1], [1, np.inf]),
    ],
)
def test_invalid_data(nodes_, values):
    with pytest.raises(ValueError):
        METHODS["barycentric"](nodes_, values)


def test_divided_differences_known_values():
    # f(x) = x^2 on 0, 1, 2: f[x0]=0, f[x0,x1]=1, f[x0,x1,x2]=1
    np.testing.assert_allclose(divided_differences([0, 1, 2], [0, 1, 4]), [0, 1, 1])


def test_barycentric_is_stable_for_many_chebyshev_nodes():
    # the naive Lagrange products overflow to nan by n ~ 700; barycentric with
    # Chebyshev nodes stays at machine precision
    f = lambda x: 1 / (1 + 25 * x**2)
    x = nodes.chebyshev_extrema(1000)
    p = METHODS["barycentric"](x, f(x))
    assert max_norm_error(f, p, -1, 1) < 1e-12


@pytest.mark.parametrize("n", [1100, 3000])
def test_barycentric_weights_do_not_overflow(n):
    x = nodes.chebyshev_extrema(n)
    p = BarycentricInterpolator(x, np.cos(x))
    assert np.all(np.isfinite(p.weights)) and np.all(p.weights != 0)
    assert max_norm_error(np.cos, p, -1, 1) < 1e-13


@pytest.mark.parametrize("method", [BarycentricInterpolator, NewtonInterpolator])
@pytest.mark.parametrize("a,b", [(-1, 1), (-1e6, 1e6), (0, 1e-8), (1e6, 1e6 + 1)])
@pytest.mark.parametrize("n", [60, 200])
def test_stable_for_large_n_and_extreme_intervals(method, a, b, n):
    def f(x):
        return np.cos(6 * (x - a) / (b - a))

    x = nodes.chebyshev_extrema(n, a, b)
    assert max_norm_error(f, method(x, f(x)), a, b) < 1e-12


@pytest.mark.parametrize("method", ALL)
def test_near_node_and_non_finite_input(method):
    p = method([0, 0.5, 1], [1, 2, 0])
    assert p(5e-324) == pytest.approx(1.0)
    assert p(1e-310) == pytest.approx(1.0)
    assert np.all(np.isnan(p([np.inf, -np.inf, np.nan])))


@pytest.mark.parametrize("span", [1.0, 1e-300])
def test_barycentric_near_node_on_tiny_span(span):
    # regression: an x 1e-10 of the span from a node used to give nan when the
    # span itself was tiny
    p = BarycentricInterpolator(np.array([0.0, 0.5, 1.0]) * span, [1.0, 2.0, 0.0])
    near = 1e-10 * span
    assert p(near) == pytest.approx(1.0, abs=1e-8)
    assert p(5e-324) == pytest.approx(1.0)


def test_leja_order_is_a_permutation_starting_at_largest():
    t = np.array([-0.5, 0.1, 0.9, -1.0, 0.3])
    order = leja_order(t)
    assert sorted(order) == list(range(t.size))
    assert order[0] == 3


@st.composite
def separated_data(draw):
    """Distinct nodes at least 0.1 apart (nearly coincident nodes are
    ill-conditioned for every method) and matching values."""
    gaps = draw(st.lists(st.floats(0.1, 2.0), min_size=0, max_size=15))
    start = draw(st.floats(-10, 10))
    x = start + np.concatenate([[0.0], np.cumsum(gaps)])
    x = draw(st.permutations(x.tolist()))
    y = draw(st.lists(st.floats(-10, 10), min_size=len(x), max_size=len(x)))
    return np.array(x), np.array(y)


@settings(max_examples=100, deadline=None)
@given(data=separated_data())
def test_methods_agree_on_random_data(data):
    x, y = data
    ps = [m(x, y) for m in ALL]
    for p in ps:
        np.testing.assert_allclose(p(x), y, rtol=1e-6, atol=1e-6)
    t = np.linspace(x.min(), x.max(), 17)
    ref = ps[1](t)
    scale = max(1.0, np.max(np.abs(ref)))
    for p in ps:
        np.testing.assert_allclose(p(t) / scale, ref / scale, atol=1e-6)
