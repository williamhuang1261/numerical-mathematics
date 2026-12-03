import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.interpolate import BarycentricInterpolator as ScipyBarycentric

from nummath import nodes
from nummath.errors import max_norm_error
from nummath.interpolation import METHODS, divided_differences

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
    # the naive Lagrange product overflows/loses accuracy long before this,
    # barycentric with Chebyshev nodes stays at machine precision
    f = lambda x: 1 / (1 + 25 * x**2)
    x = nodes.chebyshev_extrema(1000)
    p = METHODS["barycentric"](x, f(x))
    assert max_norm_error(f, p, -1, 1) < 1e-12


@settings(max_examples=50, deadline=None)
@given(
    xs=st.lists(st.floats(-100, 100, allow_nan=False), min_size=1, max_size=12, unique=True),
    data=st.data(),
)
def test_methods_agree_on_random_data(xs, data):
    x = np.array(xs)
    if x.size > 1 and np.min(np.diff(np.sort(x))) < 1e-1:
        return  # nearly coincident nodes are ill-conditioned for every method
    y = np.array(data.draw(st.lists(st.floats(-10, 10), min_size=x.size, max_size=x.size)))
    ps = [m(x, y) for m in ALL]
    for p in ps:
        np.testing.assert_allclose(p(x), y, rtol=1e-6, atol=1e-6)
    t = np.linspace(x.min(), x.max(), 17)
    ref = ps[1](t)
    scale = max(1.0, np.max(np.abs(ref)))
    for p in ps:
        np.testing.assert_allclose(p(t) / scale, ref / scale, atol=1e-6)
