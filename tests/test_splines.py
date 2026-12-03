import numpy as np
import pytest
from scipy.interpolate import CubicSpline as ScipyCubicSpline

from nummath.errors import max_norm_error
from nummath.interpolation import CubicSpline, LinearSpline, solve_tridiagonal


def order(spline, f, a, b, Ns, **kw):
    """Observed convergence order as the number of intervals doubles."""
    errs = []
    for N in Ns:
        x = np.linspace(a, b, N + 1)
        errs.append(max_norm_error(f, spline(x, f(x), **kw), a, b, 8001))
    return np.log2(np.array(errs[:-1]) / np.array(errs[1:]))


def test_solve_tridiagonal_matches_dense_solve():
    rng = np.random.default_rng(1)
    n = 50
    lower, upper = rng.random(n - 1), rng.random(n - 1)
    diag = 3 + rng.random(n)  # diagonally dominant
    rhs = rng.standard_normal(n)
    A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
    np.testing.assert_allclose(solve_tridiagonal(lower, diag, upper, rhs), np.linalg.solve(A, rhs))


def test_solve_tridiagonal_single_equation():
    np.testing.assert_allclose(solve_tridiagonal([], [2.0], [], [4.0]), [2.0])


def test_linear_spline():
    x = np.array([0.0, 1.0, 3.0])
    s = LinearSpline(x, [0.0, 2.0, 0.0])
    np.testing.assert_allclose(s([0.5, 2.0, -1.0, 4.0]), [1.0, 1.0, -2.0, -1.0])
    assert s.degree == 1
    np.testing.assert_allclose(order(LinearSpline, np.exp, 0, 1, [8, 16, 32]), 2, atol=0.1)


def test_natural_matches_scipy():
    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(-3, 3, 15))  # non-uniform knots
    y = np.sin(x)
    t = np.linspace(-4, 4, 777)
    ref = ScipyCubicSpline(x, y, bc_type="natural")(t)
    np.testing.assert_allclose(CubicSpline(x, y)(t), ref, atol=1e-12)


def test_clamped_matches_scipy():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 2, 12))
    y = np.exp(x)
    d = (np.exp(x[0]), np.exp(x[-1]))
    t = np.linspace(-0.5, 2.5, 777)
    ref = ScipyCubicSpline(x, y, bc_type=((1, d[0]), (1, d[1])))(t)
    np.testing.assert_allclose(CubicSpline(x, y, "clamped", d)(t), ref, rtol=1e-12, atol=1e-12)


def test_clamped_order_four():
    def clamped(x, y):
        return CubicSpline(x, y, "clamped", (1.0, np.e))

    np.testing.assert_allclose(order(clamped, np.exp, 0, 1, [8, 16, 32]), 4, atol=0.2)


def test_natural_order():
    # f'' = 0 at both ends of [0, pi] for sin: natural BC is exact there, O(h^4)
    np.testing.assert_allclose(order(CubicSpline, np.sin, 0, np.pi, [8, 16, 32]), 4, atol=0.2)
    # exp has f'' != 0 at the ends: the natural BC limits the order to 2
    np.testing.assert_allclose(order(CubicSpline, np.exp, 0, 1, [16, 32, 64]), 2, atol=0.2)


@pytest.mark.parametrize("bc,d", [("natural", None), ("clamped", (0.3, -1.0))])
def test_two_knots(bc, d):
    s = CubicSpline([0, 1], [1, 3], bc, d)
    np.testing.assert_allclose(s([0, 1]), [1, 3])


def test_natural_two_knots_is_linear():
    s = CubicSpline([0, 2], [1, 5])
    np.testing.assert_allclose(s([0.5, 1.0, 3.0]), [2, 3, 7])


def test_unsorted_knots_and_shapes():
    x = np.array([2.0, 0.0, 1.0, 3.0])
    s = CubicSpline(x, x**2)
    np.testing.assert_allclose(s(x), x**2, atol=1e-14)
    assert isinstance(s(0.5), float) and s(np.zeros((2, 2))).shape == (2, 2)
    assert s.degree == 3
    assert np.isnan(s(np.nan))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bc": "periodic"},
        {"bc": "clamped"},
        {"bc": "clamped", "derivatives": (1.0,)},
        {"bc": "clamped", "derivatives": (1.0, np.inf)},
        {"bc": "natural", "derivatives": (1.0, 2.0)},
        {"bc": "clamped", "derivatives": 5.0},
        {"bc": "clamped", "derivatives": ((1.0, 2.0), (3.0, 4.0))},
    ],
)
def test_invalid_boundary_conditions(kwargs):
    with pytest.raises(ValueError):
        CubicSpline([0, 1, 2], [0, 1, 0], **kwargs)


@pytest.mark.parametrize("spline", [LinearSpline, CubicSpline])
def test_needs_two_knots(spline):
    with pytest.raises(ValueError):
        spline([0.0], [1.0])


def _error_on(spline, a, b):
    def f(s):
        return np.sin(3 * (s - a) / (b - a))

    x = np.linspace(a, b, 21)
    s = spline(x, f(x))
    np.testing.assert_allclose(s(x), f(x), atol=1e-14)
    return max_norm_error(f, s, a, b)


@pytest.mark.parametrize("spline", [LinearSpline, CubicSpline])
@pytest.mark.parametrize(
    "a,b", [(0, 1e-200), (0, 1e-300), (1e300, 1.5e300), (-1e154, 1e154), (-1e300, 1e300)]
)
def test_extreme_intervals_match_unit_interval(spline, a, b):
    # a spline is invariant under affine changes of x: the error on [a, b]
    # must equal the error of the same problem on [0, 1]
    assert _error_on(spline, a, b) == pytest.approx(_error_on(spline, 0, 1), rel=1e-6)


@pytest.mark.parametrize("spline", [LinearSpline, CubicSpline])
def test_huge_values(spline):
    y = np.array([1e308, -1e308, 1e308])
    s = spline([0, 1, 2], y)
    np.testing.assert_allclose(s([0, 1, 2]), y)
    assert np.all(np.isfinite(s(np.linspace(0, 2, 11))))


def test_clamped_scaling_on_tiny_interval():
    a, b = 0.0, 1e-100

    def f(x):
        return np.exp(x * 1e100)

    x = np.linspace(a, b, 17)
    s = CubicSpline(x, f(x), "clamped", (1e100, np.e * 1e100))
    assert max_norm_error(f, s, a, b) < 1e-5
    # second derivatives reported in the original units: f'' = 1e200 * exp
    np.testing.assert_allclose(s.second_derivatives, 1e200 * f(x), rtol=1e-2)


def test_clamped_derivative_overflowing_scaled_units_rejected():
    with pytest.raises(ValueError):
        CubicSpline([-1e300, 0, 1e300], [0, 1, 0], "clamped", (1e300, 0.0))


@pytest.mark.parametrize("spline", [LinearSpline, CubicSpline])
def test_near_coincident_knots_rejected(spline):
    with pytest.raises(ValueError):
        spline([0, 5e-324, 1], [0, 1, 0])
