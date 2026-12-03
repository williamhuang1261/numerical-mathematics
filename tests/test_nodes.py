import numpy as np
import pytest

from nummath import nodes


@pytest.mark.parametrize("gen", nodes.NODE_TYPES.values())
@pytest.mark.parametrize("n", [1, 2, 7, 30])
def test_count_order_and_range(gen, n):
    x = gen(n, -3.0, 2.0)
    assert x.size == n + 1
    assert np.all(np.diff(x) > 0)
    assert x[0] >= -3.0 and x[-1] <= 2.0


def test_endpoints_included_where_expected():
    assert nodes.equidistant(5, 1, 4)[[0, -1]].tolist() == [1, 4]
    assert nodes.chebyshev_extrema(5, 1, 4)[[0, -1]].tolist() == [1, 4]
    x = nodes.chebyshev_roots(5, 1, 4)
    assert x[0] > 1 and x[-1] < 4


def test_chebyshev_extrema_matches_course_definition():
    n = 10
    expected = np.cos(np.arange(n + 1) * np.pi / n)[::-1]
    np.testing.assert_allclose(nodes.chebyshev_extrema(n), expected, atol=1e-15)


def test_chebyshev_roots_are_roots_of_T_n_plus_1():
    n = 8
    t = nodes.chebyshev_roots(n)
    T = np.polynomial.chebyshev.Chebyshev.basis(n + 1)
    np.testing.assert_allclose(T(t), 0, atol=1e-13)


def test_map_interval():
    np.testing.assert_allclose(nodes.map_interval([-1, 0, 1], -3, 2), [-3, -0.5, 2])


@pytest.mark.parametrize(
    "n,a,b",
    [
        (0, -1, 1),
        (-2, -1, 1),
        (2.5, -1, 1),
        (3.0, -1, 1),
        (True, -1, 1),
        (np.inf, -1, 1),
        (10**20, -1, 1),
        (nodes.MAX_DEGREE + 1, -1, 1),
        (3, 1, 1),
        (3, 2, 1),
        (3, -np.inf, 1),
        (3, 0, np.nan),
        (3, -1e308, 1e308),
    ],
)
@pytest.mark.parametrize("gen", nodes.NODE_TYPES.values())
def test_invalid_arguments(gen, n, a, b):
    with pytest.raises(ValueError):
        gen(n, a, b)


def test_numpy_integer_n_accepted():
    assert nodes.chebyshev_roots(np.int64(4)).size == 5
