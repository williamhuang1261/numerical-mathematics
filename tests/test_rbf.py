import numpy as np
import pytest

from nummath import nodes
from nummath.errors import max_norm_error
from nummath.interpolation import KERNELS, RBFInterpolator, condition_numbers, rbf_matrix


def runge(x):
    return 1.0 / (x**2 + 1.0)


def cos2pi(x):
    return np.cos(2 * np.pi * x)


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_interpolates_the_data(kernel):
    x = nodes.equidistant(10, -5, 5)
    p = RBFInterpolator(x, runge(x), epsilon=0.7, kernel=kernel)
    np.testing.assert_allclose(p(x), runge(x), atol=1e-10)


def test_kernel_definitions():
    r = np.array([0.0, 0.5, 2.0])
    eps = 1.5
    q = (eps * r) ** 2
    np.testing.assert_allclose(rbf_matrix(r, [0.0], eps, "gaussian")[:, 0], np.exp(-q))
    np.testing.assert_allclose(rbf_matrix(r, [0.0], eps, "multiquadric")[:, 0], np.sqrt(1 + q))
    np.testing.assert_allclose(
        rbf_matrix(r, [0.0], eps, "inverse_multiquadric")[:, 0], 1 / np.sqrt(1 + q)
    )


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_kernel_derivatives(kernel):
    g, dg = KERNELS[kernel]
    q = np.linspace(0, 5, 11)
    h = 1e-6
    np.testing.assert_allclose(dg(q), (g(q + h) - g(q - h)) / (2 * h), rtol=1e-6, atol=1e-9)


# Max-norm errors printed in the course report (Problem 1d, n = 10, equidistant nodes).
# For cos(2 pi x) on [0, 1] the nodes are 0.1 apart, and for eps <= 1 cond(M) > 1e16,
# beyond 1 / machine eps: the report's digits there are rounding noise that depends
# on the LAPACK build, so those cases are only checked to be flagged ill-conditioned.
@pytest.mark.parametrize(
    "eps,runge_err,cos_err",
    [
        (0.25, "5.302e-01", None),
        (0.5, "5.182e-02", None),
        (1.0, "2.571e-02", None),
        (2.0, "2.636e-01", "6.504e-06"),
        (5.0, "8.469e-01", "2.625e-03"),
    ],
)
def test_reproduces_report_table(eps, runge_err, cos_err):
    x = nodes.equidistant(10, -5, 5)
    err = max_norm_error(runge, RBFInterpolator(x, runge(x), eps), -5, 5, num=1001)
    assert err == pytest.approx(float(runge_err), rel=1e-3)

    x = nodes.equidistant(10, 0, 1)
    p = RBFInterpolator(x, cos2pi(x), eps)
    if cos_err is None:
        assert p.ill_conditioned
    else:
        assert not p.ill_conditioned
        err = max_norm_error(cos2pi, p, 0, 1, num=1001)
        assert err == pytest.approx(float(cos_err), rel=1e-3)


def test_condition_number_grows_as_epsilon_shrinks():
    # the report: cond(M) ~ 5.4 at eps = 1 and above 1/machine-eps for eps <~ 0.1
    x = nodes.equidistant(10, -5, 5)
    conds = condition_numbers(x, [2.0, 1.0, 0.5, 0.25])
    assert np.all(np.diff(conds) > 0)
    assert conds[1] == pytest.approx(5.4, abs=0.1)
    p = RBFInterpolator(x, runge(x), epsilon=1.0)
    assert p.condition_number == pytest.approx(conds[1])
    assert not p.ill_conditioned


def test_ill_conditioned_flag_for_small_epsilon():
    # cond(M) ~ 1e17 here: still solvable, but flagged as unreliable
    x = nodes.equidistant(10, 0, 1)
    p = RBFInterpolator(x, cos2pi(x), epsilon=0.5)
    assert p.condition_number > 1e16
    assert p.ill_conditioned


def test_singular_matrix_reported_as_value_error():
    # nodes so close that M has two identical rows in floating point
    x = np.array([0.0, np.nextafter(0.0, 1.0), 1.0])
    with pytest.raises(ValueError):
        RBFInterpolator(x, [0.0, 0.0, 1.0], epsilon=1.0)


def test_overflowing_weights_reported_as_value_error():
    # ill-conditioned M times huge data: the weights overflow
    x = nodes.equidistant(10, 0, 1)
    with pytest.raises(ValueError):
        RBFInterpolator(x, 1e300 * cos2pi(x), epsilon=0.25)


def test_shapes_and_non_finite():
    p = RBFInterpolator([0.0, 1.0, 2.0], [1.0, 0.0, 1.0])
    assert isinstance(p(0.5), float)
    assert p(np.zeros((2, 3))).shape == (2, 3)
    assert np.isnan(p(np.inf))
    assert p.degree is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": 0},
        {"epsilon": -1},
        {"epsilon": np.inf},
        {"epsilon": True},
        {"epsilon": "2"},
        {"epsilon": None},
        {"epsilon": [1.0, 2.0]},
        {"epsilon": 1j},
        {"kernel": "thin_plate"},
        {"kernel": ["gaussian"]},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        RBFInterpolator([0.0, 1.0], [0.0, 1.0], **kwargs)


def test_invalid_parameters_in_helpers():
    with pytest.raises(ValueError):
        condition_numbers([0.0, 1.0], [0.0])
    with pytest.raises(ValueError):
        condition_numbers([0.0, 1.0], [1.0], kernel="foo")
    with pytest.raises(ValueError):
        rbf_matrix([0.0], [0.0], 1.0, "foo")


def test_condition_numbers_accepts_scalar_epsilon():
    assert condition_numbers([0.0, 1.0], 1.0).shape == (1,)
