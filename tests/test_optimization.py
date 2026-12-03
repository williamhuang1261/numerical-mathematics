import numpy as np
import pytest

from nummath import nodes
from nummath.interpolation import KERNELS, RBFInterpolator
from nummath.optimization import (
    RBFNodeCost,
    gradient_descent_backtracking,
    optimize_rbf_nodes,
)


def runge(x):
    return 1.0 / (x**2 + 1.0)


def drunge(x):
    return -2 * x / (1 + x**2) ** 2


def l2_on_grid(f, p, a, b, N=1000):
    """The 2-norm error used in the course report: sqrt((b - a)/N) ||f - p||."""
    eta = np.linspace(a, b, N + 1)
    return np.sqrt((b - a) / N) * np.linalg.norm(f(eta) - p(eta))


@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize("use_df", [True, False])
def test_adjoint_gradient_matches_finite_differences(kernel, use_df):
    cost = RBFNodeCost(runge, -5, 5, 400, kernel, drunge if use_df else None)
    rng = np.random.default_rng(0)
    params = np.append(nodes.equidistant(8, -5, 5) + 0.2 * rng.standard_normal(9), 0.8)
    g = cost.gradient(params)
    h = 1e-6
    fd = np.array([(cost(params + e) - cost(params - e)) / (2 * h) for e in np.eye(10) * h])
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-6 * np.max(np.abs(fd)))


def test_cost_matches_definition():
    cost = RBFNodeCost(runge, -5, 5, 1000)
    x = nodes.equidistant(10, -5, 5)
    p = RBFInterpolator(x, runge(x), 1.0)
    assert cost(np.append(x, 1.0)) == pytest.approx(l2_on_grid(runge, p, -5, 5) ** 2)


def test_reproduces_report_optimum():
    # course report, n = 10: eps 1.2655, max error 1.246e-3 (vs 2.571e-2 equidistant),
    # optimised nodes [-5.015 -3.973 -3.003 -2.003 -0.995 0 0.995 2.003 3.003 3.973 5.015]
    res = optimize_rbf_nodes(runge, -5, 5, 10, df=drunge)
    eta = np.linspace(-5, 5, 1001)
    assert res.epsilon == pytest.approx(1.2655, abs=1e-3)
    assert np.max(np.abs(runge(eta) - res.interpolator(eta))) == pytest.approx(1.246e-3, rel=0.01)
    expected = [-5.015, -3.973, -3.003, -2.003, -0.995, 0, 0.995, 2.003, 3.003, 3.973, 5.015]
    np.testing.assert_allclose(res.nodes, expected, atol=2e-3)
    assert res.descent.history[-1] < 1e-2 * res.descent.history[0]
    assert np.all(np.diff(res.descent.history) <= 0)  # accepted steps never increase C


# Course report table: 2-norm error of optimised-node RBF vs equidistant / Chebyshev (eps = 1).
@pytest.mark.parametrize(
    "n,optimized", [(4, 5.517e-02), (6, 1.801e-02), (8, 5.296e-03), (10, 1.748e-03)]
)
def test_optimized_nodes_beat_fixed_nodes(n, optimized):
    res = optimize_rbf_nodes(runge, -5, 5, n, df=drunge)
    err_opt = l2_on_grid(runge, res.interpolator, -5, 5)
    assert err_opt == pytest.approx(optimized, rel=0.01)
    for kind in ("equidistant", "chebyshev_extrema"):
        x = nodes.NODE_TYPES[kind](n, -5, 5)
        assert err_opt < l2_on_grid(runge, RBFInterpolator(x, runge(x), 1.0), -5, 5)


def test_gradient_descent_on_quadratic_converges():
    A = np.diag([1.0, 10.0])
    res = gradient_descent_backtracking(
        lambda x: 0.5 * x @ A @ x, lambda x: A @ x, [3.0, -2.0], tol=1e-10, max_iter=2000
    )
    assert res.converged
    np.testing.assert_allclose(res.x, 0, atol=1e-9)
    assert res.iterations == len(res.history) - 1


def test_gradient_descent_rejects_undefined_trial_points():
    # cost undefined for x < 0: steps landing there must be rejected, not crash
    def cost(x):
        if x[0] < 0:
            raise ValueError
        return float((x[0] - 0.1) ** 2)

    res = gradient_descent_backtracking(cost, lambda x: 2 * (x - 0.1), [5.0], L0=0.01)
    assert res.x[0] == pytest.approx(0.1, abs=1e-6)


def test_gradient_descent_stalls_cleanly():
    # a wrong gradient never yields an acceptable step
    res = gradient_descent_backtracking(
        lambda x: float(x @ x), lambda x: -x, [1.0], inner_max=5, max_iter=10
    )
    assert res.iterations == 0 and not res.converged


def test_invalid_descent_parameters():
    with pytest.raises(ValueError):
        gradient_descent_backtracking(lambda x: 0.0, lambda x: x, [1.0], rho_inc=0.5)


def test_singular_nodes_rejected_by_cost():
    cost = RBFNodeCost(runge, -1, 1, 50)
    with pytest.raises(ValueError):
        cost(np.array([0.0, 0.0, 1.0, 1.0]))


def test_custom_initial_nodes_and_kernel():
    x0 = nodes.chebyshev_extrema(6, -5, 5)
    res = optimize_rbf_nodes(
        runge, -5, 5, 6, epsilon0=0.5, kernel="inverse_multiquadric", initial_nodes=x0, max_iter=30
    )
    assert res.interpolator.kernel == "inverse_multiquadric"
    assert res.nodes.size == 7 and np.all(np.diff(res.nodes) > 0)
    assert res.descent.history[-1] <= res.descent.history[0]
