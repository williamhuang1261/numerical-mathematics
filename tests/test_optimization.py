import numpy as np
import pytest

from nummath import nodes
from nummath.interpolation import KERNELS, RBFInterpolator
from nummath.optimization import (
    MAX_RBF_DEGREE,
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
    # optimised nodes [-5.015 -3.973 -3.003 -2.003 -0.995 0 0.995 2.003 3.003 3.973 5.015].
    # With h = (b - a)/n = 1 the spacing units equal the report's, so the descent
    # follows the same path. After 300 iterations it has not fully converged and the
    # path amplifies rounding, so tolerances are loose enough for other BLAS builds.
    res = optimize_rbf_nodes(runge, -5, 5, 10, df=drunge)
    eta = np.linspace(-5, 5, 1001)
    assert res.epsilon == pytest.approx(1.2655, abs=1e-2)
    assert np.max(np.abs(runge(eta) - res.interpolator(eta))) == pytest.approx(1.246e-3, rel=0.05)
    expected = [-5.015, -3.973, -3.003, -2.003, -0.995, 0, 0.995, 2.003, 3.003, 3.973, 5.015]
    np.testing.assert_allclose(res.nodes, expected, atol=1e-2)
    assert res.descent.history[-1] < 1e-2 * res.descent.history[0]
    assert np.all(np.diff(res.descent.history) <= 0)  # accepted steps never increase C


# Course report table: 2-norm error of optimised-node RBF (report units), to be matched
# or beaten, and the fixed-node RBF errors (eps = 1) that it must beat.
@pytest.mark.parametrize(
    "n,report_optimized", [(4, 5.517e-02), (6, 1.801e-02), (8, 5.296e-03), (10, 1.748e-03)]
)
def test_optimized_nodes_beat_fixed_nodes(n, report_optimized):
    res = optimize_rbf_nodes(runge, -5, 5, n, df=drunge)
    err_opt = l2_on_grid(runge, res.interpolator, -5, 5)
    assert err_opt <= 1.05 * report_optimized
    for kind in ("equidistant", "chebyshev_extrema"):
        x = nodes.NODE_TYPES[kind](n, -5, 5)
        assert err_opt < l2_on_grid(runge, RBFInterpolator(x, runge(x), 1.0), -5, 5)


@pytest.mark.parametrize("a,b", [(0, 1e-6), (0, 1e6), (1e6, 1e6 + 10)])
def test_optimization_is_scale_invariant(a, b):
    # the Runge problem moved to [a, b] must give the same result as on [-5, 5]
    def g(x):
        return runge(10 * (x - a) / (b - a) - 5)

    ref = optimize_rbf_nodes(runge, -5, 5, 8, max_iter=100)
    res = optimize_rbf_nodes(g, a, b, 8, max_iter=100)
    assert res.epsilon * (b - a) == pytest.approx(ref.epsilon * 10, rel=1e-3)
    # (on [1e6, 1e6 + 10] the nodes carry ~10 fewer digits, and the descent
    # path amplifies that slightly)
    np.testing.assert_allclose((res.nodes - a) / (b - a), (ref.nodes + 5) / 10, atol=1e-3)
    s, t = np.linspace(a, b, 1001), np.linspace(-5, 5, 1001)
    err = np.max(np.abs(g(s) - res.interpolator(s)))
    assert err == pytest.approx(np.max(np.abs(runge(t) - ref.interpolator(t))), rel=5e-2)


def test_function_undefined_outside_interval():
    # sqrt is undefined left of 0: derivative falls back to one-sided differences,
    # trial steps moving a node below 0 are rejected
    res = optimize_rbf_nodes(np.sqrt, 0, 1, 4, max_iter=50)
    assert res.descent.history[-1] < 0.5 * res.descent.history[0]
    assert res.nodes.min() >= 0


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


def test_converged_flag_set_when_last_iteration_converges():
    # x -> x/2 per accepted step on C = x^2/2 with L = 2: reaches tol exactly at the end
    res = gradient_descent_backtracking(
        lambda x: float(0.5 * x @ x),
        lambda x: x,
        [1.0],
        L0=1.0,
        rho_dec=1.0,
        tol=1e-12,
        max_iter=1,
    )
    assert res.iterations == 1 and res.converged


def test_non_finite_start_or_gradient_raises():
    with pytest.raises(ValueError):
        gradient_descent_backtracking(lambda x: np.nan, lambda x: x, [1.0])
    with pytest.raises(ValueError):
        gradient_descent_backtracking(lambda x: float(x @ x), lambda x: x * np.nan, [1.0])


def test_gradient_descent_stalls_cleanly():
    # a wrong gradient never yields an acceptable step
    res = gradient_descent_backtracking(
        lambda x: float(x @ x), lambda x: -x, [1.0], inner_max=5, max_iter=10
    )
    assert res.iterations == 0 and not res.converged


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rho_inc": 0.5},
        {"rho_dec": 0.0},
        {"L0": -1.0},
        {"tol": -1.0},
        {"max_iter": "3"},
        {"max_iter": 0},
        {"inner_max": 2.5},
        {"L0": "1"},
    ],
)
def test_invalid_descent_parameters(kwargs):
    with pytest.raises(ValueError):
        gradient_descent_backtracking(lambda x: 0.0, lambda x: x, [1.0], **kwargs)


def _nan_at_zero(x):
    return np.where(np.isclose(x, 0), np.nan, x)


@pytest.mark.parametrize(
    "f,a,b,kwargs",
    [
        (runge, 5, -5, {}),  # a > b used to make the optimiser maximise the error
        (runge, 5, -5, {"initial_nodes": np.linspace(-5, 5, 5)}),
        (runge, 1, 1, {}),
        (runge, np.nan, 1, {}),
        (runge, "0", 1, {}),
        (_nan_at_zero, -1, 1, {}),  # f not finite on the grid
        (lambda x: 1.0, -1, 1, {}),  # scalar instead of an array
        (lambda x: x + "a", -1, 1, {}),  # f raises TypeError
        (runge, -5, 5, {"epsilon0": True}),
        (runge, -5, 5, {"epsilon0": "2"}),
        (runge, -5, 5, {"epsilon0": None, "kernel": ["gaussian"]}),
        (runge, -5, 5, {"N": 10**10}),
        (runge, -5, 5, {"initial_nodes": np.zeros((5, 1))}),
        (runge, -5, 5, {"initial_nodes": np.linspace(-5, 5, 7)}),
        (runge, -5, 5, {"df": lambda x: 1.0}),  # scalar derivative
    ],
)
def test_invalid_problem_raises_value_error(f, a, b, kwargs):
    with pytest.raises(ValueError):
        optimize_rbf_nodes(f, a, b, 4, **kwargs)


def test_n_capped():
    with pytest.raises(ValueError):
        optimize_rbf_nodes(runge, -5, 5, MAX_RBF_DEGREE + 1)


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


def test_cost_undefined_when_a_node_leaves_the_domain_of_f():
    cost = RBFNodeCost(np.sqrt, 0, 1, 50)
    with pytest.raises(ValueError):
        cost(np.array([-0.5, 0.5, 1.0, 1.0]))  # sqrt(-0.5) is nan
