r"""Optimal node placement for RBF interpolation.

Given f sampled on a fine grid eta_0, ..., eta_N of [a, b], find nodes
x_0, ..., x_n and a shape parameter epsilon minimising

    C(x, \varepsilon) = \frac{b - a}{N} \sum_k (f(\eta_k) - \tilde f(\eta_k))^2,
    \tilde f(\eta) = \sum_i w_i \phi(|\eta - x_i|),  M w = f(x),

with gradient descent and a backtracking line search. The gradient is
computed analytically with an adjoint solve (one extra linear system), so no
automatic differentiation is needed.
"""

from dataclasses import dataclass, field

import numpy as np

from nummath import nodes as node_types
from nummath._validation import positive_int
from nummath.interpolation.rbf import (
    KERNELS,
    RBFInterpolator,
    _check_epsilon,
    _check_kernel,
)


@dataclass
class DescentResult:
    """Outcome of ``gradient_descent_backtracking``."""

    x: np.ndarray
    history: list[float] = field(default_factory=list)  # cost at every iterate
    iterations: int = 0
    converged: bool = False  # gradient norm reached ``tol``


def gradient_descent_backtracking(
    cost,
    gradient,
    x0,
    L0: float = 1.0,
    rho_inc: float = 2.0,
    rho_dec: float = 0.5,
    tol: float = 1e-9,
    max_iter: int = 300,
    inner_max: int = 40,
) -> DescentResult:
    r"""Gradient descent with a backtracking line search on the step 1/L.

    A trial step \tilde x = x - \nabla C(x) / L is accepted when

        C(\tilde x) \le C(x) + \nabla C(x) \cdot (\tilde x - x) + \frac{L}{2} \|\tilde x - x\|^2,

    after which L is multiplied by ``rho_dec`` (< 1, try a longer step next
    time); otherwise L is multiplied by ``rho_inc`` (> 1) and the step retried.
    A trial point where the cost is undefined (``ValueError`` or a non-finite
    value) counts as rejected. Stops when ||\nabla C|| <= ``tol``, after
    ``max_iter`` iterations, or when no step is accepted in ``inner_max`` tries.
    """
    if not (rho_inc > 1 and 0 < rho_dec <= 1 and L0 > 0):
        raise ValueError("need rho_inc > 1, 0 < rho_dec <= 1 and L0 > 0")
    x = np.array(x0, dtype=float)
    phi = cost(x)
    L = L0
    result = DescentResult(x, [phi])
    for _ in range(max_iter):
        g = gradient(x)
        if np.linalg.norm(g) <= tol:
            result.converged = True
            break
        for _ in range(inner_max):
            x_trial = x - g / L
            try:
                phi_trial = cost(x_trial)
            except ValueError:
                phi_trial = np.inf
            step = x_trial - x
            if np.isfinite(phi_trial) and phi_trial <= phi + g @ step + 0.5 * L * step @ step:
                x, phi, L = x_trial, phi_trial, L * rho_dec
                break
            L *= rho_inc
        else:
            break  # no acceptable step: stalled
        result.iterations += 1
        result.history.append(phi)
    result.x = x
    return result


class RBFNodeCost:
    """Cost C(x, epsilon) and its exact gradient for parameters [x_0..x_n, epsilon].

    ``df`` is the derivative of f, needed because the data f(x_i) move with
    the nodes; if omitted it is approximated by central differences.
    """

    def __init__(self, f, a: float, b: float, N: int = 1000, kernel="gaussian", df=None):
        _check_kernel(kernel)
        self.f = f
        self.df = df
        self.kernel = kernel
        self.eta = np.linspace(a, b, positive_int(N, "N") + 1)
        self.c = np.asarray(f(self.eta), dtype=float)
        self.scale = (b - a) / N

    def _derivative(self, x: np.ndarray) -> np.ndarray:
        if self.df is not None:
            return np.asarray(self.df(x), dtype=float)
        h = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x))
        return (self.f(x + h) - self.f(x - h)) / (2 * h)

    def _solve(self, params):
        params = np.asarray(params, dtype=float)
        x, eps = params[:-1], params[-1]
        g = KERNELS[self.kernel][0]
        D = x[:, None] - x[None, :]  # D_ij = x_i - x_j
        d = self.eta[:, None] - x[None, :]  # d_kj = eta_k - x_j
        M, Phi = g((eps * D) ** 2), g((eps * d) ** 2)
        y = np.asarray(self.f(x), dtype=float)
        try:
            w = np.linalg.solve(M, y)
        except np.linalg.LinAlgError:
            raise ValueError("RBF matrix is singular for these nodes") from None
        r = self.c - Phi @ w  # residual on the fine grid
        return x, eps, D, d, M, Phi, w, r

    def __call__(self, params) -> float:
        *_, r = self._solve(params)
        return float(self.scale * r @ r)

    def gradient(self, params) -> np.ndarray:
        r"""Adjoint gradient. With \lambda = M^{-1} \Phi^T r (M is symmetric),

            dC = -2 s [ r \cdot (d\Phi\, w) + \lambda \cdot (dy - dM\, w) ],

        where every derivative of a kernel entry g(\varepsilon^2 d^2) is
        g'(q) times the derivative of q = \varepsilon^2 d^2.
        """
        x, eps, D, d, M, Phi, w, r = self._solve(params)
        dg = KERNELS[self.kernel][1]
        G_eta, G_M = dg((eps * d) ** 2), dg((eps * D) ** 2)
        lam = np.linalg.solve(M, Phi.T @ r)
        e2 = eps**2

        # d/dx_j of Phi_kj = g(eps^2 (eta_k - x_j)^2) is G_eta_kj * (-2 eps^2 d_kj)
        r_dPhi_w = w * (r @ (G_eta * (-2 * e2 * d)))
        # d/dx_m of lambda^T M w, using H = G_M * D (antisymmetric)
        H = G_M * D
        lam_dM_w = 2 * e2 * (lam * (H @ w) + w * (H @ lam))
        grad_x = r_dPhi_w + lam * self._derivative(x) - lam_dM_w

        # d/d eps of g(eps^2 d^2) is g'(q) * 2 eps d^2
        grad_eps = r @ ((G_eta * 2 * eps * d**2) @ w) - lam @ ((G_M * 2 * eps * D**2) @ w)
        return -2 * self.scale * np.append(grad_x, grad_eps)


@dataclass
class NodeOptimizationResult:
    """Optimised nodes (sorted), shape parameter and the resulting interpolant."""

    nodes: np.ndarray
    epsilon: float
    interpolator: RBFInterpolator
    descent: DescentResult


def optimize_rbf_nodes(
    f,
    a: float,
    b: float,
    n: int,
    epsilon0: float = 1.0,
    kernel: str = "gaussian",
    N: int = 1000,
    df=None,
    initial_nodes=None,
    **descent_options,
) -> NodeOptimizationResult:
    """Optimise n + 1 RBF nodes and epsilon for f on [a, b].

    Starts from equidistant nodes (or ``initial_nodes``) and ``epsilon0``.
    Nodes are not constrained to [a, b]; the cost only measures the error on
    [a, b]. ``descent_options`` are passed to ``gradient_descent_backtracking``.
    """
    x0 = node_types.equidistant(n, a, b) if initial_nodes is None else initial_nodes
    x0 = np.asarray(x0, dtype=float)
    cost = RBFNodeCost(f, a, b, N, kernel, df)
    params0 = np.append(x0, _check_epsilon(epsilon0))
    descent = gradient_descent_backtracking(cost, cost.gradient, params0, **descent_options)
    x, eps = np.sort(descent.x[:-1]), abs(float(descent.x[-1]))  # phi depends on eps^2
    return NodeOptimizationResult(
        nodes=x,
        epsilon=eps,
        interpolator=RBFInterpolator(x, f(x), eps, kernel),
        descent=descent,
    )
