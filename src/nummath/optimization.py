r"""Optimal node placement for RBF interpolation.

Given f sampled on a fine grid eta_0, ..., eta_N of [a, b], find nodes
x_0, ..., x_n and a shape parameter epsilon minimising

    C(x, \varepsilon) = \frac{b - a}{N} \sum_k (f(\eta_k) - \tilde f(\eta_k))^2,
    \tilde f(\eta) = \sum_i w_i \phi(|\eta - x_i|),  M w = f(x),

with gradient descent and a backtracking line search. The gradient is
computed analytically with an adjoint solve (one extra linear system), so no
automatic differentiation is needed.

``RBFNodeCost`` is the cost exactly as defined above, in the units of the
problem. ``optimize_rbf_nodes`` minimises the same problem measured in units
of the initial node spacing h = (b - a) / n and of max |f|, so its behaviour
(step sizes, tolerance, conditioning of the line search) does not depend on
the scale of x or f.
"""

from dataclasses import dataclass, field

import numpy as np

from nummath import nodes as node_types
from nummath._validation import finite_interval, positive_int, real_number
from nummath.interpolation.rbf import KERNELS, RBFInterpolator, validate_epsilon, validate_kernel

# bounds that keep one cost evaluation (O(N n + n^3)) and a full run affordable
MAX_GRID = 20_000
MAX_RBF_DEGREE = 200
MAX_ITERATIONS = 100_000


def _call(func, x: np.ndarray, name: str) -> np.ndarray:
    """Evaluate a user function on an array, insisting on a same-shape float result."""
    try:
        # non-finite results are handled by the callers, so no numpy warnings
        with np.errstate(all="ignore"):
            y = np.asarray(func(x), dtype=float)
    except ValueError:
        raise
    except (TypeError, ArithmeticError) as exc:
        raise ValueError(f"{name} could not be evaluated: {exc}") from None
    if y.shape != x.shape:
        raise ValueError(f"{name} must return an array of shape {x.shape}, got {y.shape}")
    return y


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
    value) counts as rejected. Stops when ||\nabla C|| <= ``tol``
    (``converged``), after ``max_iter`` iterations, or when no step is
    accepted in ``inner_max`` tries (stalled).

    Raises ValueError if the cost at ``x0`` or any gradient is not finite.
    """
    L0, rho_inc, rho_dec = (
        real_number(v, k) for v, k in ((L0, "L0"), (rho_inc, "rho_inc"), (rho_dec, "rho_dec"))
    )
    tol = real_number(tol, "tol")
    if not (rho_inc > 1 and 0 < rho_dec <= 1 and L0 > 0 and tol >= 0):
        raise ValueError("need rho_inc > 1, 0 < rho_dec <= 1, L0 > 0 and tol >= 0")
    max_iter = positive_int(max_iter, "max_iter", MAX_ITERATIONS)
    inner_max = positive_int(inner_max, "inner_max", 1000)

    def checked_gradient(x, k):
        g = np.asarray(gradient(x), dtype=float)
        if g.shape != x.shape or not np.all(np.isfinite(g)):
            raise ValueError(f"gradient is not finite (or has the wrong shape) at iteration {k}")
        return g

    x = np.array(x0, dtype=float)
    phi = float(cost(x))
    if not np.isfinite(phi):
        raise ValueError(f"cost at the starting point is not finite: {phi}")
    L = L0
    result = DescentResult(x, [phi])
    for k in range(max_iter):
        g = checked_gradient(x, k)
        if np.linalg.norm(g) <= tol:
            result.converged = True
            break
        for _ in range(inner_max):
            x_trial = x - g / L
            try:
                phi_trial = float(cost(x_trial))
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
    else:
        # ran out of iterations: the last step may still have reached tol
        result.converged = bool(np.linalg.norm(checked_gradient(x, max_iter)) <= tol)
    result.x = x
    return result


class RBFNodeCost:
    """Cost C(x, epsilon) and its exact gradient for parameters [x_0..x_n, epsilon].

    ``df`` is the derivative of f, needed because the data f(x_i) move with
    the nodes; if omitted it is approximated by central differences (one-sided
    where f is undefined on one side, e.g. sqrt at 0).
    """

    def __init__(self, f, a: float, b: float, N: int = 1000, kernel="gaussian", df=None):
        a, b = finite_interval(a, b)
        N = positive_int(N, "N", MAX_GRID)
        self.f = f
        self.df = df
        self.kernel = validate_kernel(kernel)
        self.eta = np.linspace(a, b, N + 1)
        self.c = _call(f, self.eta, "f")
        if not np.all(np.isfinite(self.c)):
            raise ValueError("f must be finite on the whole interval [a, b]")
        self.scale = (b - a) / N

    def _values(self, x: np.ndarray) -> np.ndarray:
        y = _call(self.f, x, "f")
        if not np.all(np.isfinite(y)):
            raise ValueError("f is not finite at the current nodes")
        return y

    def _derivative(self, x: np.ndarray) -> np.ndarray:
        if self.df is not None:
            return _call(self.df, x, "df")
        h = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x))
        with np.errstate(all="ignore"):
            f0, fp, fm = (_call(self.f, x + s, "f") for s in (0, h, -h))
            central, forward, backward = (fp - fm) / (2 * h), (fp - f0) / h, (f0 - fm) / h
        return np.where(
            np.isfinite(central), central, np.where(np.isfinite(forward), forward, backward)
        )

    def _solve(self, params):
        params = np.asarray(params, dtype=float)
        x, eps = params[:-1], params[-1]
        g = KERNELS[self.kernel][0]
        D = x[:, None] - x[None, :]  # D_ij = x_i - x_j
        d = self.eta[:, None] - x[None, :]  # d_kj = eta_k - x_j
        M, Phi = g((eps * D) ** 2), g((eps * d) ** 2)
        y = self._values(x)
        try:
            w = np.linalg.solve(M, y)
        except np.linalg.LinAlgError:
            raise ValueError("RBF matrix is singular for these nodes") from None
        r = self.c - Phi @ w  # residual on the fine grid
        return x, eps, D, d, M, Phi, w, r

    def __call__(self, params) -> float:
        """C(x, epsilon) for params = [x_0, ..., x_n, epsilon]."""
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
    """Optimised nodes (sorted), shape parameter and the resulting interpolant.

    ``descent.history`` holds the normalised cost C / (h max|f|^2), h = (b - a) / n.
    """

    nodes: np.ndarray
    epsilon: float
    interpolator: RBFInterpolator
    descent: DescentResult


def optimize_rbf_nodes(
    f,
    a: float,
    b: float,
    n: int,
    epsilon0: float | None = None,
    kernel: str = "gaussian",
    N: int = 1000,
    df=None,
    initial_nodes=None,
    L0: float = 1.0,
    rho_inc: float = 2.0,
    rho_dec: float = 0.5,
    tol: float = 1e-9,
    max_iter: int = 300,
    inner_max: int = 40,
) -> NodeOptimizationResult:
    """Optimise n + 1 RBF nodes and epsilon for f on [a, b].

    Starts from equidistant nodes (or ``initial_nodes``) and ``epsilon0``
    (default 1 / h with h = (b - a) / n, i.e. epsilon times the spacing is 1).
    The descent runs in units of the node spacing h = (b - a) / n: u = (x - a) / h,
    delta = epsilon h, f divided by max |f|. Node positions and delta are
    then all O(1), and ``tol`` and ``L0`` mean the same thing on any interval. Nodes are not constrained to
    [a, b]; the cost only measures the error on [a, b]. The remaining
    arguments are passed to ``gradient_descent_backtracking``.
    """
    a, b = finite_interval(a, b)
    n = positive_int(n, "n", MAX_RBF_DEGREE)
    N = positive_int(N, "N", MAX_GRID)
    validate_kernel(kernel)
    h = (b - a) / n
    eps0 = 1 / h if epsilon0 is None else validate_epsilon(epsilon0)
    if initial_nodes is None:
        x0 = node_types.equidistant(n, a, b)
    else:
        x0 = np.asarray(initial_nodes, dtype=float)
        if x0.shape != (n + 1,) or not np.all(np.isfinite(x0)):
            raise ValueError(f"initial_nodes must be {n + 1} finite numbers, got shape {x0.shape}")

    f_scale = float(np.max(np.abs(RBFNodeCost(f, a, b, N, kernel).c))) or 1.0

    def f_unit(u):
        return _call(f, a + h * u, "f") / f_scale

    def df_unit(u):
        return _call(df, a + h * u, "df") * (h / f_scale)

    cost = RBFNodeCost(f_unit, 0.0, float(n), N, kernel, None if df is None else df_unit)
    params0 = np.append((x0 - a) / h, eps0 * h)
    descent = gradient_descent_backtracking(
        cost, cost.gradient, params0, L0, rho_inc, rho_dec, tol, max_iter, inner_max
    )
    x = np.sort(a + h * descent.x[:-1])
    eps = abs(float(descent.x[-1])) / h  # phi depends on eps^2 only
    return NodeOptimizationResult(
        nodes=x,
        epsilon=eps,
        interpolator=RBFInterpolator(x, f(x), eps, kernel),
        descent=descent,
    )
