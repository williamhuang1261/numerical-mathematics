"""Interpolation error measures and the classical error bound."""

import math

import numpy as np


def _grid(a: float, b: float, num: int) -> np.ndarray:
    if not (np.isfinite(a) and np.isfinite(b)) or not a < b or not np.isfinite(b - a):
        raise ValueError(f"need finite a < b with finite b - a, got a={a!r}, b={b!r}")
    if num < 2:
        raise ValueError(f"num must be at least 2, got {num!r}")
    return np.linspace(a, b, num)


def max_norm_error(f, p, a: float, b: float, num: int = 2001) -> float:
    """Estimate ||f - p||_inf on [a, b] by sampling ``num`` equispaced points."""
    x = _grid(a, b, num)
    return float(np.max(np.abs(f(x) - p(x))))


def l2_error(f, p, a: float, b: float, num: int = 2001) -> float:
    """Estimate ||f - p||_2 = sqrt(int_a^b (f - p)^2 dx) with the trapezoidal rule."""
    x = _grid(a, b, num)
    return float(np.sqrt(np.trapezoid((f(x) - p(x)) ** 2, x)))


def _log_abs_nodal(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """log |omega(x)|, summed in log space so large n cannot overflow."""
    with np.errstate(divide="ignore"):
        return np.sum(np.log(np.abs(x[..., None] - nodes)), axis=-1)


def nodal_polynomial(x, nodes) -> np.ndarray:
    """omega(x) = prod_i (x - x_i). Overflow gives +-inf rather than nan."""
    x = np.asarray(x, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    sign = np.prod(np.sign(x[..., None] - nodes), axis=-1)
    with np.errstate(over="ignore"):
        return sign * np.exp(_log_abs_nodal(x, nodes))


def interpolation_error_bound(
    derivative_bound: float, nodes, a: float, b: float, num: int = 2001
) -> float:
    r"""Bound on ||f - p_n||_inf over [a, b] from

        f(x) - p_n(x) = f^{(n+1)}(\xi) / (n+1)! * \omega(x),

    given ``derivative_bound`` >= max |f^{(n+1)}| on [a, b]. The factor
    max |omega| is estimated on a fine grid (nodes included). Computed in log
    space; returns inf if the bound exceeds the float range, and the smallest
    positive float (never 0) if it is below it.
    """
    if derivative_bound < 0:
        raise ValueError(f"derivative_bound must be non-negative, got {derivative_bound!r}")
    if derivative_bound == 0:
        return 0.0
    nodes = np.asarray(nodes, dtype=float)
    x = np.union1d(_grid(a, b, num), nodes)
    log_bound = (
        math.log(derivative_bound)
        + float(np.max(_log_abs_nodal(x, nodes)))
        - math.lgamma(nodes.size + 1)
    )
    try:
        return math.exp(log_bound) or math.ulp(0.0)
    except OverflowError:
        return math.inf
