"""Interpolation error measures and the classical error bound."""

from math import factorial

import numpy as np


def _grid(a: float, b: float, num: int) -> np.ndarray:
    if not a < b:
        raise ValueError(f"need a < b, got a={a!r}, b={b!r}")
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


def nodal_polynomial(x, nodes) -> np.ndarray:
    """omega(x) = prod_i (x - x_i)."""
    x = np.asarray(x, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    return np.prod(x[..., None] - nodes, axis=-1)


def interpolation_error_bound(
    derivative_bound: float, nodes, a: float, b: float, num: int = 2001
) -> float:
    r"""Bound on ||f - p_n||_inf over [a, b] from

        f(x) - p_n(x) = f^{(n+1)}(\xi) / (n+1)! * \omega(x),

    given ``derivative_bound`` >= max |f^{(n+1)}| on [a, b]. The factor
    max |omega| is estimated on a fine grid (nodes included).
    """
    nodes = np.asarray(nodes, dtype=float)
    x = np.union1d(_grid(a, b, num), nodes)
    omega_max = np.max(np.abs(nodal_polynomial(x, nodes)))
    return float(derivative_bound * omega_max / factorial(nodes.size))
