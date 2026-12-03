"""Hermite interpolation: match function values and first derivatives."""

import numpy as np

from nummath.interpolation.base import Interpolator
from nummath.interpolation.newton import leja_order


def hermite_divided_differences(nodes, values, derivatives) -> tuple[np.ndarray, np.ndarray]:
    """Newton coefficients of the Hermite interpolant.

    Each node is repeated twice, z = (x_0, x_0, x_1, x_1, ...). A first-order
    divided difference over a repeated node is defined as the derivative,
    f[x_i, x_i] = f'(x_i); all higher orders use the usual recursion (their
    denominators are non-zero since every node appears exactly twice).
    Returns (z, coefficients).
    """
    x = np.asarray(nodes, dtype=float)
    z = np.repeat(x, 2)
    c = np.repeat(np.asarray(values, dtype=float), 2)
    dy = np.repeat(np.asarray(derivatives, dtype=float), 2)
    if z.size > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            first = (c[1:] - c[:-1]) / (z[1:] - z[:-1])
        c[1:] = np.where(z[1:] == z[:-1], dy[1:], first)
    for k in range(2, z.size):
        c[k:] = (c[k:] - c[k - 1 : -1]) / (z[k:] - z[:-k])
    return z, c


class HermiteInterpolator(Interpolator):
    r"""Polynomial p of degree <= 2n + 1 with p(x_i) = y_i and p'(x_i) = y'_i.

    Built in Newton form on doubled nodes (``hermite_divided_differences``).
    As for ``NewtonInterpolator``, nodes are mapped to [-1, 1] and put in Leja
    order for stability; derivatives are rescaled accordingly. The error is

        f(x) - p(x) = f^{(2n+2)}(\xi) / (2n+2)! \prod_i (x - x_i)^2.
    """

    def __init__(self, nodes, values, derivatives):
        dy = np.asarray(derivatives, dtype=float)
        if dy.shape != np.shape(nodes):
            raise ValueError(
                f"derivatives shape {dy.shape} does not match nodes shape {np.shape(nodes)}"
            )
        if not np.all(np.isfinite(dy)):
            raise ValueError("derivatives must be finite")
        self.derivatives = dy
        super().__init__(nodes, values)

    @property
    def degree(self) -> int:
        return 2 * self.nodes.size - 1

    def _fit(self) -> None:
        lo, hi = self.nodes.min(), self.nodes.max()
        self._center = 0.5 * lo + 0.5 * hi
        self._half_width = 0.5 * hi - 0.5 * lo if hi > lo else 1.0
        order = leja_order(self._to_unit(self.nodes))
        # d/dt = half_width * d/dx under x = center + half_width * t
        self._z, self.coefficients = hermite_divided_differences(
            self._to_unit(self.nodes[order]),
            self.values[order],
            self.derivatives[order] * self._half_width,
        )

    def _to_unit(self, x: np.ndarray) -> np.ndarray:
        return (x - self._center) / self._half_width

    def _horner(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nested evaluation of p and dp/dt."""
        c, z = self.coefficients, self._z
        t = self._to_unit(x)
        p = np.full_like(t, c[-1])
        dp = np.zeros_like(t)
        for k in range(c.size - 2, -1, -1):
            dp = dp * (t - z[k]) + p
            p = p * (t - z[k]) + c[k]
        return p, dp

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        return self._horner(x)[0]

    def derivative(self, x):
        """Evaluate p'(x)."""
        x = np.asarray(x, dtype=float)
        flat = np.atleast_1d(x).ravel()
        finite = np.isfinite(flat)
        dp = np.full_like(flat, np.nan)
        dp[finite] = self._horner(flat[finite])[1] / self._half_width
        return dp.reshape(x.shape) if x.ndim else dp[0]
