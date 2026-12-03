"""Barycentric Lagrange interpolation (Berrut & Trefethen, 2004)."""

import numpy as np

from nummath.interpolation.base import Interpolator


class BarycentricInterpolator(Interpolator):
    r"""Second (true) barycentric form

        p(x) = \frac{\sum_j w_j y_j / (x - x_j)}{\sum_j w_j / (x - x_j)},
        w_j = 1 / \prod_{k \ne j} (x_j - x_k).

    Weights cost O(n^2) once, then each evaluation is O(n). The formula is
    numerically stable for well-conditioned node sets such as Chebyshev nodes.
    """

    def _fit(self) -> None:
        x = self.nodes
        # weights are only needed up to a common factor; rescaling the
        # differences by 4/(b - a) keeps the products from over/underflowing
        scale = 4.0 / (x.max() - x.min()) if x.size > 1 else 1.0
        diff = (x[:, None] - x[None, :]) * scale
        np.fill_diagonal(diff, 1.0)
        w = 1.0 / np.prod(diff, axis=1)
        self.weights = w / np.max(np.abs(w))

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        diff = x[:, None] - self.nodes[None, :]
        exact = diff == 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            c = self.weights / diff
            p = (c @ self.values) / c.sum(axis=1)
        # at a node the formula is 0/0 (or inf/inf): return the data directly
        rows, cols = np.nonzero(exact)
        p[rows] = self.values[cols]
        return p
