"""Lagrange interpolation in its textbook form."""

import numpy as np

from nummath.interpolation.base import Interpolator


class LagrangeInterpolator(Interpolator):
    r"""p(x) = \sum_i y_i l_i(x),  l_i(x) = \prod_{j \ne i} (x - x_j) / (x_i - x_j).

    Evaluation costs O(n^2) per point, and the running products overflow to
    nan for n ~ 700. Kept for reference: it is the direct translation of the
    definition. Prefer ``BarycentricInterpolator``.
    """

    def _fit(self) -> None:
        pass  # nothing to precompute in the textbook form

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        xi, yi = self.nodes, self.values
        p = np.zeros_like(x)
        for i in range(xi.size):
            li = np.ones_like(x)
            for j in range(xi.size):
                if j != i:
                    li *= (x - xi[j]) / (xi[i] - xi[j])
            p += yi[i] * li
        return p
