"""Newton form of the interpolation polynomial via divided differences."""

import numpy as np

from nummath.interpolation.base import Interpolator


def divided_differences(nodes, values) -> np.ndarray:
    """Coefficients f[x_0], f[x_0, x_1], ..., f[x_0, ..., x_n].

    Computed in place in O(n^2): column k of the divided-difference table
    overwrites entries k, ..., n.
    """
    x = np.asarray(nodes, dtype=float)
    c = np.array(values, dtype=float)
    for k in range(1, x.size):
        c[k:] = (c[k:] - c[k - 1 : -1]) / (x[k:] - x[:-k])
    return c


class NewtonInterpolator(Interpolator):
    r"""p(x) = \sum_k f[x_0, ..., x_k] \prod_{j<k} (x - x_j).

    Evaluated with a Horner-like nested scheme in O(n) per point.
    """

    def _fit(self) -> None:
        self.coefficients = divided_differences(self.nodes, self.values)

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        c, xi = self.coefficients, self.nodes
        p = np.full_like(x, c[-1])
        for k in range(c.size - 2, -1, -1):
            p = p * (x - xi[k]) + c[k]
        return p
