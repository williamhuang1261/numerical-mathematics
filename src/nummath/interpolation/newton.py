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


def leja_order(nodes) -> np.ndarray:
    """Permutation putting nodes in Leja order.

    Start with the node of largest magnitude, then repeatedly pick the node
    maximising the product of distances to those already chosen. This keeps
    the Newton basis polynomials well scaled.
    """
    x = np.asarray(nodes, dtype=float)
    order = [int(np.argmax(np.abs(x)))]
    log_dist = np.zeros_like(x)
    for _ in range(x.size - 1):
        with np.errstate(divide="ignore"):
            log_dist += np.log(np.abs(x - x[order[-1]]))
        log_dist[order] = -np.inf
        order.append(int(np.argmax(log_dist)))
    return np.array(order)


class NewtonInterpolator(Interpolator):
    r"""p(x) = \sum_k f[t_0, ..., t_k] \prod_{j<k} (t - t_j).

    To stay stable for large n the nodes are first mapped to t in [-1, 1] and
    put in Leja order (see ``leja_order``); with naive increasing order the
    divided differences grow like (b - a)^{-k} and accuracy is lost by n ~ 50.
    Evaluated with a Horner-like nested scheme in O(n) per point.
    """

    def _fit(self) -> None:
        lo, hi = self.nodes.min(), self.nodes.max()
        self._center = 0.5 * lo + 0.5 * hi
        self._half_width = 0.5 * hi - 0.5 * lo if hi > lo else 1.0
        order = leja_order(self._to_unit(self.nodes))
        self._t = self._to_unit(self.nodes[order])
        self.coefficients = divided_differences(self._t, self.values[order])

    def _to_unit(self, x: np.ndarray) -> np.ndarray:
        return (x - self._center) / self._half_width

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        c, ti = self.coefficients, self._t
        t = self._to_unit(x)
        p = np.full_like(t, c[-1])
        for k in range(c.size - 2, -1, -1):
            p = p * (t - ti[k]) + c[k]
        return p
