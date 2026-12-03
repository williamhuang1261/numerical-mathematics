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
        # the product of n differences over/underflows for large n, so the
        # weights are formed in log space; they are only needed up to a common
        # factor, which lets us normalise by the largest one
        diff = x[:, None] - x[None, :]
        np.fill_diagonal(diff, 1.0)
        log_w = -np.sum(np.log(np.abs(diff)), axis=1)
        sign = np.prod(np.sign(diff), axis=1)
        self.weights = sign * np.exp(log_w - log_w.max())

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        diff = x[:, None] - self.nodes[None, :]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            c = self.weights / diff
            p = (c @ self.values) / c.sum(axis=1)
        # at (or within underflow distance of) a node the formula is 0/0 or
        # inf/inf: return the data at the nearest node. Only do so when x
        # really is that close, so a genuine overflow far away stays non-finite
        dist = np.abs(diff)
        nearest = np.argmin(dist, axis=1)
        span = self.nodes.max() - self.nodes.min() or 1.0
        at_node = ~np.isfinite(p) & (dist[np.arange(x.size), nearest] <= 1e-12 * span)
        p[at_node] = self.values[nearest[at_node]]
        return p
