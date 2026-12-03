"""Piecewise polynomial interpolation on K subintervals."""

import numpy as np

from nummath import nodes as node_types
from nummath._validation import positive_int
from nummath.interpolation.barycentric import BarycentricInterpolator
from nummath.interpolation.base import Interpolator


def piecewise_nodes(K: int, n: int, a: float = -1.0, b: float = 1.0, kind="equidistant"):
    """K * n + 1 nodes: [a, b] split into K equal subintervals, each holding
    n + 1 nodes of the given ``kind`` (any node type that includes both
    endpoints). Neighbouring subintervals share their common endpoint.
    """
    if kind not in ("equidistant", "chebyshev_extrema"):
        raise ValueError(
            f"kind must be 'equidistant' or 'chebyshev_extrema' (nodes that include "
            f"the subinterval endpoints), got {kind!r}"
        )
    K = positive_int(K, "K")
    n = positive_int(n, "n")
    if K * n > node_types.MAX_DEGREE:
        raise ValueError(f"K * n must be at most {node_types.MAX_DEGREE}, got {K * n}")
    generate = node_types.NODE_TYPES[kind]
    v = node_types.equidistant(K, a, b)  # subinterval boundaries v_0, ..., v_K
    pieces = [generate(n, v[k], v[k + 1])[:-1] for k in range(K)]
    x = np.concatenate([*pieces, [b]])
    if not np.all(np.diff(x) > 0):
        raise ValueError(f"[{a}, {b}] is too small to hold {x.size} distinct nodes")
    return x


class PiecewisePolynomialInterpolator(Interpolator):
    r"""Continuous piecewise polynomial of degree ``degree``.

    The sorted nodes x_0 < ... < x_N, with N = K * degree, are grouped into K
    consecutive blocks of degree + 1 nodes sharing their endpoints. On each
    block [v_{k}, v_{k+1}] the data are interpolated by a polynomial; since
    every v_k belongs to two blocks, the result is continuous.

    For smooth f and K equal subintervals of width h the error is
    O(h^{degree + 1}): convergence comes from refining h, not from raising
    the degree, so there is no Runge phenomenon.
    """

    def __init__(self, nodes, values, degree: int = 1):
        self.piece_degree = positive_int(degree, "degree")
        super().__init__(nodes, values)

    def _fit(self) -> None:
        order = np.argsort(self.nodes)
        x, y = self.nodes[order], self.values[order]
        d = self.piece_degree
        if x.size < 2 or (x.size - 1) % d:
            raise ValueError(f"need K * {d} + 1 nodes for degree {d} pieces (K >= 1), got {x.size}")
        self.breakpoints = x[::d]
        self.pieces = [
            BarycentricInterpolator(x[k : k + d + 1], y[k : k + d + 1])
            for k in range(0, x.size - 1, d)
        ]

    @property
    def degree(self) -> int:
        return self.piece_degree

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        # points outside [a, b] are extrapolated with the first / last piece
        idx = np.clip(
            np.searchsorted(self.breakpoints, x, side="right") - 1, 0, len(self.pieces) - 1
        )
        p = np.empty_like(x)
        for k in np.unique(idx):
            mask = idx == k
            p[mask] = self.pieces[k](x[mask])
        return p
