"""Linear and cubic spline interpolation."""

import numpy as np

from nummath.interpolation.base import Interpolator


def solve_tridiagonal(lower, diag, upper, rhs) -> np.ndarray:
    """Solve a tridiagonal system with the Thomas algorithm in O(n).

    ``lower`` and ``upper`` have length n - 1, ``diag`` and ``rhs`` length n.
    No pivoting: intended for diagonally dominant systems, such as the
    spline equations, for which it is stable.
    """
    b = np.array(diag, dtype=float)
    d = np.array(rhs, dtype=float)
    a = np.asarray(lower, dtype=float)
    c = np.asarray(upper, dtype=float)
    n = b.size
    for i in range(1, n):  # forward elimination
        m = a[i - 1] / b[i - 1]
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]
    x = np.empty(n)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):  # back substitution
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


class _Spline(Interpolator):
    """Shared set-up: sorted knots and locating the interval of each point."""

    def _sort(self) -> tuple[np.ndarray, np.ndarray]:
        if self.nodes.size < 2:
            raise ValueError("a spline needs at least 2 nodes")
        order = np.argsort(self.nodes)
        self._x, self._y = self.nodes[order], self.values[order]
        return self._x, self._y

    def _interval(self, x: np.ndarray) -> np.ndarray:
        # points outside [x_0, x_n] use the first / last piece (extrapolation)
        i = np.searchsorted(self._x, x, side="right") - 1
        return np.clip(i, 0, self._x.size - 2)


class LinearSpline(_Spline):
    """Piecewise linear interpolant ("connect the dots"). Error O(h^2)."""

    def _fit(self) -> None:
        x, y = self._sort()
        self.slopes = np.diff(y) / np.diff(x)

    @property
    def degree(self) -> int:
        return 1

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        i = self._interval(x)
        return self._y[i] + self.slopes[i] * (x - self._x[i])


class CubicSpline(_Spline):
    r"""Cubic spline S in C^2 through the data, written with its second
    derivatives M_i = S''(x_i). On [x_i, x_{i+1}], with h_i = x_{i+1} - x_i,

        S(x) = M_i (x_{i+1} - x)^3 / (6 h_i) + M_{i+1} (x - x_i)^3 / (6 h_i)
             + (y_i / h_i - M_i h_i / 6) (x_{i+1} - x)
             + (y_{i+1} / h_i - M_{i+1} h_i / 6) (x - x_i).

    Continuity of S' at interior knots gives the tridiagonal system

        h_{i-1} M_{i-1} + 2 (h_{i-1} + h_i) M_i + h_i M_{i+1}
            = 6 ((y_{i+1} - y_i) / h_i - (y_i - y_{i-1}) / h_{i-1}),

    closed by the boundary condition:

    - ``"natural"``: M_0 = M_n = 0. Error O(h^2) near the ends unless
      f''(a) = f''(b) = 0, O(h^4) away from them.
    - ``"clamped"``: S'(a), S'(b) given by ``derivatives=(da, db)``. Error O(h^4).
    """

    def __init__(self, nodes, values, bc: str = "natural", derivatives=None):
        if bc not in ("natural", "clamped"):
            raise ValueError(f"bc must be 'natural' or 'clamped', got {bc!r}")
        if bc == "clamped":
            if derivatives is None or len(derivatives) != 2:
                raise ValueError("clamped splines need derivatives=(da, db)")
            if not np.all(np.isfinite(np.asarray(derivatives, dtype=float))):
                raise ValueError("derivatives must be finite")
        elif derivatives is not None:
            raise ValueError("derivatives are only used with bc='clamped'")
        self.bc = bc
        self.end_derivatives = derivatives
        super().__init__(nodes, values)

    @property
    def degree(self) -> int:
        return 3

    def _fit(self) -> None:
        x, y = self._sort()
        h = np.diff(x)
        slope = np.diff(y) / h
        n = x.size - 1
        lower, upper = np.zeros(n), np.zeros(n)
        diag, rhs = np.ones(n + 1), np.zeros(n + 1)
        # interior rows i = 1, ..., n-1
        lower[:-1] = h[:-1]
        diag[1:-1] = 2 * (h[:-1] + h[1:])
        upper[1:] = h[1:]
        rhs[1:-1] = 6 * np.diff(slope)
        if self.bc == "clamped":
            da, db = (float(d) for d in self.end_derivatives)
            diag[0], upper[0], rhs[0] = 2 * h[0], h[0], 6 * (slope[0] - da)
            lower[-1], diag[-1], rhs[-1] = h[-1], 2 * h[-1], 6 * (db - slope[-1])
        # natural: rows 0 and n stay M_0 = 0, M_n = 0
        self.second_derivatives = solve_tridiagonal(lower, diag, upper, rhs)

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        i = self._interval(x)
        xs, ys, M = self._x, self._y, self.second_derivatives
        h = xs[i + 1] - xs[i]
        left, right = xs[i + 1] - x, x - xs[i]
        return (
            M[i] * left**3 / (6 * h)
            + M[i + 1] * right**3 / (6 * h)
            + (ys[i] / h - M[i] * h / 6) * left
            + (ys[i + 1] / h - M[i + 1] * h / 6) * right
        )
