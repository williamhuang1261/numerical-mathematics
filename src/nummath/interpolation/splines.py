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


# knots closer than this, relative to the knot span, are rejected
MIN_RELATIVE_SPACING = 1e-12


class _Spline(Interpolator):
    """Shared set-up for splines.

    Knots are sorted and mapped to t in [-1, 1], and the data are divided by
    max |y|, so the spline equations never see the raw scale of x or y: this
    keeps them free of overflow on tiny or huge intervals and for huge values.
    """

    def _prepare(self) -> tuple[np.ndarray, np.ndarray]:
        if self.nodes.size < 2:
            raise ValueError("a spline needs at least 2 nodes")
        order = np.argsort(self.nodes)
        x, y = self.nodes[order], self.values[order]
        self._center = 0.5 * x[0] + 0.5 * x[-1]
        self._half_width = 0.5 * x[-1] - 0.5 * x[0]
        self._t = self._to_unit(x)
        if not np.all(np.diff(self._t) > 2 * MIN_RELATIVE_SPACING):
            raise ValueError("knots are too close together relative to the knot span")
        self._y_scale = np.max(np.abs(y)) or 1.0
        self._ys = y / self._y_scale
        return self._t, self._ys

    def _to_unit(self, x: np.ndarray) -> np.ndarray:
        return (x - self._center) / self._half_width

    def _interval(self, t: np.ndarray) -> np.ndarray:
        # points outside [x_0, x_n] use the first / last piece (extrapolation)
        i = np.searchsorted(self._t, t, side="right") - 1
        return np.clip(i, 0, self._t.size - 2)


class LinearSpline(_Spline):
    """Piecewise linear interpolant ("connect the dots"). Error O(h^2)."""

    def _fit(self) -> None:
        self._prepare()

    @property
    def degree(self) -> int:
        return 1

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        t = self._to_unit(x)
        i = self._interval(t)
        ts, ys = self._t, self._ys
        s = (t - ts[i]) / (ts[i + 1] - ts[i])  # local coordinate, in [0, 1] inside
        return ((1 - s) * ys[i] + s * ys[i + 1]) * self._y_scale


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

    The system is set up and solved in the scaled coordinates of ``_Spline``
    (the spline is invariant under affine changes of x and scaling of y).
    """

    def __init__(self, nodes, values, bc: str = "natural", derivatives=None):
        if bc not in ("natural", "clamped"):
            raise ValueError(f"bc must be 'natural' or 'clamped', got {bc!r}")
        if bc == "clamped":
            if derivatives is None:
                raise ValueError("clamped splines need derivatives=(da, db)")
            d = np.asarray(derivatives, dtype=float)
            if d.shape != (2,) or not np.all(np.isfinite(d)):
                raise ValueError(f"derivatives must be two finite numbers, got {derivatives!r}")
            derivatives = d
        elif derivatives is not None:
            raise ValueError("derivatives are only used with bc='clamped'")
        self.bc = bc
        self.end_derivatives = derivatives
        super().__init__(nodes, values)

    @property
    def degree(self) -> int:
        return 3

    def _fit(self) -> None:
        t, y = self._prepare()
        h = np.diff(t)
        slope = np.diff(y) / h
        n = t.size - 1
        lower, upper = np.zeros(n), np.zeros(n)
        diag, rhs = np.ones(n + 1), np.zeros(n + 1)
        # interior rows i = 1, ..., n-1
        lower[:-1] = h[:-1]
        diag[1:-1] = 2 * (h[:-1] + h[1:])
        upper[1:] = h[1:]
        rhs[1:-1] = 6 * np.diff(slope)
        if self.bc == "clamped":
            # dS/dt = half_width * dS/dx, then divide by the y scale
            with np.errstate(over="ignore"):
                da, db = self.end_derivatives * (self._half_width / self._y_scale)
            if not (np.isfinite(da) and np.isfinite(db)):
                raise ValueError("end derivatives are too large for this interval and data")
            diag[0], upper[0], rhs[0] = 2 * h[0], h[0], 6 * (slope[0] - da)
            lower[-1], diag[-1], rhs[-1] = h[-1], 2 * h[-1], 6 * (db - slope[-1])
        # natural: rows 0 and n stay M_0 = 0, M_n = 0
        self._M = solve_tridiagonal(lower, diag, upper, rhs)

    @property
    def second_derivatives(self) -> np.ndarray:
        """S''(x_i) at the sorted knots, in the original units."""
        return self._M * self._y_scale / self._half_width**2

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        t = self._to_unit(x)
        i = self._interval(t)
        ts, ys, M = self._t, self._ys, self._M
        h = ts[i + 1] - ts[i]
        left, right = ts[i + 1] - t, t - ts[i]
        s = (
            M[i] * left**3 / (6 * h)
            + M[i + 1] * right**3 / (6 * h)
            + (ys[i] / h - M[i] * h / 6) * left
            + (ys[i + 1] / h - M[i + 1] * h / 6) * right
        )
        return s * self._y_scale
