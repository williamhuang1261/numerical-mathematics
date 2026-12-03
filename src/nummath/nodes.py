"""Interpolation node distributions.

All generators return ``n + 1`` nodes (so that a degree-``n`` polynomial is
determined by them) in increasing order on the interval ``[a, b]``.
"""

import operator

import numpy as np

MAX_DEGREE = 10_000


def _check_args(n: int, a: float, b: float) -> int:
    """Validate the arguments of a node generator and return n as an int."""
    try:
        if isinstance(n, (bool, np.bool_)):
            raise TypeError
        n = operator.index(n)
    except TypeError:
        raise ValueError(f"n must be an integer, got {n!r}") from None
    if not 1 <= n <= MAX_DEGREE:
        raise ValueError(f"n must be between 1 and {MAX_DEGREE}, got {n}")
    if not (np.isfinite(a) and np.isfinite(b)) or not a < b or not np.isfinite(b - a):
        raise ValueError(f"need finite a < b with finite b - a, got a={a!r}, b={b!r}")
    return n


def map_interval(t, a: float, b: float) -> np.ndarray:
    """Affine map Psi: [-1, 1] -> [a, b], Psi(t) = (b - a)/2 * t + (b + a)/2."""
    t = np.asarray(t, dtype=float)
    return 0.5 * (b - a) * t + 0.5 * (b + a)


def equidistant(n: int, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """n + 1 equally spaced nodes on [a, b], endpoints included."""
    n = _check_args(n, a, b)
    return np.linspace(a, b, n + 1)


def chebyshev_extrema(n: int, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """n + 1 Chebyshev-Lobatto nodes (extrema of T_n) mapped to [a, b].

    On [-1, 1] these are cos(k*pi/n), k = 0, ..., n. Endpoints are included.
    """
    n = _check_args(n, a, b)
    t = np.cos(np.arange(n + 1) * np.pi / n)[::-1]
    x = map_interval(t, a, b)
    x[0], x[-1] = a, b  # remove rounding error at the endpoints
    return x


def chebyshev_roots(n: int, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """n + 1 Chebyshev-Gauss nodes (roots of T_{n+1}) mapped to [a, b].

    On [-1, 1] these are cos((2k + 1)*pi / (2n + 2)), k = 0, ..., n.
    Endpoints are not included. They minimise max |prod (x - x_i)| over [a, b].
    """
    n = _check_args(n, a, b)
    k = np.arange(n + 1)
    t = np.cos((2 * k + 1) * np.pi / (2 * n + 2))[::-1]
    return map_interval(t, a, b)


NODE_TYPES = {
    "equidistant": equidistant,
    "chebyshev_extrema": chebyshev_extrema,
    "chebyshev_roots": chebyshev_roots,
}
