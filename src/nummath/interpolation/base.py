"""Common interface for interpolators."""

from abc import ABC, abstractmethod

import numpy as np


class Interpolator(ABC):
    """Interpolant p through the data (x_i, y_i), i = 0, ..., n.

    Subclasses build p in ``_fit`` and evaluate it in ``_evaluate``. Calling the
    interpolator accepts a scalar or an array and returns the same shape.
    """

    def __init__(self, nodes, values):
        x = np.asarray(nodes, dtype=float)
        y = np.asarray(values, dtype=float)
        if x.ndim != 1 or x.size == 0:
            raise ValueError("nodes must be a non-empty 1-d array")
        if y.shape != x.shape:
            raise ValueError(f"values shape {y.shape} does not match nodes shape {x.shape}")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("nodes and values must be finite")
        if np.unique(x).size != x.size:
            raise ValueError("nodes must be distinct")
        self.nodes = x
        self.values = y
        self._fit()

    @property
    def degree(self) -> int | None:
        """Maximal degree n of the interpolating polynomial (None if p is not one)."""
        return self.nodes.size - 1

    @abstractmethod
    def _fit(self) -> None: ...

    @abstractmethod
    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate p on a 1-d float array."""

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        flat = np.atleast_1d(x).ravel()
        # p is only defined at finite points: inf/nan inputs give nan
        finite = np.isfinite(flat)
        p = np.full_like(flat, np.nan)
        p[finite] = self._evaluate(flat[finite])
        return p.reshape(x.shape) if x.ndim else p[0]
