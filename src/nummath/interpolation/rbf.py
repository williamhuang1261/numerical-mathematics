"""Radial basis function (RBF) interpolation."""

import numpy as np

from nummath._validation import real_number
from nummath.interpolation.base import Interpolator


# Each kernel is written as phi(r) = g(q) with q = (eps * r)^2. Working with q
# instead of r = |x - x_i| keeps every kernel smooth at r = 0 (sqrt is not
# differentiable there), which matters when differentiating with respect to
# the node positions (see nummath.optimization).
def _gaussian(q):
    return np.exp(-q)


def _gaussian_dq(q):
    return -np.exp(-q)


def _multiquadric(q):
    return np.sqrt(1 + q)


def _multiquadric_dq(q):
    return 0.5 / np.sqrt(1 + q)


def _inverse_multiquadric(q):
    return 1 / np.sqrt(1 + q)


def _inverse_multiquadric_dq(q):
    return -0.5 * (1 + q) ** -1.5


# name -> (g, dg/dq)
KERNELS = {
    "gaussian": (_gaussian, _gaussian_dq),
    "multiquadric": (_multiquadric, _multiquadric_dq),
    "inverse_multiquadric": (_inverse_multiquadric, _inverse_multiquadric_dq),
}

# above this condition number the computed weights carry no correct digits
ILL_CONDITIONED = 1 / np.finfo(float).eps


def validate_kernel(kernel) -> str:
    """Return ``kernel`` if it names a kernel in ``KERNELS``, else raise ValueError."""
    if not isinstance(kernel, str) or kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {sorted(KERNELS)}, got {kernel!r}")
    return kernel


def validate_epsilon(epsilon) -> float:
    """Return the shape parameter as a positive finite float, else raise ValueError."""
    epsilon = real_number(epsilon, "epsilon")
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon!r}")
    return epsilon


def rbf_matrix(x, centers, epsilon: float, kernel: str = "gaussian") -> np.ndarray:
    """Matrix A_ij = phi(|x_i - c_j|) of the kernel with shape parameter epsilon."""
    g = KERNELS[validate_kernel(kernel)][0]
    d = np.asarray(x, dtype=float)[:, None] - np.asarray(centers, dtype=float)[None, :]
    return g((epsilon * d) ** 2)


def condition_numbers(nodes, epsilons, kernel: str = "gaussian") -> np.ndarray:
    """2-norm condition number of the interpolation matrix M for each epsilon.

    Shows the trade-off of the shape parameter: small epsilon (flat kernels)
    often approximates better but makes M numerically singular.
    """
    validate_kernel(kernel)
    nodes = np.asarray(nodes, dtype=float)
    return np.array(
        [
            np.linalg.cond(rbf_matrix(nodes, nodes, validate_epsilon(e), kernel))
            for e in np.atleast_1d(np.asarray(epsilons, dtype=object))
        ]
    )


class RBFInterpolator(Interpolator):
    r"""p(x) = \sum_i w_i \phi(|x - x_i|), with weights from M w = y,
    M_ij = \phi(|x_i - x_j|).

    Kernels (q = (\varepsilon r)^2): ``"gaussian"`` e^{-q}, ``"multiquadric"``
    \sqrt{1 + q}, ``"inverse_multiquadric"`` 1 / \sqrt{1 + q}. Gaussian and
    inverse multiquadric give a positive definite M for distinct nodes, the
    multiquadric a non-singular one. The shape parameter ``epsilon`` is in
    units of 1/x, so it must be chosen relative to the node spacing h
    (epsilon * h ~ 1 is a reasonable start): small epsilon * h means flat,
    wide kernels and an ill-conditioned M (see ``condition_number``), large
    epsilon * h means spiky kernels that barely overlap.
    """

    def __init__(self, nodes, values, epsilon: float = 1.0, kernel: str = "gaussian"):
        self.kernel = validate_kernel(kernel)
        self.epsilon = validate_epsilon(epsilon)
        super().__init__(nodes, values)

    def _fit(self) -> None:
        M = rbf_matrix(self.nodes, self.nodes, self.epsilon, self.kernel)
        self.condition_number = float(np.linalg.cond(M))
        try:
            self.weights = np.linalg.solve(M, self.values)
        except np.linalg.LinAlgError:
            raise ValueError(
                f"RBF matrix is singular (epsilon={self.epsilon}); increase epsilon"
            ) from None
        if not np.all(np.isfinite(self.weights)):
            raise ValueError(f"RBF weights are not finite (epsilon={self.epsilon})")

    @property
    def ill_conditioned(self) -> bool:
        """True when cond(M) exceeds 1 / machine epsilon: the weights are unreliable."""
        return self.condition_number > ILL_CONDITIONED

    @property
    def degree(self) -> None:
        """None: an RBF interpolant is not a polynomial."""
        return None

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        return rbf_matrix(x, self.nodes, self.epsilon, self.kernel) @ self.weights
