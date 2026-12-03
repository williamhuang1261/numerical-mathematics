"""Polynomial, piecewise polynomial and radial basis function interpolation."""

from nummath.interpolation.barycentric import BarycentricInterpolator
from nummath.interpolation.base import Interpolator
from nummath.interpolation.hermite import HermiteInterpolator, hermite_divided_differences
from nummath.interpolation.lagrange import LagrangeInterpolator
from nummath.interpolation.newton import NewtonInterpolator, divided_differences, leja_order
from nummath.interpolation.piecewise import PiecewisePolynomialInterpolator, piecewise_nodes
from nummath.interpolation.rbf import KERNELS, RBFInterpolator, condition_numbers, rbf_matrix
from nummath.interpolation.splines import CubicSpline, LinearSpline, solve_tridiagonal

# global polynomial interpolants, all built from (nodes, values) alone
METHODS = {
    "lagrange": LagrangeInterpolator,
    "barycentric": BarycentricInterpolator,
    "newton": NewtonInterpolator,
}

__all__ = [
    "KERNELS",
    "METHODS",
    "BarycentricInterpolator",
    "CubicSpline",
    "HermiteInterpolator",
    "Interpolator",
    "LagrangeInterpolator",
    "LinearSpline",
    "NewtonInterpolator",
    "PiecewisePolynomialInterpolator",
    "RBFInterpolator",
    "condition_numbers",
    "divided_differences",
    "hermite_divided_differences",
    "leja_order",
    "piecewise_nodes",
    "rbf_matrix",
    "solve_tridiagonal",
]
