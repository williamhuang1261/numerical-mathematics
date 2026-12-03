"""Polynomial interpolation methods."""

from nummath.interpolation.barycentric import BarycentricInterpolator
from nummath.interpolation.base import Interpolator
from nummath.interpolation.lagrange import LagrangeInterpolator
from nummath.interpolation.newton import NewtonInterpolator, divided_differences, leja_order

METHODS = {
    "lagrange": LagrangeInterpolator,
    "barycentric": BarycentricInterpolator,
    "newton": NewtonInterpolator,
}

__all__ = [
    "METHODS",
    "BarycentricInterpolator",
    "Interpolator",
    "LagrangeInterpolator",
    "NewtonInterpolator",
    "divided_differences",
    "leja_order",
]
