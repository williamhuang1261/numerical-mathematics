"""Argument checks shared across modules."""

import operator

import numpy as np


def positive_int(value, name: str, maximum: int | None = None) -> int:
    """Return ``value`` as an int in [1, maximum], or raise ValueError.

    Accepts Python and NumPy integers; rejects bools, floats (even 2.0) and
    anything else, so that bad user input always surfaces as a ValueError.
    """
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        value = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if value < 1 or (maximum is not None and value > maximum):
        bounds = f"between 1 and {maximum}" if maximum is not None else "at least 1"
        raise ValueError(f"{name} must be {bounds}, got {value}")
    return value


def real_number(value, name: str) -> float:
    """Return ``value`` as a finite float, or raise ValueError.

    Rejects bools and strings (so "2" or True are not silently accepted) and
    anything float() cannot convert.
    """
    if isinstance(value, (bool, np.bool_, str, bytes)):
        # ValueError (not TypeError) on purpose: all bad user input surfaces the same way
        raise ValueError(f"{name} must be a real number, got {value!r}")  # noqa: TRY004
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real number, got {value!r}") from None
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def finite_interval(a, b) -> tuple[float, float]:
    """Return (a, b) as floats with a < b and b - a finite, or raise ValueError."""
    a, b = real_number(a, "a"), real_number(b, "b")
    if not a < b or not np.isfinite(b - a):
        raise ValueError(f"need a < b with finite b - a, got a={a!r}, b={b!r}")
    return a, b
