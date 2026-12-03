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
