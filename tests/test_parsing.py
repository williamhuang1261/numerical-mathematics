import time

import numpy as np
import pytest
import sympy as sp

from nummath.service.parsing import MAX_LENGTH, X, parse_function


@pytest.mark.parametrize(
    "text,x,expected",
    [
        ("exp(x)*cos(4*x)", 0.5, np.exp(0.5) * np.cos(2)),
        ("1/(1+25x^2)", 0.2, 0.5),
        ("2x sin(pi x)", 0.5, 1.0),
        ("e^x", 1.0, np.e),
        ("x**2", 3.0, 9.0),
        ("1e-3*x", 2.0, 2e-3),
        ("ln(x+2)", 0.0, np.log(2)),
        ("(x+1)(x-1)", 3.0, 8.0),
        ("-x^2", 2.0, -4.0),
        ("abs(x)", -2.0, 2.0),
        ("heaviside(x)", 0.0, 0.5),
        ("sign(x)", -3.0, -1.0),
        ("3", 7.0, 3.0),
        ("sqrt(2) x", 2.0, 2 * np.sqrt(2)),
    ],
)
def test_valid_functions(text, x, expected):
    f = parse_function(text)
    assert f(np.array([x]))[0] == pytest.approx(expected)


def test_constant_broadcasts_and_shapes():
    f = parse_function("3")
    assert f(np.zeros((2, 3))).shape == (2, 3)


def test_derivative_and_latex():
    f = parse_function("x^3")
    assert f.derivative()(np.array([2.0]))[0] == pytest.approx(12.0)
    assert f.derivative(2).expr == sp.diff(f.expr, X, 2)
    assert "x" in f.latex


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('ls')",
        "x.__class__",
        "().__class__",
        "lambda: 1",
        "open('f')",
        "x; import os",
        "[x]",
        "x if x else 1",
        "exec",
        "y",
        "x,1",
        "sin(x",
        "Integer(2)",
        "x==1",
        "",
        "   ",
        "x++",
        "e()",
        "sin",
        "1/0",
        "x/0",
        "log(-1)",
        "sqrt(-1)",
        "exp(1000)",
        "1e999",
        "99999999999999999999",
        "x" * (MAX_LENGTH + 1),
        "(-8)^(1/3)",
        "SIN(x)",  # names are case-sensitive
        "Pi*x",
        "E^x",
        "(x^2).exp",  # attribute access
        "x.e1",
        "x*sin",  # a function used as a value
        "heaviside*x",
    ],
)
def test_rejected_inputs(text):
    with pytest.raises(ValueError):
        parse_function(text)


@pytest.mark.parametrize("text", ["9^9^9^9", "10^10^10", "x + 9^9^9^9^9^9^9", "sin(x)^(10^400)"])
def test_huge_constants_rejected_quickly(text):
    # constant folding in float64: these must not start a big-number computation
    start = time.monotonic()
    with pytest.raises(ValueError):
        parse_function(text)
    assert time.monotonic() - start < 2.0


def test_non_string_rejected():
    with pytest.raises(ValueError):
        parse_function(None)


def test_undefined_points_give_nan_not_warnings():
    f = parse_function("log(x)")
    with np.errstate(all="raise"):
        y = f(np.array([-1.0, 0.0, 1.0]))
    assert np.isnan(y[0]) and not np.isfinite(y[1]) and y[2] == 0


def test_error_messages_do_not_leak_internals():
    with pytest.raises(ValueError) as info:
        parse_function("heaviside*x")
    assert "0x" not in str(info.value) and "lambda" not in str(info.value)


def test_callable_and_derivatives_are_cached():
    f = parse_function("sin(x)^2")
    f(np.array([0.1]))
    assert f.derivative() is f.derivative()
    assert f._cache["f"] is not None


@pytest.mark.parametrize("text,order", [("heaviside(x)", 1), ("sign(x)", 1), ("abs(x)", 2)])
def test_derivative_of_non_smooth_function_raises(text, order):
    # abs(x)' = sign(x) is still a function; abs(x)'' involves a Dirac delta
    with pytest.raises(ValueError, match="not differentiable"):
        parse_function(text).derivative(order)
