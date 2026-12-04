"""Safe parsing of user-typed functions f(x).

SymPy's ``parse_expr`` uses ``eval`` internally, so user text never reaches it
unchecked. The text is first validated against a strict grammar (allowed
characters, a whitelist of identifiers, bounded length and number size) and
only then parsed, unevaluated, into a SymPy expression in the single variable
x. Constant subexpressions are then folded bottom-up in float64 arithmetic,
so an input like ``9^9^9^9`` overflows (and is rejected) in microseconds
instead of starting an exact or arbitrary-precision computation in SymPy.
"""

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

MAX_LENGTH = 200
MAX_NUMBER_DIGITS = 15

X = sp.Symbol("x", real=True)

# identifier -> SymPy object; nothing else may appear in an expression
FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "sign": sp.sign,
    "heaviside": lambda t, **kwargs: sp.Heaviside(t, sp.Rational(1, 2), **kwargs),
}
CONSTANTS = {"pi": sp.pi, "e": sp.E}
ALLOWED_NAMES = {"x": X, **FUNCTIONS, **CONSTANTS}

_ALLOWED_CHARS = re.compile(r"[0-9A-Za-z_.+\-*/^() \t]*")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_NUMBER = re.compile(r"\d*\.?\d+(?:[eE][+-]?\d+)?")
_TRANSFORMATIONS = (*standard_transformations, convert_xor, implicit_multiplication_application)
# the only names the generated code may reference besides ALLOWED_NAMES
# (with evaluate=False, operators become Add/Mul/Pow calls)
_PARSER_GLOBALS = {
    "__builtins__": {},
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
}


@dataclass(frozen=True)
class ParsedFunction:
    """A parsed f(x): the SymPy expression and a vectorised NumPy callable.

    The callable and the derivatives are built once and cached: lambdify is
    far more expensive than evaluating the result.
    """

    text: str
    expr: sp.Expr
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def __call__(self, x) -> np.ndarray:
        """Evaluate f at x (array or scalar); nan where f is undefined."""
        if "f" not in self._cache:
            self._cache["f"] = lambdify_expr(self.expr)
        return self._cache["f"](x)

    def derivative(self, order: int = 1) -> "ParsedFunction":
        """f^(order) as a ParsedFunction. Raises ValueError if f is not that
        smooth (the derivative involves Dirac deltas, e.g. for heaviside or sign)."""
        key = ("d", order)
        if key not in self._cache:
            d = sp.diff(self.expr, X, order)
            if d.has(sp.DiracDelta, sp.Derivative, sp.Subs):
                raise ValueError(
                    "this method needs f' but f is not differentiable everywhere "
                    "(e.g. heaviside or sign)"
                )
            self._cache[key] = ParsedFunction(f"d^{order}/dx^{order} ({self.text})", d)
        return self._cache[key]

    @property
    def latex(self) -> str:
        """LaTeX for display. Whole-number floats (from the parser's integer -> float
        step) are shown as integers again, so 1/(25x^2 + 1) does not read 1.0/(25.0x^2.0 + 1.0)^1.0.
        Safe to evaluate: every constant was already folded into a finite float."""
        whole = {v: sp.Integer(int(v)) for v in self.expr.atoms(sp.Float) if float(v).is_integer()}
        return sp.latex(self.expr.xreplace(whole))


def _check_text(text: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("enter a function of x, e.g. exp(x)*cos(4*x)")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"the function may be at most {MAX_LENGTH} characters long")
    if not _ALLOWED_CHARS.fullmatch(text):
        bad = sorted({c for c in text if not _ALLOWED_CHARS.fullmatch(c)})
        raise ValueError(f"unsupported character(s): {' '.join(bad)}")
    if "__" in text:
        raise ValueError("unsupported name")
    for number in _NUMBER.findall(text):
        if len(number.replace(".", "").split("e")[0].split("E")[0]) > MAX_NUMBER_DIGITS:
            raise ValueError(f"numbers may have at most {MAX_NUMBER_DIGITS} digits")
    # identifiers that are not part of a number (e.g. the 'e' in 1e5)
    without_numbers = _NUMBER.sub(" ", text)
    if "." in without_numbers:
        raise ValueError("'.' may only appear inside a number")
    for name in _IDENTIFIER.findall(without_numbers):
        if name not in ALLOWED_NAMES:
            allowed = ", ".join(sorted(ALLOWED_NAMES))
            raise ValueError(f"unknown name '{name}' (names are lowercase). Allowed: {allowed}")


def _fold_constants(expr: sp.Basic) -> sp.Basic:
    """Rebuild ``expr`` without evaluation, replacing every constant subtree by
    its float64 value. Raises ValueError for constants that overflow or are
    not real (e.g. 10^10^10, exp(1000), log(-1))."""
    if expr.is_Atom:
        if isinstance(expr, sp.Number) and not np.isfinite(float(expr)):
            raise ValueError("a number in the function is too large")
        return sp.Float(expr) if isinstance(expr, sp.Integer) else expr
    args = [_fold_constants(arg) for arg in expr.args]
    with sp.evaluate(False):
        rebuilt = expr.func(*args)
    if rebuilt.free_symbols:
        return rebuilt
    with np.errstate(all="ignore"):
        value = complex(sp.lambdify((), rebuilt, modules="numpy")())
    if value.imag != 0 or not np.isfinite(value.real):
        shown = sp.sstr(expr)
        shown = shown if len(shown) <= 40 else shown[:37] + "..."
        raise ValueError(f"the constant {shown} is undefined, not real, or too large")
    return sp.Float(value.real)


def parse_function(text: str) -> ParsedFunction:
    """Parse ``text`` into a function of x, or raise ValueError with a readable message."""
    _check_text(text)
    try:
        with warnings.catch_warnings():
            # e.g. "x*sin" (a function used as a value) is only a SymPy deprecation
            # warning: treat it as the error it is
            warnings.simplefilter("error")
            expr = parse_expr(
                text,
                local_dict=dict(ALLOWED_NAMES),
                global_dict=dict(_PARSER_GLOBALS),
                transformations=_TRANSFORMATIONS,
                evaluate=False,
            )
            if not isinstance(expr, sp.Expr):
                raise ValueError("the input is not a mathematical expression")  # noqa: TRY004
            expr = _fold_constants(expr)
    except sp.SympifyError:
        raise ValueError(
            "could not read the function (is a function missing its argument?)"
        ) from None
    except ValueError:
        raise
    except ZeroDivisionError:
        raise ValueError("the function divides by zero") from None
    except OverflowError:
        raise ValueError("a number in the function is too large") from None
    except Exception as exc:  # noqa: BLE001 - text already passed the grammar check
        raise ValueError(f"could not read the function ({exc.__class__.__name__})") from None
    if expr.free_symbols - {X}:  # pragma: no cover - the name whitelist already ensures this
        raise ValueError("the function may only depend on x")
    return ParsedFunction(text, expr)


def lambdify_expr(expr: sp.Expr):
    """Vectorised NumPy callable for ``expr``; constants broadcast to the input shape.

    Evaluation warnings are silenced: callers check the result for non-finite
    values (e.g. log of a negative number gives nan).
    """
    fn = sp.lambdify(X, expr, modules="numpy")

    def f(x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            y = np.asarray(fn(x), dtype=float)
        return np.broadcast_to(y, x.shape).astype(float)

    return f
