"""Catalogue of interpolation methods exposed by the API.

Every method is built the same way, ``build(method, f, a, b, n, node_type, params)``,
whatever its constructor needs (degree, boundary condition, derivatives, ...).
``n`` is each method's resolution parameter; ``MethodSpec.n_meaning`` says
what it counts. The UI only shows the interpolant on [a, b] (no extrapolation).
"""

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import sympy as sp

from nummath import nodes as node_types
from nummath._validation import positive_int, real_number
from nummath.errors import interpolation_error_bound
from nummath.interpolation import (
    BarycentricInterpolator,
    CubicSpline,
    HermiteInterpolator,
    LagrangeInterpolator,
    LinearSpline,
    NewtonInterpolator,
    PiecewisePolynomialInterpolator,
    RBFInterpolator,
    piecewise_nodes,
)
from nummath.interpolation.rbf import KERNELS
from nummath.optimization import optimize_rbf_nodes
from nummath.service.parsing import ParsedFunction, X, lambdify_expr

ALL_NODES = list(node_types.NODE_TYPES)
ENDPOINT_NODES = ["equidistant", "chebyshev_extrema"]

# budget for the symbolic derivatives behind the error bound
BOUND_MAX_ORDER = 31
BOUND_TIME_BUDGET = 1.0  # seconds
BOUND_MAX_OPS = 4000


@dataclass(frozen=True)
class ParamSpec:
    """A method parameter as the UI should present and validate it."""

    name: str
    label: str
    kind: str  # "int", "float" or "choice"
    default: object = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple = ()
    help: str = ""


@dataclass(frozen=True)
class MethodSpec:
    """Everything the API and UI need to know about one method."""

    id: str
    name: str
    family: str
    n_meaning: str
    max_n: int
    node_types: list
    formula: str  # LaTeX
    description: str
    when_to_use: str
    complexity: str
    params: tuple = field(default_factory=tuple)
    has_bound: bool = False

    def as_dict(self) -> dict:
        """JSON-ready form for /api/methods."""
        return asdict(self)


METHODS = {
    m.id: m
    for m in [
        MethodSpec(
            id="lagrange",
            name="Lagrange (textbook)",
            family="Global polynomial",
            n_meaning="polynomial degree n (n + 1 nodes)",
            max_n=100,
            node_types=ALL_NODES,
            formula=r"p(x)=\sum_{i=0}^{n} y_i \prod_{j\ne i}\frac{x-x_j}{x_i-x_j}",
            description="The definition, evaluated directly. Same polynomial as the "
            "barycentric and Newton forms, but O(n^2) per point and it overflows for large n.",
            when_to_use="Teaching and checking: it is the formula from the textbook.",
            complexity="O(n²) per evaluation point",
            has_bound=True,
        ),
        MethodSpec(
            id="barycentric",
            name="Barycentric Lagrange",
            family="Global polynomial",
            n_meaning="polynomial degree n (n + 1 nodes)",
            max_n=1000,
            node_types=ALL_NODES,
            formula=r"p(x)=\frac{\sum_j \frac{w_j y_j}{x-x_j}}{\sum_j \frac{w_j}{x-x_j}},\quad "
            r"w_j=\prod_{k\ne j}\frac{1}{x_j-x_k}",
            description="The numerically stable way to evaluate the interpolating "
            "polynomial. With Chebyshev nodes it is accurate to machine precision even "
            "for thousands of nodes.",
            when_to_use="Global polynomial interpolation of smooth functions, with "
            "Chebyshev nodes.",
            complexity="O(n²) setup, O(n) per point",
            has_bound=True,
        ),
        MethodSpec(
            id="newton",
            name="Newton divided differences",
            family="Global polynomial",
            n_meaning="polynomial degree n (n + 1 nodes)",
            max_n=500,
            node_types=ALL_NODES,
            formula=r"p(x)=\sum_{k=0}^{n} f[x_0,\dots,x_k]\prod_{j<k}(x-x_j)",
            description="Divided-difference coefficients evaluated with a Horner-like "
            "scheme. Nodes are mapped to [-1, 1] and put in Leja order for stability.",
            when_to_use="When nodes are added one at a time, or the coefficients themselves "
            "are of interest.",
            complexity="O(n²) setup, O(n) per point",
            has_bound=True,
        ),
        MethodSpec(
            id="hermite",
            name="Hermite",
            family="Global polynomial",
            n_meaning="n + 1 nodes, matching f and f' (degree 2n + 1)",
            max_n=100,
            node_types=ALL_NODES,
            formula=r"p(x_i)=f(x_i),\ p'(x_i)=f'(x_i),\ \deg p\le 2n+1",
            description="Matches values and first derivatives (f' computed symbolically). "
            "Newton form on doubled nodes.",
            when_to_use="When derivative data is available: about half the nodes for the "
            "same accuracy.",
            complexity="O(n²) setup, O(n) per point",
        ),
        MethodSpec(
            id="piecewise",
            name="Piecewise polynomial",
            family="Piecewise",
            n_meaning="number of subintervals K",
            max_n=500,
            node_types=ENDPOINT_NODES,
            formula=r"p|_{[v_k,v_{k+1}]}\in\mathcal P_d,\quad \|f-p\|_\infty=O(h^{d+1})",
            description="[a, b] is split into K equal subintervals with a degree-d "
            "polynomial on each; neighbours share endpoints, so p is continuous.",
            when_to_use="Robust default: converges by refining h, no Runge phenomenon.",
            complexity="O(d²) setup per piece, O(d) per point",
            params=(ParamSpec("degree", "Degree d on each piece", "int", 2, 1, 10),),
        ),
        MethodSpec(
            id="linear_spline",
            name="Linear spline",
            family="Spline",
            n_meaning="number of intervals (n + 1 knots)",
            max_n=5000,
            node_types=ALL_NODES,
            formula=r"S|_{[x_i,x_{i+1}]}\ \text{linear},\quad \|f-S\|_\infty=O(h^2)",
            description="Connect the dots.",
            when_to_use="Fast, shape-preserving, but only O(h²) accurate and not smooth.",
            complexity="O(n) setup, O(log n) per point",
        ),
        MethodSpec(
            id="cubic_spline",
            name="Cubic spline",
            family="Spline",
            n_meaning="number of intervals (n + 1 knots)",
            max_n=5000,
            node_types=ALL_NODES,
            formula=r"S\in C^2,\ S|_{[x_i,x_{i+1}]}\in\mathcal P_3,\quad "
            r"h_{i-1}M_{i-1}+2(h_{i-1}+h_i)M_i+h_iM_{i+1}=6\Delta_i",
            description="Twice continuously differentiable piecewise cubic. The second "
            "derivatives M_i solve a tridiagonal system (Thomas algorithm). Clamped uses "
            "f'(a), f'(b), computed symbolically.",
            when_to_use="Smooth curves through many points: O(h⁴) with clamped ends.",
            complexity="O(n) setup, O(log n) per point",
            params=(
                ParamSpec(
                    "bc",
                    "Boundary condition",
                    "choice",
                    "natural",
                    choices=("natural", "clamped"),
                    help="natural: S''=0 at the ends; clamped: S'=f' at the ends",
                ),
            ),
        ),
        MethodSpec(
            id="rbf",
            name="Radial basis functions",
            family="RBF",
            n_meaning="n + 1 centres",
            max_n=200,
            node_types=ALL_NODES,
            formula=r"p(x)=\sum_i w_i\,\varphi(\varepsilon|x-x_i|),\quad M w=y,\ "
            r"M_{ij}=\varphi(\varepsilon|x_i-x_j|)",
            description="A combination of shifted kernels. Small ε (flat kernels) "
            "approximates well but makes M ill-conditioned; the condition number is reported.",
            when_to_use="Scattered data and higher dimensions; here, to explore the "
            "accuracy / conditioning trade-off.",
            complexity="O(n³) setup, O(n) per point",
            params=(
                ParamSpec("kernel", "Kernel", "choice", "gaussian", choices=tuple(KERNELS)),
                ParamSpec(
                    "shape",
                    "Shape ε·h",
                    "float",
                    1.0,
                    1e-3,
                    1e3,
                    help="ε times the node spacing h = (b - a)/n",
                ),
            ),
        ),
        MethodSpec(
            id="rbf_optimized",
            name="RBF with optimised nodes",
            family="RBF",
            n_meaning="n + 1 centres",
            max_n=20,
            node_types=ALL_NODES,
            formula=r"\min_{x,\varepsilon}\ \frac{b-a}{N}\sum_k\big(f(\eta_k)-p(\eta_k)\big)^2",
            description="Node positions and ε are optimised by gradient descent with "
            "backtracking; the gradient is computed analytically with an adjoint solve. "
            "Starts from the chosen node type with ε·h = 1.",
            when_to_use="To see how much node placement matters for a fixed budget of nodes.",
            complexity="O(N n + n³) per iteration",
            params=(
                ParamSpec("kernel", "Kernel", "choice", "gaussian", choices=tuple(KERNELS)),
                ParamSpec("iterations", "Iterations", "int", 150, 1, 300),
            ),
        ),
    ]
}


@dataclass
class Built:
    """An interpolant with the data it was built from and method-specific extras."""

    interpolant: object
    nodes: np.ndarray
    values: np.ndarray
    extras: dict = field(default_factory=dict)


def _param(spec: MethodSpec, params: dict, name: str):
    """Validated value of a method parameter (default when missing)."""
    p = next(p for p in spec.params if p.name == name)
    value = params.get(name, p.default)
    if p.kind == "choice":
        if value not in p.choices:
            raise ValueError(f"{p.label} must be one of {', '.join(p.choices)}, got {value!r}")
        return value
    value = positive_int(value, p.label) if p.kind == "int" else real_number(value, p.label)
    if (p.minimum is not None and value < p.minimum) or (
        p.maximum is not None and value > p.maximum
    ):
        raise ValueError(f"{p.label} must be between {p.minimum} and {p.maximum}, got {value}")
    return value


def _finite_values(f: ParsedFunction, x: np.ndarray, what: str = "f") -> np.ndarray:
    y = f(x)
    bad = ~np.isfinite(y)
    if bad.any():
        raise ValueError(f"{what} is not defined (or infinite) at x = {x[bad][0]:.6g}")
    return y


def validate_choice(method: str, node_type: str, params) -> dict:
    """Check method, node type and parameters; return the parameters with defaults filled in."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {', '.join(METHODS)}")
    spec = METHODS[method]
    if node_type not in spec.node_types:
        raise ValueError(f"{spec.name} supports node types {', '.join(spec.node_types)}")
    params = params or {}
    unknown = set(params) - {p.name for p in spec.params}
    if unknown:
        raise ValueError(f"unknown parameter(s) for {spec.name}: {', '.join(sorted(unknown))}")
    return {p.name: _param(spec, params, p.name) for p in spec.params}


def build(method: str, f: ParsedFunction, a: float, b: float, n: int, node_type: str, params):
    """Build the interpolant of ``method`` for f on [a, b]. Raises ValueError for bad input."""
    params = validate_choice(method, node_type, params)
    spec = METHODS[method]
    n = positive_int(n, "n", spec.max_n)

    if method == "piecewise":
        degree = _param(spec, params, "degree")
        x = piecewise_nodes(n, degree, a, b, node_type)
        y = _finite_values(f, x)
        return Built(PiecewisePolynomialInterpolator(x, y, degree), x, y)

    x = node_types.NODE_TYPES[node_type](n, a, b)
    y = _finite_values(f, x)
    if method in ("lagrange", "barycentric", "newton"):
        cls = {
            "lagrange": LagrangeInterpolator,
            "barycentric": BarycentricInterpolator,
            "newton": NewtonInterpolator,
        }[method]
        return Built(cls(x, y), x, y)
    if method == "hermite":
        dy = _finite_values(f.derivative(), x, "f'")
        return Built(HermiteInterpolator(x, y, dy), x, y)
    if method == "linear_spline":
        return Built(LinearSpline(x, y), x, y)
    if method == "cubic_spline":
        bc = _param(spec, params, "bc")
        ends = None
        if bc == "clamped":
            ends = _finite_values(f.derivative(), np.array([a, b]), "f'")
        return Built(CubicSpline(x, y, bc, ends), x, y)
    if method == "rbf":
        kernel, shape = _param(spec, params, "kernel"), _param(spec, params, "shape")
        p = RBFInterpolator(x, y, shape * n / (b - a), kernel)
        extras = {
            "epsilon": float(p.epsilon),
            "condition_number": float(p.condition_number),
            "ill_conditioned": bool(p.ill_conditioned),
        }
        return Built(p, x, y, extras)
    # rbf_optimized
    kernel, iterations = _param(spec, params, "kernel"), _param(spec, params, "iterations")
    _finite_values(f, np.linspace(a, b, 1001))
    df = f.derivative()
    res = optimize_rbf_nodes(
        f,
        a,
        b,
        n,
        kernel=kernel,
        df=lambda t: _finite_values(df, t, "f'"),
        initial_nodes=x,
        max_iter=iterations,
    )
    p = res.interpolator
    extras = {
        "epsilon": float(p.epsilon),
        "condition_number": float(p.condition_number),
        "ill_conditioned": bool(p.ill_conditioned),
        "initial_nodes": x.tolist(),
        "iterations": res.descent.iterations,
        "cost_history": [float(c) for c in res.descent.history],
    }
    return Built(p, res.nodes, f(res.nodes), extras)


def derivative_bound(f: ParsedFunction, order: int, a: float, b: float):
    """Estimate of max |f^(order)| on [a, b], or (None, reason).

    The derivative is taken symbolically one order at a time, within a time and
    size budget (high-order derivatives of some expressions grow very fast).
    The maximum is sampled on a fine grid, so it is an estimate (it can miss a
    sharp peak between grid points).
    """
    if order > BOUND_MAX_ORDER:
        return None, f"only computed for n + 1 ≤ {BOUND_MAX_ORDER}"
    start = time.monotonic()
    d = f.expr
    for _ in range(order):
        d = sp.diff(d, X)
        if d.has(sp.DiracDelta, sp.Derivative, sp.Subs):
            return None, "f is not smooth enough (its derivatives are not functions)"
        if time.monotonic() - start > BOUND_TIME_BUDGET or sp.count_ops(d) > BOUND_MAX_OPS:
            return None, "the derivative became too expensive to compute"
    try:
        values = lambdify_expr(d)(np.linspace(a, b, 4001))
    except Exception:  # noqa: BLE001 - any SymPy/NumPy failure means "no bound"
        return None, "the derivative could not be evaluated"
    if not np.all(np.isfinite(values)):
        return None, f"f^({order}) is unbounded on [a, b]"
    return float(np.max(np.abs(values))), None


def error_bound(method: str, f: ParsedFunction, nodes: np.ndarray, a: float, b: float):
    """Classical estimate max|f^(n+1)| / (n+1)! * max|omega| for global polynomials.

    This bounds the error in exact arithmetic; the computed interpolant also
    carries rounding error (see ``rounding_floor``). Since max|f^(n+1)| is
    sampled on a grid, the value is an estimate of the bound.
    """
    if not METHODS[method].has_bound:
        return None, "no classical bound for this method"
    m, reason = derivative_bound(f, nodes.size, a, b)
    if m is None:
        return None, reason
    bound = interpolation_error_bound(m, nodes, a, b)
    return (bound if math.isfinite(bound) else None), (None if math.isfinite(bound) else "overflow")


def rounding_floor(fx: np.ndarray) -> float:
    """Error level that floating-point evaluation alone can reach, ~100 eps max|f|.

    An exact-arithmetic bound below this cannot be checked numerically."""
    return float(100 * np.finfo(float).eps * np.max(np.abs(fx), initial=0.0))
