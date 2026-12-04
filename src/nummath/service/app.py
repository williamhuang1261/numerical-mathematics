"""FastAPI app: the HTTP interface to the interpolation methods.

All routes live under /api (so the same app works behind Vercel's /api
functions). For local development the static frontend in ``public/`` is also
served at /, so ``uvicorn api.index:app`` runs the whole site.
"""

import time
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nummath import nodes as node_types
from nummath._validation import finite_interval
from nummath.errors import l2_error, max_norm_error
from nummath.service.parsing import MAX_LENGTH, ParsedFunction, parse_function
from nummath.service.registry import (
    METHODS,
    build,
    error_bound,
    rounding_floor,
    validate_choice,
)

MAX_POINTS = 2000
MAX_CONVERGENCE_RUNS = 100
# total compute time for one convergence request (Vercel stops functions at 30 s);
# entries not reached in time are reported as skipped
CONVERGENCE_BUDGET = 15.0
PUBLIC_DIR = Path(__file__).resolve().parents[3] / "public"

NODE_TYPE_NAMES = {
    "equidistant": "Equidistant",
    "chebyshev_extrema": "Chebyshev (extrema, endpoints included)",
    "chebyshev_roots": "Chebyshev (roots, endpoints excluded)",
}

app = FastAPI(
    title="Numerical Mathematics API",
    description="Interpolation methods implemented from scratch with NumPy.",
    version="0.1.0",
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    """Bad user input (raised as ValueError throughout the library) -> 422 with the message."""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Request-schema errors as one readable "field: message" string."""
    messages = []
    for err in exc.errors():
        where = ".".join(str(p) for p in err["loc"] if p != "body")
        messages.append(f"{where}: {err['msg']}" if where else err["msg"])
    return JSONResponse(status_code=422, content={"detail": "; ".join(messages)})


Params = dict[str, Annotated[str, Field(max_length=40)] | float | int]


class Problem(BaseModel):
    """The function to interpolate and the interval [a, b]."""

    expr: str = Field(max_length=MAX_LENGTH, examples=["1/(1+25x^2)"])
    a: float = Field(examples=[-1.0])
    b: float = Field(examples=[1.0])


class MethodChoice(BaseModel):
    """A method from /api/methods, a node type it supports, and its parameters."""

    method: str = Field(examples=["barycentric"])
    node_type: str = Field("chebyshev_extrema", examples=["chebyshev_extrema"])
    params: Params = Field(default_factory=dict)


class InterpolateRequest(Problem, MethodChoice):
    """Interpolate with resolution n; f and p are returned on ``points`` grid points."""

    n: int = Field(examples=[10])
    points: int = Field(500, ge=50, le=MAX_POINTS)


class EvaluateRequest(Problem, MethodChoice):
    """Compare p(x0) with f(x0) for a point x0 in [a, b]."""

    n: int = Field(examples=[10])
    x0: float = Field(examples=[0.3])


class ConvergenceRequest(Problem):
    """Errors for every combination of up to 4 methods and up to 30 values of n."""

    methods: list[MethodChoice] = Field(min_length=1, max_length=4)
    n_values: list[int] = Field(min_length=1, max_length=30)
    points: int = Field(1000, ge=50, le=MAX_POINTS)


def _json_floats(values) -> list:
    """Floats for JSON: non-finite values become null."""
    arr = np.asarray(values, dtype=float)
    return [float(v) if np.isfinite(v) else None for v in arr]


def _json_float(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _setup(req: Problem) -> tuple[ParsedFunction, float, float]:
    a, b = finite_interval(req.a, req.b)
    return parse_function(req.expr), a, b


def _errors(f, p, a, b, points):
    with np.errstate(all="ignore"):
        return max_norm_error(f, p, a, b, points), l2_error(f, p, a, b, points)


@app.head("/api/health", include_in_schema=False)
@app.get("/api/health")
def health() -> dict:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/api/methods")
def methods() -> dict:
    """Method catalogue: names, parameters, formulas and limits, to drive the UI."""
    return {
        "methods": [m.as_dict() for m in METHODS.values()],
        "node_types": [{"id": k, "name": NODE_TYPE_NAMES[k]} for k in node_types.NODE_TYPES],
        "limits": {"points": MAX_POINTS, "expr_length": MAX_LENGTH},
    }


@app.post("/api/interpolate")
def interpolate(req: InterpolateRequest) -> dict:
    """Interpolate f on [a, b] and report the interpolant, the error and the error bound."""
    f, a, b = _setup(req)
    built = build(req.method, f, a, b, req.n, req.node_type, req.params)
    x = np.linspace(a, b, req.points)
    fx = f(x)
    bad = ~np.isfinite(fx)
    if bad.any():
        raise ValueError(f"f is not defined (or infinite) at x = {x[bad][0]:.6g}")
    with np.errstate(all="ignore"):
        px = built.interpolant(x)
    err_max, err_l2 = _errors(f, built.interpolant, a, b, max(req.points, 1001))
    bound, bound_note = error_bound(req.method, f, built.nodes, a, b)
    warnings = []
    if not np.all(np.isfinite(px)):
        warnings.append("the interpolant overflowed: try fewer nodes or a stabler method")
    if built.extras.get("ill_conditioned"):
        warnings.append("the RBF matrix is ill-conditioned: the result is unreliable")
    return {
        "method": req.method,
        "method_name": METHODS[req.method].name,
        "n": req.n,
        "node_type": req.node_type,
        "expr_latex": f.latex,
        "nodes": {"x": _json_floats(built.nodes), "y": _json_floats(built.values)},
        "x": _json_floats(x),
        "f": _json_floats(fx),
        "p": _json_floats(px),
        "error": _json_floats(np.abs(fx - px)),
        "max_error": _json_float(err_max),
        "l2_error": _json_float(err_l2),
        "bound": _json_float(bound),
        "bound_note": bound_note,
        "rounding_floor": _json_float(rounding_floor(fx)),
        "extras": built.extras,
        "warnings": warnings,
    }


@app.post("/api/evaluate")
def evaluate(req: EvaluateRequest) -> dict:
    """Compare p(x0) with f(x0) at a point of [a, b]."""
    f, a, b = _setup(req)
    if not a <= req.x0 <= b:
        raise ValueError(f"x0 must lie in [a, b] = [{a:g}, {b:g}]")
    built = build(req.method, f, a, b, req.n, req.node_type, req.params)
    fx0 = float(f(np.array([req.x0]))[0])
    if not np.isfinite(fx0):
        raise ValueError(f"f is not defined at x0 = {req.x0:g}")
    with np.errstate(all="ignore"):
        px0 = float(built.interpolant(req.x0))
    return {
        "x0": req.x0,
        "f": fx0,
        "p": _json_float(px0),
        "abs_error": _json_float(abs(fx0 - px0)),
        "rel_error": _json_float(abs(fx0 - px0) / abs(fx0)) if fx0 != 0 else None,
    }


@app.post("/api/convergence")
def convergence(req: ConvergenceRequest) -> dict:
    """Max-norm and L2 error against n for up to four methods."""
    f, a, b = _setup(req)
    n_values = sorted(set(req.n_values))
    if len(req.methods) * len(n_values) > MAX_CONVERGENCE_RUNS:
        raise ValueError(f"at most {MAX_CONVERGENCE_RUNS} (method, n) combinations")
    for choice in req.methods:  # configuration errors fail the whole request
        validate_choice(choice.method, choice.node_type, choice.params)
    deadline = time.monotonic() + CONVERGENCE_BUDGET
    series = []
    for choice in req.methods:
        max_errors, l2_errors, notes = [], [], []
        for n in n_values:
            # per-n problems (n above the method's limit, f undefined at a node)
            # are reported as notes so the rest of the curve still shows
            err_max = err_l2 = note = None
            if time.monotonic() > deadline:
                note = "skipped: time budget for this request used up"
            else:
                try:
                    built = build(choice.method, f, a, b, n, choice.node_type, choice.params)
                    err_max, err_l2 = _errors(f, built.interpolant, a, b, req.points)
                except ValueError as exc:
                    note = str(exc)
            max_errors.append(_json_float(err_max))
            l2_errors.append(_json_float(err_l2))
            notes.append(note)
        series.append(
            {
                "method": choice.method,
                "method_name": METHODS[choice.method].name,
                "node_type": choice.node_type,
                "params": choice.params,
                "max_error": max_errors,
                "l2_error": l2_errors,
                "notes": notes,
            }
        )
    return {"n_values": n_values, "series": series}


if PUBLIC_DIR.is_dir():  # local development: serve the frontend too
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")
