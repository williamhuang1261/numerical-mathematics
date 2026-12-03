# Numerical Mathematics

Interpolation methods from a numerical mathematics course (TMA4215, NTNU), implemented from scratch in Python, plus a small interactive app for trying them out.

> 🚧 Work in progress.

## What's here

| Method | Notes |
|---|---|
| Lagrange interpolation | Equidistant vs. Chebyshev nodes, Runge phenomenon |
| Barycentric & Newton forms | Stable and efficient evaluation |
| Piecewise polynomial | Interpolation on K subintervals |
| Cubic splines | Natural and clamped boundary conditions |
| Hermite interpolation | Matches function values and derivatives |
| Radial basis functions | Shape parameter vs. conditioning trade-off |
| Optimal node placement | Gradient descent with backtracking |

## Interactive demo

A small web app on top of the library: type any function of x, pick a method and a node
distribution, and compare the interpolant with the true function.

- **Interpolant:** f and p on [a, b], the pointwise error |f − p| on a log scale, max and L2
  errors, and the classical error bound max|f⁽ⁿ⁺¹⁾|/(n+1)! · max|ω| for global polynomials
  (derivatives computed symbolically). Overlay up to two more methods.
- **Convergence:** error against n for several methods at once, with a one-click demo of the
  Runge phenomenon (equidistant vs. Chebyshev nodes vs. cubic splines).
- **Check a point:** p(x₀) against f(x₀), and whether the error stays within the bound.

Functions are parsed safely with SymPy: the text is validated against a whitelist before it is
parsed, and constants are folded in float64, so hostile input cannot run code or hang the server.

### API

The page is a static frontend over a small FastAPI service (`src/nummath/service`), deployed as a
Vercel Python function (`api/index.py`). Interactive docs are served at `/api/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /api/methods` | Method catalogue: parameters, formulas, limits |
| `POST /api/interpolate` | Interpolant, error, error bound for one method |
| `POST /api/convergence` | Error against n for up to four methods |
| `POST /api/evaluate` | p(x₀) against f(x₀) |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api]"
pytest
uvicorn api.index:app --reload   # site and API at http://127.0.0.1:8000
```

## License

MIT
