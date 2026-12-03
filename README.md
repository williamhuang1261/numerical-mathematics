# Numerical Mathematics

Interpolation methods from a numerical mathematics course (TMA4215, NTNU), implemented from scratch in Python, plus a small interactive app for trying them out.

> 🚧 Work in progress.

## What's here (planned)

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

Type any function, pick a method and a node distribution, and compare the interpolant to the true function. The app reports the max-norm and L2 errors and shows convergence as n grows.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api]"
pytest
vercel dev   # serves the frontend and the API locally
```

## License

MIT
