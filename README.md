# Numerical Mathematics: Interpolation

[![CI](https://github.com/williamhuang1261/numerical-mathematics/actions/workflows/ci.yml/badge.svg)](https://github.com/williamhuang1261/numerical-mathematics/actions/workflows/ci.yml)

Interpolation methods from a numerical mathematics course (TMA4215, NTNU), implemented from scratch
in Python with NumPy, tested against SciPy, and served through a small web app where you can type a
function and check the results yourself.

**Live demo: [numerical-mathematics.vercel.app](https://numerical-mathematics.vercel.app)** · [API docs](https://numerical-mathematics.vercel.app/api/docs)

![The web app comparing equidistant and Chebyshev nodes on the Runge function](docs/images/interpolant.png)

## What's here

| Method | Highlights |
|---|---|
| Lagrange | The textbook formula, kept as a reference |
| Barycentric Lagrange | Weights in log space, stable to thousands of Chebyshev nodes |
| Newton divided differences | Nodes mapped to [-1, 1] and put in Leja order for stability |
| Hermite | Matches values and derivatives; Newton form on doubled nodes |
| Piecewise polynomial | K subintervals of degree d, error O(h^(d+1)) |
| Linear and cubic splines | Natural or clamped ends; a hand-written Thomas solver |
| Radial basis functions | Gaussian and multiquadric kernels, condition number reported |
| Optimal node placement | Gradient descent with backtracking; analytic adjoint gradient |

Plus node distributions (equidistant, Chebyshev extrema and roots), error norms, and the classical
error bound max|f⁽ⁿ⁺¹⁾|/(n+1)! · max|ω|.

```python
import numpy as np
from nummath import nodes
from nummath.errors import max_norm_error
from nummath.interpolation import BarycentricInterpolator

f = lambda x: 1 / (1 + 25 * x**2)
x = nodes.chebyshev_extrema(30)
p = BarycentricInterpolator(x, f(x))
print(max_norm_error(f, p, -1, 1))  # 2.4e-03; equidistant nodes give 2.4e+03
```

## Notebooks

- [The Runge phenomenon](notebooks/01_runge_phenomenon.ipynb): why equidistant nodes diverge and Chebyshev nodes converge
- [Convergence rates and error bounds](notebooks/02_convergence_and_error_bounds.ipynb): measured error against the classical bound, observed orders of piecewise methods and splines
- [RBF conditioning and node optimisation](notebooks/03_rbf_conditioning_and_node_optimisation.ipynb): the shape-parameter trade-off, and optimising nodes with gradient descent

## The web app

- **Interpolant:** f and p on [a, b], the pointwise error on a log scale, max and L2 errors, and
  the error bound for global polynomials (from symbolic derivatives). Overlay up to two more methods.
- **Convergence:** error against n for several methods, with a one-click Runge phenomenon demo.
- **Check a point:** p(x₀) against f(x₀), and whether the error stays within the bound.

![Convergence tab: the Runge phenomenon](docs/images/convergence.png)

The page is a static frontend (Plotly, KaTeX) over a FastAPI service deployed as a Vercel Python
function.

| Endpoint | Purpose |
|---|---|
| `GET /api/methods` | Method catalogue: parameters, formulas, limits |
| `POST /api/interpolate` | Interpolant, error and error bound for one method |
| `POST /api/convergence` | Error against n for up to four methods |
| `POST /api/evaluate` | p(x₀) against f(x₀) |

Typed functions are parsed with SymPy, which uses `eval` internally, so the text is first checked
against a whitelist of characters and names, and every constant is computed in float64 before SymPy
evaluates anything. Input such as `__import__('os')` or `9^9^9^9` is rejected in milliseconds.

## What I learned

- **The formula and the algorithm are different things.** Lagrange, barycentric and Newton forms
  compute the same polynomial, but only the barycentric form survives large n. Barycentric weights
  overflow above about 1000 nodes unless they are computed in log space, and the Newton form starts
  losing accuracy around n ≈ 50 (and has none left by n ≈ 60) unless the nodes are rescaled and
  put in Leja order.
- **Scale invariance has to be designed in.** Splines returned NaN on [0, 1e-160], and the node
  optimiser stalled on [0, 1e6]. Working in units of the interval (or of the node spacing) fixed both.
- **Conditioning sets how many digits you can trust.** An RBF with cond(M) above 10¹⁶ returns
  numbers, but none of their digits are meaningful. Some of the errors in my own course report were
  rounding noise for exactly this reason.
- **An error bound is a statement about exact arithmetic.** Past n ≈ 20 the measured error is the
  rounding floor, not the truncation error the bound describes.
- **Reproducing earlier results makes good tests.** The test suite checks the numbers from the
  course report (e.g. the Runge error of 2388 at n = 30), the convergence orders, and agreement with
  SciPy. An independent review of each development phase found bugs that the tests had missed.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api]"       # add ",notebooks" to run the notebooks
pytest                             # ~400 tests
uvicorn api.index:app --reload     # site and API at http://127.0.0.1:8000
```

## Project layout

```
src/nummath/           the library: nodes, interpolation/, errors, optimization
src/nummath/service/   parsing, method registry and FastAPI app
api/index.py           Vercel entry point
public/                the web page
notebooks/             worked examples
tests/                 pytest + hypothesis
```

## License

MIT
