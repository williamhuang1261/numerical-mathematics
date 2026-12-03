import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nummath.service import registry
from nummath.service.app import app
from nummath.service.parsing import parse_function
from nummath.service.registry import METHODS, derivative_bound

client = TestClient(app)
RUNGE = {"expr": "1/(1+25x^2)", "a": -1, "b": 1}


def post(path, body):
    return client.post(path, json=body)


def test_health_and_methods():
    assert client.get("/api/health").json() == {"status": "ok"}
    data = client.get("/api/methods").json()
    ids = [m["id"] for m in data["methods"]]
    assert ids == list(METHODS)
    assert {t["id"] for t in data["node_types"]} == {
        "equidistant",
        "chebyshev_extrema",
        "chebyshev_roots",
    }
    for m in data["methods"]:
        assert m["max_n"] >= 1 and m["formula"] and m["node_types"]


@pytest.mark.parametrize("method", list(METHODS))
def test_every_method_interpolates(method):
    # Chebyshev nodes where available: equidistant global polynomials on the Runge
    # function have error ~1 at this n (the Runge phenomenon)
    types = METHODS[method].node_types
    node_type = "chebyshev_extrema" if "chebyshev_extrema" in types else types[0]
    r = post(
        "/api/interpolate",
        {**RUNGE, "n": 8, "method": method, "node_type": node_type, "points": 200},
    )
    assert r.status_code == 200, r.json()
    j = r.json()
    assert len(j["x"]) == len(j["f"]) == len(j["p"]) == len(j["error"]) == 200
    assert j["max_error"] is not None and j["max_error"] < 1
    assert len(j["nodes"]["x"]) == len(j["nodes"]["y"]) >= 2


def test_reproduces_runge_report_number():
    # course report: equidistant n = 30 on [-5, 5] has max error ~2388
    r = post(
        "/api/interpolate",
        {"expr": "1/(1+x^2)", "a": -5, "b": 5, "n": 30, "method": "barycentric",
         "node_type": "equidistant", "points": 2000},
    )  # fmt: skip
    assert r.json()["max_error"] == pytest.approx(2388, rel=0.01)


def test_error_bound_holds_and_is_reported():
    r = post("/api/interpolate", {"expr": "exp(x)*cos(4x)", "a": -1, "b": 1, "n": 10,
                                  "method": "lagrange"})  # fmt: skip
    j = r.json()
    assert j["bound"] is not None and j["max_error"] <= j["bound"]
    assert j["bound_note"] is None


@pytest.mark.parametrize(
    "expr,note",
    [("abs(x)", "not smooth"), ("tanh(5x)", "too expensive")],
)
def test_bound_unavailable_is_explained(expr, note):
    r = post("/api/interpolate", {"expr": expr, "a": -1, "b": 1, "n": 30, "method": "barycentric"})
    j = r.json()
    assert j["bound"] is None and note in j["bound_note"]


def test_bound_not_offered_for_other_methods_or_large_n():
    j = post("/api/interpolate", {**RUNGE, "n": 8, "method": "cubic_spline"}).json()
    assert j["bound"] is None and j["bound_note"]
    m, reason = derivative_bound(parse_function("x"), registry.BOUND_MAX_ORDER + 1, -1, 1)
    assert m is None and reason


def test_rbf_extras_and_warning():
    j = post("/api/interpolate", {**RUNGE, "n": 10, "method": "rbf",
                                  "params": {"shape": 1.0}}).json()  # fmt: skip
    assert set(j["extras"]) == {"epsilon", "condition_number", "ill_conditioned"}
    assert j["extras"]["epsilon"] == pytest.approx(1.0 * 10 / 2)
    j = post("/api/interpolate", {**RUNGE, "n": 30, "method": "rbf",
                                  "params": {"shape": 0.05}}).json()  # fmt: skip
    assert j["extras"]["ill_conditioned"] and any("ill-conditioned" in w for w in j["warnings"])


def test_rbf_optimized_improves_on_start():
    j = post("/api/interpolate", {**RUNGE, "n": 8, "method": "rbf_optimized",
                                  "params": {"iterations": 40}}).json()  # fmt: skip
    history = j["extras"]["cost_history"]
    assert history[-1] < history[0] and j["extras"]["iterations"] <= 40


def test_overflow_reported_as_warning_with_null_values(monkeypatch):
    # no method overflows within the API caps, so simulate an interpolant that does
    real_build = registry.build

    def overflowing_build(*args):
        built = real_build(*args)
        built.interpolant = lambda x: np.full_like(np.asarray(x, dtype=float), np.inf)
        return built

    monkeypatch.setattr("nummath.service.app.build", overflowing_build)
    j = post("/api/interpolate", {**RUNGE, "n": 10, "method": "barycentric"}).json()
    assert j["max_error"] is None and all(v is None for v in j["p"])
    assert any("overflowed" in w for w in j["warnings"])


def test_bound_when_derivative_cannot_be_evaluated(monkeypatch):
    def broken(expr):
        raise NameError("not printable")

    monkeypatch.setattr(registry, "lambdify_expr", broken)
    m, reason = derivative_bound(parse_function("sin(x)"), 3, -1, 1)
    assert m is None and "could not be evaluated" in reason


def test_evaluate():
    j = post("/api/evaluate", {**RUNGE, "n": 20, "method": "cubic_spline", "x0": 0.3}).json()
    assert j["f"] == pytest.approx(1 / (1 + 25 * 0.09))
    assert j["abs_error"] == pytest.approx(abs(j["f"] - j["p"]))
    assert j["rel_error"] == pytest.approx(j["abs_error"] / j["f"])
    j = post("/api/evaluate", {"expr": "x", "a": -1, "b": 1, "n": 4, "method": "barycentric",
                               "x0": 0.0}).json()  # fmt: skip
    assert j["rel_error"] is None


def test_convergence_shows_runge_phenomenon():
    body = {
        **RUNGE,
        "n_values": [10, 20, 40],
        "methods": [
            {"method": "barycentric", "node_type": "equidistant"},
            {"method": "barycentric", "node_type": "chebyshev_extrema"},
        ],
    }
    j = post("/api/convergence", body).json()
    equi, cheb = (s["max_error"] for s in j["series"])
    assert equi[-1] > equi[0]  # diverges
    assert cheb[-1] < cheb[0] < 1  # converges


def test_convergence_reports_per_n_problems_as_notes():
    body = {**RUNGE, "n_values": [50, 150], "methods": [{"method": "lagrange"}]}
    s = post("/api/convergence", body).json()["series"][0]
    assert s["max_error"][1] is None and "n must be" in s["notes"][1]


@pytest.mark.parametrize(
    "path,body,message",
    [
        ("/api/interpolate", {**RUNGE, "n": 5, "method": "nope"}, "unknown method"),
        ("/api/interpolate", {**RUNGE, "expr": "__import__('os')", "n": 5, "method": "newton"},
         "unsupported character"),
        ("/api/interpolate", {**RUNGE, "a": 1, "b": -1, "n": 5, "method": "newton"}, "a < b"),
        ("/api/interpolate", {**RUNGE, "n": 5000, "method": "barycentric"}, "n must be"),
        ("/api/interpolate", {**RUNGE, "expr": "log(x)", "n": 5, "method": "barycentric"},
         "not defined"),
        ("/api/interpolate", {**RUNGE, "expr": "1/(x-1)", "n": 4, "method": "barycentric",
                              "node_type": "equidistant"}, "not defined"),
        ("/api/interpolate", {**RUNGE, "n": 5, "method": "rbf", "params": {"shape": -1}},
         "between"),
        ("/api/interpolate", {**RUNGE, "n": 5, "method": "rbf", "params": {"foo": 1}},
         "unknown parameter"),
        ("/api/interpolate", {**RUNGE, "n": 5, "method": "cubic_spline",
                              "params": {"bc": "periodic"}}, "must be one of"),
        ("/api/interpolate", {**RUNGE, "n": 5, "method": "piecewise",
                              "node_type": "chebyshev_roots"}, "supports node types"),
        ("/api/interpolate", {"expr": "x"}, "Field required"),
        ("/api/interpolate", {**RUNGE, "n": "ten", "method": "newton"}, "valid integer"),
        ("/api/interpolate", {**RUNGE, "n": 5, "method": "newton", "points": 10**6}, "less than"),
        ("/api/evaluate", {**RUNGE, "n": 5, "method": "newton", "x0": 3}, "x0 must lie"),
        ("/api/evaluate", {"expr": "1/x", "a": -1, "b": 1, "n": 5, "method": "barycentric",
                           "node_type": "chebyshev_roots", "x0": 0}, "not defined at x0"),
        ("/api/convergence", {**RUNGE, "n_values": [5], "methods": [{"method": "nope"}]},
         "unknown method"),
        ("/api/convergence", {**RUNGE, "n_values": list(range(1, 31)),
                              "methods": [{"method": "newton"}] * 4}, "at most"),
        ("/api/convergence", {**RUNGE, "n_values": [], "methods": [{"method": "newton"}]},
         "at least 1"),
    ],
)  # fmt: skip
def test_bad_input_gives_readable_422(path, body, message):
    r = post(path, body)
    assert r.status_code == 422
    assert message in r.json()["detail"]


@pytest.mark.parametrize(
    "method,params",
    [("hermite", {}), ("cubic_spline", {"bc": "clamped"}), ("rbf_optimized", {})],
)
@pytest.mark.parametrize("expr", ["heaviside(x)", "sign(x)"])
def test_methods_needing_f_prime_reject_non_smooth_functions(method, params, expr):
    # used to be a 500: the lambdified derivative contained DiracDelta
    r = post("/api/interpolate", {"expr": expr, "a": -1, "b": 1, "n": 6, "method": method,
                                  "params": params})  # fmt: skip
    assert r.status_code == 422 and "not differentiable" in r.json()["detail"]


def test_bound_reports_rounding_floor():
    # exact-arithmetic bound far below what floating point can reach: the floor explains it
    j = post("/api/interpolate", {"expr": "exp(x)", "a": -1, "b": 1, "n": 30,
                                  "method": "barycentric"}).json()  # fmt: skip
    assert j["bound"] < 1e-30 < j["max_error"]
    assert j["max_error"] <= j["bound"] + j["rounding_floor"]


def test_convergence_deduplicates_and_sorts_n():
    body = {**RUNGE, "n_values": [8, 4, 8, 4], "methods": [{"method": "barycentric"}]}
    j = post("/api/convergence", body).json()
    assert j["n_values"] == [4, 8] and len(j["series"][0]["max_error"]) == 2


def test_convergence_time_budget(monkeypatch):
    monkeypatch.setattr("nummath.service.app.CONVERGENCE_BUDGET", -1.0)
    body = {**RUNGE, "n_values": [4, 8], "methods": [{"method": "barycentric"}]}
    s = post("/api/convergence", body).json()["series"][0]
    assert s["max_error"] == [None, None] and all("skipped" in n for n in s["notes"])


def test_expensive_convergence_request_stays_fast():
    # review: 4 x rbf_optimized x 25 n-values with a long expression took 160 s
    # (f was re-lambdified on every call)
    expr = "exp(sin(x)*cos(x^2))*tan(x)/(1+x^2)^x+log(2+sin(3x))*sqrt(2+cos(x))"
    body = {"expr": expr, "a": -1, "b": 1, "n_values": [20] * 25,
            "methods": [{"method": "rbf_optimized", "params": {"iterations": 300}}] * 4}  # fmt: skip
    start = time.monotonic()
    assert post("/api/convergence", body).status_code == 200
    assert time.monotonic() - start < 10


def test_clamped_spline_needs_derivative_at_ends():
    r = post("/api/interpolate", {"expr": "sqrt(x)", "a": 0, "b": 1, "n": 5,
                                  "method": "cubic_spline", "params": {"bc": "clamped"}})  # fmt: skip
    assert r.status_code == 422 and "f'" in r.json()["detail"]


def test_hermite_needs_finite_derivative():
    r = post("/api/interpolate", {"expr": "sqrt(x)", "a": 0, "b": 1, "n": 5,
                                  "method": "hermite", "node_type": "equidistant"})  # fmt: skip
    assert r.status_code == 422


def test_interpolate_rejects_function_undefined_between_nodes():
    # nodes avoid 0 for even n with chebyshev_roots, but the plot grid does not
    r = post("/api/interpolate", {"expr": "1/x", "a": -1, "b": 1, "n": 5,
                                  "method": "barycentric", "node_type": "chebyshev_roots",
                                  "points": 101})  # fmt: skip
    assert r.status_code == 422 and "not defined" in r.json()["detail"]


def test_docs_available():
    assert client.get("/api/docs").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200


def test_frontend_served_locally():
    r = client.get("/")
    assert r.status_code == 200 and "Interpolation Lab" in r.text
    assert client.get("/app.js").status_code == 200
