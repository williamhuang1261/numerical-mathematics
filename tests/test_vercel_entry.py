"""The Vercel entry point must route /api/index?__path=... like the original URL."""

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

spec = importlib.util.spec_from_file_location(
    "vercel_index", Path(__file__).resolve().parent.parent / "api" / "index.py"
)
vercel_index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vercel_index)
client = TestClient(vercel_index.app)


def test_rewritten_get_reaches_the_original_route():
    assert client.get("/api/index?__path=health").json() == {"status": "ok"}
    assert "methods" in client.get("/api/index?__path=methods").json()


def test_rewritten_post_and_other_query_parameters_survive():
    body = {"expr": "x^2", "a": -1, "b": 1, "n": 4, "method": "barycentric"}
    r = client.post("/api/index?__path=interpolate", json=body)
    assert r.status_code == 200 and r.json()["max_error"] < 1e-12
    r = client.get("/api/index?__path=openapi.json&x=1")
    assert r.status_code == 200


def test_path_traversal_and_odd_input_stay_harmless():
    for path in ("../../etc/passwd", "..%2F..%2Fetc%2Fpasswd", "%00", "health/../../x"):
        r = client.get(f"/api/index?__path={path}")
        assert r.status_code == 404, path
    assert client.head("/api/index?__path=health").status_code == 200


def test_requests_without_the_parameter_are_untouched():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/index").status_code == 404
