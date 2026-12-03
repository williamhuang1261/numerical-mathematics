"""Vercel entry point: exposes the FastAPI app (all routes under /api)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nummath.service.app import app

__all__ = ["app"]
