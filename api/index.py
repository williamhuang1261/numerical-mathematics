"""Vercel entry point: exposes the FastAPI app (all routes under /api).

vercel.json rewrites /api/<path> to this function as /api/index?__path=<path>,
because the function itself only ever sees its own path (/api/index). The
small ASGI wrapper below puts the original path back before FastAPI routes
the request.
"""

import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nummath.service.app import app as fastapi_app

PATH_PARAM = "__path"


class RestoreOriginalPath:
    """ASGI middleware: /api/index?__path=foo&x=1 -> /api/foo?x=1."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].rstrip("/") == "/api/index":
            query = parse_qsl(scope["query_string"].decode("latin-1"), keep_blank_values=True)
            original = [v for k, v in query if k == PATH_PARAM]
            if original:
                path = "/api/" + original[0].lstrip("/")
                rest = urlencode([(k, v) for k, v in query if k != PATH_PARAM])
                scope = {
                    **scope,
                    "path": path,
                    "raw_path": path.encode(),
                    "query_string": rest.encode("latin-1"),
                }
        await self.inner(scope, receive, send)


app = RestoreOriginalPath(fastapi_app)

__all__ = ["app"]
