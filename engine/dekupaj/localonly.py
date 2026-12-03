"""Only this machine's own pages and tools may talk to the engine.

The engine listens on 127.0.0.1, but a browser will carry requests there for any web page:
a page whose host name re-resolves to 127.0.0.1 (DNS rebinding) reads answers as if it were the bench,
and any page can post a form. So a request is answered only when its Host is this machine, its Origin
(when a browser sends one) is the bench itself, and it is not a fetch started by another site.
urllib, curl, the MCP server and the watch folder send no Origin and pass.
"""
from __future__ import annotations

from urllib.parse import urlsplit

LOCAL = {"127.0.0.1", "localhost", "::1"}
REFUSED = b'{"detail":"DEKUPAJ only answers pages and tools on this machine"}'


def allowed(method: str, path: str, headers: dict[str, str]) -> bool:
    """headers: lower-case names."""
    host = headers.get("host", "")
    try:
        if urlsplit("//" + host).hostname not in LOCAL:
            return False
        origin = headers.get("origin")
        if origin is not None:
            o = urlsplit(origin)
            if o.scheme != "http" or o.hostname not in LOCAL or o.netloc.lower() != host.lower():
                return False
    except ValueError:
        return False
    if headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        # a link from another page may open the bench; nothing else may come from one
        page = method == "GET" and headers.get("sec-fetch-mode") == "navigate" and headers.get("sec-fetch-dest") == "document"
        return page and not path.startswith(("/api/", "/files/"))
    return True


class LocalOnly:
    """ASGI middleware: 403 for anything `allowed` refuses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
            if not allowed(scope.get("method", "GET"), scope.get("path", "/"), headers):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(REFUSED)).encode())]})
                await send({"type": "http.response.body", "body": REFUSED})
                return
        await self.app(scope, receive, send)
