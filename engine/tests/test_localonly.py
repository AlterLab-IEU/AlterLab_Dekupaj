"""The engine answers this machine's own pages and tools, and no other web page (dekupaj/localonly.py)."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dekupaj.localonly import LocalOnly, allowed  # noqa: E402

H = "127.0.0.1:8790"

OK = [
    ("urllib, curl, MCP, watch folder", "POST", "/api/projects/from-path", {"host": H}),
    ("the bench's own fetch", "POST", "/api/projects", {"host": H, "origin": f"http://{H}", "sec-fetch-site": "same-origin"}),
    ("opened as localhost", "GET", "/api/projects", {"host": "localhost:8790", "origin": "http://localhost:8790"}),
    ("IPv6 loopback", "GET", "/", {"host": "[::1]:8790"}),
    ("typed into the address bar", "GET", "/", {"host": H, "sec-fetch-site": "none", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),
    ("a link on another site opens the bench", "GET", "/", {"host": H, "sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),
]
REFUSED = [
    ("DNS rebinding", "POST", "/api/projects/from-path", {"host": "rebind.evil.example:8790"}),
    ("look-alike host", "GET", "/api/projects", {"host": "127.0.0.1.evil.example:8790"}),
    ("no Host", "GET", "/api/projects", {}),
    ("broken Host", "GET", "/api/projects", {"host": "[::1"}),
    ("form posted by another site", "POST", "/api/projects", {"host": H, "origin": "https://evil.example", "sec-fetch-site": "cross-site"}),
    ("sandboxed page", "POST", "/api/projects", {"host": H, "origin": "null"}),
    ("page on another local port", "POST", "/api/projects", {"host": H, "origin": "http://127.0.0.1:3000"}),
    ("https page claiming the host", "POST", "/api/projects", {"host": H, "origin": f"https://{H}"}),
    ("another site's <img> on a project file", "GET", "/files/20260101-000000-abcdef/mix.wav", {"host": H, "sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors", "sec-fetch-dest": "image"}),
    ("another site's link to a project file", "GET", "/files/20260101-000000-abcdef/source", {"host": H, "sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),
    ("another local port framing the API", "GET", "/api/projects", {"host": H, "sec-fetch-site": "same-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),
]


@pytest.mark.parametrize("why, method, path, headers", OK, ids=[c[0] for c in OK])
def test_answered(why, method, path, headers):
    assert allowed(method, path, headers)


@pytest.mark.parametrize("why, method, path, headers", REFUSED, ids=[c[0] for c in REFUSED])
def test_refused(why, method, path, headers):
    assert not allowed(method, path, headers)


def _call(headers):
    sent, reached = [], []

    async def app(scope, receive, send):
        reached.append(scope["path"])

    async def send(msg):
        sent.append(msg)

    scope = {"type": "http", "method": "POST", "path": "/api/projects/from-path",
             "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}
    asyncio.run(LocalOnly(app)(scope, None, send))
    return sent, reached


def test_middleware_stops_a_refused_request_before_the_app():
    sent, reached = _call({"Host": "rebind.evil.example:8790"})
    assert reached == [] and sent[0]["status"] == 403 and b"this machine" in sent[1]["body"]


def test_middleware_passes_a_local_request_through():
    sent, reached = _call({"Host": H})
    assert reached == ["/api/projects/from-path"] and sent == []
