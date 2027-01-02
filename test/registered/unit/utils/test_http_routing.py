"""Auth and metrics must select the same template as the HTTP router."""

import unittest

from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Host, Match, Route

from sglang.srt.utils.http_routing import get_route_template
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestHttpRouting(CustomTestCase):
    def test_included_route_respects_custom_matches(self):
        # A custom matcher can reject a path that matches its regex. Auth and
        # metrics must then use the template of the route FastAPI dispatches to.
        class ArticleRoute(APIRoute):
            def matches(self, scope):
                if scope["path"].endswith("/archive"):
                    return Match.NONE, {}
                return super().matches(scope)

        app = FastAPI()
        router = APIRouter(route_class=ArticleRoute)
        router.add_api_route("/articles/{slug}", lambda: "article")
        app.include_router(router, prefix="/api")
        app.add_api_route("/api/articles/archive", lambda: "archive")

        with TestClient(app) as client:
            for path, handler, template in (
                ("/api/articles/archive", "archive", "/api/articles/archive"),
                ("/api/articles/news", "article", "/api/articles/{slug}"),
            ):
                with self.subTest(path=path):
                    self.assertEqual(client.get(path).json(), handler)
                    scope = {
                        "type": "http",
                        "method": "GET",
                        "path": path,
                        "fastapi": {},
                    }
                    self.assertEqual(get_route_template(app, scope), template)
                    self.assertEqual(scope["fastapi"], {})

    def test_direct_route_match_preserves_request_scope(self):
        # Auth and metrics probe routes before FastAPI dispatches the request.
        # A custom matcher's path rewrite must stay local to that probe.
        class AliasRoute(Route):
            def matches(self, scope):
                scope["path"] = scope["path"].removeprefix("/alias")
                return super().matches(scope)

        app = FastAPI()
        app.router.routes.append(AliasRoute("/items", lambda request: None))

        for path, template in (("/alias/items", "/items"), ("/alias/other", None)):
            with self.subTest(path=path):
                scope = {"type": "http", "method": "GET", "path": path}
                self.assertEqual(get_route_template(app, scope), template)
                self.assertEqual(scope["path"], path)

    def test_included_websocket_keeps_parameterized_prefix(self):
        app = FastAPI()
        router = APIRouter()
        router.add_api_websocket_route("/events", lambda: None)
        app.include_router(router, prefix="/tenants/{tenant}")
        scope = {"type": "websocket", "path": "/tenants/a/events"}
        self.assertEqual(get_route_template(app, scope), "/tenants/{tenant}/events")

    def test_host_match_does_not_expose_the_client_path(self):
        app = FastAPI()
        app.router.routes.insert(0, Host("example.org", app=FastAPI()))
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/docs",
            "headers": [(b"host", b"example.org")],
        }
        self.assertIsNone(get_route_template(app, scope))


if __name__ == "__main__":
    unittest.main()
