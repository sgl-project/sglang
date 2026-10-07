"""Resolve the registered route template before FastAPI dispatches a request."""


def iter_leaf_routes(routes):
    for route in routes:
        # FastAPI >= 0.137 keeps included routers nested. Their effective
        # routes already include all prefixes, including path parameters.
        if hasattr(route, "effective_route_contexts"):
            for context in route.effective_route_contexts():
                yield context.starlette_route or context
        else:
            yield route


def get_route_template(app, scope: dict) -> str | None:
    """Prefer a full match, then Starlette's first partial match for a 405."""
    from fastapi.routing import APIRoute
    from starlette.routing import Match

    matched_route = None
    for route in iter_leaf_routes(app.routes):
        matcher, match_scope = route, scope.copy()
        original = getattr(route, "original_route", None)
        if isinstance(original, APIRoute):
            matcher = original
            # On included routes, super().matches() needs the prefixed path.
            match_scope["fastapi"] = {
                **scope.get("fastapi", {}),
                "effective_route_context": route,
            }
        try:
            match, _ = matcher.matches(match_scope)
        except Exception:
            # TODO(auth): Avoid falling back to NORMAL on matcher errors.
            continue
        if match == Match.FULL:
            matched_route = route
            break
        if match == Match.PARTIAL and matched_route is None:
            matched_route = route

    # Starlette Host and custom BaseRoute implementations can lack a path.
    return getattr(matched_route, "path", None)
