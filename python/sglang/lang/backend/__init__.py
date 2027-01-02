"""The backends of the frontend language. Those of other providers need an import."""

from importlib import import_module


def __getattr__(name: str):
    if name not in ("base_backend", "runtime_endpoint"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return import_module(f"{__name__}.{name}")
