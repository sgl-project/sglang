"""The frontend language, whose modules load on first use."""

from importlib import import_module

_MODULES = (
    "api",
    "backend",
    "chat_template",
    "choices",
    "global_config",
    "interpreter",
    "ir",
)


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return import_module(f"{__name__}.{name}")
