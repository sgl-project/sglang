# SPDX-License-Identifier: Apache-2.0
"""Packages that import the module of a name when the name is first used."""

from collections.abc import Callable
from importlib import import_module
from typing import Any


def lazy_exports(
    namespace: dict[str, Any], modules: dict[str, str]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return ``__getattr__`` and ``__dir__`` of a package.

    ``namespace`` is the package's ``globals()``, and ``modules`` names the
    submodule that defines each public name.
    """
    package = namespace["__name__"]

    def get(name: str) -> Any:
        if name not in modules:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(f".{modules[name]}", package), name)
        namespace[name] = value
        return value

    return get, lambda: sorted({*namespace, *modules})
