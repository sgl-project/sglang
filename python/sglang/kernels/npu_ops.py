"""Bind Ascend operators without requiring the optional wheel at startup."""

from typing import Any

_PACKAGE = "sgl_kernel_npu"
_OPERATORS = f"{_PACKAGE}.operators"
_MISSING = object()


def _import_ops(submodule, attr):
    module = f"{_OPERATORS}.{submodule}"
    if attr is None:
        # Match `from ...operators import x`, including re-exported modules.
        module, _, attr = module.rpartition(".")
    names = attr if isinstance(attr, tuple) else (attr,)
    if not names:
        return ()

    # Use a real from-import: Python supplies the exact ImportError,
    # including the origin and partial-initialization diagnostics.
    if not all(name.isidentifier() for name in (*module.split("."), *names)):
        raise ValueError("NPU module and symbol names must be identifiers")
    bindings = {}
    exec(f"from {module} import {', '.join(names)}", {}, bindings)
    values = tuple(bindings[name] for name in names)
    return values if isinstance(attr, tuple) else values[0]


def _resolve(submodule, attr):
    try:
        return _import_ops(submodule, attr)
    except ModuleNotFoundError as exc:
        if exc.name != _PACKAGE:
            raise
        return _MISSING


def optional_npu_ops(
    submodule: str,
    attr: str | tuple[str, ...] | None = None,
) -> Any:
    """Return the real bindings, or None per binding if the wheel is absent."""
    result = _resolve(submodule, attr)
    if result is not _MISSING:
        return result
    return (None,) * len(attr) if isinstance(attr, tuple) else None


def _missing_op(feature, target):
    return RuntimeError(
        f"{feature} requires {_PACKAGE} on Ascend (missing {target}). "
        "Check that sgl-kernel-npu is installed and that its wheel matches this "
        "device's SoC, CANN, and torch_npu versions. If no matching wheel is "
        "available for this device, this feature is unavailable on this device."
    )


class _MissingModule:
    def __init__(self, feature, module):
        self._feature = feature
        self._module = module

    def __getattr__(self, name):
        raise _missing_op(self._feature, f"{self._module}.{name}")


def _missing_function(feature, target):
    def unavailable(*args, **kwargs):
        raise _missing_op(feature, target)

    return unavailable


def required_npu_ops(
    submodule: str, attr: str | tuple[str, ...] | None = None, *, feature: str
) -> Any:
    """Return the real bindings, or stand-ins that fail when used."""
    result = _resolve(submodule, attr)
    if result is not _MISSING:
        return result

    module = f"{_OPERATORS}.{submodule}"
    if attr is None:
        return _MissingModule(feature, module)
    if isinstance(attr, tuple):
        return tuple(_missing_function(feature, f"{module}.{name}") for name in attr)
    return _missing_function(feature, f"{module}.{attr}")
