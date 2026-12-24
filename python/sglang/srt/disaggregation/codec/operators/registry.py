"""Operator registry and vendor plugin loading.

Framework and operators stay decoupled: the framework never imports a
vendor kernel; it asks this registry for the operator matching the YAML's
component/dtype/precision requirements. Vendors register either directly
(``register_operator``) or through the ``sglang.pd_codec_operators`` entry
point group, where an entry resolves to a factory, a bundle exposing
``register(registrar)``, or a module with ``register_operators(registrar)``.
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Iterable, Optional, Sequence

from sglang.srt.disaggregation.codec.operators.base import (
    ConversionOperator,
    OperatorCaps,
    OperatorQuery,
)
from sglang.srt.disaggregation.codec.spi import (
    ExecutionDevice,
    SelfCheckReport,
)

logger = logging.getLogger(__name__)

OPERATOR_ENTRY_POINT_GROUP = "sglang.pd_codec_operators"
LEGACY_OPERATOR_ENTRY_POINT_GROUPS = ("sglang_pd_codec_operators",)

# Registered operators. Keyed by a stable identity so reloading an entry
# point or calling register_builtin_operators() twice is idempotent.
_OPERATORS: dict[tuple, ConversionOperator] = {}
_ENTRY_POINTS_LOADED: set[str] = set()


def operator_key(caps: OperatorCaps) -> tuple:
    return (
        caps.vendor,
        caps.name,
        int(caps.component),
        int(caps.src),
        int(caps.dst),
        caps.quant_src,
        caps.quant_dst,
    )


def _probe_operator(obj, context=None) -> ConversionOperator:
    op = obj(context) if callable(obj) and not isinstance(obj, ConversionOperator) else obj
    if not isinstance(op, ConversionOperator):
        # Duck-typed vendor operators are accepted when they expose the SPI.
        required = ("describe", "export_async", "import_async", "selfcheck")
        missing = [m for m in required if not hasattr(op, m)]
        if missing:
            raise TypeError(
                f"operator {obj!r} does not implement ConversionOperator "
                f"(missing {missing})"
            )
    return op


def register_operator(
    operator,
    *,
    name: Optional[str] = None,
    vendor: Optional[str] = None,
    context=None,
    replace: bool = False,
) -> ConversionOperator:
    """Register one operator or factory under every capability it declares.

    Duplicate registrations with the same identity are a wiring error unless
    ``replace=True`` (tests / dynamic vendor reload). Returns the instance.
    """
    op = _probe_operator(operator, context=context)
    caps = op.describe()
    if name:
        caps = _replace_caps(caps, name=name)
    if vendor:
        caps = _replace_caps(caps, vendor=vendor)
    key = operator_key(caps)
    if key in _OPERATORS and not replace:
        raise ValueError(f"duplicate codec operator registration: {key}")
    # Keep the caps override with the instance via a tiny wrapper attribute.
    try:
        op._registered_caps = caps  # type: ignore[attr-defined]
    except Exception:
        pass
    _OPERATORS[key] = op
    return op


def _replace_caps(caps: OperatorCaps, *, name: Optional[str] = None,
                  vendor: Optional[str] = None) -> OperatorCaps:
    import msgspec

    changes = {}
    if name:
        changes["name"] = name
    if vendor:
        changes["vendor"] = vendor
    return msgspec.structs.replace(caps, **changes)


def _caps_of(op: ConversionOperator) -> OperatorCaps:
    return getattr(op, "_registered_caps", None) or op.describe()


def register_operator_factory(factory, context=None) -> int:
    """Register every operator a factory/bundle produces; returns count."""
    if hasattr(factory, "register") and callable(factory.register):
        before = len(_OPERATORS)
        factory.register(register_operator)
        return len(_OPERATORS) - before
    result = _probe_operator(factory, context=context)
    items = result if isinstance(result, (list, tuple)) else (result,)
    added = 0
    for item in items:
        op = _probe_operator(item)
        key = operator_key(_caps_of(op))
        if key in _OPERATORS:
            continue
        register_operator(op, context=context)
        added += 1
    return added


def load_entry_point_operators(
    context=None,
    *,
    vendors: Optional[Sequence[str]] = None,
    reload: bool = False,
) -> int:
    """Load operators registered by vendor packages.

    ``vendors`` restricts loading to entry points whose name matches. The
    loader is idempotent and never fails on an existing registration; a
    malformed entry raises with the concrete entry name.
    """
    wanted = set(vendors or ())
    added = 0
    for group in (OPERATOR_ENTRY_POINT_GROUP,) + LEGACY_OPERATOR_ENTRY_POINT_GROUPS:
        for ep in entry_points(group=group):
            if wanted and ep.name not in wanted:
                continue
            marker = f"{group}:{ep.name}"
            if not reload and marker in _ENTRY_POINTS_LOADED:
                continue
            obj = ep.load()
            try:
                if hasattr(obj, "register_operators") and callable(obj.register_operators):
                    before = len(_OPERATORS)
                    obj.register_operators(register_operator)
                    added += len(_OPERATORS) - before
                elif hasattr(obj, "register") and callable(obj.register):
                    before = len(_OPERATORS)
                    obj.register(register_operator)
                    added += len(_OPERATORS) - before
                elif callable(obj):
                    added += register_operator_factory(obj, context=context)
                else:
                    raise TypeError(
                        f"operator entry point {ep.name!r} ({ep.value!r}) must "
                        "be a factory, a module with register_operators(), or "
                        "an object with register()"
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"failed to load codec operator entry point {ep.name!r} "
                    f"({ep.value!r}): {exc}"
                ) from exc
            _ENTRY_POINTS_LOADED.add(marker)
    return added


def _matches(op: ConversionOperator, query: OperatorQuery) -> bool:
    caps = _caps_of(op)
    if caps.component != query.component:
        return False
    if int(query.direction) not in [int(d) for d in caps.directions]:
        return False
    if int(query.device) not in [int(d) for d in caps.devices]:
        return False
    if caps.src != query.src or caps.dst != query.dst:
        return False
    if caps.quant_src != query.quant_src or caps.quant_dst != query.quant_dst:
        return False
    if query.route not in caps.routes:
        return False
    if query.wire_profile and caps.wire_profiles and (
        query.wire_profile not in caps.wire_profiles
    ):
        return False
    if query.vendor and caps.vendor != query.vendor:
        return False
    if query.name and caps.name != query.name:
        return False
    return True


def find_operator(query: OperatorQuery) -> ConversionOperator:
    """Resolve the unique operator matching a query; fail closed otherwise."""
    candidates = [op for op in _OPERATORS.values() if _matches(op, query)]
    if not candidates:
        return None  # type: ignore[return-value]
    if len(candidates) > 1:
        names = ", ".join(
            f"{_caps_of(op).vendor}/{_caps_of(op).name}" for op in candidates
        )
        raise ValueError(
            "ambiguous codec operator selection for "
            f"component={query.component.name} "
            f"{query.src.name}->{query.dst.name} "
            f"quant={query.quant_src}->{query.quant_dst} "
            f"direction={query.direction.name} device={query.device.name}: "
            f"{names}; set conversion.vendor/operator or per-component operator"
        )
    return candidates[0]


def resolve_operator(query: OperatorQuery) -> ConversionOperator:
    """Find an operator, lazily loading built-ins and vendor entry points."""
    register_builtin_operators()
    load_entry_point_operators(vendors=(query.vendor,) if query.vendor else None)
    op = find_operator(query)
    if op is None:
        raise KeyError(
            "no codec operator registered for "
            f"component={query.component.name} "
            f"{query.src.name}->{query.dst.name} "
            f"quant={query.quant_src}->{query.quant_dst} "
            f"direction={query.direction.name} device={query.device.name} "
            f"vendor={query.vendor or '<any>'} name={query.name or '<any>'}"
        )
    return op


def list_operators() -> list[ConversionOperator]:
    register_builtin_operators()
    return list(_OPERATORS.values())


def reset_operator_registry_for_tests() -> None:
    _OPERATORS.clear()
    _ENTRY_POINTS_LOADED.clear()


def register_builtin_operators() -> None:
    """Idempotently register framework built-ins and CUDA operators."""
    from sglang.srt.disaggregation.codec.operators.builtin import (
        CopyOperator,
        builtin_copy_operators,
    )

    for op in builtin_copy_operators():
        key = operator_key(op.describe())
        if key not in _OPERATORS:
            register_operator(op)
    try:
        import torch

        if torch.cuda.is_available():
            from sglang.srt.disaggregation.codec.operators.cuda import (
                cuda_e4m3_operators,
            )

            for op in cuda_e4m3_operators():
                key = operator_key(op.describe())
                if key not in _OPERATORS:
                    register_operator(op)
    except Exception:  # noqa: BLE001 - no CUDA env: CPU operators still load
        logger.debug("CUDA codec operators not registered", exc_info=True)


__all__ = [
    "LEGACY_OPERATOR_ENTRY_POINT_GROUPS",
    "OPERATOR_ENTRY_POINT_GROUP",
    "find_operator",
    "list_operators",
    "load_entry_point_operators",
    "register_builtin_operators",
    "register_operator",
    "register_operator_factory",
    "reset_operator_registry_for_tests",
    "resolve_operator",
]
