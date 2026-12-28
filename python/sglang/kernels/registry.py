"""In-memory registry of :class:`KernelSpec` entries.

The registry is the single inventory of "which operators have which backend
implementations". It is populated at import time by the ``sglang.kernels.ops.*``
group packages, using only metadata (import path strings) — registering a spec
never imports ``torch`` or a kernel backend.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from sglang.kernels.spec import CapabilityRequirement, KernelBackend, KernelSpec


class KernelRegistry:
    """Maps ``"<group>.<name>"`` operator ids to their :class:`KernelSpec` list."""

    def __init__(self) -> None:
        self._by_op: Dict[str, List[KernelSpec]] = defaultdict(list)

    def register(self, spec: KernelSpec) -> KernelSpec:
        """Register ``spec``.

        Re-registering an identical spec is idempotent so that module reloads
        during tests remain safe. A different spec for the same ``(op,
        backend)`` pair is rejected because silently replacing it makes the
        selected implementation depend on import order.
        """
        existing = self._by_op[spec.op]
        for other in existing:
            if other.backend == spec.backend:
                if other != spec:
                    raise ValueError(
                        f"Conflicting kernel registration for op {spec.op!r}, "
                        f"backend {spec.backend.value!r}: "
                        f"{other.target!r} != {spec.target!r}"
                    )
                return spec
        existing.append(spec)
        return spec

    def get(self, op: str) -> List[KernelSpec]:
        """All registered specs for ``op`` (empty list if none)."""
        return list(self._by_op.get(op, ()))

    def get_backend(self, op: str, backend: KernelBackend) -> KernelSpec:
        """The spec for ``op`` provided by ``backend``.

        Raises ``KeyError`` if no such implementation is registered.
        """
        for spec in self._by_op.get(op, ()):
            if spec.backend == backend:
                return spec
        raise KeyError(f"No '{backend.value}' backend registered for op {op!r}")

    def has(self, op: str) -> bool:
        return bool(self._by_op.get(op))

    def ops(self) -> List[str]:
        """Sorted list of all registered operator ids."""
        return sorted(self._by_op.keys())

    def all_specs(self) -> List[KernelSpec]:
        specs: List[KernelSpec] = []
        for op in self.ops():
            specs.extend(self._by_op[op])
        return specs


# Process-wide registry. Group packages register into this instance on import.
registry = KernelRegistry()


def register_kernel(spec: KernelSpec) -> KernelSpec:
    """Register ``spec`` in the process-wide :data:`registry`."""
    return registry.register(spec)


def register_op(
    op: str,
    backend: KernelBackend,
    capabilities: frozenset[CapabilityRequirement] = frozenset(),
    *,
    module: str | None = None,
    target: str | None = None,
) -> KernelSpec:
    """Register a function in its operator group, or an explicit import target.

    For group.name, module defaults to name. Aliases, bound methods and
    external implementations supply the full module:attribute as target.
    """
    if target is None:
        group, name = op.split(".", 1)
        target = f"sglang.kernels.ops.{group}.{module or name}:{name}"
    elif module is not None:
        raise ValueError("Specify either module or target")
    return register_kernel(
        KernelSpec(op=op, backend=backend, target=target, capabilities=capabilities)
    )


def _register_op(
    op: str,
    backend: KernelBackend,
    *,
    module: str | None = None,
    capabilities: frozenset[CapabilityRequirement] = frozenset(),
) -> KernelSpec:
    """Register a group-local function whose name matches the operator.

    For group.name the target is sglang.kernels.ops.group.<module>:name.
    Use an explicit KernelSpec for aliases, bound methods and external targets.
    """
    group, name = op.split(".", 1)
    return register_kernel(
        KernelSpec(
            op=op,
            backend=backend,
            target=f"sglang.kernels.ops.{group}.{module or name}:{name}",
            capabilities=capabilities,
        )
    )
