"""NPU megakernel provider contract and opt-in discovery."""

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable, Literal, Optional, Protocol, Union


@dataclass(frozen=True)
class PreparationView:
    model: Any
    token_to_kv_pool: Any
    physical_slots: bool


@dataclass(frozen=True)
class Decline:
    """A refusal from prepare. Expected refusals are logged at info level."""

    reason: str
    expected: bool = False


class NpuBinding(Protocol):
    role: str
    draft_mode: str

    def build(self, model: Any) -> None: ...
    def graph_backend(self, runner: Any, enable_memory_saver: bool) -> Any: ...
    def draft_runtime(self, worker: Any) -> Any: ...


@dataclass(frozen=True)
class MegakernelSpec:
    """Run ``prepare`` without TP collectives because a peer may decline locally.

    SGLang calls ``build`` only after all TP ranks agree to use the binding.
    """

    role: Literal["target", "nextn"]
    prepare: Callable[[PreparationView, Any], Union[NpuBinding, Decline, None]]


_registry: dict[str, set[str]] = {}


def register(*, architecture: str, path: str) -> None:
    """Register a module:attribute path from a general plugin entry point."""
    _registry.setdefault(architecture, set()).add(path)


def find_spec(architecture: str) -> Optional[MegakernelSpec]:
    if not _registry:
        raise RuntimeError(
            "No NPU megakernel provider registered. Install a compatible provider "
            "and check the SGLANG_PLUGINS allowlist."
        )
    paths = _registry.get(architecture)
    if paths is None:
        return None
    # The general loader catches registration errors. Reject ambiguity here
    # so the existing TP preflight reports the conflict before building.
    if len(paths) > 1:
        raise RuntimeError(f"Conflicting NPU megakernel providers for {architecture}")
    (path,) = paths
    module, attr = path.split(":", 1)
    spec = getattr(import_module(module), attr)
    if not isinstance(spec, MegakernelSpec):
        raise TypeError(f"Invalid NPU megakernel spec at {path}")
    return spec
