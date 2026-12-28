# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree implementations of the loaded model's forward method."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence, runtime_checkable

import msgspec

from sglang.kernels.plugin_kernels.megakernel.spec import (
    PlatformPreparationView,
    Requirements,
)

if TYPE_CHECKING:
    import torch

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

MODEL_FORWARD_API_VERSION = 1


class ForwardBuildContext(msgspec.Struct, frozen=True):
    """Worker resources available after weight loading and before pool sizing."""

    target: str
    tp_group: Any
    tokens_per_request: int
    deadline_s: float


class BuiltModelForward(Protocol):
    """A complete implementation must serve every admitted target batch."""

    def forward(
        self,
        input_ids: Any,
        positions: Any,
        forward_batch: ForwardBatch,
        *args,
        **kwargs,
    ) -> Any:
        """Preserve the original model's arguments, output and cache semantics."""


@runtime_checkable
class SupportsForwardPlanning(Protocol):
    def plan(self, batch: ForwardBatch) -> Callable | None:
        """Return a forward callable or None to run the original model.

        Decide from host metadata shared by all ranks. During graph capture the
        choice is recorded in the graph and is not revisited on replay.
        """


@runtime_checkable
class SupportsPreparation(Protocol):
    def prepare(self, view: PlatformPreparationView) -> None:
        """Bind live resources before warmup. May run again on recapture."""


@runtime_checkable
class SupportsPoolLayout(Protocol):
    @property
    def pool_layout(self) -> Any:
        """Layout consumed by the active platform before pool sizing."""


class ModelForwardSpec(msgspec.Struct, frozen=True, kw_only=True):
    """An explicitly selected target-model provider. No width grid is required.

    Selective providers must preserve the original model's weights and cache
    representation for calls they decline. A provider error is always fatal to
    the call, even if the original forward is still usable.
    """

    name: str
    api_version: int
    requires: Requirements
    build: Callable[[torch.nn.Module, Any, ForwardBuildContext], BuiltModelForward]
    selective: bool = False
    config_disable_reasons: Callable[[Any, Any], list[str]] | None = None
    model_disable_reasons: Callable[[torch.nn.Module, Any], list[str]] | None = None
    request_disable_reasons: Callable[[Any], list[str]] | None = None
    register_hooks: Callable[[], None] | None = None
    mlp_sync_cohort_metadata: bool = False


# Discovery runs in each process. Do not import the unselected implementations.
_REGISTRY: dict[tuple[str, str, str], set[str]] = {}


def register_model_forward(
    *, name: str, architecture: str, target: str, path: str
) -> None:
    """Register a module:attribute for --model-forward-provider NAME."""
    if (
        not all((name, architecture, target))
        or path.count(":") != 1
        or not all(path.split(":"))
    ):
        raise ValueError(
            "Expected a name, architecture, target and module:attribute path"
        )
    # Plugin callbacks are best-effort. Retain conflicts so selection fails
    # deterministically even if the loader would swallow a registration error.
    _REGISTRY.setdefault((name, architecture, target), set()).add(path)


def resolve_registration(
    *, name: str, architectures: Sequence[str], target: str
) -> tuple[str, str]:
    for arch in architectures:
        paths = _REGISTRY.get((name, arch, target))
        if paths:
            if len(paths) != 1:
                raise ValueError(
                    f"Ambiguous forward provider {name} for {arch} on {target}: {sorted(paths)}"
                )
            return arch, next(iter(paths))
    raise ValueError(
        f"No forward provider {name!r} registered for {architectures} on {target}"
    )


def load_spec(
    *, name: str, architecture: str, target: str, path: str
) -> ModelForwardSpec:
    """Recheck the launcher's registration in the local plugin registry."""
    _, local = resolve_registration(
        name=name, architectures=[architecture], target=target
    )
    if local != path:
        raise ValueError(
            f"Forward provider {name} registered at {local}, expected {path}"
        )
    module, attr = path.split(":")
    spec = getattr(importlib.import_module(module), attr)
    if not isinstance(spec, ModelForwardSpec) or spec.name != name:
        raise ValueError(f"{path} must export a ModelForwardSpec named {name!r}")
    if spec.api_version != MODEL_FORWARD_API_VERSION:
        raise ValueError(
            f"{path} uses forward API {spec.api_version}, expected {MODEL_FORWARD_API_VERSION}"
        )
    if target not in spec.requires.device_targets:
        raise ValueError(f"{name} does not support device target {target}")
    return spec
