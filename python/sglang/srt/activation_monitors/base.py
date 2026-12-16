from __future__ import annotations

from typing import Mapping, Protocol

import msgspec
import torch
from sglang_activation_monitor_core.schemas import ModelIdentity as ModelIdentity
from sglang_activation_monitor_core.schemas import OutputSpec as OutputSpec
from sglang_activation_monitor_core.schemas import (
    validate_monitor_specs as validate_monitor_specs,
)


class TapSpec(msgspec.Struct, frozen=True):
    tap_id: str
    layer_id: int
    location: str
    representation: str
    token_shape: tuple[int, ...]
    dtype: torch.dtype
    tp_layout: str = "replicated"
    feature_order: str = "row_major"


class MonitorIdentity(msgspec.Struct, frozen=True):
    implementation: str
    implementation_version: str
    weights_digest: str
    config_digest: str
    model: ModelIdentity | None = None


class MonitorAllocation(msgspec.Struct, frozen=True):
    max_rows: int
    device: torch.device
    tap_specs: Mapping[str, TapSpec]
    tp_rank: int = 0
    tp_size: int = 1


class MonitorStep(msgspec.Struct, frozen=True):
    valid_rows: torch.Tensor  # bool[N], including speculative candidates
    out: torch.Tensor  # float32[N, len(output_specs)]
    out_valid: torch.Tensor  # bool[N], cleared by the engine before run()


class ActivationMonitor(Protocol):
    name: str
    tap_ids: tuple[str, ...]
    output_specs: tuple[OutputSpec, ...]
    identity: MonitorIdentity

    def allocate(self, allocation: MonitorAllocation) -> None: ...

    def on_tap(self, tap_id: str, hidden: torch.Tensor) -> None:
        """Reduce borrowed read-only activations before returning."""
        ...

    def run(self, step: MonitorStep) -> None: ...
