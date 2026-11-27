"""Checkpoint-backed linear scores over selected residual activations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from sglang_activation_monitor_core.linear import LinearProjection
from sglang_activation_monitor_core.schemas import LinearCheckpoint as LinearCheckpoint
from sglang_activation_monitor_core.schemas import RMSNormalization as RMSNormalization

from sglang.srt.activation_monitors.base import (
    ActivationMonitor,
    MonitorAllocation,
    MonitorIdentity,
    MonitorStep,
)
from sglang.srt.activation_monitors.checkpoint import load_checkpoint


class LinearMonitor(LinearProjection, ActivationMonitor):
    """Compute bias + sum(W @ normalize(hidden)) per token."""

    def __init__(self, name: str, checkpoint: Path):
        config, tensors, config_digest, digest = load_checkpoint(
            checkpoint, LinearCheckpoint
        )
        super().__init__(config, tensors)
        self.name = name
        self.identity = MonitorIdentity(
            implementation=f"{__name__}.LinearMonitor",
            implementation_version="1",
            weights_digest=digest,
            config_digest=config_digest,
            model=config.base_model,
        )

    def allocate(self, allocation: MonitorAllocation) -> None:
        specs = [allocation.tap_specs[tap] for tap in self.tap_ids]
        if {spec.layer_id for spec in specs} != set(self._host_weights):
            raise ValueError(
                "Monitor tensor layers do not match the selected model taps"
            )
        for spec in specs:
            if spec.tp_layout != "replicated" or math.prod(
                spec.token_shape
            ) != self.input_width(spec.layer_id):
                raise ValueError(f"Linear monitor cannot read tap {spec.tap_id!r}")
        self.prepare(
            device=allocation.device,
            max_rows=allocation.max_rows,
            tap_layers={spec.tap_id: spec.layer_id for spec in specs},
        )

    def run(self, step: MonitorStep) -> None:
        self.scores_into(step.out)
        step.out_valid.copy_(step.valid_rows & torch.isfinite(step.out).all(dim=1))


def create_linear_monitor(*, name: str, config: dict[str, Any]) -> LinearMonitor:
    if set(config) != {"checkpoint"}:
        raise ValueError("Linear monitor config must contain only 'checkpoint'")
    return LinearMonitor(name, Path(config["checkpoint"]))
