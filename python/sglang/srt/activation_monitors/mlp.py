"""Pointwise GELU MLP scores over a residual activation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from sglang_activation_monitor_core.checkpoint import mlp_tensor_shapes
from sglang_activation_monitor_core.mlp import mlp_scores_into
from sglang_activation_monitor_core.schemas import MLPCheckpoint as MLPCheckpoint

from sglang.srt.activation_monitors.base import (
    ActivationMonitor,
    MonitorAllocation,
    MonitorIdentity,
    MonitorStep,
)
from sglang.srt.activation_monitors.checkpoint import load_checkpoint, validate_tensors


class MLPMonitor(ActivationMonitor):
    """Normalize, project through GELU, then read out float32 token scores."""

    def __init__(self, name: str, checkpoint: Path):
        c, self._weights, config_digest, digest = load_checkpoint(
            checkpoint, MLPCheckpoint
        )
        validate_tensors(self._weights, mlp_tensor_shapes(c))
        self.name, self.tap_ids, self.output_specs = name, c.tap_ids, c.outputs
        self._config = c
        self.identity = MonitorIdentity(
            implementation=f"{__name__}.MLPMonitor",
            implementation_version="1",
            weights_digest=digest,
            config_digest=config_digest,
            model=c.base_model,
        )

    def allocate(self, allocation: MonitorAllocation) -> None:
        c = self._config
        tap = allocation.tap_specs[self.tap_ids[0]]
        if tap.tp_layout != "replicated" or math.prod(tap.token_shape) != c.hidden_size:
            raise ValueError(f"MLP monitor cannot read tap {tap.tap_id!r}")
        if allocation.max_rows <= 0:
            raise ValueError("Monitor max_rows must be positive")
        self._dtype = getattr(torch, c.compute_dtype)
        self._weights = {
            key: value.to(
                device=allocation.device,
                dtype=self._dtype if key.startswith("feature.") else torch.float32,
            )
            for key, value in self._weights.items()
        }
        self._scores = torch.empty(
            allocation.max_rows,
            len(self.output_specs),
            device=allocation.device,
            dtype=torch.float32,
        )

    def on_tap(self, tap_id: str, hidden: torch.Tensor) -> None:
        if hidden.shape[0] > self._scores.shape[0]:
            raise RuntimeError("Monitor rows exceed the allocated capacity")
        mlp_scores_into(
            hidden,
            self._scores,
            feature_weight=self._weights["feature.weight"],
            feature_bias=self._weights["feature.bias"],
            readout_weight=self._weights["readout.weight"],
            readout_bias=self._weights["readout.bias"],
            compute_dtype=self._dtype,
            normalization=self._config.normalization,
            norm_weight=self._weights.get("input_norm.weight"),
        )

    def run(self, step: MonitorStep) -> None:
        step.out.copy_(self._scores[: step.out.shape[0]])
        step.out_valid.copy_(step.valid_rows & torch.isfinite(step.out).all(dim=1))


def create_mlp_monitor(*, name: str, config: dict[str, Any]) -> MLPMonitor:
    if set(config) != {"checkpoint"}:
        raise ValueError("MLP monitor config must contain only 'checkpoint'")
    return MLPMonitor(name, Path(config["checkpoint"]))
