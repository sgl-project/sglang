"""Native linear probe with direct FP32 feature standardization."""

from pathlib import Path
from typing import Any

import torch
from sglang_activation_monitor_core.schemas import StandardizedLinearCheckpoint

from sglang.srt.activation_monitors.base import (
    ActivationMonitor,
    MonitorAllocation,
    MonitorIdentity,
    MonitorStep,
)
from sglang.srt.activation_monitors.checkpoint import load_checkpoint, validate_tensors


class StandardizedLinearMonitor(ActivationMonitor):
    def __init__(self, name: str, checkpoint: Path):
        config, weights, config_digest, weights_digest = load_checkpoint(
            checkpoint, StandardizedLinearCheckpoint
        )
        width = (config.hidden_size,)
        validate_tensors(
            weights, {"weight": width, "bias": (), "mu": width, "sd": width}
        )
        if not (weights["sd"] > 0).all():
            raise ValueError(
                "Standardized linear monitor needs positive standard deviations"
            )
        self.name, self.tap_ids, self.output_specs = (
            name,
            config.tap_ids,
            config.outputs,
        )
        self.identity = MonitorIdentity(
            implementation=f"{__name__}.StandardizedLinearMonitor",
            implementation_version="1",
            config_digest=config_digest,
            weights_digest=weights_digest,
            model=config.base_model,
        )
        self._config = config
        self._weights = weights

    def allocate(self, allocation: MonitorAllocation) -> None:
        config = self._config
        tap = allocation.tap_specs[self.tap_ids[0]]
        if (
            tap.representation != "residual"
            or tap.feature_order != "row_major"
            or tap.tp_layout != "replicated"
            or tap.token_shape != (config.hidden_size,)
            or tap.dtype != getattr(torch, config.activation_dtype)
        ):
            raise ValueError(
                f"Standardized linear monitor cannot read tap {tap.tap_id!r}"
            )
        if allocation.max_rows <= 0:
            raise ValueError("Monitor max_rows must be positive")
        self._weights = {k: v.to(allocation.device) for k, v in self._weights.items()}
        self._scratch = torch.empty(
            min(allocation.max_rows, 1024),
            config.hidden_size,
            dtype=torch.float32,
            device=allocation.device,
        )
        self._scores = torch.full(
            (allocation.max_rows,),
            float("nan"),
            dtype=torch.float32,
            device=allocation.device,
        )

    def on_tap(self, tap_id: str, hidden: torch.Tensor) -> None:
        rows = hidden.shape[0]
        if rows > self._scores.shape[0]:
            raise RuntimeError("Monitor rows exceed the allocated capacity")
        chunk_rows = self._scratch.shape[0]
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            features = self._scratch[: end - start]
            scores = self._scores[start:end]
            # Center before projection to preserve small differences near the mean.
            # Elementwise FP32 multiplication and reduction do not use TF32 matmul.
            features.copy_(hidden[start:end])
            features.sub_(self._weights["mu"]).div_(self._weights["sd"])
            features.mul_(self._weights["weight"])
            torch.sum(features, dim=1, out=scores)
            scores.add_(self._weights["bias"])
            if self._config.temperature is not None:
                scores.div_(self._config.temperature)
            if self._config.output_transform == "sigmoid":
                # An infinite logit would otherwise look like a valid probability.
                scores.masked_fill_(~torch.isfinite(scores), float("nan"))
                scores.sigmoid_()

    def run(self, step: MonitorStep) -> None:
        scores = self._scores[: step.out.shape[0]]
        step.out[:, 0].copy_(scores)
        step.out_valid.copy_(step.valid_rows & torch.isfinite(scores))
        scores.fill_(float("nan"))


def create_standardized_linear_monitor(
    *, name: str, config: dict[str, Any]
) -> StandardizedLinearMonitor:
    if set(config) != {"checkpoint"}:
        raise ValueError(
            "Standardized linear monitor config must contain only 'checkpoint'"
        )
    return StandardizedLinearMonitor(name, Path(config["checkpoint"]))
