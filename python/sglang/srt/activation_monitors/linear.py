"""Checkpoint-backed linear scores over selected residual activations."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

import msgspec
import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.schemas import RMSNormalization as RMSNormalization

from sglang.srt.activation_monitors.base import (
    ActivationMonitor,
    ModelIdentity,
    MonitorAllocation,
    MonitorIdentity,
    MonitorStep,
    OutputSpec,
    validate_monitor_specs,
)
from sglang.srt.activation_monitors.checkpoint import load_checkpoint

_CHUNK_ROWS = 1024


class LinearCheckpoint(msgspec.Struct, forbid_unknown_fields=True):
    format_version: Literal[1]
    architecture: Literal["linear"]
    base_model: ModelIdentity
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[OutputSpec, ...]
    hidden_size: int | None = None
    weights_sha256: str | None = None
    weights_dtype: Literal["float32"] = "float32"
    normalization: dict[str, Any] = msgspec.field(default_factory=dict)

    def __post_init__(self):
        validate_monitor_specs(self.tap_ids, self.outputs)
        normalization = self.normalization.get("type", "none")
        if normalization not in ("none", "per_tap_standardization", "rms_norm"):
            raise ValueError(f"Unsupported linear normalization: {normalization!r}")
        if Path(self.weights).is_absolute():
            raise ValueError("Monitor weights must be relative to the checkpoint")


class LinearMonitor(ActivationMonitor):
    """Compute bias + sum(W @ normalize(hidden)) per token."""

    def __init__(self, name: str, checkpoint: Path):
        config, tensors, config_digest, digest = load_checkpoint(
            checkpoint, LinearCheckpoint
        )
        self.name = name
        self.tap_ids = config.tap_ids
        self.output_specs = config.outputs
        self.identity = MonitorIdentity(
            implementation=f"{__name__}.LinearMonitor",
            implementation_version="1",
            weights_digest=digest,
            config_digest=config_digest,
            model=config.base_model,
        )
        self._config = config
        normalization = config.normalization.get("type", "none")
        self._rms_norm = (
            msgspec.convert(config.normalization, type=RMSNormalization)
            if normalization == "rms_norm"
            else None
        )
        layers: dict[int, dict[str, torch.Tensor]] = {}
        for key, value in tensors.items():
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"Invalid linear monitor tensor {key!r}")
            if key == "bias":
                continue
            match = re.fullmatch(r"layers\.(\d+)\.(weight|mean|scale|gain)", key)
            if match is None:
                raise ValueError(f"Unknown linear monitor tensor {key!r}")
            layers.setdefault(int(match[1]), {})[match[2]] = value
        count = len(self.output_specs)
        bias = tensors.get("bias", torch.zeros(count))
        if bias.shape != (count,):
            raise ValueError("Linear monitor bias must match its output count")
        self._bias = bias.double()
        self._host_weights = {}
        self._host_gains = {}
        for layer, values in layers.items():
            weight = values.get("weight")
            if weight is None or weight.ndim != 2 or weight.shape[0] != count:
                raise ValueError(
                    f"Layer {layer} needs weights shaped [outputs, hidden]"
                )
            width = weight.shape[1]
            if width == 0 or (
                config.hidden_size is not None and width != config.hidden_size
            ):
                raise ValueError(f"Layer {layer} has an incompatible hidden size")
            weight = weight.double()
            if normalization == "per_tap_standardization":
                mean, scale = values.get("mean"), values.get("scale")
                if (
                    mean is None
                    or scale is None
                    or mean.shape != (width,)
                    or scale.shape != (width,)
                    or "gain" in values
                ):
                    raise ValueError(
                        f"Layer {layer} needs mean and scale shaped [hidden]"
                    )
                weight = weight * scale.double()
                self._bias -= weight @ mean.double()
            elif self._rms_norm is not None:
                gain = values.get("gain")
                if set(values) != {"weight", "gain"} or gain.shape != (width,):
                    raise ValueError(f"Layer {layer} needs RMS gain shaped [hidden]")
                self._host_gains[layer] = gain
            elif set(values) != {"weight"}:
                raise ValueError("Unexpected linear monitor normalization tensors")
            weight = weight.float()
            if not torch.isfinite(weight).all():
                raise ValueError(f"Layer {layer} normalization overflows float32")
            self._host_weights[layer] = weight.t().contiguous()
        if len(layers) != len(self.tap_ids):
            raise ValueError("Linear monitor needs one weight matrix per selected tap")
        self._bias = self._bias.float()
        if not torch.isfinite(self._bias).all():
            raise ValueError("Linear monitor bias overflows float32")

    def allocate(self, allocation: MonitorAllocation) -> None:
        if allocation.max_rows <= 0:
            raise ValueError("Monitor max_rows must be positive")
        specs = [allocation.tap_specs[tap] for tap in self.tap_ids]
        if {spec.layer_id for spec in specs} != set(self._host_weights):
            raise ValueError(
                "Monitor tensor layers do not match the selected model taps"
            )
        for spec in specs:
            weight = self._host_weights[spec.layer_id]
            if (
                spec.tp_layout != "replicated"
                or math.prod(spec.token_shape) != weight.shape[0]
            ):
                raise ValueError(f"Linear monitor cannot read tap {spec.tap_id!r}")
        self._weights = {
            spec.tap_id: self._host_weights[spec.layer_id].to(allocation.device)
            for spec in specs
        }
        self._bias = self._bias.to(allocation.device)
        self._tap_indices = {tap: i for i, tap in enumerate(self.tap_ids)}
        self._max_rows = allocation.max_rows
        self._device = allocation.device
        self._width = max(weight.shape[0] for weight in self._weights.values())
        self._input, self._projected = self._allocate_scratch(self._max_rows)
        if self._rms_norm is not None:
            self._gains = {
                spec.tap_id: self._host_gains[spec.layer_id].to(allocation.device)
                for spec in specs
            }
            self._roundtrip = {
                dtype: (
                    self._input
                    if dtype == "float32"
                    else torch.empty_like(self._input, dtype=getattr(torch, dtype))
                )
                for dtype in {
                    self._rms_norm.input_dtype,
                    self._rms_norm.output_dtype,
                }
            }

    def _allocate_scratch(self, rows: int):
        return (
            torch.empty(
                (min(rows, _CHUNK_ROWS), self._width),
                dtype=torch.float32,
                device=self._device,
            ),
            torch.empty(
                (len(self.tap_ids), rows, len(self.output_specs)),
                dtype=torch.float32,
                device=self._device,
            ),
        )

    def _scratch(self, rows: int):
        if rows > self._max_rows:
            raise RuntimeError("Monitor rows exceed the allocated capacity")
        return self._input, self._projected

    def on_tap(self, tap_id: str, hidden: torch.Tensor) -> None:
        rows = hidden.shape[0]
        scratch, projected = self._scratch(rows)
        chunk_rows = scratch.shape[0]
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            self._project_chunk(
                tap_id=tap_id,
                hidden=hidden[start:end],
                out=projected[self._tap_indices[tap_id], start:end],
            )

    def _project_chunk(self, *, tap_id: str, hidden: torch.Tensor, out: torch.Tensor):
        hidden = hidden.flatten(1)
        rows = hidden.shape[0]
        inputs = self._input[:rows, : hidden.shape[1]]
        if self._rms_norm is None:
            inputs.copy_(hidden)
        else:
            rounded_input = self._roundtrip[self._rms_norm.input_dtype][
                :rows, : hidden.shape[1]
            ]
            rounded_output = self._roundtrip[self._rms_norm.output_dtype][
                :rows, : hidden.shape[1]
            ]
            rounded_input.copy_(hidden)
            inputs.copy_(rounded_input)
            inputs.copy_(
                F.rms_norm(
                    inputs,
                    (inputs.shape[-1],),
                    self._gains[tap_id],
                    eps=self._rms_norm.epsilon,
                )
            )
            # Preserve both rounding steps before the float32 projection.
            rounded_input.copy_(inputs)
            rounded_output.copy_(rounded_input)
            inputs.copy_(rounded_output)
        torch.mm(inputs, self._weights[tap_id], out=out)

    def run(self, step: MonitorStep) -> None:
        rows = step.out.shape[0]
        _, projected = self._scratch(rows)
        torch.sum(projected[:, :rows], dim=0, out=step.out)
        step.out.add_(self._bias)
        step.out_valid.copy_(step.valid_rows & torch.isfinite(step.out).all(dim=1))


def create_linear_monitor(*, name: str, config: dict[str, Any]) -> LinearMonitor:
    if set(config) != {"checkpoint"}:
        raise ValueError("Linear monitor config must contain only 'checkpoint'")
    return LinearMonitor(name, Path(config["checkpoint"]))
