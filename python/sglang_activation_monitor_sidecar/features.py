import math
from pathlib import Path

import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.linear import LinearProjection
from sglang_activation_monitor_core.mlp import mlp_scores_into
from sglang_activation_monitor_sidecar.checkpoint import (
    LoadedCheckpoint,
    load_checkpoint,
)

_TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
}


def _resolve_torch_dtype(name: str) -> torch.dtype:
    dtype = _TORCH_DTYPES.get(name)
    if dtype is None:
        raise ValueError(f"Unsupported torch dtype: {name!r}")
    return dtype


class FeatureProjector:
    def __init__(self, checkpoint: str | Path | LoadedCheckpoint, device="cpu"):
        self.checkpoint = (
            checkpoint
            if isinstance(checkpoint, LoadedCheckpoint)
            else load_checkpoint(checkpoint)
        )
        self.config = self.checkpoint.config
        self.compatibility_id = self.checkpoint.compatibility_id
        self.device = torch.device(device)
        self.linear = None
        if self.config.architecture == "linear":
            self.linear = LinearProjection(self.config, self.checkpoint.weights)
            self.dtype = torch.float32
            self.output_width = len(self.config.outputs)
            return
        self.compute_dtype = _resolve_torch_dtype(self.config.compute_dtype)
        self.is_mlp = self.config.architecture == "mlp"
        self.dtype = torch.float32 if self.is_mlp else self.compute_dtype
        self.output_width = (
            len(self.config.outputs) if self.is_mlp else self.config.feature_size
        )
        weights = self.checkpoint.weights
        self.gain = (
            weights["input_norm.weight"].to(self.device)
            if "input_norm.weight" in weights
            else None
        )
        self.weight = weights["feature.weight"].to(self.device, self.compute_dtype)
        self.bias = weights["feature.bias"].to(self.device, self.compute_dtype)
        if self.is_mlp:
            self.readout = weights["readout.weight"].to(self.device)
            self.readout_bias = weights["readout.bias"].to(self.device)
        else:
            self.input_dtype = _resolve_torch_dtype(self.config.input_dtype)

    def input_width(self, layer_id):
        return (
            self.linear.input_width(layer_id)
            if self.linear is not None
            else self.config.hidden_size
        )

    def prepare(self, max_rows, tap_layers):
        if self.linear is not None:
            self.linear.prepare(
                device=self.device, max_rows=max_rows, tap_layers=tap_layers
            )

    @torch.no_grad()
    def on_tap(self, tap_id, hidden, out):
        if self.linear is not None:
            with torch.autocast(hidden.device.type, enabled=False):
                self.linear.on_tap(tap_id, hidden)
        else:
            self.project(hidden, out=out[: hidden.shape[0]])

    @torch.no_grad()
    def finish(self, out):
        if self.linear is not None:
            self.linear.scores_into(out)

    @torch.no_grad()
    def project(
        self, hidden: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.linear is not None:
            raise ValueError(
                "Linear scores require on_tap() for each tap, then finish()"
            )
        if (
            hidden.ndim not in (2, 3)
            or math.prod(hidden.shape[1:]) != self.config.hidden_size
            or hidden.device != self.weight.device
            or not hidden.is_floating_point()
        ):
            raise ValueError("Probe input must contain residual rows on its device")
        if self.is_mlp:
            return self._mlp_scores(hidden, out=out)
        if out is None:
            features = torch.empty(
                (hidden.shape[0], self.output_width),
                device=hidden.device,
                dtype=self.dtype,
            )
        else:
            features = out
        with torch.autocast(hidden.device.type, enabled=False):
            for start in range(0, hidden.shape[0], 1024):
                end = min(start + 1024, hidden.shape[0])
                value = hidden[start:end].flatten(1).to(self.input_dtype)
                value = F.rms_norm(
                    value.float(),
                    (value.shape[-1],),
                    self.gain,
                    self.config.rms_epsilon,
                ).to(self.input_dtype)
                features[start:end].copy_(
                    F.gelu(F.linear(value.to(self.dtype), self.weight, self.bias))
                )
        return features

    def _mlp_scores(self, hidden, *, out: torch.Tensor | None = None):
        scores = (
            torch.empty(
                hidden.shape[0],
                self.output_width,
                device=hidden.device,
                dtype=torch.float32,
            )
            if out is None
            else out
        )
        mlp_scores_into(
            hidden,
            scores,
            feature_weight=self.weight,
            feature_bias=self.bias,
            readout_weight=self.readout,
            readout_bias=self.readout_bias,
            compute_dtype=self.compute_dtype,
            normalization=self.config.normalization,
            norm_weight=self.gain,
        )
        return scores
