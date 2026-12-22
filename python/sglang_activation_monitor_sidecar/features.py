"""Engine-side pointwise projection for exported features or stateless scores."""

import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.linear import LinearProjection
from sglang_activation_monitor_core.mlp import mlp_scores_into
from sglang_activation_monitor_core.projection import TORCH_DTYPES, projected_chunks
from sglang_activation_monitor_core.schemas import RMSNormalization
from sglang_activation_monitor_sidecar.checkpoint import (
    LoadedCheckpoint,
    ProbeCheckpoint,
    load_checkpoint,
)


def _features_into(hidden, out, *, activation=None, **projection):
    with torch.autocast(hidden.device.type, enabled=False):
        for rows, features in projected_chunks(hidden, **projection):
            out[rows].copy_(features if activation is None else activation(features))


class FeatureProjector:
    def __init__(self, checkpoint: str | Path | LoadedCheckpoint, device="cpu"):
        self.checkpoint = (
            checkpoint
            if isinstance(checkpoint, LoadedCheckpoint)
            else load_checkpoint(checkpoint)
        )
        config = self.config = self.checkpoint.config
        weights = self.checkpoint.weights
        self.compatibility_id = self.checkpoint.compatibility_id
        self.device = torch.device(device)
        self.linear = None
        if config.architecture == "linear":
            self.linear = LinearProjection(config, weights)
            self.dtype = torch.float32
            self.output_width = len(config.outputs)
            return
        compute_dtype = TORCH_DTYPES[config.compute_dtype]
        prefix = "" if config.architecture == "covariance" else "feature."
        self.weight = weights[prefix + "weight"].to(self.device, compute_dtype)
        self.device = self.weight.device
        self.dtype = self.weight.dtype
        self.output_width = self.weight.shape[0]

        if config.architecture == "mlp":
            self.dtype = torch.float32
            self.output_width = len(config.outputs)
            normalization = config.normalization
            project = partial(
                mlp_scores_into,
                readout_weight=weights["readout.weight"].to(self.device),
                readout_bias=weights["readout.bias"].to(self.device),
            )
        elif isinstance(config, ProbeCheckpoint):
            normalization = RMSNormalization(
                "rms_norm", config.rms_epsilon, config.input_dtype, config.input_dtype
            )
            project = partial(_features_into, activation=F.gelu)
        else:
            normalization = config.normalization
            project = _features_into

        gain = weights.get("input_norm.weight")
        self._project = partial(
            project,
            feature_weight=self.weight,
            feature_bias=weights[prefix + "bias"].to(self.device, compute_dtype),
            compute_dtype=compute_dtype,
            normalization=normalization,
            norm_weight=gain.to(self.device) if gain is not None else None,
        )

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
            self.project(hidden, out=out)

    @torch.no_grad()
    def finish(self, out):
        if self.linear is not None:
            self.linear.scores_into(out)

    @torch.no_grad()
    def project(
        self, hidden: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Project the active rows, reusing the export buffer when supplied."""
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
        if out is None:
            out = hidden.new_empty(
                (hidden.shape[0], self.output_width), dtype=self.dtype
            )
        else:
            out = out[: hidden.shape[0]]
        self._project(hidden, out)
        return out
