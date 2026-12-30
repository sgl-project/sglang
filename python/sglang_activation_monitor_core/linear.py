"""Checkpoint-backed linear projections independent of serving integration."""

import re

import msgspec
import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.schemas import LinearCheckpoint, RMSNormalization

_CHUNK_ROWS = 1024


class LinearProjection:
    """Capture per-tap projections and sum them in checkpoint-declared order."""

    def __init__(self, config: LinearCheckpoint, tensors: dict[str, torch.Tensor]):
        self.tap_ids, self.output_specs = config.tap_ids, config.outputs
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
        self._host_means = {}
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
                self._host_means[layer] = mean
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

    def input_width(self, layer_id: int) -> int:
        if layer_id not in self._host_weights:
            raise ValueError(
                "Monitor tensor layers do not match the selected model taps"
            )
        return self._host_weights[layer_id].shape[0]

    def prepare(self, *, device, max_rows: int, tap_layers: dict[str, int]) -> None:
        if max_rows <= 0:
            raise ValueError("Monitor max_rows must be positive")
        if set(tap_layers) != set(self.tap_ids) or set(tap_layers.values()) != set(
            self._host_weights
        ):
            raise ValueError(
                "Monitor tensor layers do not match the selected model taps"
            )
        self._weights = {
            tap: self._host_weights[layer].to(device)
            for tap, layer in tap_layers.items()
        }
        self._bias = self._bias.to(device)
        self._tap_indices = {tap: i for i, tap in enumerate(self.tap_ids)}
        self._max_rows = max_rows
        self._device = device
        self._width = max(weight.shape[0] for weight in self._weights.values())
        self._input, self._projected = self._allocate_scratch(self._max_rows)
        self._means = {
            tap: self._host_means[layer].to(device)
            for tap, layer in tap_layers.items()
            if layer in self._host_means
        }
        if self._rms_norm is not None:
            self._gains = {
                tap: self._host_gains[layer].to(device)
                for tap, layer in tap_layers.items()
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
            if tap_id in self._means:
                # Folding the mean into the bias would cancel in float32 after the projection.
                inputs.sub_(self._means[tap_id])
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

    def scores_into(self, out: torch.Tensor) -> None:
        _, projected = self._scratch(out.shape[0])
        torch.sum(projected[:, : out.shape[0]], dim=0, out=out)
        out.add_(self._bias)
