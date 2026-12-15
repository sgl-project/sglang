# SPDX-License-Identifier: Apache-2.0
"""Online W8A8 projections for Pi0.5: INT8 on sm80+, FP8 (E4M3) on sm89+.

Weights are quantized symmetrically per output channel after the BF16 checkpoint is loaded; activations are
quantized per token at runtime. Both scales are applied in the GEMM epilogue, so no calibration data or
quantized checkpoint is needed. The projection set is the one the ModelOpt FP8 path uses.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import torch
from torch import nn

from sglang.multimodal_gen.runtime.vla.pi05_quantization import get_projection_names

INT8_COMPONENTS = ("paligemma", "action_expert", "vision", "projector")


def int8_supported(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device) >= (8, 0)
    )


def validate_w8a8_components(
    components: list[str], field_name: str = "int8_components"
) -> list[str]:
    if not isinstance(components, list) or not all(
        isinstance(c, str) for c in components
    ):
        raise ValueError(f"{field_name} must be a list of strings")
    if len(set(components)) != len(components):
        raise ValueError(f"{field_name} must be unique")
    unknown = set(components) - set(INT8_COMPONENTS)
    if unknown:
        raise ValueError(
            f"Unsupported Pi0.5 {field_name} {sorted(unknown)}; choose from {INT8_COMPONENTS}"
        )
    return components


def validate_int8_components(components: list[str]) -> list[str]:
    return validate_w8a8_components(components, "int8_components")


def _quantize_weight_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.detach().float()
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp_(-128, 127).to(torch.int8)
    return q, scale.contiguous()


@cache
def _int8_quantizer():
    # Keep the backend import lazy without resolving it for every projection.
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    return per_token_quant_int8


@cache
def _int8_scaled_mm_for_device(device: torch.device):
    # The native INT8 kernel dispatches through SM90. Later architectures
    # use Triton's INT32 accumulation with the same token and channel scales.
    if torch.cuda.get_device_capability(device) > (9, 0):
        from sglang.kernels.ops.gemm.fp8_kernel import triton_scaled_mm

        return triton_scaled_mm

    from sgl_kernel import int8_scaled_mm

    return int8_scaled_mm


class Pi05QuantizedInput(NamedTuple):
    values: torch.Tensor
    scales: torch.Tensor
    shape: torch.Size


class Pi05Int8Linear(nn.Module):
    """Drop-in for a Pi0.5 projection: keeps the caller's tensor or (output, bias) interface."""

    def __init__(
        self,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        tensor_output: bool,
        output_dtype: torch.dtype,
    ):
        super().__init__()
        q, scale = self._quantize_weight(weight)
        self.out_features, self.in_features = q.shape
        self.register_buffer("weight", q, persistent=False)
        self.register_buffer("weight_scale", scale, persistent=False)
        self.register_buffer(
            "bias",
            None if bias is None else bias.detach().to(torch.bfloat16).contiguous(),
            persistent=False,
        )
        self.tensor_output = tensor_output
        self.output_dtype = output_dtype

    @staticmethod
    def _quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _quantize_weight_per_channel(weight)

    @classmethod
    def from_module(cls, module: nn.Module) -> Pi05Int8Linear:
        if not isinstance(module, nn.Linear) and module.skip_bias_add:
            raise ValueError("Pi0.5 W8A8 does not support skip_bias_add projections")
        return cls(
            weight=module.weight,
            bias=module.bias,
            tensor_output=isinstance(module, nn.Linear),
            output_dtype=module.weight.dtype,
        )

    @staticmethod
    def use_sm80(x: torch.Tensor) -> bool:
        # The extra launches pay off under graph replay but regress eager latency.
        return (
            x.is_cuda
            and torch.version.cuda is not None
            and torch.cuda.is_current_stream_capturing()
            and not torch.is_grad_enabled()
            and torch.cuda.get_device_capability(x.device) == (8, 0)
        )

    def forward(
        self, x: torch.Tensor | Pi05QuantizedInput, *, fuse_gelu_mul: bool = False
    ):
        leading = x.shape[:-1]
        if isinstance(x, Pi05QuantizedInput):
            x_q, x_scale = x.values, x.scales
            x = x_q
        elif fuse_gelu_mul:
            from sglang.kernels.ops.diffusion import pi05_gelu_quant

            x_q, x_scale = pi05_gelu_quant(x.view(-1, 2 * self.in_features))
        else:
            flat = x.reshape(-1, self.in_features)
            if flat.dtype != torch.bfloat16:
                flat = flat.to(torch.bfloat16)
            x_q, x_scale = _int8_quantizer()(flat)
        if (
            self.out_features == 1024
            and Pi05Int8Linear.use_sm80(x)
            and self.in_features in (2048, 4096)
            and x_q.shape[0] == 50
            and self.bias is None
            and self.weight.is_contiguous()
            and not self.weight.is_neg()
            and not self.weight_scale.is_neg()
            and self.weight_scale.is_contiguous()
            and self.weight_scale.dtype == torch.float32
        ):
            from sglang.kernels.ops.diffusion import pi05_split_k

            out = pi05_split_k(x_q, self.weight, x_scale, self.weight_scale)
        else:
            scaled_mm = _int8_scaled_mm_for_device(x.device)
            out = scaled_mm(
                x_q,
                self.weight.t(),
                x_scale,
                self.weight_scale,
                torch.bfloat16,
                self.bias,
            )
        out = out.reshape(*leading, self.out_features)
        if out.dtype != self.output_dtype:
            out = out.to(self.output_dtype)
        return out if self.tensor_output else (out, None)


def fp8_supported(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device) >= (8, 9)
    )


def _quantize_weight_per_channel_fp8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    w = weight.detach().float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / fp8_max
    q = (w / scale).clamp_(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q, scale.contiguous()


class Pi05Fp8OnlineLinear(Pi05Int8Linear):
    """FP8 (E4M3) W8A8 with per-channel weight and per-token activation scales."""

    @staticmethod
    def _quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _quantize_weight_per_channel_fp8(weight)

    def forward(self, x: torch.Tensor):
        from sgl_kernel import fp8_scaled_mm

        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        leading = x.shape[:-1]
        x_q, x_scale = sglang_per_token_quant_fp8(
            x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        )
        # fp8_scaled_mm takes the weight as a [K, N] column-major operand.
        out = fp8_scaled_mm(
            x_q, self.weight.t(), x_scale, self.weight_scale, torch.bfloat16, self.bias
        )
        out = out.reshape(*leading, self.out_features).to(self.output_dtype)
        return out if self.tensor_output else (out, None)


def quantize_projections_int8(model: nn.Module, components: list[str]) -> list[str]:
    """Replace loaded BF16 projections in place; call after weights are loaded."""
    return _replace_projections(
        model, validate_int8_components(components), Pi05Int8Linear
    )


def quantize_projections_fp8(model: nn.Module, components: list[str]) -> list[str]:
    """Replace loaded BF16 projections in place; call after weights are loaded."""
    return _replace_projections(
        model,
        validate_w8a8_components(components, "fp8_components"),
        Pi05Fp8OnlineLinear,
    )


def _replace_projections(
    model: nn.Module, components: list[str], linear_cls: type[Pi05Int8Linear]
) -> list[str]:
    names = get_projection_names(model, components)
    for name in names:
        module = model.get_submodule(name)
        parent_name, _, child_name = name.rpartition(".")
        setattr(
            model.get_submodule(parent_name),
            child_name,
            linear_cls.from_module(module),
        )
    return names
