# SPDX-License-Identifier: Apache-2.0

from typing import Any, Callable, Optional, cast

import torch
from torch.nn import Parameter

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.parameter import (
    ChannelQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    cutlass_fp8_supported,
    normalize_e4m3fn_to_e4m3fnuz,
    use_aiter_bpreshuffle_gemm,
)
from sglang.srt.layers.quantization.quark.schemes import QuarkLinearScheme
from sglang.srt.layers.quantization.utils import requantize_with_max_scale
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_hip
from sglang.srt.utils.aiter import use_aiter

__all__ = ["QuarkW8A8Fp8"]

_is_fp8_fnuz = is_fp8_fnuz()
_is_hip = is_hip()
_use_aiter = use_aiter()
if _use_aiter:
    from aiter.ops.shuffle import shuffle_weight

    from sglang.kernels.ops.gemm.smallm_fp8_gfx950 import smallm_fp8_gemm_enabled


class QuarkW8A8Fp8(QuarkLinearScheme):
    def __init__(
        self, weight_config: dict[str, Any], input_config: Optional[dict[str, Any]]
    ):
        self.cutlass_fp8_supported = cutlass_fp8_supported()
        self.weight_qscheme = cast(str, weight_config.get("qscheme"))
        self.is_static_input_scheme: bool = False
        self.input_qscheme: Optional[str] = None
        if input_config is not None:
            self.is_static_input_scheme = not cast(bool, input_config.get("is_dynamic"))
            self.input_qscheme = cast(str, input_config.get("qscheme"))

        self.per_token = (
            not self.is_static_input_scheme and self.input_qscheme == "per_channel"
        )
        self.out_dtype = torch.get_default_dtype()

    @classmethod
    def get_min_capability(cls) -> int:
        # lovelace and up
        return 89

    def process_weights_after_loading(self, layer) -> None:
        # If per tensor, when we have a fused module (e.g. QKV) with per
        # tensor scales (thus N scales being passed to the kernel),
        # requantize so we can always run per tensor
        if self.weight_qscheme == "per_tensor":
            if _is_fp8_fnuz:
                input_scale = getattr(layer, "input_scale", None)
                weight, max_w_scale, input_scale = normalize_e4m3fn_to_e4m3fnuz(
                    weight=layer.weight,
                    weight_scale=layer.weight_scale,
                    input_scale=input_scale,
                )
                if input_scale is not None:
                    layer.input_scale = Parameter(input_scale, requires_grad=False)
            else:
                max_w_scale = layer.weight_scale
                weight = layer.weight

            max_w_scale, weight = requantize_with_max_scale(
                weight=weight,
                weight_scale=max_w_scale,
                logical_widths=layer.logical_widths,
            )

            layer.weight = Parameter(weight.t(), requires_grad=False)
            layer.weight_scale = Parameter(max_w_scale, requires_grad=False)

        # If channelwise, scales are already lined up, so just transpose.
        elif self.weight_qscheme == "per_channel":
            weight = layer.weight

            if _is_fp8_fnuz:
                input_scale = getattr(layer, "input_scale", None)
                weight, weight_scale, input_scale = normalize_e4m3fn_to_e4m3fnuz(
                    weight=weight,
                    weight_scale=layer.weight_scale,
                    input_scale=input_scale,
                )
                if input_scale is not None:
                    layer.input_scale = Parameter(input_scale, requires_grad=False)
            else:
                weight_scale = layer.weight_scale.data
            if _is_hip and weight.shape[0] % 16 != 0:
                # hipBLASLt needs the GEMM's N to be a multiple of 16 and
                # torch._scaled_mm raises instead of padding. A narrow output
                # partition cannot satisfy that at any batch size (Kimi-K3's KDA
                # b_proj emits one beta channel per head, 12 at TP=8), so serve
                # this linear dequantized; at that width it is memory-bound.
                layer.weight = Parameter(
                    (weight.to(torch.float32) * weight_scale.view(-1, 1))
                    .to(self.out_dtype)
                    .t(),
                    requires_grad=False,
                )
                layer.weight_scale = None
                layer.input_scale = None
                return
            if self.per_token:
                weight_scale = weight_scale.view(-1, 1)
            if use_aiter_bpreshuffle_gemm(weight.shape[0]):
                layer.weight = Parameter(
                    shuffle_weight(weight, (16, 16)).t(), requires_grad=False
                )
                # Explicit layout marker: the per-channel fp8 weight is now
                # preshuffled for gemm_a8w8_bpreshuffle, so a folded per-token
                # (fp8, scale[M, 1]) activation tuple may feed it directly. Read
                # by _is_per_channel_dynamic_fp8 instead of inferring preshuffle
                # from a global capability flag. Set on the aiter preshuffle path
                # regardless of ``per_token`` (which only controls scale layout).
                layer._fp8_weight_preshuffled = True
            else:
                layer.weight = Parameter(weight.t(), requires_grad=False)
            # required by torch.compile to be torch.nn.Parameter
            layer.weight_scale = Parameter(weight_scale, requires_grad=False)

        else:
            raise ValueError(f"Unknown quantization scheme {self.weight_qscheme}")

        # INPUT SCALE
        if self.is_static_input_scheme:
            layer.input_scale = Parameter(layer.input_scale.max(), requires_grad=False)
        else:
            layer.input_scale = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        # Set True in process_weights_after_loading only when the per-channel fp8
        # weight is preshuffled for the per-token bpreshuffle GEMM (aiter path);
        # gates the fused-quant fold in _is_per_channel_dynamic_fp8.
        layer._fp8_weight_preshuffled = False

        # WEIGHT
        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        # WEIGHT SCALE
        if self.weight_qscheme == "per_channel":
            weight_scale = ChannelQuantScaleParameter(
                data=torch.empty((sum(output_partition_sizes)), dtype=torch.float32),
                output_dim=0,
                weight_loader=weight_loader,
            )
        else:
            assert self.weight_qscheme == "per_tensor"
            weight_scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )
            set_weight_attrs(weight_scale, {"needs_scalar_to_array": True})

        # min requirement for fp8 kernels
        weight_scale[:] = torch.finfo(torch.float32).min
        layer.register_parameter("weight_scale", weight_scale)

        # INPUT SCALE
        if self.is_static_input_scheme:
            input_scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )
            input_scale[:] = torch.finfo(torch.float32).min
            set_weight_attrs(input_scale, {"needs_scalar_to_array": True})
            layer.register_parameter("input_scale", input_scale)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Activations must be a plain bf16 tensor: per-channel FP8 (weight_scale
        # [N, 1]) is gated off the aiter fused RMSNorm+quant kernel upstream by
        # _is_block_scale_fp8, so the per-token quant happens in apply_fp8_linear.
        # The one exception is the per-token (fp8, scale [M, 1]) pair that the
        # Qwen3.5 producers send to the gfx950 small-M FP8 GEMM (smallm_fp8_gfx950).
        input_scale = layer.input_scale
        pre_quant_output_dtype = None
        if isinstance(x, tuple) and _use_aiter and smallm_fp8_gemm_enabled():
            # The fused RMSNorm+per-token-quant producer emits (fp8, scale) or
            # (fp8, scale, orig_dtype); the dtype slot, when present, sets the
            # GEMM output dtype (matches the native Fp8LinearMethod contract).
            if len(x) > 2:
                x, input_scale, pre_quant_output_dtype = x
            else:
                x, input_scale = x
            assert (
                self.per_token
                and layer.weight_scale is not None
                and x.dtype == torch.float8_e4m3fn
                and input_scale.dtype == torch.float32
                and input_scale.numel() == x.shape[0]
            ), "quark W8A8 FP8 only accepts a per-token (fp8, scale) tuple"
        assert not isinstance(x, tuple), (
            "quark W8A8 FP8 linear received a pre-quantized tuple; a fused "
            "RMSNorm+quant producer was not gated off by _is_block_scale_fp8 "
            "(per-channel FP8 must fall through to the plain bf16 path)."
        )
        if _is_hip and layer.weight_scale is None:
            # Dequantized at load; weight is [in, out] like the fp8 path's.
            output = torch.matmul(x, layer.weight)
            return output if bias is None else output + bias

        return apply_fp8_linear(
            x,
            layer.weight,
            layer.weight_scale,
            input_scale=input_scale,
            bias=bias,
            cutlass_fp8_supported=self.cutlass_fp8_supported,
            use_per_token_if_dynamic=self.per_token,
            pre_quant_output_dtype=pre_quant_output_dtype,
        )
