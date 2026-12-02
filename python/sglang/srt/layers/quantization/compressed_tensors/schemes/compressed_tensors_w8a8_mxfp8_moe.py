from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.intel_xpu import (
    IntelXpuMoeQuantInfo,
    can_use_xpu_fp8_moe,
)
from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    get_moe_runner_backend,
    get_moe_weight_sizes,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

__all__ = ["CompressedTensorsW8A8MXFp8MoE"]

_is_xpu = is_xpu()
MXFP8_GROUP_SIZE = 32


class CompressedTensorsW8A8MXFp8MoE(CompressedTensorsMoEScheme):
    """Compressed-tensors OCP MXFP8 (group-32 E4M3 weights + uint8 UE8M0 scales) MoE."""

    def __init__(self, weight_quant, input_quant):
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.group_size = MXFP8_GROUP_SIZE
        self.weight_block_size = [1, MXFP8_GROUP_SIZE]

    @classmethod
    def get_min_capability(cls) -> int:
        if _is_xpu:
            return 20
        # CUDA/ROCm MXFP8 MoE kernels require load-time scale swizzling not
        # implemented in this scheme.
        return 999

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del params_dtype
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        if hidden_size % self.group_size != 0:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by "
                f"group_size={self.group_size} for MXFP8 MoE."
            )
        if intermediate_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"intermediate_size_per_partition={intermediate_size_per_partition} "
                f"must be divisible by group_size={self.group_size} for MXFP8 MoE."
            )

        layer.weight_block_size = self.weight_block_size
        w13_up_dim, w2_down_dim, weight_padded = get_moe_weight_sizes(
            intermediate_size_per_partition,
            is_aiter_moe=False,
            is_concat=layer.moe_runner_config.is_gated,
            is_packed=False,
        )
        extra_weight_attrs.update({"weight_padded": weight_padded})

        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_up_dim,
                hidden_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                w2_down_dim,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_up_dim,
                hidden_size // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                w2_down_dim // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.GROUP.value}
        )
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_weight.data, requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(layer.w2_weight.data, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(
            layer.w13_weight_scale.data, requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            layer.w2_weight_scale.data, requires_grad=False
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        del layer
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() or (
            _is_xpu and moe_runner_backend.is_intel_xpu()
        ):
            if _is_xpu and can_use_xpu_fp8_moe(
                moe_runner_config, self.weight_block_size, use_mxfp8=True
            ):
                moe_runner_backend = MoeRunnerBackend.INTEL_XPU
            else:
                moe_runner_backend = MoeRunnerBackend.TRITON

        if moe_runner_backend.is_intel_xpu() or moe_runner_backend.is_triton():
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        else:
            raise ValueError(
                "compressed-tensors MXFP8 MoE supports --moe-runner-backend "
                f"auto, intel_xpu and triton; got {moe_runner_backend.value}."
            )

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            b13=getattr(layer, "w13_weight_bias", None),
            b2=getattr(layer, "w2_weight_bias", None),
            use_fp8_w8a8=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            block_shape=self.weight_block_size,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if self.runner.runner_backend.is_intel_xpu():
            quant_info = IntelXpuMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                b13=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                use_fp8_w8a8=True,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
            )
            return self.runner.run(dispatch_output, quant_info)
        return self.runner.run(dispatch_output, self.get_triton_quant_info(layer))
