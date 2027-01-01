"""W4AFP8 MoE scheme: INT4 group-quantized weights + 8-bit dynamic activations.

Loads INT4 weights from compressed-tensors pack-quantized format,
converts to CUTLASS W4A8 layout, and runs CUTLASS grouped GEMM
with dynamic FP8 activation quantization.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from compressed_tensors import CompressionFormat

from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.quantization.w4afp8 import interleave_scales
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsW4AFP8MoE"]


def _unpack_repack_int32_to_cutlass_int8(
    weight_packed: torch.Tensor, num_bits: int
) -> torch.Tensor:
    """Convert compressed-tensors pack_to_int32 format to CUTLASS int8-packed format.

    pack_to_int32 stores 8 unsigned-offset int4 values per int32.
    CUTLASS expects pairs of signed int4 values packed into int8
    (low nibble = even index, high nibble = odd index, two's complement).

    Args:
        weight_packed: [E, N, K // pack_factor] int32  (pack_factor = 32 // num_bits)
        num_bits: quantization bit width (e.g. 4)

    Returns:
        [E, N, K // 2] int8 in CUTLASS layout
    """
    pack_factor = 32 // num_bits
    mask = (1 << num_bits) - 1
    offset = 1 << (num_bits - 1)
    pair_factor = pack_factor // 2

    # Repack directly into CUTLASS int8 without materializing full unpacked int32.
    # This reduces peak memory from O(pack_factor) large int32 buffers to O(1) temporaries.
    out = torch.empty(
        (*weight_packed.shape[:-1], weight_packed.shape[-1], pair_factor),
        dtype=torch.int8,
        device=weight_packed.device,
    )
    for pair_idx in range(pair_factor):
        low_shift = num_bits * (2 * pair_idx)
        high_shift = low_shift + num_bits

        low_nibbles = ((weight_packed >> low_shift) & mask) - offset
        high_nibbles = ((weight_packed >> high_shift) & mask) - offset
        out[..., pair_idx] = ((high_nibbles << 4) | (low_nibbles & 0x0F)).to(torch.int8)

    return out.flatten(-2).contiguous()


class CompressedTensorsW4AFP8MoE(CompressedTensorsMoEScheme):
    """W4AFP8 MoE: INT4 weights (pack-quantized) + dynamic per-token 8-bit activations.

    Uses CUTLASS W4A8 grouped GEMM on Hopper (SM90), and falls back to the
    Triton W4A16 MoE runner on non-SM90 devices (e.g. Blackwell SM100/SM103
    where Hopper WGMMA is unavailable) or when ``--moe-runner-backend triton``
    is requested.
    """

    def __init__(
        self,
        quant_config: CompressedTensorsConfig,
        weight_quant,
        input_quant,
        scheme_format: str | None = None,
    ):
        self.quant_config = quant_config
        self.num_bits = weight_quant.num_bits
        self.packed_factor = 32 // self.num_bits
        self.group_size = weight_quant.group_size
        if self.group_size != 128:
            raise ValueError(
                f"CUTLASS W4AFP8 MoE requires group_size=128, got {self.group_size}"
            )
        self.weight_quant = weight_quant
        self.input_quant = input_quant

        if not weight_quant.symmetric:
            raise ValueError("W4AFP8MoE only supports symmetric weight quantization")
        if weight_quant.actorder in ("group", "dynamic"):
            raise ValueError("W4AFP8MoE does not support weight_g_idx")

        effective_format = scheme_format or self.quant_config.quant_format
        allowed_formats = (
            (CompressionFormat.pack_quantized.value,)
            if scheme_format is not None
            else (CompressionFormat.pack_quantized.value, "mixed-precision")
        )
        if effective_format not in allowed_formats:
            raise ValueError(
                f"W4AFP8MoE requires pack-quantized format, got {effective_format!r}"
            )

    @staticmethod
    def _use_cutlass_w4a8() -> bool:
        return get_platform().is_sm90 and not get_moe_runner_backend().is_triton()

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported
        from sglang.srt.layers.moe.utils import get_moe_runner_backend

        if get_moe_runner_backend().is_flashinfer_cutlass():
            raise ValueError(
                "FlashInfer W4AFP8 supports native w4afp8 checkpoints with static "
                "activation scales, not compressed-tensors W4AFP8. "
                "Use --moe-runner-backend cutlass for this checkpoint."
            )

        if (
            hidden_size % self.group_size != 0
            or intermediate_size_per_partition % self.group_size != 0
        ):
            raise ValueError(
                f"W4AFP8MoE requires hidden_size ({hidden_size}) and "
                f"intermediate_size_per_partition ({intermediate_size_per_partition}) "
                f"to be divisible by group_size ({self.group_size}). "
                f"For TP8 when moe_intermediate_size / tp_size is unaligned, "
                f"set --ep-size 2 (or higher aligned EP) so intermediate_size_per_partition "
                f"is a multiple of {self.group_size}."
            )

        layer.params_dtype = params_dtype

        # Weights in checkpoint (non-transposed) layout: [E, N, K // pack_factor]
        # This matches the pack-quantized checkpoint format directly.
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.packed_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.packed_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # Scales: [E, N, K // group_size]
        num_groups_w13 = hidden_size // self.group_size
        num_groups_w2 = intermediate_size_per_partition // self.group_size

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.GROUP.value}
        )

        w13_scale = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                2 * intermediate_size_per_partition,
                num_groups_w13,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_scale)
        set_weight_attrs(w13_scale, extra_weight_attrs)

        w2_scale = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                hidden_size,
                num_groups_w2,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_scale)
        set_weight_attrs(w2_scale, extra_weight_attrs)

        # Placeholder params to accept checkpoint tensors that we don't use.
        # Without these, the weight loader warns "not found in params_dict".
        for name, shape in [
            ("w13_weight_shape", (num_experts, 2)),
            ("w2_weight_shape", (num_experts, 2)),
        ]:
            p = torch.nn.Parameter(
                torch.empty(shape, dtype=torch.int32), requires_grad=False
            )
            layer.register_parameter(name, p)
            set_weight_attrs(p, extra_weight_attrs)

        self._init_cutlass_buffers(
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            layer.w13_weight_packed.device,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Convert pack-quantized INT32 weights to CUTLASS INT8-packed format.

        Unpacks weights from compressed-tensors pack_to_int32 format and repacks
        into CUTLASS int8 layout, then interleaves scales.
          INT32 [E, N, K//8] → unpack signed int4 → repack INT8 [E, N, K//2]
          Scales [E, N, K//gs] → interleaved bfloat16
        """
        if getattr(layer, "is_w4afp8_converted", False):
            return

        if not self._use_cutlass_w4a8():
            scale_dtype = getattr(layer, "params_dtype", torch.bfloat16)
            w13 = layer.w13_weight_packed.data.contiguous().view(torch.uint8)
            w2 = layer.w2_weight_packed.data.contiguous().view(torch.uint8)
            layer.w13_weight_packed = torch.nn.Parameter(w13, requires_grad=False)
            layer.w2_weight_packed = torch.nn.Parameter(w2, requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(
                layer.w13_weight_scale.data.to(scale_dtype).contiguous(),
                requires_grad=False,
            )
            layer.w2_weight_scale = torch.nn.Parameter(
                layer.w2_weight_scale.data.to(scale_dtype).contiguous(),
                requires_grad=False,
            )
            layer.is_w4afp8_converted = True
            return

        dtype = torch.bfloat16

        # TODO: currently only support per tensor quant.
        layer.a13_scale = None
        layer.a2_scale = None

        w13 = _unpack_repack_int32_to_cutlass_int8(
            layer.w13_weight_packed.data, self.num_bits
        )
        layer.w13_weight_packed = torch.nn.Parameter(w13, requires_grad=False)

        w2 = _unpack_repack_int32_to_cutlass_int8(
            layer.w2_weight_packed.data, self.num_bits
        )
        layer.w2_weight_packed = torch.nn.Parameter(w2, requires_grad=False)

        w13_weight_scale = layer.w13_weight_scale.to(dtype)
        w13_weight_scale = interleave_scales(w13_weight_scale)
        layer.w13_weight_scale = torch.nn.Parameter(
            w13_weight_scale, requires_grad=False
        )

        w2_weight_scale = layer.w2_weight_scale.to(dtype)
        w2_weight_scale = interleave_scales(w2_weight_scale)
        layer.w2_weight_scale = torch.nn.Parameter(w2_weight_scale, requires_grad=False)

        layer.is_w4afp8_converted = True

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        if not self._use_cutlass_w4a8():
            logger.info_once(
                "Serving compressed-tensors W4AFP8 MoE via Triton W4A16 MoE "
                "(CUTLASS W4A8 grouped GEMM is SM90 Hopper-only)."
            )
            self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)

    def get_triton_quant_info(self, layer: torch.nn.Module):
        from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo

        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            use_int4_w4a16=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            block_shape=[0, self.group_size],
        )

    def _init_cutlass_buffers(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        device: torch.device,
    ):
        """Pre-allocate stride and workspace tensors for CUTLASS grouped GEMM."""
        self.a_strides1 = torch.full(
            (num_experts, 3), hidden_size, device=device, dtype=torch.int64
        )
        self.c_strides1 = torch.full(
            (num_experts, 3),
            2 * intermediate_size,
            device=device,
            dtype=torch.int64,
        )
        self.a_strides2 = torch.full(
            (num_experts, 3), intermediate_size, device=device, dtype=torch.int64
        )
        self.c_strides2 = torch.full(
            (num_experts, 3), hidden_size, device=device, dtype=torch.int64
        )
        self.b_strides1 = self.a_strides1
        self.s_strides13 = self.c_strides1
        self.b_strides2 = self.a_strides2
        self.s_strides2 = self.c_strides2

        self.expert_offsets = torch.empty(
            num_experts + 1, dtype=torch.int32, device=device
        )
        self.problem_sizes1 = torch.empty(
            (num_experts, 3), dtype=torch.int32, device=device
        )
        self.problem_sizes2 = torch.empty(
            (num_experts, 3), dtype=torch.int32, device=device
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        """Run the forward pass for W4AFP8 MoE."""
        return self.apply_weights(layer, dispatch_output)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if self.runner is not None:
            return self.runner.run(dispatch_output, self.get_triton_quant_info(layer))

        from sglang.srt.layers.moe.cutlass_w4a8_moe import cutlass_w4a8_moe
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        if self.moe_runner_config.activation != "silu":
            raise ValueError(
                "CUTLASS W4AFP8 MoE only supports SiLU activation, got "
                f"{self.moe_runner_config.activation!r}."
            )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # TODO: currently, group_size is hardcoded to 128 in the cutlass_w4a8_moe kernel.
        output = cutlass_w4a8_moe(
            x,
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_weights,
            topk_ids,
            self.a_strides1,
            self.b_strides1,
            self.c_strides1,
            self.a_strides2,
            self.b_strides2,
            self.c_strides2,
            self.s_strides13,
            self.s_strides2,
            self.expert_offsets,
            self.problem_sizes1,
            self.problem_sizes2,
            layer.a13_scale,
            layer.a2_scale,
            routed_scaling_factor=self.moe_runner_config.routed_scaling_factor or 1.0,
            swiglu_limit=self.moe_runner_config.swiglu_limit,
        )
        return StandardCombineInput(hidden_states=output)
