# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.utils import route_dropped_experts_to_local
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_xpu

logger = logging.getLogger(__name__)

__all__ = [
    "CompressedTensorsW4A16Mxfp4MoE",
    "XPUCompressedTensorsW4A4Mxfp4MoE",
]

MXFP4_GROUP_SIZE = 32
_is_xpu = is_xpu()

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )


class CompressedTensorsW4A16Mxfp4MoE(CompressedTensorsMoEScheme):
    """Split-expert MXFP4 MoE with BF16 activations on CUDA and Intel XPU.

    Serves a compressed-tensors ``mxfp4-pack-quantized`` checkpoint whose experts
    are stored **split per expert** (``experts.{e}.{gate,up,down}_proj.*``), which
    is a different layout from the fused GPT-OSS mxfp4 that ``Mxfp4MoEMethod``
    and ``Mxfp4MarlinMoEMethod`` handle -- those register ``w13/w2_weight``, so a
    split-expert checkpoint dies on ``KeyError: ...experts.w2_weight_packed``.

    Serves mxfp4a16 and mxfp4 w4a4. Both backends keep activations unquantized.
    If the checkpoint stores static activation scales, they are loaded and
    dropped; dynamic activation quantization has no serialized scale.

    Unlike NVFP4 there is no ``weight_global_scale``: MXFP4's E8M0 scales are
    absolute powers of two, so no outer scale is stored and none is passed to the
    runner. That also means the compressed-tensors reciprocal convention (CT
    stores 1/scale where Marlin wants the scale) does not arise here.

    w13 stays in the checkpoint's native [w1; w3] order, which is what
    silu_and_mul in fused_marlin_moe.py expects. _load_w13 reads
    load_up_proj_weight_first off layer.quant_method rather than off the scheme,
    so that order comes from the flag's default and must not be overridden here.
    """

    # MXFP4 Marlin combines weighted routes without applying an output scale.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, has_input_global_scale: bool = False):
        # True for a w4a4 checkpoint being served weight-only.
        self.has_input_global_scale = has_input_global_scale
        self.group_size = MXFP4_GROUP_SIZE

    @classmethod
    def get_min_capability(cls) -> int:
        # FP4 Marlin is weight-only and needs no FP4 tensor cores.
        return 80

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

        if (
            hidden_size % self.group_size != 0
            or intermediate_size_per_partition % self.group_size != 0
        ):
            raise ValueError(
                f"MXFP4 experts require hidden_size and intermediate_size_per_partition "
                f"to be divisible by {self.group_size}, got {hidden_size} and "
                f"{intermediate_size_per_partition}."
            )
        layer.params_dtype = params_dtype
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.hidden_size = hidden_size

        # Gated experts fuse gate and up into w13; non-gated experts have only up.
        # prepare_moe_mxfp4_layer_for_marlin repacks the same number of shards.
        w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1

        # Two fp4 items are packed per byte along the input dimension.
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // 2,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        group_attrs = dict(extra_weight_attrs)
        group_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value

        # E8M0 exponents arrive as raw uint8 bytes with no float8 dtype attached;
        # _normalize_scale_tensor reinterprets them rather than converting.
        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, group_attrs)

        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, group_attrs)

        if self.has_input_global_scale:
            tensor_attrs = dict(extra_weight_attrs)
            tensor_attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value

            w13_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, w13_num_shards, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_input_global_scale", w13_input_global_scale)
            set_weight_attrs(w13_input_global_scale, tensor_attrs)

            w2_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w2_input_global_scale", w2_input_global_scale)
            set_weight_attrs(w2_input_global_scale, tensor_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        if _is_xpu:
            logger.info_once("Using Intel XPU grouped GEMM for weight-only MXFP4 MoE")
        else:
            self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._drop_input_global_scales(layer)

        if _is_xpu:
            self._prepare_xpu_moe_weights(layer)
            return

        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        # prepare_moe_mxfp4_layer_for_marlin reads `w13/w2_weight`;
        # compressed-tensors uses the `_packed` names.
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w13_weight_packed")
        layer.w2_weight = torch.nn.Parameter(
            layer.w2_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w2_weight_packed")

        # The helper derives its working dtype from `orig_dtype`, falling back to
        # the bias dtype and then bfloat16. A compressed-tensors checkpoint has
        # no bias, so state the activation dtype explicitly rather than relying
        # on that fallback.
        layer.orig_dtype = layer.params_dtype

        # check_moe_marlin_supports_layer is deliberately not called: it tests
        # group_size against the GPTQ/AWQ set and reports on the int4 zero-point
        # parameters this layout does not have. The helper below asserts the
        # group size itself; validate shapes explicitly.
        if layer.hidden_size % 128 != 0:
            raise ValueError(
                f"MXFP4 Marlin MoE requires hidden_size % 128 == 0, got "
                f"{layer.hidden_size}."
            )
        if layer.intermediate_size_per_partition % 64 != 0:
            raise ValueError(
                "MXFP4 Marlin MoE requires intermediate_size_per_partition % 64 "
                f"== 0, got {layer.intermediate_size_per_partition}."
            )

        prepare_moe_mxfp4_layer_for_marlin(layer)

    def _prepare_xpu_moe_weights(self, layer: torch.nn.Module) -> None:
        # Lays the weights out for fused_experts; a build whose kernels read the
        # checkpoint layout returns them as is.
        from sgl_kernel import get_moe_weight_plan, prepare_moe_weights

        weights = (layer.w13_weight_packed.data, layer.w2_weight_packed.data)
        scales = (layer.w13_weight_scale.data, layer.w2_weight_scale.data)
        plan = get_moe_weight_plan(quantization="mxfp4", weights=weights, scales=scales)
        (w13, w2), (w13_scale, w2_scale) = prepare_moe_weights(plan, weights, scales)
        layer.w13_weight_packed.data, layer.w2_weight_packed.data = w13, w2
        layer.w13_weight_scale.data, layer.w2_weight_scale.data = w13_scale, w2_scale

    def _drop_input_global_scales(self, layer: torch.nn.Module) -> None:
        if self.has_input_global_scale:
            delattr(layer, "w13_input_global_scale")
            delattr(layer, "w2_input_global_scale")

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if _is_xpu:
            from sgl_kernel import fused_experts, is_xe3_arch

            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
            from sglang.srt.models.deepseek_common import dsv41_xpu

            topk_weights, topk_ids, _ = dispatch_output.topk_output
            # fused_experts skips the -1 ids of other EP ranks' experts; mapping
            # them to expert 0 makes that expert run every dropped row.
            if not dsv41_xpu.enabled():
                topk_weights, topk_ids = route_dropped_experts_to_local(
                    topk_weights=topk_weights, topk_ids=topk_ids
                )
            gate_up = layer.w13_weight_packed
            down = layer.w2_weight_packed
            if is_xe3_arch():
                gate_up = gate_up.view(torch.int8)
                down = down.view(torch.int8)
            # MXFP4 rows quantized ahead of the experts (XPU prefill-CP MoE):
            # hidden_states then only carries the shape and dtype.
            prequant = (
                {"a_mxfp4": dispatch_output.hidden_states_pre_quant}
                if dispatch_output.hidden_states_pre_quant is not None
                else {}
            )
            return StandardCombineInput(
                hidden_states=fused_experts(
                    dispatch_output.hidden_states,
                    gate_up,
                    down,
                    topk_weights,
                    topk_ids,
                    use_mxfp4_w4a16=True,
                    w1_scale=layer.w13_weight_scale,
                    w2_scale=layer.w2_weight_scale,
                    activation=self.moe_runner_config.activation,
                    # fuse_routed_scaling_factor_in_topk: topk_weights already carry it.
                    routed_scaling_factor=None,
                    swiglu_limit=self.moe_runner_config.swiglu_limit,
                    **prequant,
                )
            )

        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            build_marlin_moe_quant_info,
        )

        return self.runner.run(dispatch_output, build_marlin_moe_quant_info(layer))


class XPUCompressedTensorsW4A4Mxfp4MoE(CompressedTensorsW4A16Mxfp4MoE):
    """Split-expert MXFP4 using the existing Xe3P W4A4 grouped GEMM."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 35

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        if not hasattr(torch.ops.sgl_kernel, "mxfp4_blockwise_scaled_grouped_mm"):
            raise RuntimeError(
                "Intel XPU MXFP4 W4A4 MoE requires a CRI-enabled "
                "sglang-kernel-xpu build with the MXFP4 grouped GEMM."
            )
        if (
            not moe_runner_config.is_gated
            or moe_runner_config.activation != "silu"
            or moe_runner_config.swiglu_limit is not None
            or moe_runner_config.gemm1_alpha is not None
            or moe_runner_config.gemm1_beta is not None
            or moe_runner_config.gemm1_clamp_limit is not None
            or moe_runner_config.apply_router_weight_on_input
            or moe_runner_config.no_combine
        ):
            raise ValueError(
                "Intel XPU MXFP4 W4A4 requires standard gated SiLU, "
                "with routing weights applied to the combined expert outputs."
            )
        self.moe_runner_config = moe_runner_config
        logger.info_once("Using Intel XPU grouped GEMM for native MXFP4 W4A4 MoE")

    def _prepare_xpu_moe_weights(self, layer: torch.nn.Module) -> None:
        # cutlass_fused_experts_mxfp4 reads the checkpoint layout.
        pass

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sgl_kernel import cutlass_fused_experts_mxfp4

        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        hidden_states = dispatch_output.hidden_states
        if hidden_states.shape[0] == 0:
            return StandardCombineInput(hidden_states=hidden_states)
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        topk_weights, topk_ids = route_dropped_experts_to_local(
            topk_weights=topk_weights, topk_ids=topk_ids
        )
        output = cutlass_fused_experts_mxfp4(
            hidden_states.contiguous(),
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_weights,
            topk_ids,
        )
        if self.moe_runner_config.routed_scaling_factor is not None:
            output.mul_(self.moe_runner_config.routed_scaling_factor)
        return StandardCombineInput(hidden_states=output)
