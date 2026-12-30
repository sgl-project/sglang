"""MXFP4 routed-expert MoE method for Ascend 950.

DeepSeek-V4's FP4 expert checkpoint stores block-32 MXFP4 weights with E8M0
scales. This module adapts those checkpoint weights to the shared Ascend MoE
runner and Ascend 950 grouped-matmul kernels.
"""

from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUW4A8MXFP4MoEMethod,
)
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    build_ascend_quant_info,
    create_ascend_moe_runner,
    process_npu_fp4_expert_weights,
)
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.layers.utils.common import set_weight_attrs

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import DispatchOutput

# MXFP4 group size, fixed at 32 by the msmodelslim export format.
MXFP4_BLOCK_SIZE = 32

# DeepGEMM Combine uses a uint32 mask for routed and shared inputs.
_DEEPGEMM_COMBINE_MASK_BITS = 32


def _wrap_mxfp4_scale_weight_loader(weight_loader):
    def load_scale(param, loaded_weight, *args, **kwargs):
        if param.dtype == torch.uint8 and loaded_weight.dtype == torch.float8_e8m0fnu:
            loaded_weight = loaded_weight.view(torch.uint8)
        return weight_loader(param, loaded_weight, *args, **kwargs)

    return load_scale


class NPUW4A8MXFP4FusedMoEMethod(FusedMoEMethodBase):
    """DeepSeek-V4 routed experts on Ascend 950: W4A8 MXFP weights.

    The checkpoint-specific loading remains here while execution is delegated
    to the shared Ascend MoE runner.
    """

    def __init__(self, prefix: str = ""):
        self.prefix = prefix
        # ``None`` selects the full MX dynamic-quant defaults used by the
        # original DeepSeek-V4 path; the shared ModelSlim path keeps its
        # historical explicit ``dst_type`` behavior.
        # TODO: Fuse DeepSeek-V4 W13 GMM + SwiGLU + MXFP8 requant with
        # npu_grouped_matmul_swiglu_quant_v2 once it accepts swiglu_limit.
        # V4 sets swiglu_limit=10.0; the current fused op implements only
        # standard SwiGLU and would skip the required gate/up clamps.
        self.w13_kernel = NPUW4A8MXFP4MoEMethod(
            dynamic_quant_kwargs=None, weight_prefix="w13"
        )
        self.w2_kernel = NPUW4A8MXFP4MoEMethod(
            dynamic_quant_kwargs=None, weight_prefix="w2"
        )
        self.runner = None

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

        # Two FP4 values per stored byte, hence the // 2 on the K dimension.
        w13_weight = torch.nn.Parameter(
            torch.empty(
                (num_experts, 2 * intermediate_size_per_partition, hidden_size // 2),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        w2_weight = torch.nn.Parameter(
            torch.empty(
                (num_experts, hidden_size, intermediate_size_per_partition // 2),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.BLOCK.value
        if weight_loader := scale_attrs.get("weight_loader"):
            scale_attrs["weight_loader"] = _wrap_mxfp4_scale_weight_loader(
                weight_loader
            )
        w13_weight_scale = torch.nn.Parameter(
            torch.zeros(
                (
                    num_experts,
                    2 * intermediate_size_per_partition,
                    hidden_size // MXFP4_BLOCK_SIZE,
                ),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.zeros(
                (
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // MXFP4_BLOCK_SIZE,
                ),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        # Scales ship as raw E8M0 exponent bytes; no ue8m0 requantization here.
        w13_weight_scale.format_ue8m0 = False
        w2_weight_scale.format_ue8m0 = False
        layer.register_parameter("w13_weight_scale_inv", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, scale_attrs)
        layer.register_parameter("w2_weight_scale_inv", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, scale_attrs)

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config):
        from sglang.srt.layers.moe.utils import (
            MoeRunnerBackend,
            get_moe_a2a_backend,
            get_moe_ascend_ops_config,
            get_moe_runner_backend,
        )

        backend = get_moe_runner_backend()
        if backend.is_auto():
            backend = MoeRunnerBackend.ASCEND
        if not backend.is_ascend():
            raise ValueError(
                f"NPU W4A8 MXFP4 requires the Ascend MoE runner, got {backend.value}"
            )

        if (
            get_moe_a2a_backend().is_ascend_ops()
            and get_moe_ascend_ops_config().fused_op_provider == "deepgemm"
        ):
            from inspect import signature

            from deep_gemm.mega import inference

            # Post-scaling needs one extra bit for the shared FFN. At Top-32
            # all bits are taken, so scale in Top-K as on older providers.
            params = signature(inference.fp8_fp4_mega_moe).parameters
            self.fuse_routed_scaling_factor_in_topk = (
                "shared_routed_post_scale" not in params
                or moe_runner_config.top_k == _DEEPGEMM_COMBINE_MASK_BITS
            )
        self.runner = create_ascend_moe_runner(
            layer,
            moe_runner_config,
            w13_kernel=self.w13_kernel,
            w2_kernel=self.w2_kernel,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.hardware_backend.npu.utils import NPUACLFormat
        from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
            AscendOpsDispatcher,
        )

        if layer.w13_weight_scale_inv.data.max() == 0:
            raise RuntimeError(
                f"FP4 expert weight scales are all zero (never loaded) for "
                f"prefix={self.prefix!r}; the checkpoint scale names likely did "
                "not match w13_weight_scale_inv."
            )
        if layer.w2_weight_scale_inv.data.max() == 0:
            raise RuntimeError(
                f"FP4 expert weight scales are all zero (never loaded) for "
                f"prefix={self.prefix!r}; the checkpoint scale names likely did "
                "not match w2_weight_scale_inv."
            )

        dispatcher = getattr(layer, "dispatcher", None)
        if (
            isinstance(dispatcher, AscendOpsDispatcher)
            and dispatcher.fused_experts is not None
        ):
            # DeepGEMM interleaves gate/up weights and scales from checkpoint
            # order and performs its own NZ conversion.
            dispatcher.fused_experts.pack_routed_weights(layer)
            return

        nz_format = NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
        process_npu_fp4_expert_weights(layer, npu_format=nz_format)
        layer.w13_weight_scale_inv = torch.nn.Parameter(
            layer.w13_weight_scale_inv.data, requires_grad=False
        )
        layer.w2_weight_scale_inv = torch.nn.Parameter(
            layer.w2_weight_scale_inv.data, requires_grad=False
        )

        if dispatcher is not None:
            dispatcher.set_quant_config(dict(self.w13_kernel.DISPATCHER_QUANT_CONFIG))

    def apply(self, layer: torch.nn.Module, dispatch_output: "DispatchOutput"):
        if self.runner is None:
            raise RuntimeError("The NPU FP4 MoE runner has not been initialized")

        quant_info = build_ascend_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)
