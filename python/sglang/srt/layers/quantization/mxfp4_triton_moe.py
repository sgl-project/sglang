"""DeepSeek-V4 MXFP4 experts on SM80 with the Triton ``mxfp4_triton_moe`` kernels.

Selected with ``--moe-runner-backend triton_mxfp4``. The experts stay in the
checkpoint's layout (e2m1 bytes, ue8m0 scales per 32 values) with no repacking
or padding. The expert sum is accumulated in fixed point, so a token's output
doesn't depend on the rest of the batch; with ``--enable-deterministic-inference``
the GEMV path for one or two tokens is off too, so it doesn't depend on the
batch size either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import Module

from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput


class Mxfp4TritonMoEMethod(FusedMoEMethodBase):
    """MXFP4 (E8M0 scales) MoE in Triton, batch invariant; SM80 and newer."""

    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, fp8_method, prefix: str):
        self._fp8 = fp8_method
        self.prefix = prefix

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if intermediate_size_per_partition % 32 or hidden_size % 128:
            raise ValueError(
                f"{self.prefix}: Mxfp4TritonMoEMethod needs the intermediate size "
                f"per partition to be a multiple of 32 and the hidden size a "
                f"multiple of 128 (got {intermediate_size_per_partition}, "
                f"{hidden_size})."
            )
        # Checkpoint scales stay in E8M0; the kernels read their bytes.
        self._fp8.create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            fp4_scale_dtype=torch.float8_e8m0fnu,
            **extra_weight_attrs,
        )

    def create_moe_runner(self, layer: Module, moe_runner_config) -> None:
        self.moe_runner_config = moe_runner_config

    def get_moe_runner_backend(self, layer: Module):
        return None

    def process_weights_after_loading(self, layer: Module) -> None:
        from sglang.kernels.ops.quantization.fp4_bytes import fp4_scales_fit

        self._fp8.process_weights_after_loading(layer)
        # The packed BF16 decoder needs every scale code <= 128 (DeepSeek-V4's
        # expert scales are 115..128); otherwise the float32 decoder runs, with
        # the same bits.
        layer.mxfp4_packed_decode = fp4_scales_fit(
            layer.w13_weight_scale_inv
        ) and fp4_scales_fit(layer.w2_weight_scale_inv)

    def apply(self, layer: Module, dispatch_output: DispatchOutput) -> CombineInput:
        from sglang.kernels.ops.moe.mxfp4_triton_moe import mxfp4_triton_moe
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        topk_output = dispatch_output.topk_output
        swiglu_limit = self.moe_runner_config.swiglu_limit
        out = mxfp4_triton_moe(
            dispatch_output.hidden_states,
            layer.w13_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight,
            layer.w2_weight_scale_inv,
            topk_output.topk_weights,
            topk_output.topk_ids,
            layer.num_local_experts,
            swiglu_limit=float("inf") if swiglu_limit is None else swiglu_limit,
            packed=layer.mxfp4_packed_decode,
            batch_invariant=get_exec().deterministic.enable_deterministic_inference,
        )
        return StandardCombineInput(hidden_states=out)
