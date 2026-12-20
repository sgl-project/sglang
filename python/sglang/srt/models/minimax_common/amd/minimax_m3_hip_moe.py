# SPDX-License-Identifier: Apache-2.0
"""The gfx950 MoE layer of minimax_m3: folds the shared expert into the aiter MoE output.
minimax_m3_hip.moe_cls() reaches it lazily, since it subclasses minimax_m3's MiniMaxM3MoE."""

import logging
from contextlib import nullcontext
from typing import Union

import torch

from sglang.kernels.ops.moe.aiter_moe_addend import (
    apply_aiter_moe_addend_patch,
    moe_output_addend,
)
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE, _input_rows
from sglang.srt.runtime_context import get_forward, get_parallel

logger = logging.getLogger(__name__)


class MiniMaxM3MoEGfx950(MiniMaxM3MoE):
    """The MoE layer on gfx950; a gfx950 FFN norm hands it ``(fp8, scale, bf16 norm)``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # aiter's reducing stage2 must fold the addend that forward_normal offers
        apply_aiter_moe_addend_patch()
        self._mxfp4_moe = None

    @torch.no_grad()
    def prepare_mxfp4_moe(self):
        """Pack MX weights before AITER transforms the checkpoint tensors."""
        try:
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            kernels = _require_amd_op("moe.minimax_m31.mxfp4.h6144_i768_e128_top4")
        except ImportError as exc:
            raise ImportError(
                "SGLANG_MINIMAX_M3_AMD_MOE requires amd-kernels with the "
                "mxfp4_h6144_i768_e128_top4 MoE implementation."
            ) from exc

        from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
            QuarkW4A4MXFp4MoE,
        )

        cfg = self.config
        if (
            self.tp_size != 4
            or get_parallel().moe_ep_size != 1
            or get_parallel().attn_tp_size != 4
            or not self.moe_a2a_backend.is_none()
            or not isinstance(getattr(self.experts, "scheme", None), QuarkW4A4MXFp4MoE)
            or self.supports_deferred_finalize
            or self.num_fused_shared_experts
            or self.shared_experts is None
            or cfg.num_experts_per_tok != 4
            or cfg.scoring_func != "sigmoid"
            or self.e_score_correction_bias is None
            or cfg.hidden_act != "swigluoai"
        ):
            raise ValueError(
                "amd-kernels requires M3.1, TP4, top-4 sigmoid and separate shared experts"
            )
        routed = self.experts
        gate = self.shared_experts.gate_up_proj
        down = self.shared_experts.down_proj

        def scale(layer):
            return (
                layer.weight_scale
                if hasattr(layer, "weight_scale")
                else layer.weight_scale_inv
            )

        weights = (
            routed.w13_weight,
            routed.w13_weight_scale,
            routed.w2_weight,
            routed.w2_weight_scale,
            gate.weight,
            scale(gate),
            down.weight,
            scale(down),
        )
        reason = kernels.unsupported_reason(
            *weights,
            swiglu=(
                cfg.swiglu_alpha,
                cfg.swiglu_limit,
                getattr(cfg, "swiglu_beta", 1.0),
            ),
        )
        if reason is not None:
            raise ValueError(f"Unsupported M3.1 MoE weights: {reason}")
        packed = [x.detach().view(torch.uint8) for x in weights]
        if self.layer_id == 3:
            logger.info("M3.1 routed gate weights before packing: %s", self.gate.weight.dtype)
        shared = kernels.SharedWeights.from_row_major(*packed[4:])
        self._mxfp4_weights = kernels.MoeWeights.from_row_major(
            self.gate.weight.detach().float(),
            self.e_score_correction_bias.detach(),
            *packed[:4],
            shared=shared,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        # Keep the expert parameters registered and their loaders intact. Only
        # one layout fits in the serving budget. The view has the loader shape,
        # while amd-kernels reads the same storage with its own tile dimensions.
        w = self._mxfp4_weights
        for param, data in zip(weights[:4], (w.w13, w.w13_scale, w.w2, w.w2_scale)):
            param.data = data.view(param.dtype).view_as(param)
        routed._amd_kernels_mxfp4 = True
        kernels.warm_up_mxfp4_moe(w)
        self._mxfp4_moe = kernels.mxfp4_moe
        logger.info("M3.1 layer %s uses amd-kernels MXFP4 MoE", self.layer_id)

    def forward_normal(
        self, hidden_states: torch.Tensor
    ) -> Union[torch.Tensor, MoeDeferredFinalize]:
        shared_input = hidden_states
        if isinstance(hidden_states, tuple):
            # (fp8, scale) for the shared expert, the bf16 norm for router and experts
            shared_input, hidden_states = hidden_states[:2], hidden_states[2]
        defer_finalize = get_forward().defer_moe_finalize
        if self._mxfp4_moe is not None:
            if hidden_states.shape[0] == 0:
                return hidden_states
            if defer_finalize or hidden_states.dtype != torch.bfloat16:
                raise ValueError(
                    "M3.1 amd-kernels MoE requires BF16 and immediate finalization"
                )
            return self._mxfp4_moe(hidden_states.contiguous(), self._mxfp4_weights)
        if hidden_states.shape[0] > 0:
            # the alt-stream overlap of the parent is CUDA-only (alt_stream is None on ROCm)
            shared_output = self._forward_shared_experts(shared_input)
            # dynamo cannot trace the context-variable handoff
            fold_shared = (
                shared_output is not None
                and not defer_finalize
                and not torch.compiler.is_compiling()
            )
            with (
                moe_output_addend(shared_output) if fold_shared else nullcontext()
            ) as addend:
                final_hidden_states = self._forward_router_experts(
                    hidden_states, defer_finalize=defer_finalize
                )
            if addend is not None and addend.consumed:
                shared_output = None
        else:
            shared_output = None
            topk_output = self.topk.empty_topk_output(hidden_states.device)
            final_hidden_states = self.experts(hidden_states, topk_output)

        if defer_finalize:
            from sglang.srt.layers.moe.utils import sum_post_experts_output

            return MoeDeferredFinalize.from_flashinfer(
                final_hidden_states,
                gated_shared_output=shared_output,
                m=hidden_states.shape[0],
                reduce=sum_post_experts_output,
            )
        if shared_output is not None:
            final_hidden_states = final_hidden_states + shared_output
        return final_hidden_states

    def _forward_shared_experts(self, hidden_states):
        if _input_rows(hidden_states) > 0 and self.num_fused_shared_experts == 0:
            return self.shared_experts(hidden_states)
        return None
