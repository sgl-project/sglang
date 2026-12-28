"""Packed NVFP4 routed experts for Muse Spark, on public SGLang + FlashInfer.

Muse applies an RMSNorm to each expert's output *before* the top-k weighted sum.
The fused TRT-LLM MoE kernel folds GEMM2 and that combine together, so the norm
has nowhere to go. We therefore ask the kernel for its un-combined output
(``do_finalize=False``) and run a CuTeDSL unpermute -> norm -> weighted-sum
implementation built on public CUDA Python and CUTLASS APIs.

Weight allocation and scale processing come from the public ModelOpt quant
method, with Muse's gated TRT-LLM alignment substituted through an instance
hook; the GEMMs come from public FlashInfer. The Torch finalize below remains
as the no-post-norm fallback and reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Optional

import torch
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
    fused_norm_fp4_quant,
    fused_norm_fp4_quant_static,
)
from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
from sglang.kernels.ops.moe.muse_spark_nvfp4_w4a16_moe import (
    DG_MIN,
    SP_MIN,
)
from sglang.kernels.ops.moe.muse_spark_nvfp4_w4a16_moe import (
    is_supported as fused_w4a16_supported,
)
from sglang.kernels.ops.moe.muse_spark_nvfp4_w4a16_moe import (
    nvfp4_w4a16_moe_sp,
    nvfp4_w4a16_moe_with_post_norm,
    sp_dynamic_guest_ids,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.distributed import moe_tensor_model_parallel_all_reduce
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xRMSNorm,
    refill_cached,
)
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import _worker_device_capability
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from flashinfer.fused_moe import (
        TrtllmMoERoutingMetadata,
        TrtllmMoERoutingMetadataSlot,
    )

    from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
        FinalizePushWorkspace,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

# 1 / (fp8_e4m3_max * 6)
_NVFP4_PER_TOKEN_SCALE_INV = 1.0 / (448.0 * 6.0)

_MARLIN_SHAPE_ALIGNMENT = 64
_MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
# Below MIN the localized TRT-LLM MoE's domain fork/join cancels the local
# weight reads; above MAX compute dominates (flashinfer_prims_ts runs every
# call partitioned).
_LOCALIZED_TRTLLM_MOE_MIN_TOKENS = 16
_LOCALIZED_TRTLLM_MOE_MAX_TOKENS = 512

# Measured range: decode up to c = 128 with 8 draft tokens.
_ROUTING_METADATA_MAX_TOKENS = 1024
# Smallest token count from which routing on the router stream was measured to beat the fused
# routing, per (compute capability, TP size); unlisted configurations keep the fused routing.
_ROUTING_METADATA_MIN_TOKENS: dict[tuple[tuple[int, int], int], int] = {
    ((10, 3), 4): 8,
    ((10, 3), 8): 8,
    ((10, 7), 4): 8,
    ((10, 7), 8): 8,
}
# Graph-stable routing metadata per token count and tile, shared by all layers: layers run in
# order on both streams, so a populate never overwrites metadata a previous layer still reads.
_routing_metadata: dict[tuple, TrtllmMoERoutingMetadata] = {}


class _DirectDispatcher:
    """Stand-in for a FusedMoE token dispatcher.

    ``process_weights_after_loading`` hands the activation scales to
    ``layer.dispatcher`` so an all-to-all backend can quantize before dispatch.
    We invoke the kernel directly on a single node, so there is nothing to
    configure -- the scales are read straight off the layer in ``forward``.
    """

    local_expert_mapping = None

    def set_quant_config(self, quant_config: dict) -> None:
        self.quant_config = quant_config


class MuseSpark1xFp4Experts(nn.Module):
    """Routed experts held as packed NVFP4 and executed by the TRT-LLM kernel.

    Weight *preparation* is delegated to the public ModelOpt method with Muse's
    gated aligner; only the forward is hand-written, because of the
    post-expert norm.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        num_local_experts: int,
        local_expert_offset: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        quant_config: QuantizationConfig,
        params_dtype: Optional[torch.dtype] = None,
        expert_tp_size: int = 1,
    ) -> None:
        super().__init__()
        # create_weights sizes the activation scales from ``num_experts``, so it
        # must be the LOCAL count; the kernel separately wants the global count.
        self.num_experts = num_local_experts
        self.global_num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size
        self.top_k = top_k
        self.expert_tp_size = expert_tp_size
        self.params_dtype = params_dtype or torch.get_default_dtype()
        self.quant_config = quant_config
        self.quant_method = MuseSparkNvFp4FusedMoEMethod(quant_config)
        self.moe_runner_backend = self.quant_method.get_moe_runner_backend(self)
        # SwiGLU, and no routed_scaling here -- Muse folds its route_scale into
        # the topk weights before they reach us.
        self.moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            runner_backend=self.moe_runner_backend,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            top_k=top_k,
            num_fused_shared_experts=0,
            params_dtype=self.params_dtype,
            routing_method_type=1,
            activation="silu",
            is_gated=True,
            routed_scaling_factor=1.0,
            inplace=False,
        )
        self.dispatcher = _DirectDispatcher()

        capability = _worker_device_capability() if is_cuda() else None
        self.use_marlin = self.moe_runner_backend.is_marlin()
        self._sm_major = capability[0] if capability is not None else 0
        if self.use_marlin:
            assert hidden_size % _MARLIN_SHAPE_ALIGNMENT == 0, (
                f"NVFP4 Marlin MoE needs expert hidden_size divisible by "
                f"{_MARLIN_SHAPE_ALIGNMENT}, got {hidden_size}. Gated NVFP4 Marlin "
                "preparation asserts on the unpadded shape instead of padding."
            )
            assert intermediate_size % _MARLIN_SHAPE_ALIGNMENT == 0, (
                f"NVFP4 Marlin MoE needs moe_intermediate_size divisible by "
                f"{_MARLIN_SHAPE_ALIGNMENT}, got {intermediate_size}. Gated NVFP4 "
                "Marlin preparation asserts on the unpadded shape instead of "
                "padding."
            )
        from sglang.srt.layers.muse_spark.fused.glue import hopper_kernels_enabled

        # Why these experts cannot run the fused W4A16 kernels, or None.
        self.fused_w4a16_blocker: Optional[str] = None
        if not self.use_marlin:
            self.fused_w4a16_blocker = "the MoE runner is not Marlin"
        elif self.params_dtype != torch.bfloat16:
            self.fused_w4a16_blocker = "the activations are not BF16"
        elif num_local_experts == num_experts:
            self.fused_w4a16_blocker = "the experts are not expert-parallel"
        elif expert_tp_size != 1:
            self.fused_w4a16_blocker = "the experts are tensor-parallel"
        elif not hopper_kernels_enabled():
            self.fused_w4a16_blocker = "SGLANG_MUSE_SPARK_HOPPER_KERNELS is off"
        elif not fused_w4a16_supported(
            hidden_size, intermediate_size, num_local_experts, top_k
        ):
            self.fused_w4a16_blocker = (
                f"hidden {hidden_size}, intermediate {intermediate_size}, "
                f"{num_local_experts} local experts and top-k {top_k} on this device "
                "are not the tuned SM90 shape (4096, 4096, 32 experts, top-k 8)"
            )
        self.use_fused_w4a16 = self.fused_w4a16_blocker is None
        self.dynamic_guest_setup = self.dynamic_guests = None
        self._megamoe_weights_built = False

        # post_expert_norm is unknown until set_post_expert_norm; start with the
        # OSS default (standard, eps=1e-8) and rebuild when the real module arrives.
        self._post_expert_norm: Optional[nn.Module] = None
        self._post_expert_norm_eps = 1e-8
        self._post_expert_norm_weight_first = True
        self._fused_finalize_op = (
            None
            if self.use_marlin
            else FusedPostExpertNormWeightedSumTRTLLM(
                topk=top_k, hidden_dim=hidden_size, eps=1e-8, weight_first=False
            )
        )
        self.register_buffer("_post_expert_norm_weight", None, persistent=False)
        self._post_expert_norm_weight_f32: Optional[torch.Tensor] = None

        expert_map = None
        if num_local_experts != num_experts:
            start = local_expert_offset
            expert_map = torch.full((num_experts,), -1, dtype=torch.int32)
            expert_map[start : start + num_local_experts] = torch.arange(
                num_local_experts, dtype=torch.int32
            )
        self.register_buffer("_expert_map", expert_map, persistent=False)

        # prims_ts reads the same TRT-LLM weight layout.
        self.use_prims_ts = self.moe_runner_backend.is_flashinfer_prims_ts()
        self.localized_moe_weights: Optional[list[dict]] = None
        self.localized_moe_streams = None
        self.localized_moe_sm_count: Optional[int] = None
        self.prims_ts_shards = None
        self.prims_ts_resources = None
        if self.use_prims_ts and capability not in ((10, 0), (10, 3), (10, 7)):
            raise ValueError(
                "--moe-runner-backend flashinfer_prims_ts needs an SM100, SM103 or "
                f"SM107 device, got {capability}."
            )
        if (
            not self.use_marlin
            and not self.use_prims_ts
            and not self.quant_method.enable_flashinfer_trtllm_moe
        ):
            raise ValueError(
                "Packed NVFP4 experts need the FlashInfer TRT-LLM MoE backend, "
                "which prepares the shuffled FP4 weights this forward reads, or "
                "Marlin. Launch with --moe-runner-backend flashinfer_trtllm or "
                "flashinfer_prims_ts on SM100-family GPUs, or marlin."
            )
        self.quant_method.create_weights(
            layer=self,
            num_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=self.params_dtype,
            extra_weight_attrs={},
        )
        if self.use_marlin:
            self.w13_blockscale_swizzled = None
            self.w2_blockscale_swizzled = None

    @torch.no_grad()
    def set_post_expert_norm(self, post_expert_norm: Optional[nn.Module]) -> None:
        """Cache the effective weight and norm form for the fused finalize.

        Which form applies is selected by ``use_ffn_learnable_scales`` in the
        model config (see ``models/muse_spark.py``): ``True`` selects
        ``MuseSpark1xRMSNormWithInputScale`` (weight-first,
        ``rms_norm(weight*x)``), ``False`` selects ``MuseSpark1xRMSNorm``
        (standard, ``rms_norm(x) * weight``). The released checkpoint sets
        ``True``, so deriving the form here is robustness rather than a
        behaviour change for it; a ``False`` export would previously have been
        mis-scaled by the hardcoded weight-first form.

        ``post_expert_norm`` is *not* registered as a submodule — it already
        belongs to the parent block, so registering it here would duplicate its
        weight in ``state_dict`` and create a reference cycle.
        """
        if post_expert_norm is None:
            # Bypass nn.Module.__setattr__ so None (and later the module) are
            # not treated as submodules.
            object.__setattr__(self, "_post_expert_norm", None)
            self._post_expert_norm_weight = None
            return
        # Lazy import to avoid circular import at module load.
        from sglang.srt.layers.muse_spark.muse_spark_layers import (
            MuseSpark1xRMSNormWithInputScale,
        )

        weight = post_expert_norm._get_effective_weight()
        if weight is None:
            weight = torch.ones(
                self.hidden_size,
                dtype=torch.bfloat16,
                device=self.gate_up_proj.device,
            )
        object.__setattr__(self, "_post_expert_norm", post_expert_norm)
        # In place on a reload: captured graphs keep the first build's addresses.
        self._post_expert_norm_weight = refill_cached(
            self._post_expert_norm_weight, weight.detach().to(torch.bfloat16)
        )
        eps = float(getattr(post_expert_norm, "eps", 1e-8))
        weight_first = isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale)
        self._post_expert_norm_eps = eps
        self._post_expert_norm_weight_first = weight_first
        # Rebuild the fused op with the correct eps/weight_first; the old
        # op (wrong form) is discarded so it cannot silently mis-scale.
        if self._fused_finalize_op is not None and (
            self._fused_finalize_op.eps != eps
            or self._fused_finalize_op.weight_first != weight_first
        ):
            self._fused_finalize_op = FusedPostExpertNormWeightedSumTRTLLM(
                topk=self.top_k,
                hidden_dim=self.hidden_size,
                eps=eps,
                weight_first=weight_first,
            )
        if self.use_fused_w4a16:
            self._post_expert_norm_weight_f32 = refill_cached(
                self._post_expert_norm_weight_f32,
                self._post_expert_norm_weight.float(),
            )

    def relocate_local_experts(self, stacks: Mapping[str, torch.Tensor]) -> None:
        """Move named expert tensors (weights or ``*_weight_scale``) onto the
        leading ``num_local_experts`` rows of caller-owned stacks, keeping values.
        Call before CUDA graph capture: captured graphs keep the old addresses."""
        relocate_local_expert_parameters(self, stacks)

    def pre_norm_weight(self, pre_expert_norm: nn.Module) -> Optional[torch.Tensor]:
        """Public for plugins; the BF16 weight the fused norm + FP4 quantization reads."""
        return self._pre_norm_weight(pre_expert_norm)

    def _pre_norm_weight(self, pre_expert_norm: nn.Module) -> Optional[torch.Tensor]:
        weight = pre_expert_norm._get_effective_weight()
        cached = getattr(self, "_pre_norm_weight_cache", (None, None))
        if cached[0] is not weight:
            cached = (
                weight,
                None if weight is None else weight.to(torch.bfloat16).contiguous(),
            )
            self._pre_norm_weight_cache = cached
        return cached[1]

    def forward_dispatched(
        self,
        dispatch_output: FlashinferDispatchOutput,
        post_expert_norm: Optional[nn.Module],
    ) -> FlashinferCombineInput:
        """Run expert-owned SP rows and build the BF16 A2A combine payload."""
        if self.use_marlin:
            raise ValueError(
                "Muse Spark sequence-parallel prefill dispatches the routed "
                "experts through the TRT-LLM FP4 MoE runner, which needs a "
                f"Blackwell (SM100+) device; this device reports SM{self._sm_major}x "
                "and resolved the Marlin W4A16 backend. Launch without "
                "sequence-parallel prefill on SM80-SM90."
            )
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
            FlashInferTrtllmFp4MoeQuantInfo,
            flashinfer_trtllm_deferred_finalize_context,
            fused_experts_none_to_flashinfer_trtllm_fp4,
        )
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferCombineInput,
        )

        quant_info = FlashInferTrtllmFp4MoeQuantInfo(
            w13_weight=self.gate_up_proj,
            w2_weight=self.down_proj,
            w13_weight_scale=self.gate_up_proj_weight_scale,
            w2_weight_scale=self.down_proj_weight_scale,
            g1_scale_c=self.g1_scale_c,
            g1_alphas=self.g1_alphas,
            g2_alphas=self.g2_alphas,
            w13_input_scale_quant=self.w13_input_scale_quant,
            global_num_experts=self.global_num_experts,
            local_expert_offset=self.local_expert_offset,
            local_num_experts=self.num_local_experts,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            routing_method_type=1,
            use_per_token_activation=self.quant_config.use_per_token_activation,
            gemm1_alpha=getattr(self, "gemm1_alpha", None),
            gemm1_beta=getattr(self, "gemm1_beta", None),
            gemm1_clamp_limit=getattr(self, "gemm1_clamp_limit", None),
        )
        with flashinfer_trtllm_deferred_finalize_context():
            runner_output = fused_experts_none_to_flashinfer_trtllm_fp4(
                dispatch_output,
                quant_info,
                self.moe_runner_config,
                use_routed_topk=True,
            )
        deferred_output = runner_output.hidden_states
        if not isinstance(deferred_output, FlashInferTrtllmDeferredFinalizeOutput):
            raise TypeError(
                "Muse Spark SP prefill requires deferred TRTLLM FP4 output, got "
                f"{type(deferred_output).__name__}."
            )
        combine_payload = self._finalize_deferred_output(
            deferred_output,
            num_tokens=dispatch_output.hidden_states.shape[0],
            post_expert_norm=post_expert_norm,
            out_dtype=torch.bfloat16,
        )
        return FlashinferCombineInput(combine_payload)

    def finalize_deferred_output(
        self,
        deferred_output,
        *,
        num_tokens: int,
        post_expert_norm: Optional[nn.Module],
        out_dtype: torch.dtype,
        ar_workspace: FinalizePushWorkspace | None = None,
    ) -> torch.Tensor:
        """Public for plugins; fused with the TP all-reduce when ``ar_workspace`` is set."""
        return self._finalize_deferred_output(
            deferred_output,
            num_tokens=num_tokens,
            post_expert_norm=post_expert_norm,
            out_dtype=out_dtype,
            ar_workspace=ar_workspace,
        )

    def _finalize_deferred_output(
        self,
        deferred_output,
        *,
        num_tokens: int,
        post_expert_norm: Optional[nn.Module],
        out_dtype: torch.dtype,
        ar_workspace: FinalizePushWorkspace | None = None,
    ) -> torch.Tensor:
        use_fused = (
            self._post_expert_norm is not None
            and self._post_expert_norm is post_expert_norm
            and self._post_expert_norm_weight is not None
        )
        if not use_fused and post_expert_norm is not None:
            self.set_post_expert_norm(post_expert_norm)
            use_fused = self._post_expert_norm_weight is not None

        if not use_fused or post_expert_norm is None:
            output = finalize_with_post_expert_norm(
                gemm2_out=deferred_output.gemm2_out,
                expert_weights=deferred_output.expert_weights,
                expanded_idx_to_permuted_idx=(
                    deferred_output.expanded_idx_to_permuted_idx
                ),
                num_tokens=num_tokens,
                hidden_size=self.hidden_size,
                top_k=deferred_output.top_k,
                post_expert_norm=post_expert_norm,
                out_dtype=out_dtype,
            )

            if ar_workspace is not None:
                torch.distributed.all_reduce(output, group=ar_workspace.group)
            return output

        output = torch.empty(
            num_tokens,
            self.hidden_size,
            dtype=torch.bfloat16,
            device=deferred_output.gemm2_out.device,
        )
        self._fused_finalize_op(
            gemm2_output=deferred_output.gemm2_out,
            expert_weights=deferred_output.expert_weights,
            expanded_idx_to_permuted_idx=(deferred_output.expanded_idx_to_permuted_idx),
            rms_norm_weight=self._post_expert_norm_weight,
            output=output,
            ar_workspace=ar_workspace,
        )
        return output.to(out_dtype)

    def _marlin_expert_outputs(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project local routes; finalization skips undefined inactive slots."""
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _map_topk_ids_to_local_experts,
        )
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        hidden_states = hidden_states.contiguous()
        num_tokens, size_k = hidden_states.shape
        topk = topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        gemm1_n = 2 * size_n
        expert_map = self._expert_map

        local_topk_ids = topk_ids.to(torch.int32)
        if expert_map is not None:
            local_topk_ids = _map_topk_ids_to_local_experts(local_topk_ids, expert_map)
        local_topk_ids = local_topk_ids.contiguous()
        topk_weights = topk_scores.to(torch.float32).contiguous()

        for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
            if num_tokens * topk / self.num_local_experts / block_size_m < 0.9:
                break

        if num_tokens == 1 and topk <= 32 and expert_map is None:
            from sglang.kernels.ops.moe.moe_align_single_token import (
                moe_align_single_token,
            )

            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_single_token(
                    local_topk_ids, block_size_m, return_inactive_prefix_count=True
                )
            )
        else:
            align_num_experts = (
                self.global_num_experts
                if expert_map is not None
                else self.num_local_experts
            )
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                local_topk_ids,
                block_size_m,
                align_num_experts,
                return_inactive_prefix_count=expert_map is None,
            )

        # Both aligners emit ascending block IDs with inactive blocks first;
        # no expert remapping occurs after this ordering is established.
        workspace = marlin_make_workspace(hidden_states.device, max_blocks_per_sm=4)
        cache2 = torch.empty(
            (num_tokens * topk, size_n),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        cache13 = torch.empty(
            (num_tokens * topk * max(gemm1_n, size_k),),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        cache1 = cache13[: num_tokens * topk * gemm1_n].view(-1, gemm1_n)
        cache3 = cache13[: num_tokens * topk * size_k].view(-1, size_k)

        cache1 = moe_wna16_marlin_gemm(
            hidden_states,
            cache1,
            self.w13_weight,
            None,
            self.w13_weight_scale,
            self.w13_weight_scale_2,
            None,
            None,
            None,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights,
            moe_block_size=block_size_m,
            top_k=topk,
            mul_topk_weights=False,
            is_ep=expert_map is not None,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=num_tokens,
            size_n=gemm1_n,
            size_k=size_k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=expert_map is None,
        )
        silu_and_mul(
            cache1.view(-1, gemm1_n),
            cache2,
            expert_ids=local_topk_ids.view(-1),
            expert_step=1,
        )
        return moe_wna16_marlin_gemm(
            cache2,
            cache3,
            self.w2_weight,
            None,
            self.w2_weight_scale,
            self.w2_weight_scale_2,
            None,
            None,
            None,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights,
            moe_block_size=block_size_m,
            top_k=1,
            mul_topk_weights=False,
            is_ep=expert_map is not None,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=num_tokens * topk,
            size_n=size_k,
            size_k=size_n,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=expert_map is None,
        ).view(num_tokens, topk, size_k), local_topk_ids

    def sp_exchange_ready(self, num_tokens: int) -> bool:
        return self._fused_w4a16_ready() and num_tokens >= SP_MIN

    def forward_sp_exchange(self, topk_scores, topk_ids, buffers, rows: int) -> None:
        dg = self.dynamic_guests if topk_ids.shape[0] >= DG_MIN else None
        local_ids = (
            self._expert_map[topk_ids]
            if dg is None
            else sp_dynamic_guest_ids(topk_ids, buffers.rank, dg.gsrc, buffers.route_ns)
        )
        nvfp4_w4a16_moe_sp(
            local_ids,
            topk_scores,
            self.w13_weight,
            self.w13_weight_scale_2,
            self.w2_weight,
            self.w2_weight_scale_2,
            self._post_expert_norm_weight_f32,
            shard=buffers.shard[:rows],
            shard_ptrs=buffers.shard_ptrs,
            recv_ptrs=buffers.recv_ptrs,
            dg=dg,
        )

    def _fused_w4a16_ready(self) -> bool:
        return (
            self.use_fused_w4a16
            and self._post_expert_norm_weight is not None
            and self._post_expert_norm_weight_first
            and self._post_expert_norm_eps == 1e-8
        )

    def _forward_marlin(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        if post_expert_norm is None:
            raise ValueError(
                "The NVFP4 Marlin fallback requires moe_use_post_expert_norm=True. "
                "Marlin carries one NVFP4 global scale per expert, so "
                "w13_weight_scale_2 is collapsed to its gate column and every "
                "expert output picks up a constant gain 1/r with "
                "r = w3_weight_scale_2 / w1_weight_scale_2. The post-expert "
                "RMSNorm cancels that gain exactly; without it the expert "
                "outputs are mis-scaled per expert. Run this checkpoint on "
                "SM100+ with --moe-runner-backend flashinfer_trtllm instead."
            )
        if pre_expert_norm is not None:
            hidden_states = _pre_expert_rms_norm(pre_expert_norm, hidden_states)
        if self._fused_w4a16_ready():
            return nvfp4_w4a16_moe_with_post_norm(
                hidden_states,
                self._expert_map[topk_ids],
                topk_scores,
                self.w13_weight,
                self.w13_weight_scale_2,
                self.w2_weight,
                self.w2_weight_scale_2,
                self._post_expert_norm_weight_f32,
            )
        expert_outputs, local_topk_ids = self._marlin_expert_outputs(
            hidden_states, topk_scores, topk_ids
        )
        if self.expert_tp_size > 1:
            expert_outputs = moe_tensor_model_parallel_all_reduce(expert_outputs)
        if self._post_expert_norm is not post_expert_norm:
            self.set_post_expert_norm(post_expert_norm)
        if self._post_expert_norm_weight is not None:
            return fused_post_expert_norm_weighted_sum(
                expert_outputs,
                topk_scores,
                norm_weight=self._post_expert_norm_weight,
                eps=self._post_expert_norm_eps,
                weight_first=self._post_expert_norm_weight_first,
                slot_expert_ids=local_topk_ids,
            )
        return finalize_identity_with_post_expert_norm(
            expert_outputs=expert_outputs,
            topk_scores=topk_scores,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            slot_expert_ids=local_topk_ids,
        )

    def _localized_moe_kwargs(self, num_tokens: int) -> dict:
        """FlashInfer's localized-MoE arguments when this call runs localized."""
        shards = self.localized_moe_weights
        if (
            self.use_prims_ts
            or shards is None
            or not (
                _LOCALIZED_TRTLLM_MOE_MIN_TOKENS
                <= num_tokens
                <= _LOCALIZED_TRTLLM_MOE_MAX_TOKENS
            )
        ):
            return {}
        return dict(
            localized_weights=shards,
            localized_streams=self.localized_moe_streams,
            localized_sm_count=self.localized_moe_sm_count,
        )

    def _routed_moe_op(self):
        """The FlashInfer routed MoE op; each takes the TRT-LLM arguments."""
        if self.use_prims_ts:
            # Localized layers run every call partitioned over the two domains.
            if self.prims_ts_resources is not None:
                return self._prims_ts_partitioned_moe
            from flashinfer.fused_moe import prims_ts_fp4_block_scale_routed_moe

            return prims_ts_fp4_block_scale_routed_moe
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

        return trtllm_fp4_block_scale_routed_moe

    def _prims_ts_partitioned_moe(
        self,
        *,
        topk_ids,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        **kwargs,
    ):
        """prims_ts split over the two SM107 locality domains, on this layer's
        localized shards instead of the full weights."""
        from flashinfer.fused_moe import prims_ts_fp4_block_scale_moe_partitioned

        topk_ids, topk_weights = (
            topk_ids if isinstance(topk_ids, tuple) else (topk_ids, None)
        )
        w13, sf13, w2, sf2 = self.prims_ts_shards
        return prims_ts_fp4_block_scale_moe_partitioned(
            routing_logits=None,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            gemm1_weights=w13,
            gemm1_weights_scale=sf13,
            gemm2_weights=w2,
            gemm2_weights_scale=sf2,
            partition_resources=self.prims_ts_resources,
            partition_strategy="tp_n_tp_n",
            **kwargs,
        )

    def populate_routing_metadata(
        self, packed_topk_ids: torch.Tensor, *, tp_size: int
    ) -> Optional[TrtllmMoERoutingMetadataSlot]:
        """Build the routed MoE's routing_metadata (trtllm-gen, prims_ts, or
        partitioned prims_ts) on the current router stream. Returns None, keeping
        the fused routing, outside the measured (GPU, TP, token count) range and
        while FlashInfer autotunes (the tuner explores tiles)."""
        from flashinfer.autotuner import AutoTuner

        num_tokens, top_k = packed_topk_ids.shape
        min_tokens = _ROUTING_METADATA_MIN_TOKENS.get(
            (torch.cuda.get_device_capability(packed_topk_ids.device), tp_size)
        )
        if (
            self.use_marlin
            # Measured with expert-parallel experts only.
            or self.expert_tp_size != 1
            or min_tokens is None
            or not min_tokens <= num_tokens <= _ROUTING_METADATA_MAX_TOKENS
            or AutoTuner.get().is_tuning_mode
        ):
            return None
        from flashinfer.fused_moe import (
            RoutingInputMode,
            populate_trtllm_moe_routing_metadata_,
            prims_ts_fp4_block_scale_moe_routing_tile_n,
            trtllm_fp4_block_scale_moe_routing_tile_n,
            trtllm_moe_allocate_routing_metadata_multi_tile,
        )

        # The tile forward's routed call runs: the tuned one if any, else the default.
        # Activations are quantized later, so only their shapes and dtypes are passed.
        hs_fp4, hs_scale, per_token_scale = self._prepared_input_meta(num_tokens)
        routing_tile_n = trtllm_fp4_block_scale_moe_routing_tile_n
        gemm1_weights = self.gate_up_proj
        gemm1_weights_scale = self.gate_up_proj_weight_scale.view(torch.float8_e4m3fn)
        extra_kwargs: dict = {}
        if self.use_prims_ts:
            routing_tile_n = prims_ts_fp4_block_scale_moe_routing_tile_n
            if self.prims_ts_resources is not None:
                gemm1_weights, gemm1_weights_scale, w2, _ = self.prims_ts_shards
                extra_kwargs = dict(
                    gemm2_weights=w2,
                    partition_resources=self.prims_ts_resources,
                    partition_strategy="tp_n_tp_n",
                )
        elif (
            localized_sm_count := self._localized_moe_kwargs(num_tokens).get(
                "localized_sm_count"
            )
        ) is not None:
            extra_kwargs = dict(localized_sm_count=localized_sm_count)
        tile_n = routing_tile_n(
            packed_topk_ids,
            hs_fp4,
            hs_scale,
            gemm1_weights,
            gemm1_weights_scale,
            self.global_num_experts,
            top_k,
            self.intermediate_size_per_partition,
            self.num_local_experts,
            do_finalize=False,
            activation_type=3,  # SwiGLU
            per_token_scale=per_token_scale,
            **extra_kwargs,
        )
        if tile_n is None:  # No tile can run; the fused routing raises the error.
            return None
        key = (
            num_tokens,
            top_k,
            packed_topk_ids.device,
            self.global_num_experts,
            self.num_local_experts,
            self.local_expert_offset,
            tile_n,
        )
        metadata = _routing_metadata.get(key)
        if metadata is None:
            metadata = _routing_metadata[key] = (
                trtllm_moe_allocate_routing_metadata_multi_tile(
                    packed_topk_ids,
                    num_experts=self.global_num_experts,
                    top_k=top_k,
                    local_expert_offset=self.local_expert_offset,
                    num_local_experts=self.num_local_experts,
                    tile_ns=(tile_n,),
                    routing_input_mode=RoutingInputMode.PackedPrecomputed,
                )
            )
        populate_trtllm_moe_routing_metadata_(metadata, packed_topk_ids)
        return metadata.slots[0]

    def _prepared_input_meta(self, num_tokens: int):
        """prepare_input's outputs as meta tensors: shapes and dtypes, no data."""
        meta = torch.device("meta")
        hs_fp4 = torch.empty(
            num_tokens, self.hidden_size // 2, dtype=torch.uint8, device=meta
        )
        hs_scale = torch.empty(
            num_tokens, self.hidden_size // 16, dtype=torch.float8_e4m3fn, device=meta
        )
        per_token_scale = None
        if self.quant_config.use_per_token_activation:
            per_token_scale = torch.empty(num_tokens, dtype=torch.float32, device=meta)
        return hs_fp4, hs_scale, per_token_scale

    def prepare_input(
        self,
        hidden_states: torch.Tensor,
        pre_expert_norm: Optional[nn.Module] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Normalize and FP4-quantize activations. Does not depend on routing."""
        seq_len, hidden_size = hidden_states.shape
        if pre_expert_norm is not None and self.quant_config.use_per_token_activation:
            hs_fp4, hs_scale_linear, per_token_scale, _ = fused_norm_fp4_quant(
                hidden_states,
                self._pre_norm_weight(pre_expert_norm),
                pre_expert_norm.eps,
                _NVFP4_PER_TOKEN_SCALE_INV,
            )
        elif self.quant_config.use_per_token_activation:
            # Calibration-free checkpoints ship activation scales of exactly 1.0,
            # so the scale has to be computed per token at runtime instead.
            from flashinfer import SfLayout, nvfp4_quantize

            global_scale_inv = torch.full(
                (1,),
                _NVFP4_PER_TOKEN_SCALE_INV,
                dtype=torch.float32,
                device=hidden_states.device,
            )
            hs_fp4_bytes, hs_sf_bytes, per_token_scale = nvfp4_quantize(
                hidden_states,
                global_scale_inv,
                sfLayout=SfLayout.layout_linear,
                per_token_activation=True,
                backend="cute-dsl",
            )
            seq_len, hidden_size = hidden_states.shape
            hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
            hs_scale_linear = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(
                seq_len, hidden_size // 16
            )
        elif pre_expert_norm is not None:
            per_token_scale = None
            hs_fp4, hs_scale_linear = fused_norm_fp4_quant_static(
                hidden_states,
                self._pre_norm_weight(pre_expert_norm),
                pre_expert_norm.eps,
                self.w13_input_scale_quant,
            )
        else:
            # Match the known-good public vLLM activation path. SGLang's
            # helper selects FlashInfer's experimental CuTeDSL quantizer on
            # SM100, while vLLM's scaled_fp4_quant uses the stable CUDA
            # implementation with a linear scale-factor layout.
            from flashinfer import fp4_quantize

            per_token_scale = None
            hs_fp4_bytes, hs_sf_bytes = fp4_quantize(
                hidden_states,
                self.w13_input_scale_quant,
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
                backend="cuda",
            )
            seq_len, hidden_size = hidden_states.shape
            hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
            hs_scale_linear = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(
                seq_len, hidden_size // 16
            )
        hs_scale = hs_scale_linear.view(torch.float8_e4m3fn).reshape(
            *hs_scale_linear.shape[:-1], -1
        )
        return hs_fp4, hs_scale, per_token_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
        packed_topk_ids: Optional[torch.Tensor] = None,
        prepared_input: Optional[
            tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
        ] = None,
        *,
        routing_metadata: TrtllmMoERoutingMetadataSlot | None = None,
        ar_workspace: FinalizePushWorkspace | None = None,
    ) -> torch.Tensor:
        if self.use_marlin:
            return self._forward_marlin(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
            )

        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return hidden_states.new_zeros((0, self.hidden_size))
        if prepared_input is None:
            prepared_input = self.prepare_input(hidden_states, pre_expert_norm)
        hs_fp4, hs_scale, per_token_scale = prepared_input
        # Preserve Muse's packed fast path; the upstream FlashInfer API also
        # accepts materialized IDs and FP32 routing weights directly.
        routing = packed_topk_ids
        if routing is None:
            routing = (
                topk_ids.to(torch.int32).contiguous(),
                topk_scores.to(torch.float32).contiguous(),
            )

        routed_fp4_block_scale_moe = self._routed_moe_op()
        gemm2_out, expert_weights, expanded_idx_to_permuted_idx = (
            routed_fp4_block_scale_moe(
                topk_ids=routing,
                routing_bias=None,
                hidden_states=hs_fp4,
                hidden_states_scale=hs_scale,
                gemm1_weights=self.gate_up_proj,
                gemm1_weights_scale=self.gate_up_proj_weight_scale.view(
                    torch.float8_e4m3fn
                ),
                gemm1_bias=None,
                gemm1_alpha=getattr(self, "gemm1_alpha", None),
                gemm1_beta=getattr(self, "gemm1_beta", None),
                gemm1_clamp_limit=getattr(self, "gemm1_clamp_limit", None),
                gemm2_weights=self.down_proj,
                gemm2_weights_scale=self.down_proj_weight_scale.view(
                    torch.float8_e4m3fn
                ),
                gemm2_bias=None,
                output1_scale_scalar=self.g1_scale_c,
                output1_scale_gate_scalar=self.g1_alphas,
                output2_scale_scalar=self.g2_alphas,
                per_token_scale=per_token_scale,
                num_experts=self.global_num_experts,
                top_k=topk_ids.shape[1],
                n_group=0,
                topk_group=0,
                intermediate_size=self.intermediate_size_per_partition,
                local_expert_offset=self.local_expert_offset,
                local_num_experts=self.num_local_experts,
                # Muse folds its route_scale into the top-k weights, so the
                # kernel applies none of its own -- but it wants 1.0, not None.
                routed_scaling_factor=1.0,
                routing_method_type=1,  # unused on this path, must be 1
                do_finalize=False,  # we need the per-expert outputs
                activation_type=3,  # SwiGLU
                # Built on the router stream; the call then runs only the expert GEMMs.
                routing_metadata=routing_metadata,
                **self._localized_moe_kwargs(num_tokens),
            )[:3]
        )

        if self.expert_tp_size > 1:
            if self._post_expert_norm is not post_expert_norm:
                self.set_post_expert_norm(post_expert_norm)
            return finalize_expert_tp(
                gemm2_out,
                expanded_idx_to_permuted_idx,
                topk_scores,
                topk_ids,
                hidden_size=self.hidden_size,
                norm_weight=self._post_expert_norm_weight,
                eps=self._post_expert_norm_eps,
                weight_first=self._post_expert_norm_weight_first,
                apply_norm=post_expert_norm is not None,
            ).to(hidden_states.dtype)

        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
        )

        return self._finalize_deferred_output(
            FlashInferTrtllmDeferredFinalizeOutput(
                gemm2_out=gemm2_out,
                expert_weights=expert_weights,
                expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                top_k=topk_ids.shape[1],
            ),
            num_tokens=num_tokens,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            ar_workspace=ar_workspace,
        )


@torch.no_grad()
def relocate_local_expert_parameters(
    experts: nn.Module, stacks: Mapping[str, torch.Tensor]
) -> None:
    # Captured graphs keep reading the old storage.
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Relocate Muse experts before CUDA graph capture.")
    local = experts.num_local_experts
    tensors = dict(experts.named_parameters(recurse=False))
    tensors.update(experts.named_buffers(recurse=False))
    # Validate every stack first so a bad request leaves the module unchanged.
    for name, stack in stacks.items():
        tensor = tensors.get(name)
        if tensor is None:
            raise KeyError(f"{type(experts).__name__} has no expert tensor {name!r}")
        if (
            tensor.shape[0] != local
            or stack.shape[0] < local
            or stack.shape[1:] != tensor.shape[1:]
            or stack.dtype != tensor.dtype
            or stack.device != tensor.device
            or not stack.is_contiguous()
        ):
            raise ValueError(
                f"Cannot relocate {name} {tuple(tensor.shape)} {tensor.dtype} onto "
                f"a {tuple(stack.shape)} {stack.dtype} stack on {stack.device}: "
                f"it needs a contiguous stack of at least {local} matching rows."
            )
    for name, stack in stacks.items():
        tensor = tensors[name]
        stack[:local].copy_(tensor.data)
        tensor.data = stack[:local]

    from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
        rebind_megamoe_shared_weights,
    )

    rebind_megamoe_shared_weights(experts)


def finalize_expert_tp(
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    hidden_size: int,
    norm_weight: Optional[torch.Tensor],
    eps: float,
    weight_first: bool,
    apply_norm: bool,
) -> torch.Tensor:
    from flashinfer.comm import (
        supports_tp_moe_finalize_rmsnorm,
        tp_moe_finalize_rmsnorm,
    )

    num_tokens, top_k = topk_ids.shape
    weights = topk_scores.float().contiguous()
    idx = expanded_idx_to_permuted_idx.view(num_tokens, top_k)
    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=gemm2_out.device
    )
    if (
        apply_norm
        and norm_weight is not None
        and supports_tp_moe_finalize_rmsnorm(
            gemm2_out, weights, idx, norm_weight, output
        )
    ):
        tp_moe_finalize_rmsnorm(
            gemm2_out,
            weights,
            idx,
            norm_weight,
            output,
            eps=eps,
            gain_center=0.0,
            weight_before_norm=weight_first,
        )
        return output
    # Reduced in token order: the kernel's permutation may differ across ranks.
    rows = moe_finalize_fuse_shared(
        gemm2_out,
        expanded_idx_to_permuted_idx,
        torch.ones(num_tokens * top_k, 1, dtype=torch.float32, device=weights.device),
        None,
        top_k=1,
    )
    rows = moe_tensor_model_parallel_all_reduce(rows)
    return fused_post_expert_norm_weighted_sum(
        rows.view(num_tokens, top_k, rows.shape[1])[..., :hidden_size],
        topk_scores,
        norm_weight=norm_weight,
        eps=eps,
        weight_first=weight_first,
        apply_norm=apply_norm,
        slot_expert_ids=topk_ids,
    )


def refresh_post_expert_norms(modules) -> None:
    """After a weight reload, rewrite the FP4 experts' copies of the post-expert norm
    weight (BF16 and the FP32 one the W4A16 launch reads) from the refreshed norm.
    On the first load the quant method builds them later, so nothing is set yet."""
    for module in modules:
        if (
            isinstance(module, MuseSpark1xFp4Experts)
            and module._post_expert_norm is not None
        ):
            module.set_post_expert_norm(module._post_expert_norm)


def finalize_with_post_expert_norm(
    *,
    gemm2_out: torch.Tensor,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    post_expert_norm: Optional[nn.Module],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Unpermute, apply the per-expert norm, then the top-k weighted sum.

    ``expanded_idx_to_permuted_idx`` maps each (token, slot) pair to its row in
    the permuted ``gemm2_out``; ``-1`` marks a padded or non-local slot, which
    must contribute nothing.
    """
    flat_map = expanded_idx_to_permuted_idx.reshape(-1)
    valid = flat_map >= 0

    gathered = gemm2_out.new_zeros((flat_map.numel(), hidden_size))
    if valid.any():
        gathered[valid] = gemm2_out[flat_map[valid]].to(gathered.dtype)

    # Norm is per expert output, i.e. before the weighted sum -- not after.
    if post_expert_norm is not None:
        gathered = post_expert_norm(gathered)

    gathered = gathered.view(num_tokens, top_k, hidden_size)
    weights = expert_weights.reshape(num_tokens, top_k).to(gathered.dtype)
    weights = weights * valid.view(num_tokens, top_k).to(gathered.dtype)
    return torch.einsum("tkh,tk->th", gathered, weights).to(out_dtype)


def finalize_identity_with_post_expert_norm(
    *,
    expert_outputs: torch.Tensor,
    topk_scores: torch.Tensor,
    post_expert_norm: nn.Module,
    out_dtype: torch.dtype,
    slot_expert_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply row-local expert normalization before combining live routes."""
    num_tokens, top_k = expert_outputs.shape[0], expert_outputs.shape[1]
    normed = post_expert_norm(expert_outputs)
    weights = topk_scores.reshape(num_tokens, top_k).to(normed.dtype)
    if slot_expert_ids is not None:
        return fused_post_expert_norm_weighted_sum(
            normed,
            weights,
            apply_norm=False,
            slot_expert_ids=slot_expert_ids,
            round_product=True,
        ).to(out_dtype)
    return (normed * weights.unsqueeze(-1)).sum(dim=1).to(out_dtype)


_PLAIN_RMS_NORM_FORWARD = MuseSpark1xRMSNorm.forward


def _pre_expert_rms_norm(
    norm: nn.Module, x: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    from sglang.kernels.ops.layernorm.norm import (
        is_supported_rmsnorm_hidden_size,
        rmsnorm,
    )
    from sglang.srt.layers.muse_spark.fused.glue import hopper_kernels_enabled

    weight = norm._get_effective_weight()
    if (
        weight is None
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[0] == 0
        or not is_supported_rmsnorm_hidden_size(x.shape[1])
        or type(norm).forward is not _PLAIN_RMS_NORM_FORWARD
        or not hopper_kernels_enabled(x.device)
    ):
        return norm(x) if out is None else out.copy_(norm(x))
    if out is None:
        out = torch.empty_like(x)
    rmsnorm(x, weight, out, norm.eps)
    return out


__all__ = [
    "MuseSpark1xFp4Experts",
    "finalize_with_post_expert_norm",
    "finalize_identity_with_post_expert_norm",
]
