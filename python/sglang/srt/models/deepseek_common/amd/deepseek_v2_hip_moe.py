"""ROCm glue of DeepseekV2MoE: V4.1's split-K decode router, the DeepSeek-V4 TP router sort,
and the fused all-reduce + mHC post of the DeepSeek-V4 decode batches."""

from __future__ import annotations

import contextlib
import weakref
from typing import ContextManager, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import has_per_rank_fused_shared_slots
from sglang.srt.runtime_context import get_exec, get_model
from sglang.srt.utils import is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter

_use_aiter = use_aiter()

if _use_aiter:
    from sglang.kernels.ops.gemm.router_gemv_hip import (
        ROCM_GLM_ROUTER_MAX_TOKENS,
        rocm_gemv_split_k_max_tokens,
    )
    from sglang.kernels.ops.moe.rocm_dsv4_tp_router import (
        HIDDEN_SIZE as ROUTER_HIDDEN_SIZE,
    )
    from sglang.kernels.ops.moe.rocm_dsv4_tp_router import (
        hash_router_supported,
        load_route_k2,
        router_gate_supported,
        router_sort_scope,
        take_router_sort_input,
    )
    from sglang.kernels.ops.moe.rocm_router_gate import rocm_router_max_tokens
    from sglang.srt.layers.rocm_linear_utils import rocm_dsv3_router_split_k

# rocm_dsv4_tp_router.MAX_ROWS: the prefill sort's envelope
_ROUTER_MAX_ROWS = 16384


def router_max_tokens(gate, config, is_hash_moe: bool) -> int:
    """Rows up to which the split-K router serves gate (a MoEGate), -1 when it never does:
    V4.1 and single-group sigmoid routing with a fused shared expert slot (GLM-5.3-Flash),
    whose Triton router sums the partials; DSv4 keeps aiter's router GEMM and gate."""
    if (
        _use_aiter
        and not gate.is_deepseek_v4
        and not is_hash_moe
        and getattr(config, "scoring_func", None) == "sigmoid"
        and getattr(config, "topk_method", None) == "noaux_tc"
        and (getattr(config, "n_group", None) or 1) == 1
        and (getattr(config, "topk_group", None) or 1) == 1
    ):
        # without a global shared slot, or with EPLB, the Triton router does not take the
        # partials and select_experts would only reduce them back to logits
        num_shared_slots = get_model().shared_experts.num_shared_topk_slots
        if (
            num_shared_slots == 0
            or has_per_rank_fused_shared_slots(num_shared_slots)
            or get_exec().moe.ep_dispatch_algorithm is not None
        ):
            return -1
        if (
            rocm_gemv_split_k_max_tokens(
                n=config.n_routed_experts,
                k=config.hidden_size,
                weight_dtype=gate.weight.dtype,
            )
            < 0
        ):
            return -1
        return ROCM_GLM_ROUTER_MAX_TOKENS
    if not (
        _use_aiter
        and gate.is_deepseek_v4
        and getattr(config, "model_type", None) == "deepseek_v41"
        and not is_hash_moe
    ):
        return -1
    return rocm_router_max_tokens(
        num_experts=config.n_routed_experts,
        hidden_size=config.hidden_size,
        topk=config.num_experts_per_tok,
        weight_dtype=gate.weight.dtype,
    )


def batch_has_images(forward_batch) -> bool:
    """Whether a batch can carry image tokens: only extend batches with image inputs do, so
    every other batch takes the fused top-k instead of the vision one."""
    if forward_batch is None:
        return True
    return (
        forward_batch.forward_mode.is_extend() and forward_batch.contains_image_inputs()
    )


def forward_gate(
    moe, hidden_states: torch.Tensor, gemm_output_zero_allocator, *, fused_gate: bool
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The router logits of moe (a DeepseekV2MoE) and, on the split-K decode router, the
    partials moe.topk sums into them; fused_gate=False when anything else reads them."""
    if fused_gate and _use_aiter and not moe.is_hash:
        sort_input = take_router_sort_input(moe.gate, hidden_states)
        if sort_input is not None:
            return moe.gate(hidden_states, gemm_output_zero_allocator), sort_input
        logits_and_partials = rocm_dsv3_router_split_k(moe.gate, hidden_states)
        if logits_and_partials is not None:
            return logits_and_partials
    return moe.gate(hidden_states, gemm_output_zero_allocator), None


def _tp_router_parallel_supported() -> bool:
    """TP MoE (no EP, no a2a) whose routes nothing remaps between the router and the sort."""
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.layers.moe.topk import is_expert_remapping_enabled
    from sglang.srt.runtime_context import get_exec, get_parallel

    return (
        get_moe_a2a_backend().is_none()
        and get_parallel().moe_ep_size == 1
        and get_exec().moe.ep_dispatch_algorithm is None
        and not is_expert_remapping_enabled()
    )


def _gate_router_supported(moe) -> bool:
    from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
    from sglang.srt.layers.moe.utils import has_per_rank_fused_shared_slots

    if not (isinstance(moe.topk, TopK) and moe.gate.rocm_router_max_tokens < 0):
        return False
    cfg = moe.topk.topk_config
    num_experts, hidden_size = moe.gate.weight.shape
    return (
        cfg.scoring_func == "sqrtsoftplus"
        and not cfg.sqrtsoftplus_log1p
        and not cfg.use_grouped_topk
        and not cfg.torch_native
        and cfg.custom_routing_function is None
        and cfg.num_shared_topk_slots == 1
        and not has_per_rank_fused_shared_slots(cfg.num_shared_topk_slots)
        and cfg.output_format == TopKOutputFormat.STANDARD
        and router_gate_supported(
            num_experts=num_experts,
            hidden_size=hidden_size,
            topk=cfg.top_k - cfg.num_shared_topk_slots,
            num_shared=cfg.num_shared_topk_slots,
        )
    )


def _hash_router_supported(moe) -> bool:
    """Every step of HashTopK.forward after its fused hash top-k is a no-op for moe.topk."""
    from sglang.srt.layers.moe.hash_topk import HashTopK
    from sglang.srt.layers.moe.utils import has_per_rank_fused_shared_slots

    topk = moe.topk
    return (
        isinstance(topk, HashTopK)
        and envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.get()
        and topk.score_func == "sqrtsoftplus"
        and not topk.apply_routed_scaling_factor_on_output
        and not topk.enable_waterfill
        and topk.num_shared_topk_slots == 1
        and not has_per_rank_fused_shared_slots(topk.num_shared_topk_slots)
        and bool(topk.routed_scaling_factor)
        and hash_router_supported(
            num_experts=topk.num_experts,
            topk=topk.topk - topk.num_shared_topk_slots,
            num_shared=topk.num_shared_topk_slots,
        )
    )


def _experts_run_on_aiter(moe) -> bool:
    """The router's sort and quant are consumed only by aiter's MoE wrappers, so the layer's
    resolved expert runner must be AITER (the global aiter flag does not imply it)."""
    backend = moe.experts.runner_backend
    return backend is not None and backend.is_aiter()


def tp_router_sort_supported(moe) -> bool:
    """Whether the DeepSeek-V4 TP router sort may serve moe (a DeepseekV2MoE): an aiter TP
    MoE over 384 routed experts plus one fused shared slot, routed by the sqrtsoftplus gate
    or by the fused hash top-k."""
    if not (
        envs.SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT.get()
        and _use_aiter
        and is_gfx95_supported()
        and moe.gate.weight.shape[1] == ROUTER_HIDDEN_SIZE
        and _tp_router_parallel_supported()
        and _experts_run_on_aiter(moe)
        and (
            _hash_router_supported(moe) if moe.is_hash else _gate_router_supported(moe)
        )
    ):
        return False
    from sglang.kernels.ops.moe.moe_sorting_small import (
        apply_aiter_small_moe_sort_patch,
    )

    # the sort and quant run inside its aiter wrappers
    if not apply_aiter_small_moe_sort_patch():
        return False
    # build the HIP sort before any graph capture; the Triton sort stands in if it fails
    load_route_k2()
    return True


# Per-module support verdicts; the inputs are frozen once the model is built.
_router_sort_supported: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def tp_router_sort_scope(moe, forward_batch, num_tokens: int) -> ContextManager:
    """Arm the router sort for moe's next router call when moe is supported and the batch
    has rows it serves; otherwise a no-op context."""
    if not envs.SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT.get():
        return contextlib.nullcontext()
    supported = _router_sort_supported.get(moe)
    if supported is None:
        supported = _router_sort_supported[moe] = tp_router_sort_supported(moe)
    if (
        not supported
        or forward_batch.forward_mode.is_idle()
        or not 0 < num_tokens <= _ROUTER_MAX_ROWS
    ):
        return contextlib.nullcontext()
    return router_sort_scope(moe.topk if moe.is_hash else moe.gate)


def smallm_router_topk_output(moe, hidden_states: torch.Tensor):
    """The one-launch gate + top-k of moe (a DeepseekV2MoE) on gfx950 small batches, or None
    when the shape or config is not covered (GLM-5.x only)."""
    from sglang.kernels.ops.moe.smallm_router_gfx950 import glm_moe_topk_output

    return glm_moe_topk_output(moe, hidden_states)
