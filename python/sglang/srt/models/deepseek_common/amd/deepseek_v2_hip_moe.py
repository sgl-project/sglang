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


# ---- GLM-5.x MoE front (SGLANG_HIP_GLM5_MOE_FRONT) and striped shared slots ----

_GLM_E, _GLM_TOPK, _GLM_HIDDEN = 288, 8, 4096


def _glm_front_supported(moe) -> bool:
    """GLM-5.x routing the front kernel reproduces bit-for-bit (sigmoid noaux_tc top-8 with
    an fp32 bias, rsf folded into the weights as aiter's biased top-k does), on aiter experts
    whose sort / quant it may hand over through moe_sorting_small's wrappers."""
    from sglang.kernels.ops.moe import glm_moe_front_gfx950 as front
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.layers.moe.topk import TopK, is_expert_remapping_enabled
    from sglang.srt.runtime_context import get_parallel

    if not (
        _use_aiter
        and is_gfx95_supported()
        and isinstance(moe.topk, TopK)
        and not moe.is_hash
        and _experts_run_on_aiter(moe)
        and get_moe_a2a_backend().is_none()
        and not is_dp_attention_enabled()
        and not is_expert_remapping_enabled()
        and not is_batch_invariant_mode_enabled()
        and not envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        and not envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    ):
        return False
    cfg = moe.topk.topk_config
    n_shared = moe.num_fused_shared_experts
    ep_size = get_parallel().moe_ep_size
    gw, bias = moe.gate.weight, cfg.correction_bias
    if not (
        n_shared in (0, 1)
        # EP replicates a fused shared expert only as striped slots
        and (n_shared == 0 or ep_size == 1 or moe._striped_shared_slots)
        and moe.experts.num_experts == _GLM_E + ep_size * n_shared
        and cfg.top_k == _GLM_TOPK + n_shared
        and cfg.num_shared_topk_slots == n_shared
        and cfg.scoring_func == "sigmoid"
        and cfg.renormalize
        and cfg.custom_routing_function is None
        and not cfg.apply_routed_scaling_factor_on_output
        and (cfg.num_expert_group or 1) == 1
        and (cfg.topk_group or 1) == 1
        and bias is not None
        and bias.dtype == torch.float32
        and bias.shape == (_GLM_E,)
        and bias.is_contiguous()
        and type(gw.data) is torch.Tensor
        and gw.dtype == torch.bfloat16
        and gw.shape == (_GLM_E, _GLM_HIDDEN)
        and gw.is_contiguous()
    ):
        return False
    from sglang.kernels.ops.moe.moe_sorting_small import (
        apply_aiter_small_moe_sort_patch,
    )

    # the sort and the quant reach aiter's fused_moe through its wrappers
    if not apply_aiter_small_moe_sort_patch():
        return False
    # build the kernel and its workspace before any graph capture
    return front.prepare(gw.device)


def _glm_front_quantizes(moe) -> bool:
    """Experts whose stage1 aiter quantizes 1x128 to fp8 (block-FP8 weights), as the front does."""
    w13 = getattr(moe.experts, "w13_weight", None)
    return (
        w13 is not None
        and w13.dtype == torch.float8_e4m3fn
        and getattr(moe.experts.quant_method, "block_quant", False)
        and not getattr(moe.experts.quant_method, "use_mxfp8", False)
    )


def glm_moe_front_topk_output(moe, hidden_states: torch.Tensor):
    """For 1..128 rows: GLM-5.x gate + top-k (+ striped / fused shared slot) + this rank's aiter
    sort + stage1 quant + output zeroing in one launch, armed for the next aiter fused_moe on its
    exact routes (call glm_moe_front_disarm after the experts). None when not covered."""
    if not envs.SGLANG_HIP_GLM5_MOE_FRONT.get():
        return None
    ok = moe.__dict__.get("_glm_front_ok")
    if ok is None:
        ok = moe._glm_front_ok = _glm_front_supported(moe)
        moe._glm_front_quant = ok and _glm_front_quantizes(moe)
        # layers whose aiter MoE config (and so its sort tile per row count) is the same
        w13 = getattr(moe.experts, "w13_weight", None)
        moe._glm_front_key = (
            None
            if w13 is None
            else (tuple(w13.shape), w13.dtype, moe.experts.num_experts)
        )
    if not ok:
        return None
    from sglang.kernels.ops.moe import glm_moe_front_gfx950 as front
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.layers.moe.topk import (
        StandardTopKOutput,
        capture_routed_experts_if_allowed,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.runtime_context import get_parallel

    if not front.supported(hidden_states) or is_in_tc_piecewise_cuda_graph():
        return None
    num_token_non_padded, dispatch_info = moe.topk.routing_inputs()
    if dispatch_info is not None:
        return None
    cfg = moe.topk.topk_config
    rsf = cfg.routed_scaling_factor if cfg.routed_scaling_factor is not None else 1.0
    shared_w = cfg.fused_shared_experts_scaling_factor
    parallel = get_parallel()
    out = front.glm_moe_front(
        hidden_states,
        moe.gate.weight,
        cfg.correction_bias,
        rsf,
        ep_rank=parallel.moe_ep_rank,
        ep_size=parallel.moe_ep_size,
        n_shared=moe.num_fused_shared_experts,
        shared_weight=1.0 if shared_w is None else shared_w,
        num_token_non_padded=num_token_non_padded,
        quant=moe._glm_front_quant,
        key=moe._glm_front_key,
    )
    if out is None:
        return None
    routed = out.topk_ids[:, :_GLM_TOPK]
    capture_routed_experts_if_allowed(cfg, moe.layer_id, routed)
    get_global_expert_distribution_recorder().on_select_experts(topk_ids=routed)
    front.arm(out)
    return StandardTopKOutput(out.topk_weights, out.topk_ids, None)


def glm_moe_front_disarm() -> None:
    from sglang.kernels.ops.moe import glm_moe_front_gfx950 as front

    front.disarm()


_stripe_offsets: dict = {}


def stripe_shared_slots(moe, topk_output):
    """Striped shared slots (SGLANG_HIP_GLM5_SHARED_EP_FUSION) for routes the stock top-k wrote:
    its fused shared column (n_routed for every row) becomes n_routed + m % ep_size for row m."""
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.runtime_context import get_parallel

    if not TopKOutputChecker.format_is_standard(topk_output):
        raise NotImplementedError(
            "Striped shared-expert slots need the standard top-k output format."
        )
    ids = topk_output.topk_ids
    m = ids.shape[0]
    if m == 0:
        return topk_output
    ep_size = get_parallel().moe_ep_size
    num_routed = moe.experts.num_experts - ep_size
    key = (ids.device, ids.dtype, num_routed, ep_size)
    slots = _stripe_offsets.get(key)
    if slots is None or slots.shape[0] < m:
        n = max(1 << 15, 1 << (m - 1).bit_length())
        slots = (
            num_routed + torch.arange(n, device=ids.device, dtype=ids.dtype) % ep_size
        )
        if not torch.cuda.is_current_stream_capturing():
            _stripe_offsets[key] = slots
    # padded rows keep a zero weight, so their slot only has to be in range
    ids[:, -1].copy_(slots[:m])
    return topk_output
