"""ROCm glue of deepseek_v4: the branches the model takes under _is_hip, bound there as
_hip. The gfx950 dense fp8 routes live in deepseek_v4_gfx95_dense, the fused mHC
boundary in deepseek_v4_fused_mhc."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers import mori_gemm_ar
from sglang.srt.layers.attention.hip_flash_mla import (
    hip_attention_needs_head_pad,
    hip_kv_layout_interleaved,
    resolve_hip_flashmla_backend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as gfx95_dense
from sglang.srt.models.deepseek_common.amd.deepseek_v4_attn_proj_gfx950 import (  # noqa: F401  deepseek_v4 reaches it through this module
    prepare_attn_proj_gemms,
)
from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (  # noqa: F401  deepseek_v4 reaches apply_attention_mhc through this module
    apply_attention_mhc,
)
from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
    WO_A_MXFP8_GROUP_SIZE,
    is_wo_a_fp8_block32_supported,
    wo_a_fp8_block,
)
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_gfx95_supported

live_rows = gfx95_dense.live_rows
wo_a_fp8_grid_matmul = gfx95_dense.wo_a_fp8_grid_matmul
wo_b_emits_mxfp8 = gfx95_dense.wo_b_emits_mxfp8

_is_gfx95_supported = is_gfx95_supported()


# ---- MqaAttentionBase / MQALayer ----


def init_mqa_layer(attn, quant_config) -> None:
    """The ROCm state of MQALayer.__init__. On the gfx950 32-block route q_norm also emits
    the fp8-grid operand of wq_b; whether wq_b consumes native MXFP8, and wo_b the fp8-grid
    operand wo_a emits, resolve on first use, once the weights are loaded."""
    attn.fused_rmsnorm_fake_quant = gfx95_dense.fused_rmsnorm_fake_quant_eligible(
        quant_config
    )
    attn._wq_b_native_consumer_checked = False
    attn._wq_b_native_consumer = False
    attn._wo_b_fp8_grid_operand = None
    # the fp8 unified_kv decode can quantize wo_a's input itself, per 128 only
    attn.wo_a_fp8_block128 = attn.wo_a_fp8 and (
        wo_a_fp8_block(attn.wo_a.weight, attn.wo_a.weight_scale_inv)
        == WO_A_MXFP8_GROUP_SIZE
    )


def wo_a_emits_fp8_grid(attn) -> bool:
    """Whether V4.1's gfx950 wo_a GEMM rounds its output onto wo_b's fp8 grid."""
    return attn.is_dsv41 and gfx95_dense.wo_b_takes_fp8_grid(attn)


def wo_a_split_k_allowed() -> bool:
    """Whether the V4.1 gfx950 wo_a decode / verify kernels may run: their split-K
    reduction order depends on the row count, which batch-invariant and deterministic
    inference rule out."""
    return not (
        is_batch_invariant_mode_enabled()
        or get_exec().deterministic.enable_deterministic_inference
    )


def wo_a_fp8_block32_enabled() -> bool:
    """Whether V4.1's 32x32-block wo_a stays fp8 for aiter's preshuffled BMM. A monokernel
    reads the row-major wo_a and quantizes the bf16 one itself; deterministic and
    batch-invariant inference keep the bf16 GEMM's one reduction order."""
    return (
        is_wo_a_fp8_block32_supported()
        and not get_exec().kernel.enable_amd_monokernel
        and wo_a_split_k_allowed()
    )


def use_fused_qk_norm_rope(attn) -> bool:
    return bool(attn.q_head_norm)


def q_norm_for_wq_b(attn, q_lora: torch.Tensor) -> Tuple[torch.Tensor, object]:
    """attn.q_norm(q_lora) as (the bf16 norm the indexer reads, the operand wq_b
    consumes); on the gfx950 32-block route the second is already on the fp8 grid."""
    if attn.fused_rmsnorm_fake_quant:
        return gfx95_dense.q_norm_fake_quant(attn, q_lora)
    q_lora = attn.q_norm(q_lora)
    return q_lora, q_lora


def fuses_q_rope_into_k_store(
    attn, q_out: Optional[torch.Tensor], *, unified: bool, use_cp: bool
) -> bool:
    """Whether the K norm-rope-store launch ropes the query heads too: only the plain store
    path, where it is the cache writer and the query is consumed in place (no padded copy)."""
    return (
        not unified
        and not use_cp
        and q_out is None
        and not attn.q_head_norm
        and not envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get()
    )


def wq_b_unroped(attn, q) -> torch.Tensor:
    """attn._compute_q_b without the RoPE, which the K store launch applies."""
    q, _ = attn.wq_b(q)
    return q.view(-1, attn.n_local_heads, attn.head_dim)


def rope_q_in_attention(num_tokens: int, forward_batch) -> bool:
    """Whether the query RoPE the K store launch would apply moves into the attention's q
    MXFP8 quant instead (SGLANG_HIP_DSV41_Q_ROPE_QUANT): the V4.1 interleaved aiter_sparse
    route, which takes q_rope_freqs, from MIN_TOKENS rows (below that the K launch ropes q
    for free). The breakable-graph extend op takes no extra arguments."""
    return (
        envs.SGLANG_HIP_DSV41_Q_ROPE_QUANT.get()
        and num_tokens >= envs.SGLANG_HIP_DSV41_Q_ROPE_QUANT_MIN_TOKENS.get()
        and hip_kv_layout_interleaved()
        and resolve_hip_flashmla_backend() == "aiter_sparse"
        and not (
            forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph()
        )
    )


# wq_b [M, 1280] x [32768, 1280] mxpsh tiles of the q-quant epilogue (tile_n 128, split_k 1) and their
# prefetch depth: the tuned tiles of the M 96 / 112 rows with the xcd swizzle 4 of the M 80 row (0.2-0.7 us
# faster with the q epilogue), a 64-row tile below (the tuned rows at M 48 / 64 are another kernel; a 48-row
# tile does not fit 4 waves). The auto prefetch depth fills the LDS and reads the 43 MB weight stream slower
# at decode M than a shallow ring; the output is bitwise the same at any depth.
_WQ_B_QQUANT_NK = (32768, 1280)
_WQ_B_QQUANT_KERNELS = (
    (64, "flydsl_mxpsh_64x128x128_F8_F8_B16_w0_x4_sk1_pf_nt", 3),
    (96, "flydsl_mxpsh_96x128x256_F8_F8_B16_w0_x4_sk1_pf_nt", 2),
    (1 << 30, "flydsl_mxpsh_128x128x128_F8_F8_B16_w0_x4_sk1_pf_nt", 2),
)


def _wq_b_qquant_fn():
    try:
        from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
            gemm_a8w8_mxfp8_rope_quant_gfx950,
        )
    except ImportError:  # an aiter without the q-quant epilogue
        return None
    return gemm_a8w8_mxfp8_rope_quant_gfx950


def wq_b_q_quant(
    attn, q_for_wqb, positions: torch.Tensor, forward_batch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """q as (q8 [M, H, 512] fp8, q_scale [M, H, 16] ue8m0) out of wq_b's GEMM epilogue, which ropes
    the query and quantizes it: bitwise wq_b -> in-place query RoPE (the K store launch) ->
    fp8_grid_quantize (the attention), minus the bf16 round trip and two launches. None where it
    does not apply: the opus attention (interleaved V4.1, aiter_sparse) reads q only on decode,
    verify and draft steps, and wq_b must be aiter's preshuffled MXFP8 route on the [32768, 1280]
    weight with the fp8 + ue8m0 operand the fused q_norm emits."""
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation

    mode = forward_batch.forward_mode
    if (
        not envs.SGLANG_HIP_DSV41_WQB_Q_QUANT.get()
        or not isinstance(q_for_wqb, Mxfp8Activation)
        or not (
            mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
        )
        or not hip_kv_layout_interleaved()
        or resolve_hip_flashmla_backend() != "aiter_sparse"
    ):
        return None
    m = q_for_wqb.q.shape[0]
    if not (
        envs.SGLANG_HIP_DSV41_WQB_Q_QUANT_MIN_TOKENS.get()
        <= m
        <= envs.SGLANG_HIP_DSV41_WQB_Q_QUANT_MAX_TOKENS.get()
    ):
        return None
    wq_b = attn.wq_b
    weight = wq_b.weight
    scale_w = getattr(wq_b, "weight_scale_mx_e8m0", None)
    freqs = attn.freqs_cis
    if (
        not gfx95_dense._mxfp8_consumer(wq_b)
        or not getattr(wq_b, "mxfp8_aiter_preshuffled", False)
        or scale_w is None
        or getattr(wq_b, "bias", None) is not None
        or tuple(weight.shape) != _WQ_B_QQUANT_NK
        or attn.n_local_heads * attn.head_dim != _WQ_B_QQUANT_NK[0]
        or attn.head_dim != 512
        or q_for_wqb.q.dtype != torch.float8_e4m3fn
        or not q_for_wqb.q.is_contiguous()
        or not q_for_wqb.scale.is_contiguous()
        or positions.dtype != torch.int64
        or positions.numel() != m
        or not positions.is_contiguous()
        or freqs.dtype != torch.complex64
        or freqs.shape[-1] * 2 != 64
    ):
        return None
    gemm = _wq_b_qquant_fn()
    if gemm is None:
        return None
    _, name, depth = next(r for r in _WQ_B_QQUANT_KERNELS if m <= r[0])
    h = attn.n_local_heads
    q8 = torch.empty((m, h, 512), dtype=torch.float8_e4m3fn, device=weight.device)
    q_scale = torch.empty((m, h, 512 // 32), dtype=torch.uint8, device=weight.device)
    gemm(
        q_for_wqb.q,
        weight,
        q_for_wqb.scale,
        scale_w,
        positions,
        torch.view_as_real(freqs).flatten(-2),
        q8.view(torch.uint8),
        q_scale,
        name,
        prefetch_depth_override=depth,
    )
    return q8, q_scale


def compute_q_b(
    attn,
    q_lora: torch.Tensor,
    q_for_wqb,
    positions: torch.Tensor,
    q_out: Optional[torch.Tensor],
    unified: bool,
    use_cp: bool,
    forward_batch,
):
    """attn._compute_q_b(q_for_wqb, positions, q_out) as (q, the q_lora the indexer reads,
    whether the K norm-rope-store launch ropes q, the (freqs_real, positions) the attention
    ropes q with when neither did, the (q8, q_scale) the attention takes as is when wq_b's
    epilogue did all of it, in which case q is q8). The indexer takes the fused operand: its
    wq_b would re-round onto the same grid."""
    fuse_q_rope = _is_gfx95_supported and fuses_q_rope_into_k_store(
        attn, q_out, unified=unified, use_cp=use_cp
    )
    if not fuse_q_rope:
        return (
            attn._compute_q_b(q_for_wqb, positions, q_out),
            q_for_wqb,
            False,
            None,
            None,
        )
    # the mega attention kernel reads q directly, not through the backend
    if not attn.use_mega_attention:
        q_quant = wq_b_q_quant(attn, q_for_wqb, positions, forward_batch)
        if q_quant is not None:
            return q_quant[0], q_for_wqb, False, None, q_quant
    q = wq_b_unroped(attn, q_for_wqb)
    if not attn.use_mega_attention and rope_q_in_attention(q.shape[0], forward_batch):
        freqs = (torch.view_as_real(attn.freqs_cis).flatten(-2), positions)
        return q, q_for_wqb, False, freqs, None
    return q, q_for_wqb, True, None, None


def skip_head_pad(attn) -> bool:
    # only tilelang is built for padded head widths; aiter and Triton take the real head count
    return attn.attn_tp_size > 1 and not hip_attention_needs_head_pad()


def attention_inv_rope(
    attn,
    positions: torch.Tensor,
    forward_batch,
    unified: bool,
    *,
    wo_a_applies_inv_rope: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(freqs_real, positions) for aiter's gfx950 sparse kernel to apply the inverse RoPE
    itself; None for the other kernels, and where the fp8 wo_a front end or the prefill
    graph op keeps it."""
    if (
        unified
        or not _is_gfx95_supported
        or resolve_hip_flashmla_backend() != "aiter_sparse"
        or wo_a_applies_inv_rope
    ):
        return None
    if forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph():
        return None
    return torch.view_as_real(attn.freqs_cis).flatten(-2), positions


def fused_wo_b(attn, o) -> Optional[torch.Tensor]:
    """wo_b's GEMM fused with its all-reduce through mori (SGLANG_OPT_FUSED_WO_B_AR), or
    None to run the plain wo_b. Only for an all-reduce that is not deferred, since fusing
    performs it; mori_gemm_ar fuses only a reduce over the whole TP group, so the
    attention-TP all-reduce that follows wo_b never applies to its result."""
    # the gfx950 wo_a fork already returned [T, G * R], so only the plain tensor needs flattening
    o_in = o.flatten(1) if isinstance(o, torch.Tensor) else o
    return mori_gemm_ar.fused_wo_b(attn.wo_b, o_in)


# ---- DeepseekV4DecoderLayer ----


def init_decoder_layer(layer, quant_config) -> None:
    """The ROCm state of DeepseekV4DecoderLayerBase.__init__. input_layernorm also emits the
    pre-quantized operand of the dense projections (whether wqkv_a consumes native MXFP8
    resolves on first use), and on gfx950 one launch runs hc_post, the pre-collapse and
    the mixing stats; the kernel only supports hc_mult 4."""
    layer.fused_rmsnorm_fp8_quant = gfx95_dense.fused_rmsnorm_fp8_quant_eligible(
        quant_config
    )
    layer.fused_rmsnorm_fake_quant = gfx95_dense.fused_rmsnorm_fake_quant_eligible(
        quant_config
    )
    layer._wqkv_a_native_consumer_checked = False
    layer._wqkv_a_native_consumer = False
    # Whether the layer can take the fused boundary; fused_boundary_this_step picks
    # the step's path. The AMD monokernel checks this at attach.
    layer.hc_boundary_fused = (
        _is_gfx95_supported and layer.hc_pre_from_prev_sublayer and layer.hc_mult == 4
    )


def fused_boundary_this_step(forward_batch) -> bool:
    """Whether this step's hc_boundary_fused layers take the fused mHC boundary.

    Mega-mHC runs the seam from forward_hc_pre_from_prev instead; running both would
    apply the same post twice. _post_fusion takes Mega-mHC on prefill only, so every
    other step keeps the fused boundary.
    """
    if not envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get():
        return True
    return not forward_batch.forward_mode.is_extend_without_speculative()


def hc_post(cfg, x, residual, post, comb) -> Optional[torch.Tensor]:
    """V4.1's gfx950 hc_post at 768-4096 rows: the split-H kernel with 2048-wide blocks,
    whose ordinary stores preserve locality for the following mHC reader; None elsewhere."""
    if not (
        _is_gfx95_supported
        and cfg.pre_from_prev
        and cfg.mult == 4
        and 768 <= x.shape[0] <= 4096
        and x.shape[1] == 5120
    ):
        return None
    return mhc_post_split_h(x, residual, post, comb, block_size=2048)


def _x_quant_e8m0(layer) -> bool:
    """Whether input_layernorm's fp8 operand goes out with ue8m0 scales: only when
    every dense projection reading it (wqkv_a, or wq_a + wkv) runs the e8m0 mxscale
    GEMM (SGLANG_DSV4_DENSE_MXSCALE). Resolved on first use, after weight load."""
    cached = layer.__dict__.get("_x_quant_e8m0")
    if cached is None:
        from sglang.srt.layers.quantization.fp8_utils import dense_mxscale_ready

        attn = layer.self_attn
        if getattr(attn, "fuse_wqa_wkv", False):
            consumers = (getattr(attn, "wqkv_a", None),)
        else:
            consumers = (getattr(attn, "wq_a", None), getattr(attn, "wkv", None))
        cached = all(c is not None for c in consumers) and dense_mxscale_ready(
            *consumers
        )
        layer.__dict__["_x_quant_e8m0"] = cached
    return cached


def input_norm(
    layer,
    hidden_states: torch.Tensor,
    allow_aiter_quant: bool,
    coefficients,
    fused_rmsnorm_fp8_quant,
) -> Tuple[torch.Tensor, Optional[object]]:
    """layer.input_layernorm(hidden_states) as (the bf16 norm attention reads, the
    pre-quantized operand of its dense projections or None). coefficients is the fused
    boundary's pending reduce + sinkhorn, hosted by the gfx950 norm launch when that one runs."""
    if layer.fused_rmsnorm_fp8_quant and allow_aiter_quant:
        if coefficients is not None:
            coefficients.materialize()
        x_quant, hidden_states = fused_rmsnorm_fp8_quant(
            hidden_states,
            layer.input_layernorm.weight,
            layer.rms_norm_eps,
            e8m0=_x_quant_e8m0(layer),
        )
        return hidden_states, x_quant
    if layer.fused_rmsnorm_fake_quant:
        return gfx95_dense.input_norm_fake_quant(layer, hidden_states, coefficients)
    if coefficients is not None:
        coefficients.materialize()
    return layer.input_layernorm(hidden_states), None


# ---- DeepseekV4ForCausalLM ----


def prepare_fused_wo_b(wo_b_layers) -> None:
    """Build the fused wo_b's weight copies and symmetric window up front: they are sized
    from configuration alone, so the memory profiler then sizes the KV cache around them.
    Call after process_weights_after_loading, which lays out the mxfp8 weights they copy
    (post_load_weights runs before it), with the wo_b of every MQALayer only: DSPARK's
    attention also has a wo_b but calls it directly."""
    mori_gemm_ar.prepare_fused_wo_b(wo_b_layers)
