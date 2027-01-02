"""Attention compute kernels (Triton): decode / extend / prefill / metadata.

The Triton kernels migrated here live in this package
(``sglang.kernels.ops.attention.<module>``); import them from there. Their
``KernelSpec`` metadata is registered below for inventory (backend = Triton).
KV-cache write kernels went to the ``kvcache`` group instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.kernels import spec
from sglang.kernels.fused_op import register_cuda_fused_op
from sglang.kernels.registry import register_op
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

if TYPE_CHECKING:
    import torch

# (module, public_fn) migrated from layers/attention/triton_ops + model_executor.
_TRITON_KERNELS = [
    ("decode_attention", "decode_attention_fwd"),
    ("fp4_block16_attention", "decode_attention_fp4_block16_fwd"),
    ("fp4_block16_attention", "gather_dequant_fp4_block16_kv"),
    ("extend_attention", "extend_attention_fwd"),
    ("extend_attention", "build_unified_kv_indices"),
    ("prefill_attention", "context_attention_fwd"),
    ("merge_state", "merge_state_triton"),
    ("merge_state", "merge_attn_banks"),
    ("suffix_attention_merge", "merge_suffix_attention_in_place"),
    ("metadata", "get_num_kv_splits_triton"),
    ("metadata", "prepare_swa_spec_page_table_triton"),
    ("metadata", "normal_decode_set_metadata"),
    ("dsa.metadata", "fused_dsa_decode_metadata"),
    ("dsa.metadata", "fused_dsa_target_verify_metadata"),
    ("dsa.metadata", "fused_dsa_draft_extend_metadata"),
    ("dsa.kpool_metadata.decode", "fused_dsa_decode_metadata_kpool"),
    ("dsa.kpool_metadata.verify", "fused_dsa_target_verify_metadata_kpool"),
    ("dsa.kpool_metadata.draft_extend", "fused_dsa_draft_extend_metadata_kpool"),
    ("dsa.trivial_topk", "trivial_topk_transform"),
    ("rocm_mla_decode_rope", "decode_attention_fwd_grouped_rope"),
    ("verify_splitkv", "verify_splitkv_fwd"),
    ("unified_attention_3d_mtp", "unified_attention_3d_mtp_func"),
    ("pad", "pad_sequence_with_mask"),
    ("pad", "pad_draft_extend_query"),
    ("pad", "unpad_draft_extend_output"),
    ("pad", "seqlens_expand_triton"),
    ("position", "compute_position_triton"),
    ("table_qk_norm_rope", "table_qk_norm_rope_"),
    ("table_qk_norm_rope", "table_qk_norm_rope_fp8_kv"),
    ("dsv4.attn_metadata_kernels", "expand_prefill_causally"),
    ("dsv4.attn_metadata_kernels", "build_page_table_positions"),
    ("dsv4.attn_metadata_kernels", "build_causal_swa_page_indices"),
    ("kv_indices", "create_flashinfer_kv_indices_triton"),
    ("kv_indices", "create_flashmla_kv_indices_triton"),
    ("kv_indices", "create_chunked_prefix_cache_kv_indices"),
    ("kv_indices", "get_num_kv_index_blocks_flashmla"),
    ("kv_indices", "get_num_page_per_block_flashmla"),
    ("trtllm_mha_page_table", "build_trtllm_mha_page_table"),
    ("trtllm_mha_graph_metadata", "update_trtllm_mha_graph_metadata"),
    ("trtllm_mha_graph_metadata", "update_draft_step_seqlens"),
    ("aiter_unified_page_table", "scatter_ragged_to_page_table_kernel"),
    ("aiter_unified_page_table", "scatter_req_to_token_to_page_table_kernel"),
    ("fused_qk_rope_reshape_and_cache", "fused_qk_rope_reshape_and_cache"),
    ("mla_qk_prep", "concat_and_cast_mha_k_triton"),
    ("mla_fp8_cast", "mla_cast_fp8"),
    ("beam_shared_context", "shared_context_attention"),
    ("beam_shared_context_split_kv", "shared_context_attention_split_kv"),
    ("beam_shared_context_variable_width", "shared_context_attention_variable_width"),
    (
        "beam_shared_context_variable_width_stream_k",
        "shared_context_attention_variable_width_stream_k",
    ),
]
for _mod, _fn in _TRITON_KERNELS:
    register_op(f"attention.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

# SSA2 uses the same routing, compensation and merge on Hopper and Blackwell.
_SSA2_BLACKWELL = ((10, 0), (10, 3), (12, 0))
_SSA2_DEVICES = ((9, 0), *_SSA2_BLACKWELL)
for _op, _target, _sms in (
    ("ssa2_reorder", "routing:reorder", _SSA2_DEVICES),
    ("ssa2_select", "routing:select128", _SSA2_DEVICES),
    ("ssa2_compensate", "focus:compensate", _SSA2_DEVICES),
    ("ssa2_merge", "merge:combine", _SSA2_DEVICES),
    ("ssa2_sage", "sage:selected", _SSA2_DEVICES),
    ("ssa2_deco", "deco:selected", _SSA2_BLACKWELL),
):
    register_op(
        f"attention.{_op}",
        KernelBackend.KDA,
        capabilities=frozenset(
            CapabilityRequirement.cuda(min_sm=sm, max_sm=sm) for sm in _sms
        ),
        target=f"sglang.kernels.kda_kernels.ssa2.{_target}",
    )
del _op, _target, _sms

register_op("attention.qk_norm_rope", KernelBackend.JIT, spec.CUDA_ONLY)
register_op("attention.dcp_push_combine", KernelBackend.JIT, spec.CUDA_ONLY)
register_op("attention.ring_merge", KernelBackend.TRITON, spec.CUDA_ONLY)

register_op(
    "attention.kda_qwen38_qsa_sm121",
    KernelBackend.KDA,
    capabilities=frozenset(
        {CapabilityRequirement.cuda(min_sm=(12, 1), max_sm=(12, 1))}
    ),
    target="sglang.kernels.kda_kernels.qwen38_qsa_sm121:qwen38_qsa_sm121",
)


def can_use_kda_qwen38_qsa_sm121(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
) -> bool:
    """Check whether the packed decode fits the SM121 KDA kernel."""
    from sglang.kernels.kda_kernels.qwen38_qsa_sm121 import (
        can_use_qwen38_qsa_sm121,
    )

    return can_use_qwen38_qsa_sm121(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_k)


def qwen38_qsa_sm121_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int = 1,
    max_seqlen_k: int = 0,
    softmax_scale: float = 1.0,
    causal: bool = True,
    **_: object,
) -> torch.Tensor:
    """Run the SM121 KDA kernel for a single packed query per sequence."""
    del causal
    if max_seqlen_q != 1:
        raise ValueError(f"QSA requires max_seqlen_q=1, got {max_seqlen_q}")
    # The registered kernel validates the tensor contract for direct callers.
    return get_kernel("attention.kda_qwen38_qsa_sm121", KernelBackend.KDA)(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_k,
        softmax_scale,
    )


__all__ = ["can_use_kda_qwen38_qsa_sm121", "qwen38_qsa_sm121_varlen"]


for _mod, _fn in (
    # Flash Linear Attention
    ("fla.chunk", "chunk_gated_delta_rule"),
    ("fla.fused_recurrent", "fused_recurrent_gated_delta_rule"),
    ("fla.kda", "fused_recurrent_kda_fwd"),
    # Linear and MiniMax sparse attention
    ("linear.seg_la", "seg_la_fwd"),
    ("linear.lightning_attn", "lightning_attention"),
    ("linear.lightning_attn", "linear_decode_forward_triton"),
    ("minimax_sparse.decode.flash_with_topk_idx", "flash_decode_with_topk_idx"),
    ("minimax_sparse.prefill.flash_with_topk_idx", "flash_prefill_with_topk_index"),
    # DeepSeek DSA
    ("dsa.triton_sparse_mla", "triton_sparse_mla_fwd"),
    ("dsa.sparse_mqa_indexer", "quantize_sparse_mqa_queries"),
    ("dsa.sparse_mqa_indexer", "store_sparse_mqa_keys"),
    ("dsa.triton_sparse_mqa", "triton_sparse_mqa_fwd"),
    ("dsa.triton_sparse_mqa", "triton_sparse_mqa_fp8_fwd"),
    ("dsa.transform_index", "transform_index_page_table_prefill"),
    ("dsa.transform_index", "transform_index_page_table_decode"),
    ("dsa.transform_index", "prepare_trtllm_nope_sparse_metadata"),
    ("dsa.transform_index", "transform_index_page_table_dcp"),
    ("dsa.cp_split", "dsa_cp_interleave_q_seqs"),
    ("dsa.shard_q_layout", "swap_leading_dims"),
    # Generic attention
    ("utils", "mla_quantize_and_rope_for_fp8"),
    ("flash_mla_sm120", "flash_mla_with_kvcache_sm120"),
    ("dcp_kernels", "create_dcp_kv_indices"),
    ("dcp_kernels", "correct_attn_out"),
    ("dcp_kernels", "dcp_lse_combine_triton"),
    ("dcp_kernels", "dcp_pack_a2a_send"),
    ("pa_page_table", "_build_pa_page_table"),
    ("dsv4.triton_sparse_decode", "triton_sparse_attn_decode"),
    # RoPE and QK norm
    ("dsv4.rope", "precompute_freqs_cis"),
    ("fused_qk_norm_rope_store", "fused_qk_norm_rope_swa_store"),
    ("fused_qk_rmsnorm_rope_gate", "fused_qk_gemma_rmsnorm_rope_gate"),
    ("rotary_triton", "triton_mrope_fused"),
    ("rotary_triton", "triton_ernie45_rope_fused_inplace"),
    ("mrope", "apply_interleaved_rope_triton"),
):
    register_op(
        f"attention.{_fn.lstrip('_')}",
        KernelBackend.TRITON,
        target=f"sglang.kernels.ops.attention.{_mod}:{_fn}",
    )
del _mod, _fn


register_op(
    "attention.native_bf16_rope",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="rotary_triton",
)

# Kernels introduced with Kimi-K3, inventoried by logical operator group.
for _mod, _fn, _backend, _caps in [
    ("attn_res", "attn_res_fused_tma", KernelBackend.JIT, spec.CUDA_ONLY),
    ("attn_res_hip", "attn_res_hip", KernelBackend.TRITON, spec.HIP_ONLY),
    (
        "kda_decode_mtp",
        "fused_kda_decode_mtp_dspark",
        KernelBackend.CUTE_DSL,
        spec.CUDA_ONLY,
    ),
    (
        "kda_flydsl.kimi_k3_kda_decode",
        "flydsl_kimi_k3_kda_decode_with_f_b",
        KernelBackend.FLYDSL,
        spec.HIP_ONLY,
    ),
    # TODO(aiter#5882): remove once ROCm/aiter#5882 is in the aiter pin
    (
        "dsv4.flydsl_v4nm.mla_v4_decode",
        "flydsl_mla_decode_fwd_v4_nm",
        KernelBackend.FLYDSL,
        spec.HIP_ONLY,
    ),
    (
        "dsv4.flydsl_v4nm.mla_v4_decode",
        "flydsl_mla_v4_decode_fused",
        KernelBackend.FLYDSL,
        spec.HIP_ONLY,
    ),
    (
        "dflash_draft_swa_verify",
        "draft_swa_verify_fwd",
        KernelBackend.TRITON,
        spec.HIP_ONLY,
    ),
    (
        "dflash_draft_verify_metadata",
        "fill_draft_verify_metadata",
        KernelBackend.TRITON,
        spec.HIP_ONLY,
    ),
]:
    register_op(f"attention.{_fn}", _backend, _caps, module=_mod)
del _mod, _fn, _backend, _caps
register_op(
    "attention.fill_dspark_ring_window_buffer_hip",
    KernelBackend.TRITON,
    spec.HIP_ONLY,
    module="dspark_ring_window_hip",
)
# gfx950 DeepSeek-V4 attention block (srt/layers/attention/dsv4/hip_attn_block.py).
register_op(
    "attention.dsv4_fused_qkv_a_reduce_q_norm_quant",
    KernelBackend.TRITON,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.attention.dsv4.q_front_fused_hip:fused_qkv_a_reduce_q_norm_quant",
)
register_op(
    "attention.dsv4_compress_forward_bf16in",
    KernelBackend.JIT,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.attention.dsv4.compress:compress_forward_bf16in",
)
# Gluon kernel for decode rows over an FP8 KV cache (gate: srt qwen_sparse_attn_backend).
register_op(
    "attention.launch_gluon_qsa_sparse_attention_gfx950",
    KernelBackend.TRITON,
    spec.HIP_ONLY,
    module="qsa_sparse_attention_gluon_gfx950",
)
# Called through ops.attention.kda_fused_decode_gfx950, which checks for gfx950.
register_op(
    "attention.kda_decode_gfx950",
    KernelBackend.KDA,
    spec.HIP_ONLY,
    target="sglang.kernels.kda_kernels.kda_decode_gfx950:kda_decode_gfx950",
)


# Public entry points inventoried by logical operator group (RFC #29630).
register_op(
    "attention.cute_sparse_mla_h16_fwd",
    KernelBackend.CUTE_DSL,
    spec.CUDA_SM90_ONLY,
    module="dsv4.cute_sparse_mla_h16",
)
# Only Qwen4-35B-A3B's QSA prefill on SM90 (16 q / 2 KV heads, d 256, bf16 KV, 2051
# positions per row); sparse_attn's Triton kernels serve every other configuration
# (gate: srt qsa/sm90_prefill).
register_op(
    "attention.qsa_tile_union_prefill_sm90",
    KernelBackend.CUTE_DSL,
    spec.CUDA_SM90_ONLY,
    module="qsa_prefill.tile_union_sm90",
)
for _mod, _fn in (
    ("minicpm_sala.get_block_table", "get_block_table"),
    ("dsa.kpool_topk_transform", "fast_kpool_topk_transform_fused"),
    ("dsa.flashmla_token_pack", "flashmla_token_pack_prepare"),
    ("dsv4.topk", "topk_transform_kpool_v2"),
    ("dsv4.topk", "topk_transform_kpool_ragged_v2"),
):
    register_op(f"attention.{_fn}", KernelBackend.JIT, spec.CUDA_ONLY, module=_mod)
del _mod, _fn
register_op(
    "attention.step5_dsa_sparse_attention", KernelBackend.TRITON, spec.CUDA_ONLY
)
# Exactly the architectures DeepSelect and the Step5 block selector target.
_SM90_100_103_107 = frozenset(
    CapabilityRequirement.cuda(min_sm=sm, max_sm=sm)
    for sm in ((9, 0), (10, 0), (10, 3), (10, 7))
)
for _op, _caps in (
    ("attention.step5_dsa_indexer_norm_rope", spec.CUDA_ONLY),
    ("attention.step5_dsa_append_ring", spec.CUDA_SM89_PLUS),
    ("attention.step5_dsa_select_blocks", _SM90_100_103_107),
):
    register_op(_op, KernelBackend.TRITON, _caps, module="step5_dsa_indexer")
del _op, _caps
# tcgen05; built and checked on SM100 and SM103.
register_op(
    "attention.gdn_replayssm_verify_cuda",
    KernelBackend.JIT,
    spec.CUDA_SM100_OR_SM103,
    module="linear.gdn_replayssm_verify_cuda",
)
register_op(
    "attention.deep_select_topk",
    KernelBackend.JIT,
    _SM90_100_103_107,
    target="sglang.kernels.ops.attention.deep_select:topk",
)
for _op in (
    "attention.fused_k_indexer_norm_rope",
    "attention.fused_k_indexer_norm_rope_store",
    "attention.fused_k_indexer_norm_store",
):
    register_op(_op, KernelBackend.JIT, spec.CUDA_ONLY, module="dsa.indexer_k")
del _op
register_op(
    "attention.fused_rope_wo_a_bf16",
    KernelBackend.JIT,
    spec.CUDA_SM10X,
    module="dsv4.wo_a",
)
for _op, _mod in (
    ("attention.fp4_index_logits_decode", "dsv4.fp4_indexer"),
    ("attention.pack_prefix_current", "dllm_kv_pack"),
):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module=_mod)
del _op, _mod
register_op(
    "attention.flash_attn_gqa_512",
    KernelBackend.CUTE_DSL,
    module="flash_attention_v4",
    capabilities=frozenset(
        {CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(11, 9))}
    ),
)
register_op("attention.gemma_qkv_norm_rope", KernelBackend.TRITON, spec.CUDA_ONLY)
register_op(
    "attention.update_msa_v1_decode_plan",
    KernelBackend.TRITON,
    module="msa_v1.decode_plan",
)

for _fn in ("fp4_index_logits_paged", "finish_paged_indexer_topk"):
    register_op(
        f"attention.{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        module="dsv4.fp4_indexer",
    )
del _fn

# Muse Spark QK norm (+ RoPE, + KV store), built per layer: inventoried through
# its class methods.
register_cuda_fused_op(
    "attention.muse_spark_qk_norm_rope_store",
    "sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store:FusedQKNorm",
    KernelBackend.TRITON,
    KernelBackend.HELION,
)
# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md.
register_op(
    "attention.tlx_qk_norm_rope_kv_cache",
    KernelBackend.TLX,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.attention.tlx:qk_norm_rope_kv_cache",
)
register_op(
    "attention.tlx_paged_attention_decode",
    KernelBackend.TLX,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.attention.tlx:paged_attention_decode",
)
for _mod, _fn in [
    ("mla_qk_prep", "concat_and_cast_q_fp8_pad"),
    ("mla_qk_prep", "absorbed_bmm_concat_cast_q_fp8"),
    ("metadata", "q8kv8_topk_length_from_indices"),
    ("minimax_sparse.decode.topk_sparse", "flash_decode_with_gqa_share_sparse"),
    ("minimax_sparse.prefill.topk_sparse", "flash_prefill_with_gqa_share_sparse"),
]:
    register_op(f"attention.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn
register_op(
    "attention.absorbed_bmm_concat_cast_q_fp8",
    KernelBackend.JIT,
    capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 9))}),
    target="sglang.kernels.ops.attention.qprep_bf16_fp8_sm90:q8kv8_qprep_fwd",
)
register_op(
    "attention.topk_index_reduce",
    KernelBackend.TORCH,
    module="minimax_sparse.common.index",
)
# The context-parallel indexer serves only the gfx950 ROCm top-k contract.
for _fn in ("score_local_blocks", "select_local_candidates", "merge_candidates"):
    register_op(
        f"attention.{_fn}",
        KernelBackend.TRITON,
        spec.HIP_ONLY,
        module="minimax_sparse.decode.indexer_cp",
    )
del _fn
# Only the MiniMax-M3.1 TP8 contract on SM90 with float8_e4m3fn KV / index-K caches;
# the generic Triton kernels above serve every other configuration
# (gate: srt minimax_sparse_ops/sm90_sparse_attn).
register_op(
    "attention.flash_prefill_union_tile_fp8_sm90",
    KernelBackend.TRITON,
    spec.CUDA_SM90_ONLY,
    module="minimax_sparse.prefill.union_tile_fp8_sm90",
)
register_op(
    "attention.gluon_sparse_prefill",
    KernelBackend.AITER,
    spec.HIP_ONLY,
    module="minimax_sparse.prefill.gluon_prefill",
)
# Unlimited-OCR v2 DASH block-sparse attention: routing, attend, decode metadata.
for _mod, _fn, _backend in [
    ("attend", "dash_sparse_attn", KernelBackend.TRITON),
    ("route", "route_prefill_triton", KernelBackend.TRITON),
    ("route", "route_decode_triton", KernelBackend.TRITON),
    ("route", "win_bounds_decode", KernelBackend.TRITON),
    ("route", "kbar_refresh_tail_triton", KernelBackend.TRITON),
    ("route", "kbar_all_plan", KernelBackend.TORCH),
    ("route", "kbar_tail_plan", KernelBackend.TORCH),
    ("route", "prefill_row2req", KernelBackend.TORCH),
    ("decode_meta", "dash_decode_meta", KernelBackend.TRITON),
    ("decode_meta", "dash_decode_allow", KernelBackend.TRITON),
    ("decode_meta", "page2d_cos_sin", KernelBackend.TRITON),
    ("decode_meta", "local_union_fused", KernelBackend.TRITON),
    ("page2d_rope", "apply_page2d_rope", KernelBackend.TRITON),
    ("page2d_rope", "apply_page2d_rope_pair", KernelBackend.TRITON),
]:
    register_op(f"attention.{_fn}", _backend, module=f"unlimited_ocr_dash.{_mod}")
del _mod, _fn, _backend
register_op(
    "attention.dash_sparse_attn_decode",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="unlimited_ocr_dash.attend",
)
register_op(
    "attention.sam_rel_pos_attention",
    KernelBackend.TRITON,
    capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(8, 0))}),
)
register_op(
    "attention.mtp_verify_attn_fwd_asm",
    KernelBackend.JIT,
    spec.HIP_ONLY,
    module="vattn_asm_gfx950",
)
for _mod, _fn in [
    ("helion.kda_decode", "helion_fused_recurrent_kda_packed_decode"),
    ("helion.kda_replayssm", "helion_fused_recurrent_kda_replayssm_decode"),
    ("helion.kda_prefill", "chunk_kda"),
    ("helion.kda_verify", "helion_kda_verify"),
]:
    register_op(f"attention.{_fn}", KernelBackend.HELION, spec.CUDA_ONLY, module=_mod)
del _mod, _fn
register_op(
    "attention.fused_qkv_gating_gdn_prefill",
    KernelBackend.TRITON,
    spec.CUDA_OR_HIP,
    module="triton_gdn_fused_proj",
)
# tcgen05 + TMEM: datacenter Blackwell only (SM100 / SM103), not SM120.
for _mod, _fn in [
    ("linear.gdn_blackwell", "chunk_gated_delta_rule_cutedsl"),
    ("linear.kda_blackwell", "chunk_kda_cutedsl"),
    ("linear.kda_nvidia_prefill", "chunk_kda_fwd"),
]:
    register_op(
        f"attention.{_fn}", KernelBackend.CUTE_DSL, spec.CUDA_SM10X, module=_mod
    )
del _mod, _fn
# Exactly the kda_ptx_prefill.SM_ARCHS build targets (sm_100a, sm_103a).
register_op(
    "attention.chunk_kda_fwd",
    KernelBackend.JIT,
    spec.CUDA_SM100_OR_SM103,
    module="linear.kda_ptx_prefill",
)
# Called through ops.attention.linear.kda_gfx950_prefill, which checks for gfx950.
register_op(
    "attention.kda_prefill_gfx950",
    KernelBackend.KDA,
    spec.HIP_ONLY,
    target="sglang.kernels.kda_kernels.kda_prefill_gfx950:kda_prefill_gfx950",
)
# MmaMXF8Op assembles only for SM120 / SM121.
_SM120_OR_SM121 = frozenset(
    {CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 1))}
)
for _fn in ("fp8_attention", "fp8_attention_quantized"):
    register_op(
        f"attention.{_fn}",
        KernelBackend.CUTE_DSL,
        _SM120_OR_SM121,
        module="fp8_fa_sm120",
    )
# The fp8_attention prep split for a Ulysses exchange in the kernel's format.
for _fn in ("head_maximums", "head_scales", "quantize_heads_destination_major"):
    register_op(
        f"attention.fp8_attention_{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.attention.fp8_fa_sm120:{_fn}",
    )
del _fn
register_op(
    "attention.topk_page_table_transform_",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    module="topk_page_table",
)
register_op(
    "attention.topk_page_table_transform_",
    KernelBackend.TRITON,
    frozenset({CapabilityRequirement.MLU}),
    module="topk_page_table_mlu",
)
register_op(
    "attention.remap_dsa_seed_",
    KernelBackend.TRITON,
    frozenset({CapabilityRequirement.MLU}),
    module="topk_page_table_mlu",
)
# DSA prefill indexer top-k (sampled-threshold candidates + top-k), SM100 builds only. The optional
# HALOps wheel serves the same ops for shapes the in-repo kernels do not take.
for _fn in ("fp8_indexer_topk", "fp4_indexer_topk"):
    for _backend, _target in (
        (KernelBackend.JIT, f"indexer_topk:{_fn}"),
        (KernelBackend.HALOPS, f"halops_indexer_topk:halops_{_fn}"),
    ):
        register_op(
            f"attention.{_fn}",
            _backend,
            spec.CUDA_SM10X,
            target=f"sglang.kernels.ops.attention.dsa.litetopk_prefill.{_target}",
        )
del _fn, _backend, _target

# Muse Spark on Hopper: NVRTC verify (8-token chain / tree) and extend / mixed attention with fused
# QK-norm, RoPE, FP8 KV write and norm gate (sm_90a).
for _mod, _fn in (
    ("muse_spark_verify_sm90", "verify_attention"),
    ("muse_spark_extend_sm90", "extend_attention"),
):
    register_op(
        f"attention.muse_spark_{_fn}_sm90",
        KernelBackend.JIT,
        spec.CUDA_SM90_ONLY,
        target=f"sglang.kernels.ops.attention.{_mod}:{_fn}",
    )
del _mod, _fn

# Muse Spark on gfx950 (MI355X): Triton kernels the ROCm Muse Spark model and the aiter /
# Triton attention backends dispatch to by shape; registered for inventory.
for _mod, _fn in (
    # QK RMSNorm + interleaved RoPE + FP8 paged KV store, head_dim 64
    ("qk_norm_rope_cache", "qk_norm_rope_cache"),
    # QKV+gate split-K projection with the QK-norm/RoPE/FP8-cache epilogue
    ("qk_norm_rope_cache", "qkv_proj_qk_norm_rope_cache"),
    # 8-token GQA-8 verify on a 2047-token window, split-KV, FP8 KV page 16
    ("swa_verify_splitkv", "swa_verify_splitkv"),
    # 8-token GQA-8 verify, one 64-row tile per (request, KV head), split-KV
    ("gqa_verify_splitkv", "gqa_verify_splitkv"),
    # 8-token full-attention verify, both KV heads per program, split-KV
    ("gqa_verify_splitkv_2kv", "gqa_verify_splitkv_2kv"),
    # DFlash 8-row block extend over an FP8 prefix cache, split-KV, head_dim 128
    ("dflash_block_splitkv", "dflash_block_splitkv"),
    # FP8-Q extend, head_dim 64 GQA 8, FP8 paged KV (Gluon; full layers and the 2047 window)
    ("muse_extend_gluon", "muse_extend_attention"),
):
    register_op(f"attention.{_fn}", KernelBackend.TRITON, spec.HIP_ONLY, module=_mod)
del _mod, _fn

# Muse Spark on gfx950 (MI355X): TLX kernels of the same backends, each under the op of the
# Triton kernel whose arguments and results it shares.
for _op, _target in (
    (
        "qkv_proj_qk_norm_rope_cache",
        "qkv_proj_qk_norm_rope_cache_fused:qkv_proj_qk_norm_rope_cache_fused_tlx",
    ),
    ("gqa_verify_splitkv_2kv", "muse_verify_tlx:muse_verify_tlx"),
    ("muse_extend_attention", "muse_extend_tlx:muse_extend_attention_tlx"),
):
    register_op(
        f"attention.{_op}",
        KernelBackend.TLX,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.attention.{_target}",
    )
del _op, _target

# Muse Spark on gfx950 (MI355X): FlyDSL kernels of the same backends.
for _mod, _fn in (
    # 8-token full-attention verify, one wave per KV head, exact BF16, split-KV
    ("muse_verify_flydsl", "gqa_verify_flydsl"),
    # that verify on a length-balanced split-KV work list
    ("muse_verify_balanced", "gqa_verify_flydsl_balanced"),
    # 8-token verify on the 2047-token window, fixed splits over the window
    ("muse_verify_balanced", "swa_verify_flydsl"),
    # full-layer FP8-Q extend, head_dim 64 GQA 8, FP8 paged KV
    ("muse_extend_flydsl", "muse_extend_attention_fly"),
):
    register_op(f"attention.{_fn}", KernelBackend.FLYDSL, spec.HIP_ONLY, module=_mod)
del _mod, _fn
register_op(
    "attention.append_window_to_topk",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="dsa.append_window_to_topk",
)
# The UE8M0 packed scales are an SM100 layout.
register_op(
    "attention.postmix_fp8_wo_a_quant",
    KernelBackend.TRITON,
    spec.CUDA_SM100_PLUS,
    module="postmix_fp8_wo_a",
)
for _op in ("attention.indexer_q_quant_head_gate", "attention.indexer_head_gate"):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_SM89_PLUS, module="dsa.head_gate")
del _op
register_op(
    "attention.indexer_fp4_front_prenorm",
    KernelBackend.TRITON,
    spec.HIP_ONLY,
    module="dsa.fp4_index_hip",
)
# GLM LoopLM few-row sparse MLA decode over one or two KV banks: the Triton split-K serves
# every case; the fused CUDA kernels serve an fp8 KV cache on SM100 / SM103.
register_op(
    "attention.glm_loop_sparse_mla_decode",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    target="sglang.kernels.ops.attention.glm_loop_sparse_decode:sparse_mla_decode",
)
register_op(
    "attention.glm_loop_sparse_mla_decode",
    KernelBackend.JIT,
    spec.CUDA_SM100_OR_SM103,
    target="sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode:sparse_mla_decode_fp8",
)
for _mod, _fn in (
    ("dsa.flashindexer_select_heads", "flashindexer_select_heads_fused"),
    ("dsv4.fp4_indexer", "finish_prefill_indexer_topk"),
    ("dsv4.candidate_blocks", "select_candidate_block_ids_triton"),
    ("dfly", "build_dfly_sparse_indices_stacked"),
):
    register_op(f"attention.{_fn}", KernelBackend.TRITON, spec.CUDA_ONLY, module=_mod)
del _mod, _fn

for _mod, _fn in (
    ("verify_prepare", "prepare_verify_members"),
    ("verify_commit", "commit_verify_pending_cuda"),
):
    register_op(
        f"attention.ling_csa_{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.attention.ling.csa_{_mod}:{_fn}",
    )
del _mod, _fn

register_op("attention.ssmax_scale_q", KernelBackend.TRITON, module="ssmax")

register_op(
    "attention.inkling2_rel_verify_mxfp8_partials_sm120",
    KernelBackend.JIT,
    _SM120_OR_SM121,
    target="sglang.kernels.ops.attention.inkling2_rel_verify_mxfp8_sm120:rel_verify_mxfp8_partials_sm120",
)


for _name in ("video_rotary", "temporal_rotary", "apply_rotary"):
    register_op(
        f"attention.vidu_s3_{_name}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.attention.vidu_s3_rope:{_name}",
    )
del _name

register_op(
    "attention.sparse_gqa_prefill_sm120",
    KernelBackend.JIT,
    frozenset({CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 0))}),
)

register_op(
    "attention.clover_local_memory_triton",
    KernelBackend.TRITON,
    spec.CUDA_SM9X_SM10X,
    module="clover_gdn_triton",
)
