# SPDX-License-Identifier: Apache-2.0
"""Shape and op routing for ``sgl_amd_mono.ops`` (gfx950 FlyDSL op kernels).

Every lookup returns ``(target, "")`` on match or ``(None, reason)`` explaining why
no kernel serves the call (unsupported ISA, unknown op, or import failure).
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

SUPPORTED_ISAS = frozenset({"gfx950"})

# Canonical op name -> "module[:attribute]" target under sgl_amd_mono.ops.
# Op-first layout: ops/<family>/<model>/<dtype>/<shape>/ (plus ops/common and ops/gemm/common).
OPS: dict[str, str] = {
    # Shared FlyDSL / HIP / warmup helpers (no AITER, no SGLang)
    "common.buffer_ops": "sgl_amd_mono.ops.common.buffer_ops",
    "common.hip_runtime": "sgl_amd_mono.ops.common.hip_runtime",
    "common.shuffle": "sgl_amd_mono.ops.common.shuffle",
    "common.tensor_shim": "sgl_amd_mono.ops.common.tensor_shim",
    "common.warm_up": "sgl_amd_mono.ops.common.warm_up",
    # GEMM (shared MXFP8 tile generators + MiniMax-M3.1 shapes)
    "gemm.common.mxfp8": "sgl_amd_mono.ops.gemm.common.gemm",
    "gemm.common.mxfp8_decode": "sgl_amd_mono.ops.gemm.common.mxfp8_gemm_decode",
    "gemm.minimax_m31.bf16.n50016_k6144": "sgl_amd_mono.ops.gemm.minimax_m31.bf16.n50016_k6144",
    "gemm.minimax_m31.bf16.n50016_k6144.host": "sgl_amd_mono.ops.gemm.minimax_m31.bf16.n50016_k6144.host",
    "gemm.minimax_m31.bf16.n200064_k256.host": "sgl_amd_mono.ops.gemm.minimax_m31.bf16.n200064_k256.host",
    "gemm.minimax_m31.bf16.concat_n1536_k30720.host": "sgl_amd_mono.ops.gemm.minimax_m31.bf16.concat_n1536_k30720.host",
    "gemm.minimax_m31.bf16.concat_n1536_k30720.comm": "sgl_amd_mono.ops.gemm.minimax_m31.bf16.concat_n1536_k30720.comm",
    "gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072": "sgl_amd_mono.ops.gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072",
    "gemm.minimax_m31.mxfp8.n2560_k6144": "sgl_amd_mono.ops.gemm.minimax_m31.mxfp8.n2560_k6144",
    "gemm.minimax_m31.mxfp8.n6144_k2048": "sgl_amd_mono.ops.gemm.minimax_m31.mxfp8.n6144_k2048",
    "gemm.minimax_m31.mxfp8.n6144_k8192": "sgl_amd_mono.ops.gemm.minimax_m31.mxfp8.n6144_k8192",
    "gemm.minimax_m31.mxfp8.n50016_k6144": "sgl_amd_mono.ops.gemm.minimax_m31.mxfp8.n50016_k6144",
    "gemm.minimax_m31.mxfp8.n50016_k6144.host": "sgl_amd_mono.ops.gemm.minimax_m31.mxfp8.n50016_k6144.host",
    "gemm.minimax_m31.mxfp8.qkv_peer_slab_n10240_k6144": "sgl_amd_mono.ops.gemm.minimax_m31.mxfp8.qkv_peer_slab_n10240_k6144.gfx950",
    # Activation
    "activation.minimax_m31.mxfp8.swiglu_oai_i3072": "sgl_amd_mono.ops.activation.minimax_m31.mxfp8.swiglu_oai_i3072",
    # Attention
    "attention.minimax_m31.nvfp4.sparse_decode_gqa16_d128_p128_top16": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.sparse_decode_gqa16_d128_p128_top16",
    "attention.minimax_m31.nvfp4.sparse_decode_frozen": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.sparse_decode_gqa16_d128_p128_top16.m31_sparse_frozen",
    "attention.minimax_m31.nvfp4.sparse_decode_fused": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.sparse_decode_gqa16_d128_p128_top16.m31_sparse_fused",
    "attention.minimax_m31.nvfp4.sparse_decode_fp8": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.sparse_decode_gqa16_d128_p128_top16.m31_sparse_fp8",
    "attention.minimax_m31.nvfp4.sparse_prefill_gqa16_d128_p128_top16": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.sparse_prefill_gqa16_d128_p128_top16.host",
    "attention.minimax_m31.nvfp4.norm_rope_insert_d128_rot64_p128": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.norm_rope_insert_d128_rot64_p128",
    "attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128",
    "attention.minimax_m31.nvfp4.live_qkv_insert": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128.m31_live_kernel",
    "attention.minimax_m31.nvfp4.wr3_qkv_insert": "sgl_amd_mono.ops.attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128.m31_wr3_kernel",
    "attention.minimax_m31.fp8.draft_prefix_gqa16_d128": "sgl_amd_mono.ops.attention.minimax_m31.fp8.draft_prefix_gqa16_d128",
    "attention.minimax_m31.fp8.norm_rope_insert_d128_rot64": "sgl_amd_mono.ops.attention.minimax_m31.fp8.norm_rope_insert_d128_rot64",
    "attention.minimax_m31.fp8.norm_rope_insert_d128_rot64.qkv_host": "sgl_amd_mono.ops.attention.minimax_m31.fp8.norm_rope_insert_d128_rot64.qkv_norm_rope_insert.host",
    # Sparse Indexer
    "indexer.minimax_m31.nvfp4.d128_p128_top16": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.hip_ipc": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.hip_ipc",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.reference": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.reference",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.prefill_top16": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.prefill_top16",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.score_decode": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.score_decode",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.split4_host": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.split4.host",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.topk": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.topk",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.wide_top16": "sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.topk.m31_wide_top16",
    # MoE
    "moe.minimax_m31.mxfp4.h6144_i768_e128_top4": "sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4",
    # Norm + fused AllReduce-Add-RMSNorm
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144": "sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce": "sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_add_rmsnorm",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host": "sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_add_rmsnorm.host",
    "norm.minimax_m31.mxfp8.gemma_rmsnorm_bf16_h6144": "sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_rmsnorm_bf16_h6144",
    "norm.minimax_m31.mxfp8.allreduce_gemma_bf16_h6144": "sgl_amd_mono.ops.norm.minimax_m31.mxfp8.allreduce_gemma_bf16_h6144",
    # Collectives / Comm
    "comm.minimax_m31.int8.pull_collectives_ranks4_host": "sgl_amd_mono.ops.comm.minimax_m31.int8.pull_collectives_ranks4.host",
    "comm.minimax_m31.int8.seq_parallel_handoffs_h6144_q2048_ranks4": "sgl_amd_mono.ops.comm.minimax_m31.int8.seq_parallel_handoffs_h6144_q2048_ranks4",
    "comm.minimax_m31.bf16.sdma_push_ranks4_hsa": "sgl_amd_mono.ops.comm.minimax_m31.bf16.sdma_push_ranks4.hsa_runtime",
    "comm.minimax_m31.bf16.all_to_all_n50016_ranks4": "sgl_amd_mono.ops.comm.minimax_m31.bf16.all_to_all_n50016_ranks4",
    "comm.minimax_m31.bf16.all_to_all_n50016_ranks4_host": "sgl_amd_mono.ops.comm.minimax_m31.bf16.all_to_all_n50016_ranks4.host",
    "comm.minimax_m31.i64.all_gather_c7_ranks4": "sgl_amd_mono.ops.comm.minimax_m31.i64.all_gather_c7_ranks4",
    "comm.minimax_m31.i64.all_gather_sampler_c8_ranks4": "sgl_amd_mono.ops.comm.minimax_m31.i64.all_gather_sampler_c8_ranks4",
    # Dense decoder helpers
    "decoder.minimax_m31.mxfp8.dense_h6144_i3072_ranks4": "sgl_amd_mono.ops.decoder.minimax_m31.mxfp8.dense_h6144_i3072_ranks4",
    # Embedding
    "embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144": "sgl_amd_mono.ops.embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144",
    "embedding.minimax_m31.bf16.vocab_gather_h6144": "sgl_amd_mono.ops.embedding.minimax_m31.bf16.vocab_gather_h6144",
    # Sampling
    "sampling.minimax_m31.f32.top_p_mask_v200064": "sgl_amd_mono.ops.sampling.minimax_m31.f32.top_p_mask_v200064",
    "sampling.minimax_m31.f32.multinomial_indexed_v200064": "sgl_amd_mono.ops.sampling.minimax_m31.f32.multinomial_indexed_v200064",
    "sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_host": "sgl_amd_mono.ops.sampling.minimax_m31.bf16.gumbel_partials_bias_v200064.host",
    "sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_ref": "sgl_amd_mono.ops.sampling.minimax_m31.bf16.gumbel_partials_bias_v200064.reference",
    "sampling.minimax_m31.bf16.gumbel_combine_markov_embed_v200064_r256_host": "sgl_amd_mono.ops.sampling.minimax_m31.bf16.gumbel_combine_markov_embed_v200064_r256.host",
    "sampling.minimax_m31.bf16.markov_w2_gumbel_argmax": "sgl_amd_mono.ops.sampling.minimax_m31.bf16.markov_w2_gumbel_argmax",
}


def available() -> tuple[str, ...]:
    """All canonical op names provided by ``sgl_amd_mono.ops``."""
    return tuple(sorted(OPS))


def route_shape(
    *,
    family: str,
    model: str,
    dtype: str,
    shape: str,
    isa: Optional[str] = "gfx950",
) -> tuple[Optional[Any], str]:
    """Look up an op by ``(family, model, dtype, shape)``."""
    name = f"{family}.{model}.{dtype}.{shape}"
    return resolve(name, isa=isa)


def resolve(name: str, *, isa: Optional[str] = "gfx950") -> tuple[Optional[Any], str]:
    """Resolve canonical op ``name`` for ``isa``, returning ``(op, "")`` or ``(None, reason)``."""
    if isa is not None and isa not in SUPPORTED_ISAS:
        return None, (
            f"sgl_amd_mono.ops op {name!r} supports {sorted(SUPPORTED_ISAS)}, "
            f"not {isa!r}"
        )
    path = OPS.get(name)
    if path is None:
        return None, f"sgl_amd_mono.ops has no op named {name!r}"
    mod_name, _, attr = path.partition(":")
    try:
        mod = importlib.import_module(mod_name)
        target = getattr(mod, attr) if attr else mod
    except Exception as exc:
        return None, f"sgl_amd_mono.ops op {name!r} ({path}) failed to import: {type(exc).__name__}: {exc}"
    return target, ""
