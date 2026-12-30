from __future__ import annotations

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


@cache_once
def dcp_topk_peer_merge_module(num_ranks: int, topk: int, cand_k: int):
    args = make_cpp_args(num_ranks, topk, cand_k)
    return load_jit(
        "sail_dcp_topk_peer_merge",
        *args,
        cuda_files=["sail/dsa_dcp_topk_merge.cuh"],
        cuda_wrappers=[("dcp_topk_merge", f"SailDcpTopKMergeKernel<{args}>::run")],
    )


@cache_once
def _dcp_push_combine_occupancy_module(world_size):
    args = make_cpp_args(world_size, is_arch_support_pdl())
    return load_jit(
        "sail_dsa_dcp_push_combine_occupancy",
        *args,
        cuda_files=["sail/dsa_dcp_push_combine.cuh"],
        cuda_wrappers=[
            (
                "max_active_blocks",
                f"SailDcpPushCombineKernel<{args}>::max_active_blocks",
            )
        ],
        extra_cuda_cflags=["-O3"],
    )


def dcp_push_combine_max_active_blocks(world_size, device_id):
    return int(
        _dcp_push_combine_occupancy_module(world_size).max_active_blocks(device_id)
    )


@cache_once
def _fused_k_module(dtype, page_size, dcp_size, dcp_rank):
    args = make_cpp_args(dtype, page_size, dcp_size, dcp_rank)
    return load_jit(
        "sail_dsa_k_mxfp4",
        *args,
        cuda_files=["sail/dsa_indexer_k.cuh"],
        cuda_wrappers=[("forward", f"SailFusedKIndexerMXFP4Kernel<{args}>::forward")],
    )


def fused_k_norm_rope_store_mxfp4(
    keys,
    cache,
    loc,
    weight,
    bias,
    eps,
    cos_sin_cache,
    positions,
    *,
    page_size,
    dcp_size=1,
    dcp_rank=0,
):
    """SAIL leading-RoPE LayerNorm + MXFP4 + paged store."""
    _fused_k_module(keys.dtype, page_size, dcp_size, dcp_rank).forward(
        keys,
        cache,
        loc.to(torch.int64).contiguous(),
        weight,
        bias,
        cos_sin_cache,
        positions,
        float(eps),
    )


@cache_once
def _fused_q_module(dtype, fp4):
    args = make_cpp_args(dtype, False)
    name = (
        "FusedQIndexerRopeFirstFp4QuantKernel"
        if fp4
        else "FusedQIndexerRopeFirstInt8Kernel"
    )
    return load_jit(
        "sail_dsa_q_fp4" if fp4 else "sail_dsa_q_int8",
        *args,
        cuda_files=["sail/dsa_indexer_q.cuh"],
        cuda_wrappers=[("forward", f"{name}<{args}>::forward")],
    )


def fused_q_rope_quant(q, gate, gate_scale, cos_sin_cache, positions, *, fp4):
    """Fused SAIL V3.2 leading-RoPE quantization, without V4/V4.1 tail-RoPE or Hadamard."""
    q = q.contiguous()
    gate = gate.contiguous()
    weights = torch.empty(
        (*q.shape[:-1], 1),
        dtype=torch.bfloat16 if fp4 else torch.float32,
        device=q.device,
    )
    module = _fused_q_module(q.dtype, fp4)
    if fp4:
        packed = torch.empty((*q.shape[:-1], 64), dtype=torch.int8, device=q.device)
        scales = torch.empty(q.shape[:-1], dtype=torch.int32, device=q.device)
        module.forward(
            q,
            packed,
            scales,
            gate,
            weights,
            float(gate_scale),
            cos_sin_cache,
            positions,
        )
        return (packed, scales), weights
    quant = torch.empty_like(q, dtype=torch.int8)
    module.forward(q, quant, gate, weights, float(gate_scale), cos_sin_cache, positions)
    return quant, weights
