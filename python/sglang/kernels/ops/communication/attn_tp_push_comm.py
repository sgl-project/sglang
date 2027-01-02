"""Fused single-kernel symmetric-memory push comm for attention-TP2."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# 128-byte cache-line stride per CTA (32 x int32); must match kFlagStrideU32.
FLAG_STRIDE_I32 = 32


@cache_once
def _jit_attn_tp_push_module() -> Module:
    return load_jit(
        "attn_tp_push_comm",
        cuda_files=["distributed/attn_tp_push_comm.cuh"],
        cuda_wrappers=[
            ("all_gather", "&AttnTpPushCommKernel::run_all_gather"),
            ("reduce_scatter", "&AttnTpPushCommKernel::run_reduce_scatter"),
        ],
    )


def warmup_attn_tp_push_kernel() -> None:
    """Compile/load the JIT module eagerly outside CUDA graph capture."""
    _jit_attn_tp_push_module()


@debug_kernel_api
def attn_tp_push_all_gather(
    output: torch.Tensor,
    shard: torch.Tensor,
    local_buf: torch.Tensor,
    peer_buf: torch.Tensor,
    local_flags: torch.Tensor,
    peer_flags: torch.Tensor,
    local_gen: torch.Tensor,
    *,
    rank: int,
    num_ctas: int,
    late_reader_cycles: int = 0,
) -> None:
    _jit_attn_tp_push_module().all_gather(
        output,
        shard,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_gen,
        rank,
        num_ctas,
        late_reader_cycles,
    )


@debug_kernel_api
def attn_tp_push_reduce_scatter(
    output: torch.Tensor,
    partial: torch.Tensor,
    local_buf: torch.Tensor,
    peer_buf: torch.Tensor,
    local_flags: torch.Tensor,
    peer_flags: torch.Tensor,
    local_gen: torch.Tensor,
    *,
    rank: int,
    num_ctas: int,
    late_reader_cycles: int = 0,
) -> None:
    _jit_attn_tp_push_module().reduce_scatter(
        output,
        partial,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_gen,
        rank,
        num_ctas,
        late_reader_cycles,
    )
