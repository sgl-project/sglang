# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM100/SM103 tcgen05.mma Block-4 GQ=16 QSA sparse prefill attention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEADS = 16
_KV_HEADS = 2
_HEAD_DIM = 256
_GQ = 16
_MAX_BATCH = 65535 // _KV_HEADS
# Crossover where tcgen05 GQ=16 beats both Triton and direct NVFP4 hwcvt:
# at <= 8192 KV tokens, union amplification is bounded (1.0x at 2K, ~2.0x at 8K),
# yielding 1.9x-3.5x speedup across 1K, 8K, and high-batch bs64x2K prefills.
_MAX_SEQLEN_K = 8192
_MIN_PREFILL_ROWS = 512


@cache_once
def _jit_qsa_tcgen05_prefill_sm100_module() -> Module:
    return load_jit(
        "qsa_tcgen05_prefill_sm100",
        cuda_files=["attention/qsa_tcgen05_prefill_sm100.cuh"],
        cuda_wrappers=[("run", "sglang::qsa_tcgen05_prefill_sm100::run")],
    )


def can_use_qsa_tcgen05_prefill_sm100(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    kv_lens: torch.Tensor,
    max_kv: int,
    compress_ratio: int,
    output_gate: Optional[torch.Tensor] = None,
) -> bool:
    arch = current_arch()
    if not (
        q.is_cuda
        and (arch.is_sm(10, 0) or arch.is_sm(10, 3))
        and not torch.compiler.is_compiling()
        and compress_ratio == 4
        and _MIN_PREFILL_ROWS <= q.shape[0]
        and 0 < max_kv <= _MAX_SEQLEN_K
        and q.ndim == 3
        and q.shape[1:] == (_HEADS, _HEAD_DIM)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.ndim == 3
        and v.ndim == 3
        and k.shape[1:] == (_KV_HEADS, _HEAD_DIM)
        and v.shape == k.shape
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and k.is_contiguous()
        and v.is_contiguous()
        and indices.ndim == 2
        and indices.dtype == torch.int32
        and indices.shape[0] == q.shape[0]
        and indices.shape[1] > 0
        and indices.is_contiguous()
        and cu_q.ndim == 1
        and cu_q.dtype == torch.int32
        and cu_q.is_contiguous()
        and cu_k.ndim == 1
        and cu_k.dtype == torch.int32
        and cu_k.is_contiguous()
        and kv_lens.ndim == 1
        and kv_lens.dtype == torch.int32
        and kv_lens.is_contiguous()
    ):
        return False
    num_seqs = cu_q.numel() - 1
    if not (
        0 < num_seqs <= _MAX_BATCH
        and cu_k.numel() == num_seqs + 1
        and kv_lens.numel() == num_seqs
    ):
        return False
    if output_gate is not None:
        if not (
            output_gate.is_cuda
            and output_gate.dtype == torch.bfloat16
            and output_gate.ndim == 3
            and output_gate.shape == q.shape
            and output_gate.stride(2) == 1
            and output_gate.data_ptr() % 16 == 0
            and (output_gate.stride(0) * 2) % 16 == 0
            and (output_gate.stride(1) * 2) % 16 == 0
        ):
            return False
    return k.data_ptr() % 16 == 0 and v.data_ptr() % 16 == 0


def qsa_tcgen05_prefill_sm100(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    max_q: int,
    max_kv: int,
    output_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = torch.empty_like(q)
    num_seqs = cu_q.numel() - 1
    max_groups = (max_q + _GQ - 1) // _GQ
    topk = indices.shape[1]
    num_blocks = (max_kv + 3) // 4
    max_union_blocks = min(num_blocks, _GQ * ((topk + 3) // 4 + 1))
    union_packed = torch.empty(
        (num_seqs, max_groups, max_union_blocks), dtype=torch.int32, device=q.device
    )
    union_counts = torch.empty(
        (num_seqs, max_groups), dtype=torch.int32, device=q.device
    )
    gate_arg = output_gate if output_gate is not None else out
    _jit_qsa_tcgen05_prefill_sm100_module().run(
        q,
        k,
        v,
        gate_arg,
        output_gate is not None,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        union_packed,
        union_counts,
        float(scale),
        int(max_q),
        int(max_kv),
    )
    return out
