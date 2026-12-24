# SPDX-License-Identifier: Apache-2.0
"""Blackwell direct paged NVFP4 QSA sparse prefill attention (H_q=16, H_kv=2, D=256)."""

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
_MAX_BATCH = 65535 // _KV_HEADS


@cache_once
def _jit_qsa_nvfp4_prefill_sm100_module() -> Module:
    return load_jit(
        "qsa_nvfp4_prefill_sm100",
        cuda_files=["attention/qsa_nvfp4_prefill_sm100.cuh"],
        cuda_wrappers=[("run", "sglang::qsa_nvfp4_prefill_sm100::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


def can_use_qsa_nvfp4_prefill_sm100(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    indices: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    output_gate: Optional[torch.Tensor] = None,
) -> bool:
    arch = current_arch()
    if not (
        q.is_cuda
        and (arch.is_sm(10, 0) or arch.is_sm(10, 3) or arch.is_sm(12, 0))
        and not torch.compiler.is_compiling()
        and q.ndim == 3
        and q.shape[1:] == (_HEADS, _HEAD_DIM)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and k_codes.ndim == 3
        and v_codes.ndim == 3
        and k_codes.dtype == torch.uint8
        and v_codes.dtype == torch.uint8
        and k_codes.shape[1:] == (_KV_HEADS, _HEAD_DIM // 2)
        and v_codes.shape == k_codes.shape
        and k_codes.is_contiguous()
        and v_codes.is_contiguous()
        and k_scales.ndim == 3
        and v_scales.ndim == 3
        and k_scales.dtype == torch.uint8
        and v_scales.dtype == torch.uint8
        and k_scales.shape[1:] == (_KV_HEADS, _HEAD_DIM // 16)
        and v_scales.shape == k_scales.shape
        and k_scales.shape[0] == k_codes.shape[0]
        and k_scales.is_contiguous()
        and v_scales.is_contiguous()
        and indices.ndim == 2
        and indices.dtype == torch.int32
        and indices.shape[0] == q.shape[0]
        and indices.shape[1] > 0
        and indices.stride(1) == 1
        and req_to_token.ndim == 2
        and req_to_token.dtype == torch.int32
        and req_to_token.stride(1) == 1
        and req_indices.ndim == 1
        and req_indices.dtype == torch.int32
        and req_indices.is_contiguous()
        and cu_q.ndim == 1
        and cu_q.dtype == torch.int32
        and cu_q.is_contiguous()
        and kv_lens.ndim == 1
        and kv_lens.dtype == torch.int32
        and kv_lens.is_contiguous()
    ):
        return False
    num_seqs = cu_q.numel() - 1
    if not (
        q.shape[0] > 0
        and 0 < num_seqs <= _MAX_BATCH
        and req_indices.numel() == num_seqs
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
            and output_gate.data_ptr() % 4 == 0
        ):
            return False
    return (
        k_codes.data_ptr() % 16 == 0
        and v_codes.data_ptr() % 16 == 0
        and k_scales.data_ptr() % 16 == 0
        and v_scales.data_ptr() % 16 == 0
    )


def qsa_nvfp4_prefill_sm100(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    indices: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    max_q: int,
    output_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = torch.empty_like(q)
    gate_arg = output_gate if output_gate is not None else out
    _jit_qsa_nvfp4_prefill_sm100_module().run(
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        gate_arg,
        output_gate is not None,
        out,
        indices,
        req_to_token,
        req_indices,
        cu_q,
        kv_lens,
        float(scale),
        int(max_q),
    )
    return out
