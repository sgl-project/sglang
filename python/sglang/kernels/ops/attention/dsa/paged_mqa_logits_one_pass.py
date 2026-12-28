# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM's FP8 paged MQA logits with all of a request's rows in one Q block.

``deep_gemm.fp8_paged_mqa_logits`` packs 4 rows (128 / 32 heads) per Q block, so a request's
n = 6 verify rows stream its index K twice (a next_n = 6 call) or six times (one call row per
request). These kernels read each index-K page once per request and reduce every logit with
DeepGEMM's fp32 sequence: the logits are bit-identical to DeepGEMM's on every row's valid
positions (and, like DeepGEMM's with ``clean_logits=False``, garbage past them).

Coverage: SM100 / SM103, 32 heads x 128, FP8 E4M3 Q and index K with a fp32 scale per key,
64-token pages ([pages, 64 * 132] uint8 pool), 5..7 rows per request.
- ``paged_mqa_logits_one_pass``: any batch, DeepGEMM's schedule metadata for the 2D lengths.
- ``paged_mqa_logits_one_pass_b1``: one request, no schedule metadata; tiles are taken from a
  device counter, so CTAs placed late on SMs held by a co-running kernel take less work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_HEADS = 32
HEAD_DIM = 128
PAGE_SIZE = 64
SUPPORTED_ROWS = (5, 6, 7)

_Q_STAGES = 2
_KV_STAGES = 5
_B1_KV_STAGES = {5: 10, 6: 10, 7: 9}
_CUDA_FLAGS = [
    "--expt-extended-lambda",
    "--diag-suppress=39,161,174,177,186,940",
    "-Xptxas=--register-usage-level=10",
]

_tile_counters: Dict[int, torch.Tensor] = {}


def is_supported(rows: int, page_size: int = PAGE_SIZE) -> bool:
    return rows in SUPPORTED_ROWS and page_size == PAGE_SIZE


@cache_once
def _jit_one_pass_module(rows: int) -> Module:
    args = make_cpp_args(rows, _Q_STAGES, _KV_STAGES, is_arch_support_pdl())
    return load_jit(
        "paged_mqa_logits_one_pass",
        *args,
        cuda_files=["dsa/paged_mqa_logits_one_pass.cuh"],
        cuda_wrappers=[("run", f"sglang::PagedMQALogitsOnePass<{args}>::run")],
        extra_dependencies=["deep_gemm"],
        extra_cuda_cflags=_CUDA_FLAGS,
        cuda_arch_policy="specific",
    )


@cache_once
def _jit_one_pass_b1_module(rows: int, prewait: bool) -> Module:
    args = make_cpp_args(rows, _B1_KV_STAGES[rows], prewait, is_arch_support_pdl())
    return load_jit(
        "paged_mqa_logits_one_pass_b1",
        *args,
        cuda_files=["dsa/paged_mqa_logits_one_pass_b1.cuh"],
        cuda_wrappers=[("run", f"sglang::PagedMQALogitsOnePassB1<{args}>::run")],
        extra_dependencies=["deep_gemm"],
        extra_cuda_cflags=_CUDA_FLAGS,
        cuda_arch_policy="specific",
    )


def _get_tile_counters(device: torch.device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    counters = _tile_counters.get(index)
    if counters is None:
        counters = torch.zeros(2, dtype=torch.int32, device=device)
        _tile_counters[index] = counters
    return counters


def prepare_paged_mqa_logits_one_pass(
    rows: int, device: torch.device, *, b1_prewait: bool | None = None
) -> None:
    """Build the modules for ``rows`` and allocate the B = 1 tile counters.

    Call before CUDA-graph capture.
    """
    _jit_one_pass_module(rows)
    if b1_prewait is not None:
        _jit_one_pass_b1_module(rows, b1_prewait)
        _get_tile_counters(device)


def _logits_width(max_context_len: int) -> int:
    return -(-max_context_len // 512) * 512


def _as_kv_pool(kv_cache: torch.Tensor) -> torch.Tensor:
    kv = kv_cache if kv_cache.dtype == torch.uint8 else kv_cache.view(torch.uint8)
    return kv.view(kv.shape[0], -1)


def paged_mqa_logits_one_pass(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_context_len: int,
) -> torch.Tensor:
    """``deep_gemm.fp8_paged_mqa_logits(q_fp8, kv_cache, weights, context_lens, block_table,
    schedule_metadata, max_context_len, clean_logits=False)`` for ``q_fp8`` [B, n, 32, 128],
    ``context_lens`` [B, n] and its DeepGEMM schedule metadata."""
    batch, rows = q_fp8.shape[0], q_fp8.shape[1]
    logits = torch.empty(
        (batch * rows, _logits_width(max_context_len)),
        dtype=torch.float32,
        device=q_fp8.device,
    )
    _jit_one_pass_module(rows).run(
        q_fp8.reshape(batch * rows, NUM_HEADS, HEAD_DIM).view(torch.uint8),
        _as_kv_pool(kv_cache),
        weights,
        context_lens,
        block_table,
        schedule_metadata,
        logits,
    )
    return logits[:, :max_context_len]


def paged_mqa_logits_one_pass_b1(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_context_len: int,
    *,
    prewait: bool,
) -> torch.Tensor:
    """``paged_mqa_logits_one_pass`` for one request (``q_fp8`` [1, n, 32, 128]), without schedule
    metadata. ``prewait`` reads the lengths, the block table and the first index-K tiles before
    the PDL wait: only correct when the stream predecessor writes none of them. Launches on one
    stream at a time per device (the launches share the device's tile counters)."""
    rows = q_fp8.shape[1]
    logits = torch.empty(
        (rows, _logits_width(max_context_len)),
        dtype=torch.float32,
        device=q_fp8.device,
    )
    _jit_one_pass_b1_module(rows, prewait).run(
        q_fp8.reshape(rows, NUM_HEADS, HEAD_DIM).view(torch.uint8),
        _as_kv_pool(kv_cache),
        weights,
        context_lens,
        block_table,
        _get_tile_counters(q_fp8.device),
        logits,
    )
    return logits[:, :max_context_len]
