# SPDX-License-Identifier: Apache-2.0
"""SM120 direct candidate-block FP4 sparse MQA logits for DeepSeek-V4.1 indexers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_HEADS = (32, 64)


@cache_once
def is_sm120_fp4_sparse_mqa_supported() -> bool:
    if torch.version.cuda is None or not torch.cuda.is_available():
        return False
    arch = current_arch()
    return arch.is_sm(12, 0) or arch.is_sm(12, 1)


@cache_once
def _jit_fp4_sparse_mqa_sm120_module() -> Module:
    if not is_sm120_fp4_sparse_mqa_supported():
        raise RuntimeError("fp4_sparse_mqa_logits_sm120 requires NVIDIA SM120 or SM121")
    args = make_cpp_args(is_arch_support_pdl())
    kernel = f"sglang::fp4_sparse_mqa_sm120::Fp4SparseMqaSm120Kernel<{args}>"
    return load_jit(
        make_name("fp4_sparse_mqa_logits_sm120"),
        *args,
        cuda_files=["deepseek_v4/fp4_sparse_mqa_logits_sm120.cuh"],
        cuda_wrappers=[
            ("build_schedule", f"{kernel}::build_schedule"),
            ("sparse_logits_h32", f"{kernel}::sparse_logits<32>"),
            ("sparse_logits_h64", f"{kernel}::sparse_logits<64>"),
        ],
    )


def preload_fp4_sparse_mqa_logits_sm120() -> None:
    if is_sm120_fp4_sparse_mqa_supported():
        _jit_fp4_sparse_mqa_sm120_module()


def build_sparse_indexer_schedule_sm120(
    blocks: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Build ``[rows, (1 + topk_blocks) * 4]`` uint8 schedule storing per-row valid
    block counts and physical pool block IDs for :func:`fp4_paged_sparse_mqa_logits_sm120`."""
    rows, topk_blocks = blocks.shape
    schedule = torch.empty(
        (rows, (1 + topk_blocks) * 4), dtype=torch.uint8, device=blocks.device
    )
    _jit_fp4_sparse_mqa_sm120_module().build_schedule(
        blocks, seq_lens.contiguous(), page_table, schedule, page_size
    )
    return schedule


def fp4_paged_sparse_mqa_logits_sm120(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    schedule: torch.Tensor,
    topk_blocks: int,
) -> torch.Tensor:
    """bf16 logits ``[rows, topk_blocks * 8]`` of the published candidate blocks on SM120."""
    rows, _, heads, _ = q_fp4.shape
    if heads not in _SUPPORTED_HEADS:
        raise ValueError(f"Unsupported index head count {heads}; expected 32 or 64")
    if weights.dtype != torch.bfloat16:
        weights = weights.to(torch.bfloat16)
    logits = torch.empty(
        (rows, topk_blocks * CANDIDATE_BLOCK_SIZE),
        dtype=torch.bfloat16,
        device=q_fp4.device,
    )
    mod = _jit_fp4_sparse_mqa_sm120_module()
    fn = mod.sparse_logits_h32 if heads == 32 else mod.sparse_logits_h64
    fn(q_fp4, q_sf, k_cache, weights, schedule, logits, topk_blocks)
    return logits
