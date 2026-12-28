# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JIT SM89+ PTX FP8 MQA scoring kernels for QSA (decode & relative prefill)."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import get_activation_cuda_cflags
from sglang.kernels.spec import KernelBackend

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)


@cache_once
def _jit_qsa_mqa_module() -> Module:
    """Compile and cache the JIT QSA FP8 MQA scoring module."""
    return load_jit(
        "qsa_mqa",
        cuda_files=["attention/qsa_mqa.cuh"],
        cuda_wrappers=[
            ("decode", "sglang::qsa_mqa::qsa_mqa_decode_fp8"),
            ("prefill_relative", "sglang::qsa_mqa::qsa_mqa_prefill_relative_fp8"),
        ],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def _is_cuda_sm_supported(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    forced = get_fused_op_backend()
    if forced is not None and forced is not KernelBackend.JIT:
        return False
    if device is not None and device.type != "cuda":
        return False
    return current_arch().is_sm_at_least(8, 9)


def can_use_qsa_mqa_decode_jit(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    *,
    num_query_heads: Optional[int] = None,
) -> bool:
    if not q.is_cuda or q.ndim != 3 or k_cache.ndim != 4:
        return False
    if not _is_cuda_sm_supported(q.device):
        return False
    query_heads, head_dim = int(q.shape[1]), int(q.shape[2])
    eff_heads = query_heads if num_query_heads is None else int(num_query_heads)
    if eff_heads != 4 or query_heads < 4 or head_dim != 128:
        return False
    if (
        int(k_cache.shape[1]) != 16
        or int(k_cache.shape[2]) != 1
        or int(k_cache.shape[3]) != 128
    ):
        return False
    return q.dtype == torch.float8_e4m3fn and k_cache.dtype == torch.float8_e4m3fn


def can_use_qsa_mqa_prefill_relative_jit(
    q: torch.Tensor,
    k: torch.Tensor,
) -> bool:
    if not q.is_cuda or q.ndim != 3 or k.ndim != 3:
        return False
    if not _is_cuda_sm_supported(q.device):
        return False
    if (
        int(q.shape[1]) != 4
        or int(q.shape[2]) != 128
        or int(k.shape[1]) != 1
        or int(k.shape[2]) != 128
    ):
        return False
    return q.dtype == torch.float8_e4m3fn and k.dtype == torch.float8_e4m3fn


def _select_decode_ctas_per_req(num_reqs: int) -> int:
    if num_reqs <= 8:
        return 64
    if num_reqs <= 36:
        return 32
    if num_reqs <= 96:
        return 16
    return 8


def _align_logits_width(width: int) -> int:
    # Ragged top-k v2 loads four fp32 scores at a time; pad storage stride only.
    return ((width + 3) // 4) * 4


def qsa_mqa_decode_fp8_jit(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Compute paged FP8 QSA MQA decode scores using the JIT PTX kernel."""
    padded_len = _align_logits_width(int(max_model_len))
    if min_scored_len > 0:
        logits = torch.empty(
            (q.shape[0], padded_len), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (q.shape[0], padded_len),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if not q.shape[0] or not max_model_len or not page_table.shape[1]:
        return logits[:, :max_model_len]

    if rows_per_request in (1, 2, 3, 4):
        group_rows = rows_per_request
    elif rows_per_request > 4 and rows_per_request % 4 == 0:
        group_rows = 4
    else:
        group_rows = 1

    q_c = q.contiguous()
    k_c = k_cache.contiguous()
    pt_c = page_table.to(device=q.device, dtype=torch.int32).contiguous()
    cl_c = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    num_reqs = (int(q_c.shape[0]) + group_rows - 1) // group_rows
    ctas = _select_decode_ctas_per_req(num_reqs)
    scale = float(score_scale) if score_scale is not None else math.sqrt(q.shape[2])

    _jit_qsa_mqa_module().decode(
        q_c,
        k_c,
        pt_c,
        cl_c,
        logits,
        int(group_rows),
        int(ctas),
        int(min_scored_len),
        scale,
    )
    return logits[:, :max_model_len]


def qsa_mqa_prefill_relative_fp8_jit(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute request-relative FP8 QSA MQA prefill scores using the JIT PTX kernel."""
    rows, head_dim = int(q.shape[0]), int(q.shape[2])
    keys = int(k.shape[0])
    width = max(int(width), 1)
    padded_width = _align_logits_width(width)
    if rows == 0 or keys == 0:
        return torch.full(
            (rows, padded_width), -float("inf"), dtype=torch.float32, device=q.device
        )[:, :width]

    q_c = q.contiguous()
    k_c = k[:, 0].contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    logits = torch.empty((rows, padded_width), dtype=torch.float32, device=q.device)
    scale = float(score_scale) if score_scale is not None else math.sqrt(head_dim)

    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    row_blocks = (rows + 31) // 32
    max_k_tiles = max(1, (width + 63) // 64)
    wanted = max(1, (4 * num_sms + row_blocks - 1) // max(row_blocks, 1))
    key_splits = min(wanted, max_k_tiles, 32)

    _jit_qsa_mqa_module().prefill_relative(
        q_c, k_c, starts, ends, logits, scale, int(key_splits)
    )
    return logits[:, :width]


def prewarm_qsa_mqa_jit(device: torch.device | None = None) -> bool:
    """Pre-compile the QSA FP8 MQA JIT module (decode + prefill) before graph capture."""
    if not _is_cuda_sm_supported(device):
        return False
    _jit_qsa_mqa_module()
    return True


__all__ = [
    "can_use_qsa_mqa_decode_jit",
    "can_use_qsa_mqa_prefill_relative_jit",
    "prewarm_qsa_mqa_jit",
    "qsa_mqa_decode_fp8_jit",
    "qsa_mqa_prefill_relative_fp8_jit",
]
