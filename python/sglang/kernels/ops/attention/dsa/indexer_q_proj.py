# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GLM-5 DSA indexer q path for M <= 16 tokens in one launch.

Computes what ``wq_b`` (bf16 GEMM), the head-gate projection
``weights_proj(x.float()) * heads**-0.5`` and ``indexer_q_quant_head_gate(query, gate,
rotate=True, bf16_head_gate=False, gate_scale=1.0)`` compute, as one clustered kernel: the
wq_b and head-gate weights stream into shared memory before the PDL wait, so they load while
the predecessor (the q_a norm) runs. Optionally it reads the raw q_a and applies its RMSNorm
itself (bitwise the stock rmsnorm).

Numerics: the wq_b and head-gate sums are fp32 in a fixed order, so the bf16 query differs from
a split-K GEMM's by 1 ulp in a small fraction of elements (2 ulp seen in rare cancelled sums at
M = 16); the q path on a given query is bit-exact.

Coverage: SM100 / SM103 (DSMEM st.async, bulk copies), 32 heads x 128, q_lora 1536, hidden
4096, bf16 wq_b [4096, 1536] and fp32 weights_proj [32, 4096], 1 <= M <= 16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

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
Q_LORA_RANK = 1536
HIDDEN_SIZE = 4096
MAX_TOKENS = 16


@cache_once
def _jit_indexer_q_proj_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "indexer_q_proj",
        *args,
        cuda_files=["dsa/indexer_q_proj.cuh"],
        cuda_wrappers=[("run", f"sglang::IndexerQProj<{args}>::run")],
        cuda_arch_policy="specific",
    )


def prewarm_indexer_q_proj() -> None:
    _jit_indexer_q_proj_module()


def indexer_q_proj_supported(
    q_lora: torch.Tensor,
    x: torch.Tensor,
    wq_b: torch.Tensor,
    weights_proj: torch.Tensor,
) -> bool:
    """Whether the kernel takes these inputs; the caller checks for SM100 / SM103."""
    m = x.shape[0] if x.dim() == 2 else 0
    return (
        1 <= m <= MAX_TOKENS
        and q_lora.dim() == 2
        and q_lora.shape == (m, Q_LORA_RANK)
        and x.shape[1] == HIDDEN_SIZE
        and q_lora.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and q_lora.stride(1) == 1
        and x.stride(1) == 1
        and q_lora.stride(0) % 8 == 0
        and x.stride(0) % 4 == 0
        and q_lora.data_ptr() % 16 == 0
        and x.data_ptr() % 8 == 0
        and wq_b.dtype == torch.bfloat16
        and wq_b.shape == (NUM_HEADS * HEAD_DIM, Q_LORA_RANK)
        and wq_b.is_contiguous()
        and weights_proj.dtype == torch.float32
        and weights_proj.shape == (NUM_HEADS, HIDDEN_SIZE)
        and weights_proj.is_contiguous()
    )


def indexer_q_proj(
    q_lora: torch.Tensor,
    x: torch.Tensor,
    wq_b: torch.Tensor,
    weights_proj: torch.Tensor,
    softmax_scale: float,
    scale_fmt: Optional[str],
    *,
    q_norm_weight: Optional[torch.Tensor] = None,
    q_norm_eps: float = 1e-5,
    ext_query: Optional[torch.Tensor] = None,
    query_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(q_fp8 [M, 32, 128], weights [M, 32, 1])`` of the indexer q path.

    ``q_norm_weight``: ``q_lora`` is the raw q_a, normed in-kernel. ``ext_query`` [M, 4096] runs
    the q path on that query instead of ``q_lora @ wq_b.T``; ``query_out`` [M, 4096] receives the
    bf16 query (both for tests).
    """
    m = x.shape[0]
    q_fp8 = torch.empty(
        (m, NUM_HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=x.device
    )
    weights = torch.empty((m, NUM_HEADS, 1), dtype=torch.float32, device=x.device)
    _jit_indexer_q_proj_module().run(
        q_lora,
        x,
        wq_b,
        weights_proj,
        q_norm_weight,
        ext_query,
        query_out,
        q_fp8.view(torch.uint8),
        weights.view(m, NUM_HEADS),
        HEAD_DIM**-0.5,
        float(softmax_scale),
        NUM_HEADS**-0.5,
        float(q_norm_eps),
        scale_fmt is not None,
    )
    return q_fp8, weights
