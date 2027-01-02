"""FlashIndexer head selection: a learned gate keeps the top indexer heads' q and weights of every row."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

_BLOCK_M = 32
_BLOCK_K = 64
_BLACKWELL_CLUSTER_MAX_TOKENS = 1024


@cache_once
def _jit_flashindexer_select_heads_module(w_is_bf16: bool, use_pdl: bool):
    args = make_cpp_args(w_is_bf16, use_pdl)
    return load_jit(
        "flashindexer_select_heads",
        *args,
        cuda_files=["dsa/flashindexer_select_heads.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"dsa::flashindexer::FlashIndexerSelectHeadsKernel<{args}>::run",
            )
        ],
    )


def _use_blackwell_cluster_path(
    tokens: int,
    num_heads: int,
    hidden_size: int,
    q: torch.Tensor,
    weights: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    hidden: torch.Tensor,
) -> bool:
    if (
        tokens <= 0
        or tokens > _BLACKWELL_CLUSTER_MAX_TOKENS
        or num_heads <= 0
        or num_heads > 64
        or hidden_size < 128
        or hidden_size % 64 != 0
        or os.environ.get("TRITON_INTERPRET") == "1"
        or not q.is_cuda
        or torch.version.hip is not None
        or hidden.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or bias.dtype != torch.float32
        or weights.dtype not in (torch.float32, torch.bfloat16)
    ):
        return False
    major, _ = torch.cuda.get_device_capability(q.device)
    if major < 10:
        return False
    cuda_ver = torch.version.cuda
    if cuda_ver is not None:
        parts = cuda_ver.split(".")
        if len(parts) >= 2 and (int(parts[0]), int(parts[1])) < (12, 9):
            return False
    return True


def flashindexer_select_heads_unsupported_reason(
    num_heads: int, hidden_size: int, topk_heads: int
) -> Optional[str]:
    # The kernel spans all heads with one tl.arange, as the N of a tl.dot (>= 16), and tiles hidden by _BLOCK_K.
    min_heads = max(topk_heads, 16)
    if num_heads < min_heads or num_heads & (num_heads - 1) or hidden_size % _BLOCK_K:
        return (
            f"needs a power-of-two head count >= {min_heads} and hidden size "
            f"divisible by {_BLOCK_K}, got n_heads={num_heads}, hidden={hidden_size}"
        )
    return None


@triton.jit
def _flashindexer_select_heads_kernel(
    hidden_ptr,  # [B, HIDDEN] bf16
    weight_ptr,  # [NH, HIDDEN] bf16 (Linear weight, row = head)
    bias_ptr,  # [NH] fp32
    w_gate_ptr,  # [B, NH] fp32 or bf16 (per-row per-head weights; promoted in-kernel)
    q_i32_ptr,  # [B, NH, HDI32] int32
    q_sel_i32_ptr,  # [B, TOPK, HDI32] int32 (out)
    w_sel_ptr,  # [B, TOPK] fp32 or bf16 (out)
    B,
    HIDDEN: tl.constexpr,
    NH: tl.constexpr,
    TOPK: tl.constexpr,
    HDI32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_GDC: tl.constexpr = False,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)  # [BM]
    m_mask = offs_m < B
    offs_n = tl.arange(0, NH)  # [NH]

    acc = tl.zeros((BLOCK_M, NH), dtype=tl.float32)
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)  # [BK]
        h_tile = tl.load(
            hidden_ptr + offs_m[:, None] * HIDDEN + offs_k[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )  # [BM,BK] bf16
        w_tile = tl.load(
            weight_ptr + offs_n[None, :] * HIDDEN + offs_k[:, None]
        )  # [BK,NH] bf16
        acc = tl.dot(h_tile, w_tile, acc)  # [BM,NH]

    # Raw gate logits, no activation: rank by gate + bias, scale the kept weight by the gate.
    gates = acc  # [BM,NH]
    scores = gates + tl.load(bias_ptr + offs_n).to(tl.float32)[None, :]
    # PDL: wait for compute_q after the gate GEMM, before the w_vec/q_i32 loads.
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    w_vec = tl.load(
        w_gate_ptr + offs_m[:, None] * NH + offs_n[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)  # [BM,NH]; promote in-register so caller can pass bf16

    d = tl.arange(0, HDI32)  # [HDI32]
    NEG_INF = -float("inf")
    cur = scores
    for i in range(TOPK):
        idx = tl.argmax(cur, axis=1).to(tl.int32)  # [BM] i-th largest head
        sel_mask = offs_n[None, :] == idx[:, None]  # [BM,NH]
        cur = tl.where(sel_mask, NEG_INF, cur)
        gate_at = tl.sum(tl.where(sel_mask, gates, 0.0), axis=1)  # [BM]
        w_at = tl.sum(tl.where(sel_mask, w_vec, 0.0), axis=1)  # [BM]
        tl.store(w_sel_ptr + offs_m * TOPK + i, w_at * gate_at, mask=m_mask)
        q_off = offs_m[:, None] * NH * HDI32 + idx[:, None] * HDI32 + d[None, :]
        q_vec = tl.load(q_i32_ptr + q_off, mask=m_mask[:, None], other=0)  # [BM,HDI32]
        out_off = offs_m[:, None] * TOPK * HDI32 + i * HDI32 + d[None, :]
        tl.store(q_sel_i32_ptr + out_off, q_vec, mask=m_mask[:, None])

    # PDL: all stores are done, so let the downstream logits kernel launch.
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def flashindexer_select_heads_fused(
    q: torch.Tensor,
    weights: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    hidden: torch.Tensor,
    topk_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gate GEMM, top-k and q gather in one kernel: q [T, NH, D] fp8 or bf16, weights [T, NH] fp32 or bf16,
    gate_weight [NH, HIDDEN] and hidden [T, HIDDEN] bf16, bias [NH] fp32; NH and HIDDEN as the unsupported
    reason admits. Returns q [T, topk_heads, D] and weights [T, topk_heads] in the input dtypes."""
    tokens, num_heads, head_dim = q.shape
    assert weights.shape == (tokens, num_heads), tuple(weights.shape)
    assert hidden.shape[0] == tokens, tuple(hidden.shape)
    # Fp4Indexer selects on its bf16 q (quantized after), so count bytes, not elems.
    head_dim_i32 = head_dim * q.element_size() // 4
    q_sel_i32 = q.new_empty((tokens, topk_heads, head_dim_i32), dtype=torch.int32)
    w_sel = weights.new_empty((tokens, topk_heads))

    # PDL chains compute_q -> FlashIndexer -> logits on SM90+; not under TRITON_INTERPRET.
    pdl_enabled = is_arch_support_pdl() and os.environ.get("TRITON_INTERPRET") != "1"
    if _use_blackwell_cluster_path(
        tokens, num_heads, hidden.shape[-1], q, weights, gate_weight, bias, hidden
    ):
        mod = _jit_flashindexer_select_heads_module(
            weights.dtype == torch.bfloat16, pdl_enabled
        )
        mod.run(
            hidden.contiguous(),
            gate_weight.contiguous(),
            bias.contiguous(),
            weights.contiguous(),
            q.contiguous().view(torch.int32),
            q_sel_i32,
            w_sel,
        )
        return q_sel_i32.view(torch.uint8).view(q.dtype), w_sel

    pdl_kwargs = (
        {"USE_GDC": True, "launch_pdl": True} if pdl_enabled else {"USE_GDC": False}
    )
    _flashindexer_select_heads_kernel[(triton.cdiv(tokens, _BLOCK_M),)](
        hidden.contiguous(),
        gate_weight.contiguous(),
        bias.contiguous(),
        weights.contiguous(),
        q.contiguous().view(torch.int32),
        q_sel_i32,
        w_sel,
        tokens,
        HIDDEN=hidden.shape[-1],
        NH=num_heads,
        TOPK=topk_heads,
        HDI32=head_dim_i32,
        BLOCK_M=_BLOCK_M,
        BLOCK_K=_BLOCK_K,
        **pdl_kwargs,
    )
    return q_sel_i32.view(torch.uint8).view(q.dtype), w_sel
