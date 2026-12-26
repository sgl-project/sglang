# SPDX-License-Identifier: Apache-2.0
"""Dense ring attention with PyTorch's online output and LSE rounding."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _ring_merge_kernel(
    Out,
    Lse,
    BlockOut,
    BlockLse,
    Merged,
    MergedLse,
    seq_len,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.program_id(1)
    pos = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = pos < seq_len
    lse_idx = head * seq_len + pos
    row = (pos * HEADS + head).to(tl.int64)
    offsets = row[:, None] * DIM + tl.arange(0, DIM)[None, :]
    a = tl.load(Lse + lse_idx, valid, other=0.0)
    b = tl.load(BlockLse + lse_idx, valid, other=0.0)
    x = tl.load(Out + offsets, valid[:, None], other=0.0).to(tl.float32)
    y = tl.load(BlockOut + offsets, valid[:, None], other=0.0).to(tl.float32)

    # Match _SDPAMerger's sigmoid and logsigmoid, including the separate
    # rounding of the multiply and subtract in its eager output update.
    delta = a - b
    weight = tl.div_rn(1.0, 1.0 + libdevice.exp(delta))
    log_weight = tl.minimum(delta, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(delta)))
    tl.store(MergedLse + lse_idx, a - log_weight, valid)
    tl.store(Merged + offsets, x - weight[:, None] * (x - y), valid[:, None])


def ring_merge(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
    *,
    final: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge a BF16 [1, S, H, 128] partial and FP32 [1, H, S] LSE on CUDA.

    Keep the accumulator in FP32 until the final BF16 store.
    """
    batch, seq_len, heads, dim = out.shape
    if (
        batch != 1
        or dim != 128
        or block_out.shape != out.shape
        or lse.shape != (batch, heads, seq_len)
        or block_lse.shape != lse.shape
        or out.dtype not in (torch.bfloat16, torch.float32)
        or block_out.dtype != torch.bfloat16
        or lse.dtype != torch.float32
        or block_lse.dtype != torch.float32
        or not out.is_cuda
        or not all(
            t.device == out.device and t.is_contiguous()
            for t in (out, lse, block_out, block_lse)
        )
    ):
        raise ValueError("Expected contiguous dense ring attention partials on one GPU")

    merged = torch.empty_like(out, dtype=block_out.dtype if final else torch.float32)
    merged_lse = torch.empty_like(lse)
    rows = 16
    _ring_merge_kernel[(triton.cdiv(seq_len, rows), heads)](
        out,
        lse,
        block_out,
        block_lse,
        merged,
        merged_lse,
        seq_len,
        heads,
        dim,
        rows,
        enable_fp_fusion=False,
    )
    return merged, merged_lse
