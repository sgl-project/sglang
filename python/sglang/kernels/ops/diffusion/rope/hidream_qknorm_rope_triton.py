# SPDX-License-Identifier: Apache-2.0
"""One-launch Q/K RMSNorm + rotate-half RoPE for HiDream-O1-Image (BF16).

``HiDreamO1Attention`` applies per-head ``RMSNorm(head_dim, eps)`` to the
strided ``[B, S, H, D]`` slices of the packed qkv projection and then runs
rotate-half RoPE on both.  Because ``head_dim`` is 128, ``RMSNorm.forward_cuda``
dispatches to ``triton_one_pass_rms_norm``; the layer therefore issues four
launches (two norms, two RoPEs) over the same q/k bytes.  This kernel folds
them into one launch while reproducing both bf16 rounding chains exactly:

* norm: the fp32 ``sum(x * x) / 128`` / ``rsqrt(mean_square + eps)`` of
  ``_rms_norm_tiled_onepass`` over the same ``(BLOCK_ROWS, 128)`` tile, with the
  single bf16 store boundary before the RoPE products (``(x * rstd * w).to(bf16)``);
* rope: ``qwen3_apply_rotary_pos_emb``'s bf16 rounding -- each product rounds to
  bf16, then the two products sum once into the bf16 output:
  ``out1 = rn(x1 * c1) - rn(x2 * s1)``, ``out2 = rn(x2 * c2) + rn(x1 * s2)``.

The q/k inputs are read in place from the packed projection, so they only need
``stride(-1) == 1``, ``stride(-2) == 128`` and a token stride of at least
``heads * 128``.  Request sizes (rows, heads, strides) are runtime arguments;
only the row tile is a Triton ``tl.constexpr``.

The reference norm tiles q and k separately with
``min(16, next_pow2(max(1, rows // 512)))`` rows, and Triton's ``tl.sum``
lowering uses one reduction tree for 1/2/4-row tiles and another, stable tree
for 8/16-row tiles.  ``q`` and ``k`` have different head counts, so their row
counts can land in different classes; the predicate therefore accepts only
shapes whose two reference tiles are both at least 8 rows (``rows >= 2560``),
where the fused kernel's 16-row tile reproduces them bit for bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_HEAD_DIM = 128


def can_use_hidream_qknorm_rope(q, k, q_weight, k_weight, cos, sin) -> bool:
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or torch.version.hip is not None
        or not q.is_cuda
        or q.ndim != 4
        or q.shape[-1] != _HEAD_DIM
        or q.numel() == 0
        or k.ndim != 4
        or k.shape[:2] != q.shape[:2]
        or k.shape[-1] != _HEAD_DIM
        or k.shape[-2] == 0
        or q.stride(-1) != 1
        or q.stride(-2) != _HEAD_DIM
        or k.stride(-1) != 1
        or k.stride(-2) != _HEAD_DIM
        or q.stride(1) < q.shape[-2] * _HEAD_DIM
        or k.stride(1) < k.shape[-2] * _HEAD_DIM
        # Batch and token share a single linear index.
        or q.stride(0) != q.shape[1] * q.stride(1)
        or k.stride(0) != k.shape[1] * k.stride(1)
    ):
        return False
    rows_q = q.shape[0] * q.shape[1] * q.shape[-2]
    rows_k = k.shape[0] * k.shape[1] * k.shape[-2]
    # Reference tile rows = min(16, next_pow2(max(1, rows // 512))); both sides
    # must be in the >= 8-row reduction-tree class the fused tile matches.
    if rows_q < 5 * 512 or rows_k < 5 * 512:
        return False
    # The kernel's pointer offsets are signed 32-bit; the packed inputs span
    # the full token stride (v included), so bound each input's span.
    if q.shape[0] * q.stride(0) >= 2**31 or k.shape[0] * k.stride(0) >= 2**31:
        return False
    if any(
        t.device != q.device or t.dtype != torch.bfloat16
        for t in (q, k, q_weight, k_weight, cos, sin)
    ):
        return False
    if any(
        t.shape != (_HEAD_DIM,) or not t.is_contiguous() for t in (q_weight, k_weight)
    ):
        return False
    table_shape = q.shape[:2] + (_HEAD_DIM,)
    return all(t.shape == table_shape and t.is_contiguous() for t in (cos, sin))


@triton.jit(do_not_specialize=["rows"])
def _hidream_qknorm_rope_kernel(
    Q,
    K,
    WQ,
    WK,
    Cos,
    Sin,
    OQ,
    OK,
    rows,
    heads,
    kv_heads,
    q_stride,
    k_stride,
    eps,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    valid = row < rows
    total_heads = heads + kv_heads
    token = row // total_heads
    head = row % total_heads
    is_q = head < heads

    cols = tl.arange(0, 128)[None, :]
    mask = valid[:, None]
    q_off = token[:, None] * q_stride + head[:, None] * 128 + cols
    k_off = token[:, None] * k_stride + (head[:, None] - heads) * 128 + cols
    x = tl.load(tl.where(is_q[:, None], Q + q_off, K + k_off), mask, 0.0).to(tl.float32)

    # Same tile and arithmetic as _rms_norm_tiled_onepass (head_dim == 128).
    mean_square = tl.sum(x * x, axis=1, keep_dims=True) / 128
    rstd = tl.math.rsqrt(mean_square + eps)
    wq = tl.load(WQ + cols)
    wk = tl.load(WK + cols)
    w = tl.where(is_q[:, None], wq, wk)
    norm = (x * rstd * w).to(tl.bfloat16).to(tl.float32)

    # Rotate-half: split the head into its two halves and keep the eager
    # rounding boundary after each product.
    x1, x2 = tl.split(tl.permute(tl.reshape(norm, (BLOCK_ROWS, 2, 64)), (0, 2, 1)))
    half = tl.arange(0, 64)[None, :]
    cos_off = token[:, None] * 128 + half
    c1 = tl.load(Cos + cos_off, mask, 0.0).to(tl.float32)
    c2 = tl.load(Cos + cos_off + 64, mask, 0.0).to(tl.float32)
    s1 = tl.load(Sin + cos_off, mask, 0.0).to(tl.float32)
    s2 = tl.load(Sin + cos_off + 64, mask, 0.0).to(tl.float32)
    o1 = round_bf16_to_fp32(x1 * c1) + round_bf16_to_fp32(-x2 * s1)
    o2 = round_bf16_to_fp32(x2 * c2) + round_bf16_to_fp32(x1 * s2)
    out = tl.reshape(tl.permute(tl.join(o1, o2), (0, 2, 1)), (BLOCK_ROWS, 128))

    oq_off = (token[:, None] * heads + head[:, None]) * 128 + cols
    ok_off = (token[:, None] * kv_heads + (head[:, None] - heads)) * 128 + cols
    tl.store(tl.where(is_q[:, None], OQ + oq_off, OK + ok_off), out, mask)


@replay_launches
def hidream_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not can_use_hidream_qknorm_rope(q, k, q_weight, k_weight, cos, sin):
        raise ValueError("unsupported HiDream QK norm + RoPE input")
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[-2]
    assert dim == _HEAD_DIM and k.shape[-1] == _HEAD_DIM
    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    rows = batch * tokens * (heads + kv_heads)
    block_rows = min(16, triton.next_power_of_2(max(1, rows // 512)))
    with torch.cuda.device(q.device):
        _hidream_qknorm_rope_kernel[(triton.cdiv(rows, block_rows),)](
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            q_out,
            k_out,
            rows,
            heads,
            kv_heads,
            q.stride(1),
            k.stride(1),
            eps,
            BLOCK_ROWS=block_rows,
        )
    return q_out, k_out
