# SPDX-License-Identifier: Apache-2.0
"""Packed Z-Image Q/K RMSNorm and RoPE in one pass, with Z-Image's rounding.

``ZImageRMSNorm`` deliberately does not upcast: the mean square, the ``+ eps``, the
reciprocal square root, and each of the two weight multiplies round to bf16, so the
eager chain and the fused native norm kernel agree bit-for-bit. Re-running RoPE on
that result costs a second full read and write of q and k, which this kernel folds
into the norm pass while keeping every one of those roundings.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_HEAD_DIM = 128


def can_use_zimage_strided_qknorm_rope(
    q, k, q_weight, k_weight, cos_sin_cache, positions=None
) -> bool:
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or torch.version.hip is not None
        or not q.is_cuda
        or q.ndim != 4
        or q.shape[-1] != _HEAD_DIM
        or q.numel() == 0
        or k.shape != q.shape
        or k.stride() != q.stride()
        or q.stride(-1) != 1
        or q.stride(-2) != _HEAD_DIM
        or q.stride(0) != q.shape[1] * q.stride(1)
        or q.stride(1) < q.shape[-2] * _HEAD_DIM
    ):
        return False
    rows = q.shape[0] * q.shape[1] * q.shape[2]
    if rows * _HEAD_DIM >= 2**31:
        # the kernel's output offsets are 32-bit
        return False
    if any(
        t.device != q.device or t.dtype != torch.bfloat16
        for t in (q, k, q_weight, k_weight)
    ):
        return False
    if any(
        t.shape != (_HEAD_DIM,) or not t.is_contiguous() for t in (q_weight, k_weight)
    ):
        return False
    if not (
        isinstance(cos_sin_cache, torch.Tensor)
        and cos_sin_cache.device == q.device
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape[0] >= q.shape[1]
        and cos_sin_cache.shape[1] == _HEAD_DIM
        and cos_sin_cache.is_contiguous()
    ):
        return False
    if positions is not None and not (
        isinstance(positions, torch.Tensor)
        and positions.device == q.device
        and positions.dtype == torch.int64
        and positions.ndim == 1
        and positions.numel() == q.shape[0] * q.shape[1]
        and positions.is_contiguous()
    ):
        return False
    return True


@triton.jit
def _zimage_strided_qknorm_rope_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cache_ptr,
    positions_ptr,
    qo_ptr,
    ko_ptr,
    n_rows,
    n_tokens,
    n_heads,
    token_stride,
    cache_stride,
    eps,
    BLOCK_ROWS: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
    dims = tl.arange(0, 128)[None, :]
    if tl.program_id(1) == 0:
        x_ptr, w_ptr, y_ptr = q_ptr, qw_ptr, qo_ptr
    else:
        x_ptr, w_ptr, y_ptr = k_ptr, kw_ptr, ko_ptr

    token = rows // n_heads
    offset = token.to(tl.int64) * token_stride + (rows % n_heads) * 128
    x = tl.load(x_ptr + offset + dims, mask=rows < n_rows, other=0.0)

    sq = (x * x).to(tl.bfloat16)

    # Lane t's serial accumulation of contiguous elements 8t..8t+7: peel the
    # 8-element groups apart with ordered tl.split chains (loads stay one
    # coalesced pass) and add them in exact serial order in fp32.
    g = tl.reshape(sq, (BLOCK_ROWS, 128 // 8, 4, 2), can_reorder=False)
    p0, p1 = tl.split(g)  # elements (0,2,4,6) / (1,3,5,7)
    p00, p01 = tl.split(
        tl.reshape(p0, (BLOCK_ROWS, 128 // 8, 2, 2), can_reorder=False)
    )  # (0,4) / (2,6)
    p10, p11 = tl.split(
        tl.reshape(p1, (BLOCK_ROWS, 128 // 8, 2, 2), can_reorder=False)
    )  # (1,5) / (3,7)
    s0, s4 = tl.split(tl.reshape(p00, (BLOCK_ROWS, 128 // 8, 1, 2), can_reorder=False))
    s2, s6 = tl.split(tl.reshape(p01, (BLOCK_ROWS, 128 // 8, 1, 2), can_reorder=False))
    s1, s5 = tl.split(tl.reshape(p10, (BLOCK_ROWS, 128 // 8, 1, 2), can_reorder=False))
    s3, s7 = tl.split(tl.reshape(p11, (BLOCK_ROWS, 128 // 8, 1, 2), can_reorder=False))
    acc = tl.reshape(s0, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    acc = acc + tl.reshape(s1, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    acc = acc + tl.reshape(s2, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    acc = acc + tl.reshape(s3, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    acc = acc + tl.reshape(s4, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    acc = acc + tl.reshape(s5, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    acc = acc + tl.reshape(s6, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    acc = acc + tl.reshape(s7, (BLOCK_ROWS, 128 // 8)).to(tl.float32)
    # shfl-down butterfly over the 16 lane partials (lanes 16..31 hold the
    # additive identity in aten's 32-lane warp, so their stage is an exact
    # no-op): acc[i] += acc[i + half] for half in (8, 4, 2, 1).
    acc = tl.sum(tl.reshape(acc, (BLOCK_ROWS, 2, 8), can_reorder=False), axis=1)
    acc = tl.sum(tl.reshape(acc, (BLOCK_ROWS, 2, 4), can_reorder=False), axis=1)
    acc = tl.sum(tl.reshape(acc, (BLOCK_ROWS, 2, 2), can_reorder=False), axis=1)
    ssum = tl.sum(acc, axis=1)
    ms = (ssum / 128).to(tl.bfloat16)
    # aten adds the python-float eps in fp32 opmath, then rsqrt rounds to bf16.
    rstd = tl.rsqrt((ms.to(tl.float32) + eps).to(tl.bfloat16).to(tl.float32)).to(
        tl.bfloat16
    )

    weight = tl.load(w_ptr + dims)
    normalized = (
        ((x.to(tl.float32) * rstd.to(tl.float32)[:, None]).to(tl.bfloat16) * weight)
        .to(tl.bfloat16)
        .to(tl.float32)
    )

    # Interleaved (GPT-J) rotation over the whole head, in fp32 like FlashInfer.
    even, odd = tl.split(tl.reshape(normalized, (BLOCK_ROWS, 64, 2)))
    if HAS_POSITIONS:
        pos = tl.load(positions_ptr + token, mask=rows < n_rows, other=0)
    else:
        pos = token % n_tokens
    half = tl.arange(0, 64)[None, :]
    cos = tl.load(cache_ptr + pos * cache_stride + half, mask=rows < n_rows, other=0.0)
    sin = tl.load(
        cache_ptr + pos * cache_stride + 64 + half,
        mask=rows < n_rows,
        other=0.0,
    )
    # A subtraction from +0 canonicalizes signed zeros, so flip the sign bit of
    # the odd lane explicitly, as FlashInfer's even-lane negation does.
    negative_odd = (odd.to(tl.int32, bitcast=True) ^ -2147483648).to(
        tl.float32, bitcast=True
    )
    rotated_even = tl.fma(even, cos, negative_odd * sin)
    rotated_odd = tl.fma(odd, cos, even * sin)
    rotated = tl.reshape(tl.join(rotated_even, rotated_odd), (BLOCK_ROWS, 128))
    tl.store(y_ptr + rows * 128 + dims, rotated, mask=rows < n_rows)


@replay_launches
def zimage_strided_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, tokens, heads, dim = q.shape
    assert dim == _HEAD_DIM and k.shape == q.shape
    assert q.stride() == k.stride()
    assert q.stride(-1) == 1 and q.stride(-2) == _HEAD_DIM
    assert q.stride(0) == tokens * q.stride(1)
    assert q.dtype == k.dtype == q_weight.dtype == k_weight.dtype == torch.bfloat16
    assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[1] == _HEAD_DIM
    output_q = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    output_k = torch.empty_like(output_q)
    rows = batch * tokens * heads
    block_rows = min(16, triton.next_power_of_2(max(1, rows // 512)))
    with torch.cuda.device(q.device):
        _zimage_strided_qknorm_rope_kernel[(triton.cdiv(rows, block_rows), 2)](
            q,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions if positions is not None else q,
            output_q,
            output_k,
            rows,
            tokens,
            heads,
            q.stride(1),
            cos_sin_cache.stride(0),
            eps,
            BLOCK_ROWS=block_rows,
            HAS_POSITIONS=positions is not None,
        )
    return output_q, output_k
