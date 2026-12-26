# SPDX-License-Identifier: Apache-2.0
"""Z-Image-specific bit-exact per-head RMSNorm kernel."""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


@triton.jit
def _qk_rmsnorm_native_kernel(
    y_ptr,
    x_ptr,
    weight_ptr,
    token_stride,
    nheads,
    n_rows,
    head_dim: tl.constexpr,
    eps: tl.constexpr,
    rows_per_prog: tl.constexpr,
):
    """Per-head RMSNorm replicating the eager ZImageRMSNorm kernel chain bit-for-bit.

    The eager path (`ZImageRMSNorm.forward` on a `[rows, head_dim]` bf16 tensor)
    lowers to aten pow/mean/rsqrt/mul kernels. For bf16 rows of 128, aten's
    reduce_kernel vectorizes with 16-byte loads (8 bf16 elements per lane):
    lane t serially accumulates contiguous elements 8t .. 8t+7 in fp32
    (squares rounded to bf16 first, matching aten::pow), then a shfl-down
    butterfly tree combines the 32 lane partials (halves 16/8/4/2/1). Every
    intermediate below is rounded to bf16 at exactly the same points as the
    aten kernels, so the output satisfies `torch.equal` against the eager path
    (verified over 9M+ random rows across scales 0.005-200).
    """
    prog = tl.program_id(0)
    row_offs = tl.arange(0, rows_per_prog)
    rows = prog * rows_per_prog + row_offs
    row_mask = rows < n_rows
    tokens = rows // nheads
    heads = rows % nheads
    base = x_ptr + tokens * token_stride + heads * head_dim

    offs = tl.arange(0, head_dim)
    x = tl.load(base[:, None] + offs[None, :], mask=row_mask[:, None], other=0.0)
    sq = (x * x).to(tl.bfloat16)

    # Lane t's serial accumulation of contiguous elements 8t..8t+7: peel the
    # 8-element groups apart with ordered tl.split chains (loads stay one
    # coalesced pass) and add them in exact serial order in fp32.
    g = tl.reshape(sq, (rows_per_prog, head_dim // 8, 4, 2), can_reorder=False)
    p0, p1 = tl.split(g)  # elements (0,2,4,6) / (1,3,5,7)
    p00, p01 = tl.split(
        tl.reshape(p0, (rows_per_prog, head_dim // 8, 2, 2), can_reorder=False)
    )  # (0,4) / (2,6)
    p10, p11 = tl.split(
        tl.reshape(p1, (rows_per_prog, head_dim // 8, 2, 2), can_reorder=False)
    )  # (1,5) / (3,7)
    s0, s4 = tl.split(
        tl.reshape(p00, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    s2, s6 = tl.split(
        tl.reshape(p01, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    s1, s5 = tl.split(
        tl.reshape(p10, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    s3, s7 = tl.split(
        tl.reshape(p11, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    acc = tl.reshape(s0, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s1, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s2, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s3, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s4, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s5, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s6, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s7, (rows_per_prog, head_dim // 8)).to(tl.float32)
    # shfl-down butterfly over the 16 lane partials (lanes 16..31 hold the
    # additive identity in aten's 32-lane warp, so their stage is an exact
    # no-op): acc[i] += acc[i + half] for half in (8, 4, 2, 1).
    acc = tl.sum(tl.reshape(acc, (rows_per_prog, 2, 8), can_reorder=False), axis=1)
    acc = tl.sum(tl.reshape(acc, (rows_per_prog, 2, 4), can_reorder=False), axis=1)
    acc = tl.sum(tl.reshape(acc, (rows_per_prog, 2, 2), can_reorder=False), axis=1)
    ssum = tl.sum(acc, axis=1)
    ms = (ssum / head_dim).to(tl.bfloat16)
    # aten adds the python-float eps in fp32 opmath, then rsqrt rounds to bf16.
    rstd = tl.rsqrt((ms.to(tl.float32) + eps).to(tl.bfloat16).to(tl.float32)).to(
        tl.bfloat16
    )

    weight = tl.load(weight_ptr + offs)
    y = ((x.to(tl.float32) * rstd.to(tl.float32)[:, None]).to(tl.bfloat16) * weight).to(
        tl.bfloat16
    )
    tl.store(
        y_ptr + rows[:, None] * head_dim + offs[None, :], y, mask=row_mask[:, None]
    )


def _qk_head_token_stride(x: torch.Tensor, head_dim: int) -> int | None:
    """Token stride for a `[B, S, H, head_dim]` view whose head block is packed.

    Accepts the strided views produced by slicing a fused qkv projection: the
    last dim must be contiguous, heads packed (`stride(-2) == head_dim`), and
    tokens uniformly strided across the flattened `(B, S)` dims.
    """
    if x.dim() != 4 or x.shape[-1] != head_dim:
        return None
    if x.stride(-1) != 1 or x.stride(-2) != head_dim:
        return None
    token_stride = x.stride(1)
    if x.shape[0] > 1 and x.stride(0) != x.shape[1] * token_stride:
        return None
    return token_stride


def can_use_qk_rmsnorm_native(
    x: torch.Tensor, weight: torch.Tensor, head_dim: int
) -> bool:
    return (
        x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.numel() > 0
        and head_dim == 128
        and weight.shape == (head_dim,)
        and weight.is_contiguous()
        and _qk_head_token_stride(x, head_dim) is not None
    )


@replay_launches
def zimage_qk_rmsnorm_native(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor | None:
    """Fused, bit-exact ZImageRMSNorm over q/k heads; returns a contiguous tensor.

    Reads strided `[B, S, H, head_dim]` views (e.g. fused-qkv slices) directly,
    absorbing the `.contiguous()` materialization the eager path needs.
    Returns None when the input is not supported (caller falls back).
    """
    head_dim = x.shape[-1]
    if not can_use_qk_rmsnorm_native(x, weight, head_dim):
        return None
    token_stride = _qk_head_token_stride(x, head_dim)
    if token_stride is None:
        return None
    nheads = x.shape[2]
    n_rows = x.shape[0] * x.shape[1] * nheads
    is_sm103 = current_arch().is_sm(10, 3)
    # The production Z-Image shape is launch-bound on B300. Grouping more rows
    # while using one warp group reduces latency without changing the launch
    # tuned for other architectures.
    rows_per_prog = 16 if is_sm103 else 8
    num_warps = 4 if is_sm103 else 8
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(n_rows, rows_per_prog),)
    with torch.get_device_module().device(x.device):
        _qk_rmsnorm_native_kernel[grid](
            y,
            x,
            weight,
            token_stride,
            nheads,
            n_rows,
            head_dim,
            eps,
            rows_per_prog=rows_per_prog,
            num_warps=num_warps,
        )
    return y


@triton.jit
def _qk_rmsnorm_rope_native_kernel(
    q_out_ptr,
    k_out_ptr,
    q_ptr,
    k_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    q_token_stride,
    k_token_stride,
    cs_row_stride,
    seq_len,
    q_nheads,
    k_nheads,
    q_n_rows,
    k_n_rows,
    head_dim: tl.constexpr,
    eps: tl.constexpr,
    rows_per_prog: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    """Single-launch bit-exact per-head ZImageRMSNorm + interleaved RoPE for Q and K.

    Grid dim 1 selects Q (0) or K (1) with zero intra-CTA divergence, reads
    strided fused-QKV slices directly, applies the exact aten-matched bf16
    reduction and interleaved complex RoPE FMA, and writes contiguous outputs.
    """
    prog = tl.program_id(0)
    is_k = tl.program_id(1) == 1
    nheads = k_nheads if is_k else q_nheads
    n_rows = k_n_rows if is_k else q_n_rows
    token_stride = k_token_stride if is_k else q_token_stride
    x_ptr = k_ptr if is_k else q_ptr
    weight_ptr = k_weight_ptr if is_k else q_weight_ptr
    y_ptr = k_out_ptr if is_k else q_out_ptr

    row_offs = tl.arange(0, rows_per_prog)
    rows = prog * rows_per_prog + row_offs
    row_mask = rows < n_rows
    tokens = rows // nheads
    heads = rows % nheads
    base = x_ptr + tokens * token_stride + heads * head_dim

    offs = tl.arange(0, head_dim)
    x = tl.load(base[:, None] + offs[None, :], mask=row_mask[:, None], other=0.0)
    sq = (x * x).to(tl.bfloat16)

    g = tl.reshape(sq, (rows_per_prog, head_dim // 8, 4, 2), can_reorder=False)
    p0, p1 = tl.split(g)
    p00, p01 = tl.split(
        tl.reshape(p0, (rows_per_prog, head_dim // 8, 2, 2), can_reorder=False)
    )
    p10, p11 = tl.split(
        tl.reshape(p1, (rows_per_prog, head_dim // 8, 2, 2), can_reorder=False)
    )
    s0, s4 = tl.split(
        tl.reshape(p00, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    s2, s6 = tl.split(
        tl.reshape(p01, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    s1, s5 = tl.split(
        tl.reshape(p10, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    s3, s7 = tl.split(
        tl.reshape(p11, (rows_per_prog, head_dim // 8, 1, 2), can_reorder=False)
    )
    acc = tl.reshape(s0, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s1, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s2, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s3, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s4, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s5, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s6, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = acc + tl.reshape(s7, (rows_per_prog, head_dim // 8)).to(tl.float32)
    acc = tl.sum(tl.reshape(acc, (rows_per_prog, 2, 8), can_reorder=False), axis=1)
    acc = tl.sum(tl.reshape(acc, (rows_per_prog, 2, 4), can_reorder=False), axis=1)
    acc = tl.sum(tl.reshape(acc, (rows_per_prog, 2, 2), can_reorder=False), axis=1)
    ssum = tl.sum(acc, axis=1)
    ms = (ssum / head_dim).to(tl.bfloat16)
    rstd = tl.rsqrt((ms.to(tl.float32) + eps).to(tl.bfloat16).to(tl.float32)).to(
        tl.bfloat16
    )

    weight = tl.load(weight_ptr + offs)
    y = ((x.to(tl.float32) * rstd.to(tl.float32)[:, None]).to(tl.bfloat16) * weight).to(
        tl.bfloat16
    )

    # Interleaved RoPE in registers using the exact FMA order of the reference kernel.
    half: tl.constexpr = head_dim // 2
    y_pairs = tl.reshape(y, (rows_per_prog, half, 2), can_reorder=False)
    y0_bf16, y1_bf16 = tl.split(y_pairs)
    y0 = y0_bf16.to(tl.float32)
    y1 = y1_bf16.to(tl.float32)

    if HAS_POSITIONS:
        pos = tl.load(positions_ptr + tokens, mask=row_mask, other=0)
    else:
        pos = tokens % seq_len
    half_offs = tl.arange(0, half)
    cs_base = cos_sin_ptr + pos[:, None] * cs_row_stride
    c = tl.load(cs_base + half_offs[None, :], mask=row_mask[:, None], other=1.0)
    s = tl.load(cs_base + half + half_offs[None, :], mask=row_mask[:, None], other=0.0)

    o0 = tl.fma(y0, c, -(y1 * s)).to(tl.bfloat16)
    o1 = tl.fma(y1, c, y0 * s).to(tl.bfloat16)
    out = tl.reshape(tl.join(o0, o1), (rows_per_prog, head_dim))
    tl.store(
        y_ptr + rows[:, None] * head_dim + offs[None, :], out, mask=row_mask[:, None]
    )


def can_use_qk_rmsnorm_rope_native(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    head_dim: int,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None = None,
) -> bool:
    if cos_sin_cache is None:
        return False
    if not (
        can_use_qk_rmsnorm_native(q, q_weight, head_dim)
        and can_use_qk_rmsnorm_native(k, k_weight, head_dim)
        and q.device == k.device == cos_sin_cache.device
        and q.shape[:2] == k.shape[:2]
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.shape[-1] == head_dim
        and cos_sin_cache.stride(-1) == 1
    ):
        return False
    if positions is not None:
        if not (
            positions.is_cuda
            and positions.device == q.device
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and positions.numel() == q.shape[0] * q.shape[1]
        ):
            return False
    elif cos_sin_cache.shape[0] < q.shape[1]:
        return False
    return True


@replay_launches
def zimage_qk_rmsnorm_rope_native(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-launch bit-exact ZImageRMSNorm + interleaved RoPE over strided Q/K."""
    head_dim = q.shape[-1]
    if not can_use_qk_rmsnorm_rope_native(
        q, k, q_weight, k_weight, head_dim, cos_sin_cache, positions
    ):
        return None
    q_token_stride = _qk_head_token_stride(q, head_dim)
    k_token_stride = _qk_head_token_stride(k, head_dim)
    if q_token_stride is None or k_token_stride is None:
        return None

    seq_len = q.shape[1]
    q_nheads = q.shape[2]
    k_nheads = k.shape[2]
    n_tokens = q.shape[0] * seq_len
    q_n_rows = n_tokens * q_nheads
    k_n_rows = n_tokens * k_nheads
    max_rows = max(q_n_rows, k_n_rows)

    is_sm103 = current_arch().is_sm(10, 3)
    rows_per_prog = 16 if is_sm103 else 8
    num_warps = 4 if is_sm103 else 8

    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    grid = (triton.cdiv(max_rows, rows_per_prog), 2)
    with torch.get_device_module().device(q.device):
        _qk_rmsnorm_rope_native_kernel[grid](
            q_out,
            k_out,
            q,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions if positions is not None else q_out,
            q_token_stride,
            k_token_stride,
            cos_sin_cache.stride(0),
            seq_len,
            q_nheads,
            k_nheads,
            q_n_rows,
            k_n_rows,
            head_dim,
            eps,
            rows_per_prog=rows_per_prog,
            HAS_POSITIONS=positions is not None,
            num_warps=num_warps,
        )
    return q_out, k_out


__all__ = [
    "can_use_qk_rmsnorm_native",
    "can_use_qk_rmsnorm_rope_native",
    "zimage_qk_rmsnorm_native",
    "zimage_qk_rmsnorm_rope_native",
]
