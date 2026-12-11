"""Fast parallel strided Q/K RoPE kernel for ROCm (HIP).

Replaces ``sgl_kernel.rotary_embedding`` and ``aiter.rotary_embedding.RotaryEmbedding``
(``aiter::kn_entry_2c_sbhd_cached_indirect_inplace``) for contiguous-last-dim 2D/3D Q/K
tensors — including non-contiguous 3D slices such as MLA ``q_pe [T, H, 64]`` and
``k_pe [T, 1, 64]`` — coalescing full cache lines per head and parallelizing across
both tokens and head blocks.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_SUPPORTED_ROPE_CLASS_NAMES = frozenset(
    {
        "RotaryEmbedding",
        "YaRNScalingRotaryEmbedding",
        "DeepseekScalingRotaryEmbedding",
    }
)


@triton.jit
def _strided_rope_qk_inplace_kernel(
    pos_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    cs_row_stride,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    k_stride_h,
    n_q_heads,
    n_k_heads,
    n_q_blocks,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BH: tl.constexpr,
    IS_NEOX: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    dh = tl.arange(0, HALF)
    cs_off = pos * cs_row_stride + dh
    cos = tl.load(cos_ptr + cs_off).to(tl.float32)
    sin = tl.load(sin_ptr + cs_off).to(tl.float32)

    if blk < n_q_blocks:
        h = blk * BH + tl.arange(0, BH)
        h_mask = h < n_q_heads
        base = q_ptr + t * q_stride_t + h[:, None].to(tl.int64) * q_stride_h
    else:
        h = (blk - n_q_blocks) * BH + tl.arange(0, BH)
        h_mask = h < n_k_heads
        base = k_ptr + t * k_stride_t + h[:, None].to(tl.int64) * k_stride_h

    if IS_NEOX:
        x0 = tl.load(base + dh[None, :], mask=h_mask[:, None], other=0.0)
        x1 = tl.load(base + (HALF + dh)[None, :], mask=h_mask[:, None], other=0.0)
        x0_f = x0.to(tl.float32)
        x1_f = x1.to(tl.float32)
        o0 = (x0_f * cos[None, :] - x1_f * sin[None, :]).to(x0.dtype)
        o1 = (x1_f * cos[None, :] + x0_f * sin[None, :]).to(x1.dtype)
        tl.store(base + dh[None, :], o0, mask=h_mask[:, None])
        tl.store(base + (HALF + dh)[None, :], o1, mask=h_mask[:, None])
    else:
        d = tl.arange(0, D)
        x = tl.load(base + d[None, :], mask=h_mask[:, None], other=0.0)
        x0, x1 = tl.split(tl.reshape(x, (BH, HALF, 2)))
        x0_f = x0.to(tl.float32)
        x1_f = x1.to(tl.float32)
        o0 = (x0_f * cos[None, :] - x1_f * sin[None, :]).to(x.dtype)
        o1 = (x1_f * cos[None, :] + x0_f * sin[None, :]).to(x.dtype)
        out = tl.reshape(tl.join(o0, o1), (BH, D))
        tl.store(base + d[None, :], out, mask=h_mask[:, None])


def _unpack_qk_layout(
    x: torch.Tensor, num_tokens: int, head_size: int
) -> tuple[int, int, int] | None:
    """Return ``(num_heads, stride_t, stride_h)`` or ``None`` if unsupported."""
    if x.stride(-1) != 1 or x.shape[0] != num_tokens:
        return None
    if x.ndim == 3:
        if x.shape[2] != head_size:
            return None
        return int(x.shape[1]), int(x.stride(0)), int(x.stride(1))
    if x.ndim == 2:
        if x.shape[1] % head_size != 0:
            return None
        return int(x.shape[1] // head_size), int(x.stride(0)), int(head_size)
    return None


def _launch_triton_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cs_row_stride: int,
    rotary_dim: int,
    is_neox: bool,
) -> bool:
    if (
        not query.is_cuda
        or not key.is_cuda
        or not cos.is_cuda
        or not sin.is_cuda
        or query.dtype != key.dtype
        or query.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or rotary_dim < 2
        or rotary_dim > head_size
        or rotary_dim > 256
        or (rotary_dim & (rotary_dim - 1)) != 0
    ):
        return False

    pos = positions.reshape(-1)
    if pos.stride(0) != 1:
        return False
    num_tokens = int(pos.numel())
    if num_tokens == 0:
        return True

    q_layout = _unpack_qk_layout(query, num_tokens, head_size)
    k_layout = _unpack_qk_layout(key, num_tokens, head_size)
    if q_layout is None or k_layout is None:
        return False

    n_q_heads, q_st, q_sh = q_layout
    n_k_heads, k_st, k_sh = k_layout
    if n_q_heads == 0 and n_k_heads == 0:
        return True

    # Keep BH * rotary_dim <= 1024 elements per program; smaller BH for tiny batches
    # so work spreads across MI355X's 256 CUs.
    max_bh = min(16, max(1, 1024 // rotary_dim))
    total_heads = num_tokens * (n_q_heads + n_k_heads)
    if total_heads <= 512:
        bh = min(2, max_bh)
        num_warps = 1
    elif total_heads <= 4096:
        bh = min(8, max_bh)
        num_warps = 2
    else:
        bh = max_bh
        num_warps = 2

    n_q_blocks = triton.cdiv(n_q_heads, bh)
    n_k_blocks = triton.cdiv(n_k_heads, bh)
    _strided_rope_qk_inplace_kernel[(num_tokens, n_q_blocks + n_k_blocks)](
        pos,
        query,
        key,
        cos,
        sin,
        cs_row_stride,
        q_st,
        q_sh,
        k_st,
        k_sh,
        n_q_heads,
        n_k_heads,
        n_q_blocks,
        D=rotary_dim,
        HALF=rotary_dim // 2,
        BH=bh,
        IS_NEOX=is_neox,
        num_warps=num_warps,
    )
    return True


def try_triton_rotary_embedding_hip(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
) -> bool:
    """In-place Q/K RoPE via Triton from packed ``cos_sin_cache [max_pos, D]``."""
    if cos_sin_cache.ndim != 2 or not cos_sin_cache.is_contiguous():
        return False
    rotary_dim = int(cos_sin_cache.shape[1])
    half = rotary_dim // 2
    cos = cos_sin_cache[:, :half]
    sin = cos_sin_cache[:, half:]
    return _launch_triton_rope(
        positions,
        query,
        key,
        head_size,
        cos,
        sin,
        rotary_dim,
        rotary_dim,
        is_neox,
    )


def try_triton_rotary_embedding_module_hip(
    rotary_emb: object,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
) -> bool:
    """In-place Q/K RoPE via Triton for SGLang or AITER RotaryEmbedding modules."""
    if type(rotary_emb).__name__ not in _SUPPORTED_ROPE_CLASS_NAMES:
        return False
    if getattr(rotary_emb, "_force_native", False):
        return False
    head_size = getattr(rotary_emb, "head_size", None)
    rotary_dim = getattr(rotary_emb, "rotary_dim", None)
    is_neox = getattr(rotary_emb, "is_neox_style", None)
    if head_size is None or rotary_dim is None or is_neox is None:
        return False
    half = int(rotary_dim) // 2

    # SGLang RotaryEmbedding: packed cos_sin_cache [max_pos, rotary_dim]
    cos_sin = getattr(rotary_emb, "cos_sin_cache", None)
    if (
        isinstance(cos_sin, torch.Tensor)
        and cos_sin.is_cuda
        and cos_sin.ndim == 2
        and cos_sin.is_contiguous()
        and cos_sin.shape[1] == rotary_dim
    ):
        return try_triton_rotary_embedding_hip(
            positions, query, key, int(head_size), cos_sin, bool(is_neox)
        )

    # AITER RotaryEmbedding: separate cos_cache / sin_cache [max_pos, ..., rotary_dim // 2]
    cos_cache = getattr(rotary_emb, "cos_cache", None)
    sin_cache = getattr(rotary_emb, "sin_cache", None)
    if (
        isinstance(cos_cache, torch.Tensor)
        and isinstance(sin_cache, torch.Tensor)
        and cos_cache.is_cuda
        and sin_cache.is_cuda
        and cos_cache.is_contiguous()
        and sin_cache.is_contiguous()
        and cos_cache.shape == sin_cache.shape
        and cos_cache.shape[-1] == half
        and cos_cache.numel() == cos_cache.shape[0] * half
    ):
        return _launch_triton_rope(
            positions,
            query,
            key,
            int(head_size),
            cos_cache.view(-1, half),
            sin_cache.view(-1, half),
            half,
            int(rotary_dim),
            bool(is_neox),
        )
    return False
