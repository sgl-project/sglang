"""Cast MLA's query and latent KV to fp8 for the trtllm-gen MLA kernels at once."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_cast_fp8_kernel(
    q_out,
    k_nope_out,
    k_rope_out,
    q_nope,
    q_rope,
    k_nope,
    k_rope,
    q_progs,
    k_tokens,
    q_nope_token_stride,
    q_nope_head_stride,
    q_rope_token_stride,
    q_rope_head_stride,
    k_nope_token_stride,
    k_rope_token_stride,
    NUM_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    Q_GROUPS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CAST_K: tl.constexpr,
):
    # The fp32 -> e4m3 conversion rounds to nearest even and saturates to
    # +-448, as torch's CUDA cast does (__NV_SATFINITE); bf16 -> fp32 is exact.
    pid = tl.program_id(0).to(tl.int64)
    nope = tl.arange(0, NOPE_DIM)
    if (not CAST_K) or (pid < q_progs):
        token = pid // Q_GROUPS
        group = (pid % Q_GROUPS).to(tl.int32)
        heads = group * BLOCK_H + tl.arange(0, BLOCK_H)
        live = heads[:, None] < NUM_HEADS
        a = tl.load(
            q_nope
            + token * q_nope_token_stride
            + heads[:, None] * q_nope_head_stride
            + nope[None, :],
            mask=live,
        )
        rows = q_out + (token * NUM_HEADS + heads[:, None]) * (NOPE_DIM + ROPE_DIM)
        tl.store(
            rows + nope[None, :], a.to(tl.float32).to(q_out.dtype.element_ty), mask=live
        )
        # tl.arange rejects an empty range, so NoPE (ROPE_DIM=0) skips statically.
        if ROPE_DIM > 0:
            rope = tl.arange(0, ROPE_DIM)
            b = tl.load(
                q_rope
                + token * q_rope_token_stride
                + heads[:, None] * q_rope_head_stride
                + rope[None, :],
                mask=live,
            )
            tl.store(
                rows + NOPE_DIM + rope[None, :],
                b.to(tl.float32).to(q_out.dtype.element_ty),
                mask=live,
            )
    else:
        k_tok = (pid - q_progs) * BLOCK_K + tl.arange(0, BLOCK_K)
        k_live = k_tok[:, None] < k_tokens
        k_a = tl.load(
            k_nope + k_tok[:, None] * k_nope_token_stride + nope[None, :],
            mask=k_live,
        )
        tl.store(
            k_nope_out + k_tok[:, None] * NOPE_DIM + nope[None, :],
            k_a.to(tl.float32).to(k_nope_out.dtype.element_ty),
            mask=k_live,
        )
        if ROPE_DIM > 0:
            rope = tl.arange(0, ROPE_DIM)
            k_b = tl.load(
                k_rope + k_tok[:, None] * k_rope_token_stride + rope[None, :],
                mask=k_live,
            )
            tl.store(
                k_rope_out + k_tok[:, None] * ROPE_DIM + rope[None, :],
                k_b.to(tl.float32).to(k_rope_out.dtype.element_ty),
                mask=k_live,
            )


@triton.jit
def _mla_pack_kv_fp8_kernel(
    kv_out,
    k_nope,
    k_rope,
    k_nope_token_stride,
    k_rope_token_stride,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    nope = tl.arange(0, NOPE_DIM)
    rope = tl.arange(0, ROPE_DIM)
    k_a = tl.load(k_nope + token * k_nope_token_stride + nope)
    k_b = tl.load(k_rope + token * k_rope_token_stride + rope)
    row = kv_out + token * (NOPE_DIM + ROPE_DIM)
    tl.store(row + nope, k_a.to(tl.float32).to(kv_out.dtype.element_ty))
    tl.store(row + NOPE_DIM + rope, k_b.to(tl.float32).to(kv_out.dtype.element_ty))


_FLOAT_INPUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def mla_pack_kv_fp8_supported(k_nope: torch.Tensor, k_rope: torch.Tensor) -> bool:
    """Whether :func:`mla_pack_kv_fp8` accepts these tensors."""
    if k_nope.dim() != 2 or k_rope.dim() != 2 or k_nope.shape[0] != k_rope.shape[0]:
        return False
    nope_dim, rope_dim = k_nope.shape[-1], k_rope.shape[-1]
    return (
        nope_dim > 0
        and rope_dim > 0
        and nope_dim & (nope_dim - 1) == 0
        and rope_dim & (rope_dim - 1) == 0
        and k_nope.stride(-1) == 1
        and k_rope.stride(-1) == 1
        and k_nope.dtype in _FLOAT_INPUT_DTYPES
        and k_rope.dtype in _FLOAT_INPUT_DTYPES
    )


def mla_pack_kv_fp8(k_nope: torch.Tensor, k_rope: torch.Tensor) -> torch.Tensor:
    """Pack and cast ``(k_nope, k_rope)`` into contiguous ``[tokens, nope + rope]`` FP8."""
    tokens, nope_dim = k_nope.shape
    rope_dim = k_rope.shape[-1]
    kv_out = torch.empty(
        (tokens, nope_dim + rope_dim), dtype=torch.float8_e4m3fn, device=k_nope.device
    )
    if tokens == 0:
        return kv_out
    _mla_pack_kv_fp8_kernel[(tokens,)](
        kv_out,
        k_nope,
        k_rope,
        k_nope.stride(0),
        k_rope.stride(0),
        NOPE_DIM=nope_dim,
        ROPE_DIM=rope_dim,
        num_warps=4,
    )
    return kv_out


def mla_cast_fp8_supported(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
) -> bool:
    """Whether :func:`mla_cast_fp8` takes these tensors."""
    nope_dim, rope_dim = q_nope.shape[-1], q_rope.shape[-1]
    k_dtypes_ok = (
        k_nope.dtype in _FLOAT_INPUT_DTYPES and k_rope.dtype in _FLOAT_INPUT_DTYPES
    ) or (k_nope.dtype == torch.float8_e4m3fn and k_rope.dtype == torch.float8_e4m3fn)
    return (
        q_nope.dim() == q_rope.dim() == 3
        and k_nope.dim() == k_rope.dim() == 2
        and q_nope.shape[:2] == q_rope.shape[:2]
        and k_nope.shape[0] == k_rope.shape[0]
        and k_nope.shape[-1] == nope_dim
        and k_rope.shape[-1] == rope_dim
        and nope_dim > 0
        and nope_dim & (nope_dim - 1) == 0
        and rope_dim & (rope_dim - 1) == 0
        and all(t.stride(-1) == 1 for t in (q_nope, q_rope, k_nope, k_rope))
        and q_nope.dtype in _FLOAT_INPUT_DTYPES
        and q_rope.dtype in _FLOAT_INPUT_DTYPES
        and k_dtypes_ok
    )


def mla_cast_fp8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(cat([q_nope, q_rope], -1), k_nope, k_rope)`` cast to float8_e4m3fn.

    Bit for bit the ``.to(torch.float8_e4m3fn)`` casts on CUDA, in one launch.
    ``q_nope``/``q_rope`` are ``[q_tokens, heads, dim]`` and ``k_nope``/``k_rope``
    ``[k_tokens, dim]`` (independent token counts for prefill CP), with any token
    and head strides and a unit last stride (see :func:`mla_cast_fp8_supported`).
    The rope width may be 0 (NoPE models).
    When ``k_nope`` and ``k_rope`` are already float8_e4m3fn they pass through
    without copying.
    """
    q_tokens, heads, nope_dim = q_nope.shape
    rope_dim = q_rope.shape[-1]
    k_tokens = k_nope.shape[0]
    fp8 = torch.float8_e4m3fn
    q_out = torch.empty(
        (q_tokens, heads, nope_dim + rope_dim), dtype=fp8, device=q_nope.device
    )
    k_already_fp8 = k_nope.dtype == fp8 and k_rope.dtype == fp8
    if k_already_fp8:
        k_nope_out, k_rope_out = k_nope, k_rope
    else:
        k_nope_out = torch.empty((k_tokens, nope_dim), dtype=fp8, device=k_nope.device)
        k_rope_out = torch.empty((k_tokens, rope_dim), dtype=fp8, device=k_rope.device)
    # One head row per program left the cast at half of HBM bandwidth on a
    # 16K-token, 64-head prefill; four reach it.
    block_h = 4
    block_k = 4
    q_groups = triton.cdiv(heads, block_h)
    cast_k = not k_already_fp8 and k_tokens > 0
    q_progs = q_tokens * q_groups
    k_progs = triton.cdiv(k_tokens, block_k) if cast_k else 0
    total_progs = q_progs + k_progs
    if total_progs == 0:
        return q_out, k_nope_out, k_rope_out
    _mla_cast_fp8_kernel[(total_progs,)](
        q_out,
        k_nope_out,
        k_rope_out,
        q_nope,
        q_rope,
        k_nope,
        k_rope,
        q_progs,
        k_tokens,
        q_nope.stride(0),
        q_nope.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
        k_nope.stride(0),
        k_rope.stride(0),
        NUM_HEADS=heads,
        NOPE_DIM=nope_dim,
        ROPE_DIM=rope_dim,
        BLOCK_H=block_h,
        Q_GROUPS=q_groups,
        BLOCK_K=block_k,
        CAST_K=cast_k,
        num_warps=4,
    )
    return q_out, k_nope_out, k_rope_out
