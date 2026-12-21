"""Fused RoPE kernels for vision attention Q/K tensors."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

PreparedInplaceComplexRoPE = Tuple[torch.Tensor, torch.Tensor]

_NEOX_ROPE_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NEOX_ROPE_MAX_HEAD_DIM = 512


@triton.jit(do_not_specialize=["n_tokens"])
def _fused_qk_neox_rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    sq_t,
    sq_h,
    sk_t,
    sk_h,
    sc_t,
    ss_t,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_HK: tl.constexpr,
    Q_HEAD_CONTIG: tl.constexpr,
    K_HEAD_CONTIG: tl.constexpr,
    COS_IS_FULL: tl.constexpr,
) -> None:
    # one CTA per token: load cos/sin once into registers and rotate all Q/K heads
    token = tl.program_id(0).to(tl.int64)
    if token >= n_tokens:
        return
    d = tl.arange(0, BLOCK_D)[None, :]
    d_mask = d < HALF_DIM
    head_dim: tl.constexpr = 2 * HALF_DIM

    cos_row = cos_ptr + token * sc_t
    sin_row = sin_ptr + token * ss_t
    c1 = tl.load(cos_row + d, mask=d_mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_row + d, mask=d_mask, other=0.0).to(tl.float32)
    if COS_IS_FULL:
        c2 = tl.load(cos_row + HALF_DIM + d, mask=d_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_row + HALF_DIM + d, mask=d_mask, other=0.0).to(tl.float32)
    else:
        c2 = c1
        s2 = s1

    out_dtype = q_out_ptr.dtype.element_ty
    q_token_src = q_ptr + token * sq_t
    q_token_dst = q_out_ptr + token * (HQ * head_dim)
    for h0 in tl.static_range(0, HQ, BLOCK_HQ):
        hq = h0 + tl.arange(0, BLOCK_HQ)[:, None]
        qm = (hq < HQ) & d_mask
        # constexpr head_dim stride lets Triton vectorize loads/stores along d
        q_src = q_token_src + (hq * head_dim if Q_HEAD_CONTIG else hq * sq_h)
        q_dst = q_token_dst + hq * head_dim
        q1 = tl.load(q_src + d, mask=qm, other=0.0).to(tl.float32)
        q2 = tl.load(q_src + HALF_DIM + d, mask=qm, other=0.0).to(tl.float32)
        # match rotate_half(x) * sin + x * cos in fp32 before casting back
        tl.store(q_dst + d, (q1 * c1 + (-q2) * s1).to(out_dtype), mask=qm)
        tl.store(q_dst + HALF_DIM + d, (q2 * c2 + q1 * s2).to(out_dtype), mask=qm)

    k_token_src = k_ptr + token * sk_t
    k_token_dst = k_out_ptr + token * (HK * head_dim)
    for h0 in tl.static_range(0, HK, BLOCK_HK):
        hk = h0 + tl.arange(0, BLOCK_HK)[:, None]
        km = (hk < HK) & d_mask
        k_src = k_token_src + (hk * head_dim if K_HEAD_CONTIG else hk * sk_h)
        k_dst = k_token_dst + hk * head_dim
        k1 = tl.load(k_src + d, mask=km, other=0.0).to(tl.float32)
        k2 = tl.load(k_src + HALF_DIM + d, mask=km, other=0.0).to(tl.float32)
        tl.store(k_dst + d, (k1 * c1 + (-k2) * s1).to(out_dtype), mask=km)
        tl.store(k_dst + HALF_DIM + d, (k2 * c2 + k1 * s2).to(out_dtype), mask=km)


def can_use_fused_qk_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """whether inputs satisfy the fused NeoX vision RoPE Triton kernel contract"""
    if not (
        q.is_cuda
        and k.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and q.device == k.device == cos.device == sin.device
    ):
        return False
    if not (q.ndim == 3 and k.ndim == 3 and cos.ndim == 2 and sin.ndim == 2):
        return False
    if not (
        q.dtype == k.dtype
        and q.dtype in _NEOX_ROPE_SUPPORTED_DTYPES
        and cos.dtype in _NEOX_ROPE_SUPPORTED_DTYPES
        and sin.dtype in _NEOX_ROPE_SUPPORTED_DTYPES
    ):
        return False
    n_tokens, n_q_heads, head_dim = q.shape
    n_k_heads = k.shape[1]
    if not (
        n_tokens > 0
        and n_q_heads > 0
        and n_k_heads > 0
        and head_dim > 0
        and head_dim % 2 == 0
        and head_dim <= _NEOX_ROPE_MAX_HEAD_DIM
        and k.shape[0] == n_tokens
        and k.shape[2] == head_dim
        and cos.shape == sin.shape
        and cos.shape[0] == n_tokens
        and cos.shape[1] in (head_dim, head_dim // 2)
    ):
        return False
    return (
        q.stride(2) == 1
        and k.stride(2) == 1
        and cos.stride(1) == 1
        and sin.stride(1) == 1
    )


def apply_fused_qk_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate NeoX-style vision Q/K tensors in one Triton launch.

    Accepts strided Q/K views (e.g. from ``qkv.unbind(1)``), supports both
    power-of-2 and non-power-of-2 even head dims (e.g. 64, 72, 80, 96, 128),
    and consumes half-width ``[T, D // 2]`` or full-width ``[T, D]`` cos/sin
    tables without duplicating them.
    """
    n_tokens, n_q_heads, head_dim = q.shape
    n_k_heads = k.shape[1]
    half_dim = head_dim // 2
    block_d = triton.next_power_of_2(half_dim)
    # keep head-tile <= 2048 half-dim elements to avoid register spills on large dims
    max_block_h = max(1, 2048 // block_d)
    block_hq = min(triton.next_power_of_2(n_q_heads), max_block_h)
    block_hk = min(triton.next_power_of_2(n_k_heads), max_block_h)
    num_warps = 8 if max(block_hq, block_hk) * block_d >= 1024 else 4

    q_out = torch.empty((n_tokens, n_q_heads, head_dim), dtype=q.dtype, device=q.device)
    k_out = torch.empty((n_tokens, n_k_heads, head_dim), dtype=k.dtype, device=k.device)

    _fused_qk_neox_rope_kernel[(n_tokens,)](
        q,
        k,
        cos,
        sin,
        q_out,
        k_out,
        n_tokens,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        cos.stride(0),
        sin.stride(0),
        HQ=n_q_heads,
        HK=n_k_heads,
        HALF_DIM=half_dim,
        BLOCK_D=block_d,
        BLOCK_HQ=block_hq,
        BLOCK_HK=block_hk,
        Q_HEAD_CONTIG=q.stride(1) == head_dim,
        K_HEAD_CONTIG=k.stride(1) == head_dim,
        COS_IS_FULL=cos.shape[1] == head_dim,
        num_warps=num_warps,
    )
    return q_out, k_out


@triton.jit(do_not_specialize=["n_tokens"])
def _fused_qk_complex_rope_vec_kernel(
    q_ptr,
    k_ptr,
    freqs_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    q_stride_token: tl.constexpr,
    k_stride_token: tl.constexpr,
    freq_stride_token: tl.constexpr,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    if token >= n_tokens:
        return

    d = tl.arange(0, BLOCK_D)
    d_mask = d < HEAD_DIM
    f_vals = tl.load(
        freqs_ptr + token * freq_stride_token + d, mask=d_mask, other=0.0
    ).to(tl.float32)
    cos, sin = tl.split(tl.reshape(f_vals, (BLOCK_D // 2, 2)))
    cos = cos[None, :]
    sin = sin[None, :]

    out_dtype = q_out_ptr.dtype.element_ty
    q_src_tok = q_ptr + token * q_stride_token
    q_dst_tok = q_out_ptr + token * (N_HEADS * HEAD_DIM)
    k_src_tok = k_ptr + token * k_stride_token
    k_dst_tok = k_out_ptr + token * (N_HEADS * HEAD_DIM)

    for h0 in tl.static_range(0, N_HEADS, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)[:, None]
        hm = (h < N_HEADS) & d_mask[None, :]
        offs = h * HEAD_DIM + d[None, :]

        q_vals = tl.load(q_src_tok + offs, mask=hm, other=0.0).to(tl.float32)
        q_real, q_imag = tl.split(tl.reshape(q_vals, (BLOCK_H, BLOCK_D // 2, 2)))
        q_out_real = tl.fma(-q_imag, sin, q_real * cos)
        q_out_imag = tl.fma(q_real, sin, q_imag * cos)
        q_out = tl.reshape(tl.join(q_out_real, q_out_imag), (BLOCK_H, BLOCK_D)).to(
            out_dtype
        )
        tl.store(q_dst_tok + offs, q_out, mask=hm)

        k_vals = tl.load(k_src_tok + offs, mask=hm, other=0.0).to(tl.float32)
        k_real, k_imag = tl.split(tl.reshape(k_vals, (BLOCK_H, BLOCK_D // 2, 2)))
        k_out_real = tl.fma(-k_imag, sin, k_real * cos)
        k_out_imag = tl.fma(k_real, sin, k_imag * cos)
        k_out = tl.reshape(tl.join(k_out_real, k_out_imag), (BLOCK_H, BLOCK_D)).to(
            out_dtype
        )
        tl.store(k_dst_tok + offs, k_out, mask=hm)


@triton.jit(do_not_specialize=["n_pairs"])
def _fused_qk_complex_rope_kernel(
    q_ptr,
    k_ptr,
    freqs_ptr,
    q_out_ptr,
    k_out_ptr,
    n_pairs,
    n_heads: tl.constexpr,
    head_dim: tl.constexpr,
    q_stride_token: tl.constexpr,
    q_stride_head: tl.constexpr,
    q_stride_dim: tl.constexpr,
    k_stride_token: tl.constexpr,
    k_stride_head: tl.constexpr,
    k_stride_dim: tl.constexpr,
    freq_stride_token: tl.constexpr,
    freq_stride_pair: tl.constexpr,
    freq_stride_complex: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pair_offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pair_offsets < n_pairs
    pairs_per_row = head_dim // 2
    row = pair_offsets // pairs_per_row
    pair = pair_offsets - row * pairs_per_row
    token = row // n_heads
    head = row - token * n_heads

    q_base = token * q_stride_token + head * q_stride_head + pair * 2 * q_stride_dim
    k_base = token * k_stride_token + head * k_stride_head + pair * 2 * k_stride_dim
    freq_base = token * freq_stride_token + pair * freq_stride_pair
    cos = tl.load(freqs_ptr + freq_base, mask=mask).to(tl.float32)
    sin = tl.load(freqs_ptr + freq_base + freq_stride_complex, mask=mask).to(tl.float32)
    q_real = tl.load(q_ptr + q_base, mask=mask).to(tl.float32)
    q_imag = tl.load(q_ptr + q_base + q_stride_dim, mask=mask).to(tl.float32)
    k_real = tl.load(k_ptr + k_base, mask=mask).to(tl.float32)
    k_imag = tl.load(k_ptr + k_base + k_stride_dim, mask=mask).to(tl.float32)

    out_base = row * head_dim + pair * 2
    tl.store(
        q_out_ptr + out_base,
        tl.fma(-q_imag, sin, q_real * cos),
        mask=mask,
    )
    tl.store(
        q_out_ptr + out_base + 1,
        tl.fma(q_real, sin, q_imag * cos),
        mask=mask,
    )
    tl.store(
        k_out_ptr + out_base,
        tl.fma(-k_imag, sin, k_real * cos),
        mask=mask,
    )
    tl.store(
        k_out_ptr + out_base + 1,
        tl.fma(k_real, sin, k_imag * cos),
        mask=mask,
    )


def can_use_fused_qk_complex_rope(
    *,
    dtype: torch.dtype,
    device: torch.device,
    freqs_cis: torch.Tensor,
) -> bool:
    """Select the fused path before projecting the vision Q/K tensors.

    ``freqs_cis`` sharing the activations' device is the kernel's contract,
    which :func:`apply_fused_qk_complex_rope` asserts, not a dispatch choice.
    """
    if not (
        device.type == "cuda"
        and dtype in (torch.bfloat16, torch.float16)
        and freqs_cis.dtype == torch.complex64
    ):
        return False
    # props.major is the gfx major on ROCm, which also selects the fused path.
    return current_arch().props.major >= 9


def apply_fused_qk_complex_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate interleaved Q/K pairs with one kernel.

    ``q`` and ``k`` may be strided views of an interleaved QKV projection. The
    output is contiguous, matching the native complex-multiply implementation.
    The token count remains a runtime kernel argument so random image sizes do
    not create new Triton specializations.
    """

    if not can_use_fused_qk_complex_rope(
        dtype=q.dtype, device=q.device, freqs_cis=freqs_cis
    ):
        raise ValueError(
            "Unsupported fused vision RoPE inputs: "
            f"q={q.shape}/{q.dtype}/{q.device}, "
            f"k={k.shape}/{k.dtype}/{k.device}, "
            f"freqs={freqs_cis.shape}/{freqs_cis.dtype}/{freqs_cis.device}"
        )

    assert q.device == k.device == freqs_cis.device and q.dtype == k.dtype
    assert q.shape == k.shape and q.ndim >= 3
    assert q.shape[-1] % 2 == 0
    assert freqs_cis.shape == q.shape[:-2] + (q.shape[-1] // 2,)

    original_shape = q.shape
    # Preserve the interleaved QKV token stride when the token dimension is 1.
    # ``view(-1, ...)`` is otherwise free to collapse that singleton stride,
    # producing a different Triton specialization from real image requests.
    q_flat = q if q.ndim == 3 else q.view(-1, q.shape[-2], q.shape[-1])
    k_flat = k if k.ndim == 3 else k.view(-1, k.shape[-2], k.shape[-1])
    freqs = torch.view_as_real(freqs_cis).view(-1, q.shape[-1] // 2, 2)
    q_out = torch.empty(q_flat.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k_flat.shape, dtype=k.dtype, device=k.device)

    n_tokens, n_heads, head_dim = q_flat.shape
    if (
        n_tokens >= 512
        and q_flat.stride(2) == 1
        and k_flat.stride(2) == 1
        and q_flat.stride(1) == head_dim
        and k_flat.stride(1) == head_dim
        and freqs.stride(1) == 2
        and freqs.stride(2) == 1
    ):
        block_d = triton.next_power_of_2(head_dim)
        max_block_h = max(1, 2048 // block_d)
        block_h = min(triton.next_power_of_2(n_heads), max_block_h)
        num_warps = 8 if block_h * block_d >= 2048 else 4
        _fused_qk_complex_rope_vec_kernel[(n_tokens,)](
            q_flat,
            k_flat,
            freqs,
            q_out,
            k_out,
            n_tokens,
            q_flat.stride(0),
            k_flat.stride(0),
            freqs.stride(0),
            N_HEADS=n_heads,
            HEAD_DIM=head_dim,
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
    else:
        block = 128
        n_pairs = q_flat.numel() // 2
        _fused_qk_complex_rope_kernel[(triton.cdiv(n_pairs, block),)](
            q_flat,
            k_flat,
            freqs,
            q_out,
            k_out,
            n_pairs,
            n_heads,
            head_dim,
            q_flat.stride(0),
            q_flat.stride(1),
            q_flat.stride(2),
            k_flat.stride(0),
            k_flat.stride(1),
            k_flat.stride(2),
            freqs.stride(0),
            freqs.stride(1),
            freqs.stride(2),
            BLOCK=block,
            num_warps=4,
        )
    return q_out.view(original_shape), k_out.view(original_shape)


def prepare_fused_qk_complex_rope_inplace(
    freqs_cis: torch.Tensor,
) -> PreparedInplaceComplexRoPE:
    """Prepare the cache and positions used by the contiguous in-place kernel."""

    if freqs_cis.dtype != torch.complex64:
        raise ValueError(
            "In-place vision RoPE requires complex64 frequencies, got "
            f"{freqs_cis.dtype}/{freqs_cis.device}"
        )
    return (
        torch.cat((freqs_cis.real, freqs_cis.imag), dim=-1),
        torch.arange(
            freqs_cis.size(0),
            dtype=torch.long,
            device=freqs_cis.device,
        ),
    )


def apply_fused_qk_complex_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    prepared_rope: PreparedInplaceComplexRoPE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate contiguous Q/K tensors in place with the shared JIT kernel."""

    from sglang.kernels.ops.attention.rope import apply_rope_inplace

    cos_sin_cache, positions = prepared_rope
    apply_rope_inplace(
        q,
        k,
        cos_sin_cache,
        positions,
        is_neox=False,
        rope_dim=cos_sin_cache.size(-1),
    )
    return q, k


def precompile_fused_qk_complex_rope(
    *,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> bool:
    """Compile the dynamic-token QKV-view specialization before serving."""

    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    qkv = torch.empty((1, 3, num_heads, head_dim), dtype=dtype, device=device)
    q, k, _ = torch.unbind(qkv, dim=1)
    freqs = torch.ones((1, head_dim // 2), dtype=torch.complex64, device=device)
    if not can_use_fused_qk_complex_rope(dtype=dtype, device=q.device, freqs_cis=freqs):
        return False
    apply_fused_qk_complex_rope(q, k, freqs)
    return True
