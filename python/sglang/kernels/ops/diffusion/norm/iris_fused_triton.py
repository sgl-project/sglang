# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for ABot-World-Iris DiT and IrisWanVAE.

DiT kernels preserve Iris BF16 sublayer residual boundaries while running
LayerNorm, RMSNorm, and interleaved 3D RoPE statistics in FP32. VAE kernels
fuse IrisVAERMSNorm (+ optional conv_bias, + optional SiLU) on dense
channels-last (NHWC / NDHWC) activations in a single pass with FP32 stats.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

_SUPPORTED_DTYPES = {torch.bfloat16, torch.float16, torch.float32}
_VAE_MAX_CHANNELS = 1024


# ---------------------------------------------------------------------------
# IrisWanVAE fused NDHWC / NHWC RMSNorm (+ optional conv_bias + optional SiLU)
# ---------------------------------------------------------------------------


@triton.jit
def _iris_vae_rmsnorm_silu_kernel(
    x_ptr,
    gamma_ptr,
    bias_ptr,
    out_ptr,
    conv_bias_ptr,
    n_rows,
    channels: tl.constexpr,
    eps,
    has_bias: tl.constexpr,
    has_conv_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    rows: tl.constexpr,
    block_c: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_ids = pid * rows + tl.arange(0, rows).to(tl.int64)
    col_ids = tl.arange(0, block_c)
    col_mask = col_ids < channels
    mask = (row_ids[:, None] < n_rows) & col_mask[None, :]
    offsets = row_ids[:, None] * channels + col_ids[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if has_conv_bias:
        cb = tl.load(conv_bias_ptr + col_ids, mask=col_mask, other=0.0).to(tl.float32)
        x = (x + cb[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=1) / channels
    inv_rms = tl.rsqrt(mean_sq + eps)

    gamma = tl.load(gamma_ptr + col_ids, mask=col_mask, other=1.0).to(tl.float32)
    y = (x * inv_rms[:, None]) * gamma[None, :]
    if has_bias:
        bias = tl.load(bias_ptr + col_ids, mask=col_mask, other=0.0).to(tl.float32)
        y = y + bias[None, :]
    if apply_silu:
        y = y * tl.sigmoid(y)

    tl.store(out_ptr + offsets, y.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_iris_vae_rmsnorm_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
) -> bool:
    if (
        not x.is_cuda
        or torch.is_grad_enabled()
        or x.ndim not in (4, 5)
        or x.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    channels = x.shape[1]
    if channels <= 0 or channels > _VAE_MAX_CHANNELS or x.numel() == 0:
        return False
    if x.ndim == 5:
        if not (
            x.is_contiguous(memory_format=torch.channels_last_3d) and x.stride(1) == 1
        ):
            return False
    else:
        if not (
            x.is_contiguous(memory_format=torch.channels_last) and x.stride(1) == 1
        ):
            return False
    if (
        not gamma.is_cuda
        or gamma.device != x.device
        or gamma.numel() != channels
        or gamma.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    if bias is not None:
        if (
            not isinstance(bias, torch.Tensor)
            or not bias.is_cuda
            or bias.device != x.device
            or bias.numel() != channels
            or bias.dtype not in _SUPPORTED_DTYPES
        ):
            return False
    if conv_bias is not None:
        if (
            not conv_bias.is_cuda
            or conv_bias.device != x.device
            or conv_bias.numel() != channels
            or conv_bias.dtype not in _SUPPORTED_DTYPES
        ):
            return False
    return True


def iris_vae_rmsnorm_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    conv_bias: torch.Tensor | None = None,
    eps: float = 1e-6,
    apply_silu: bool = True,
) -> torch.Tensor:
    channels = x.shape[1]
    n_rows = x.numel() // channels
    out_dtype = torch.promote_types(x.dtype, gamma.dtype)
    if bias is not None:
        out_dtype = torch.promote_types(out_dtype, bias.dtype)
    mem_fmt = torch.channels_last_3d if x.ndim == 5 else torch.channels_last
    out = torch.empty(x.shape, dtype=out_dtype, device=x.device, memory_format=mem_fmt)

    gamma_1d = gamma.reshape(channels).contiguous()
    has_bias = bias is not None
    bias_1d = gamma_1d if bias is None else bias.reshape(channels).contiguous()
    has_conv_bias = conv_bias is not None
    cb_1d = (
        gamma_1d
        if conv_bias is None
        else conv_bias.reshape(channels).to(x.dtype).contiguous()
    )

    block_c = triton.next_power_of_2(channels)
    rows = 4 if block_c <= 512 else 2
    num_warps = 4 if block_c <= 256 else 8
    grid = (triton.cdiv(n_rows, rows),)

    _iris_vae_rmsnorm_silu_kernel[grid](
        x,
        gamma_1d,
        bias_1d,
        out,
        cb_1d,
        n_rows,
        channels=channels,
        eps=float(eps),
        has_bias=has_bias,
        has_conv_bias=has_conv_bias,
        apply_silu=apply_silu,
        rows=rows,
        block_c=block_c,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# IrisTransformer3DModel DiT fused Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _iris_ln_modulate_kernel(
    x_ptr,
    table_ptr,
    mod_ptr,
    out_ptr,
    seq_len,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    col = tl.arange(0, block_d)
    mask = col < dim

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / dim
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    mod_base = b * (6 * dim)
    shift = tl.load(table_ptr + col, mask=mask, other=0.0).to(tl.float32) + tl.load(
        mod_ptr + mod_base + col, mask=mask, other=0.0
    ).to(tl.float32)
    scale = tl.load(table_ptr + dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(mod_ptr + mod_base + dim + col, mask=mask, other=0.0).to(tl.float32)

    out = normed * (1.0 + scale) + shift
    tl.store(out_ptr + row * dim + col, out.to(out_ptr.dtype.element_ty), mask=mask)


def iris_ln_modulate(
    x: torch.Tensor,
    table: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute ``F.layer_norm(x, (D,), eps=eps) * (1 + scale) + shift``."""
    batch, seq_len, dim = x.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _iris_ln_modulate_kernel[(batch * seq_len,)](
        x.contiguous(),
        table.contiguous(),
        modulation.contiguous(),
        out,
        seq_len,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _iris_qkv_rmsnorm_q_rope_kernel(
    qkv_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_unrot_out_ptr,
    k_rot_out_ptr,
    v_out_ptr,
    seq_len,
    k_rot_seq_len,
    k_rot_offset,
    v_seq_len,
    v_offset,
    dim: tl.constexpr,
    half_dim: tl.constexpr,
    half_hd: tl.constexpr,
    eps,
    write_k_unrot: tl.constexpr,
    write_k_rot: tl.constexpr,
    block_d: tl.constexpr,
    block_half: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kind = tl.program_id(1)
    b = row // seq_len
    s = row % seq_len

    col = tl.arange(0, block_d)
    mask = col < dim
    qkv_row_base = row * (3 * dim)

    if kind == 2:
        v = tl.load(qkv_ptr + qkv_row_base + 2 * dim + col, mask=mask, other=0.0)
        v_dst_row = b * v_seq_len + v_offset + s
        tl.store(v_out_ptr + v_dst_row * dim + col, v, mask=mask)
        return

    if kind == 0:
        x = tl.load(qkv_ptr + qkv_row_base + col, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(wq_ptr + col, mask=mask, other=1.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
        # Iris sets cast_x_before_out_mul=True on Q/K RMSNorm.
        y = (
            ((x * inv_rms).to(qkv_ptr.dtype.element_ty).to(tl.float32) * w)
            .to(qkv_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        even, odd = tl.split(tl.reshape(y, (block_half, 2)))
        pair = tl.arange(0, block_half)
        pmask = pair < half_dim
        p_in_head = pair % half_hd
        cs_off = s * half_hd + p_in_head
        c = tl.load(cos_ptr + cs_off, mask=pmask, other=1.0).to(tl.float32)
        sn = tl.load(sin_ptr + cs_off, mask=pmask, other=0.0).to(tl.float32)
        re = even * c - odd * sn
        im = even * sn + odd * c
        rot = tl.reshape(tl.join(re, im), (block_d,))
        tl.store(
            q_out_ptr + row * dim + col,
            rot.to(q_out_ptr.dtype.element_ty),
            mask=mask,
        )
        return

    # kind == 1: K RMSNorm -> optional unroped K and/or roped K
    x = tl.load(qkv_ptr + qkv_row_base + dim + col, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(wk_ptr + col, mask=mask, other=1.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
    y_typed = ((x * inv_rms).to(qkv_ptr.dtype.element_ty).to(tl.float32) * w).to(
        qkv_ptr.dtype.element_ty
    )
    if write_k_unrot:
        tl.store(k_unrot_out_ptr + row * dim + col, y_typed, mask=mask)
    if write_k_rot:
        y = y_typed.to(tl.float32)
        even, odd = tl.split(tl.reshape(y, (block_half, 2)))
        pair = tl.arange(0, block_half)
        pmask = pair < half_dim
        p_in_head = pair % half_hd
        cs_off = s * half_hd + p_in_head
        c = tl.load(cos_ptr + cs_off, mask=pmask, other=1.0).to(tl.float32)
        sn = tl.load(sin_ptr + cs_off, mask=pmask, other=0.0).to(tl.float32)
        re = even * c - odd * sn
        im = even * sn + odd * c
        rot = tl.reshape(tl.join(re, im), (block_d,))
        k_dst_row = b * k_rot_seq_len + k_rot_offset + s
        tl.store(
            k_rot_out_ptr + k_dst_row * dim + col,
            rot.to(k_rot_out_ptr.dtype.element_ty),
            mask=mask,
        )


def iris_qkv_rmsnorm_q_rope(
    qkv: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    k_rot_buf: torch.Tensor | None = None,
    k_rot_offset: int = 0,
    v_buf: torch.Tensor | None = None,
    v_offset: int = 0,
    need_k_unrot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Single-launch QKV RMSNorm (across heads, cast_x_before_out_mul=True) + RoPE.

    Writes:
    - ``q_rot``: always freshly allocated ``[B, S, num_heads, head_dim]``.
    - ``k_unrot``: ``[B, S, num_heads, head_dim]`` if ``need_k_unrot`` else ``None``.
    - ``k_rot``: written into ``k_rot_buf[:, k_rot_offset:k_rot_offset+S]`` if
      ``k_rot_buf`` is supplied (and returned as ``k_rot_buf``).
    - ``v_out``: written into ``v_buf[:, v_offset:v_offset+S]`` if ``v_buf`` is
      supplied, otherwise freshly allocated ``[B, S, num_heads, head_dim]``.
    """
    batch, seq_len, three_dim = qkv.shape
    dim = three_dim // 3
    q_out = torch.empty(
        (batch, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k_unrot_out = (
        torch.empty(
            (batch, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
        )
        if need_k_unrot
        else None
    )
    if v_buf is None:
        v_out = torch.empty(
            (batch, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
        )
        v_seq_len = seq_len
        v_off = 0
    else:
        v_out = v_buf
        v_seq_len = v_buf.shape[1]
        v_off = v_offset

    write_k_rot = k_rot_buf is not None
    k_rot_target = q_out if k_rot_buf is None else k_rot_buf
    k_rot_seq_len = seq_len if k_rot_buf is None else k_rot_buf.shape[1]
    k_unrot_target = q_out if k_unrot_out is None else k_unrot_out

    block_d = triton.next_power_of_2(dim)
    block_half = block_d // 2
    num_warps = 4 if block_d <= 1024 else 8

    _iris_qkv_rmsnorm_q_rope_kernel[(batch * seq_len, 3)](
        qkv.contiguous(),
        w_q.contiguous(),
        w_k.contiguous(),
        q_cos.contiguous(),
        q_sin.contiguous(),
        q_out,
        k_unrot_target,
        k_rot_target,
        v_out,
        seq_len,
        k_rot_seq_len,
        k_rot_offset,
        v_seq_len,
        v_off,
        dim=dim,
        half_dim=dim // 2,
        half_hd=head_dim // 2,
        eps=float(eps),
        write_k_unrot=need_k_unrot,
        write_k_rot=write_k_rot,
        block_d=block_d,
        block_half=block_half,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return q_out, k_unrot_out, k_rot_buf, v_out


@triton.jit
def _iris_gather_rope_kv_kernel(
    cache_k_ptr,
    cache_v_ptr,
    k_cos_ptr,
    k_sin_ptr,
    k_rot_out_ptr,
    v_out_ptr,
    prefix_len,
    cache_seq_len,
    total_seq_len,
    ref_tokens,
    start,
    dim: tl.constexpr,
    half_dim: tl.constexpr,
    half_hd: tl.constexpr,
    block_d: tl.constexpr,
    block_half: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kind = tl.program_id(1)
    b = row // prefix_len
    s = row % prefix_len
    src_s = tl.where(s < ref_tokens, s, start + (s - ref_tokens))
    src_row = b * cache_seq_len + src_s
    dst_row = b * total_seq_len + s

    col = tl.arange(0, block_d)
    mask = col < dim

    if kind == 1:
        v = tl.load(cache_v_ptr + src_row * dim + col, mask=mask, other=0.0)
        tl.store(v_out_ptr + dst_row * dim + col, v, mask=mask)
        return

    k = tl.load(cache_k_ptr + src_row * dim + col, mask=mask, other=0.0).to(tl.float32)
    even, odd = tl.split(tl.reshape(k, (block_half, 2)))
    pair = tl.arange(0, block_half)
    pmask = pair < half_dim
    p_in_head = pair % half_hd
    cs_off = s * half_hd + p_in_head
    c = tl.load(k_cos_ptr + cs_off, mask=pmask, other=1.0).to(tl.float32)
    sn = tl.load(k_sin_ptr + cs_off, mask=pmask, other=0.0).to(tl.float32)
    re = even * c - odd * sn
    im = even * sn + odd * c
    rot = tl.reshape(tl.join(re, im), (block_d,))
    tl.store(
        k_rot_out_ptr + dst_row * dim + col,
        rot.to(k_rot_out_ptr.dtype.element_ty),
        mask=mask,
    )


def iris_gather_rope_kv(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_cos: torch.Tensor,
    k_sin: torch.Tensor,
    k_rot_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    ref_tokens: int,
    start: int,
    prefix_len: int,
) -> None:
    """Gather reference + sliding-window KV prefix into ``[:, :prefix_len]`` and RoPE K."""
    if prefix_len <= 0:
        return
    batch, cache_seq_len, num_heads, head_dim = cache_k.shape
    dim = num_heads * head_dim
    total_seq_len = k_rot_out.shape[1]
    block_d = triton.next_power_of_2(dim)
    block_half = block_d // 2
    num_warps = 4 if block_d <= 1024 else 8

    _iris_gather_rope_kv_kernel[(batch * prefix_len, 2)](
        cache_k.contiguous(),
        cache_v.contiguous(),
        k_cos.contiguous(),
        k_sin.contiguous(),
        k_rot_out,
        v_out,
        prefix_len,
        cache_seq_len,
        total_seq_len,
        ref_tokens,
        start,
        dim=dim,
        half_dim=dim // 2,
        half_hd=head_dim // 2,
        block_d=block_d,
        block_half=block_half,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )


@triton.jit
def _iris_sa_res_gate_affine_ln_kernel(
    x_ptr,
    sa_out_ptr,
    table_ptr,
    mod_ptr,
    norm_w_ptr,
    norm_b_ptr,
    x_out_ptr,
    norm_out_ptr,
    seq_len,
    prefix,
    video_len,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    s = row % seq_len
    col = tl.arange(0, block_d)
    mask = col < dim

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    sa = tl.load(sa_out_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    gate_off = 2 * dim + col
    gate = tl.load(table_ptr + gate_off, mask=mask, other=0.0).to(tl.float32) + tl.load(
        mod_ptr + b * (6 * dim) + gate_off, mask=mask, other=0.0
    ).to(tl.float32)
    # Materialize the BF16 sublayer residual boundary before LayerNorm.
    x_new_typed = (x + gate * sa).to(x_out_ptr.dtype.element_ty)
    tl.store(x_out_ptr + row * dim + col, x_new_typed, mask=mask)

    if s >= prefix:
        xf = x_new_typed.to(tl.float32)
        mean = tl.sum(xf, axis=0) / dim
        diff = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / dim
        normed = diff * tl.rsqrt(var + eps)
        w = (
            tl.load(norm_w_ptr + col, mask=mask, other=1.0)
            .to(x_out_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        bias = (
            tl.load(norm_b_ptr + col, mask=mask, other=0.0)
            .to(x_out_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        out = normed * w + bias
        dst_row = b * video_len + (s - prefix)
        tl.store(
            norm_out_ptr + dst_row * dim + col,
            out.to(norm_out_ptr.dtype.element_ty),
            mask=mask,
        )


def iris_sa_res_gate_affine_ln(
    x: torch.Tensor,
    sa_out: torch.Tensor,
    table: torch.Tensor,
    modulation: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    *,
    eps: float = 1e-6,
    prefix: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``x = x + gate * sa_out`` and affine ``LayerNorm(x[:, prefix:])``."""
    batch, seq_len, dim = x.shape
    video_len = seq_len - prefix
    x_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    norm_out = torch.empty((batch, video_len, dim), dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _iris_sa_res_gate_affine_ln_kernel[(batch * seq_len,)](
        x.contiguous(),
        sa_out.contiguous(),
        table.contiguous(),
        modulation.contiguous(),
        norm_w.contiguous(),
        norm_b.contiguous(),
        x_out,
        norm_out,
        seq_len,
        prefix,
        video_len,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return x_out, norm_out


@triton.jit
def _iris_ca_res_ln_modulate_kernel(
    x_ptr,
    ca_out_ptr,
    table_ptr,
    mod_ptr,
    x_out_ptr,
    norm_out_ptr,
    seq_len,
    prefix,
    video_len,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    s = row % seq_len
    col = tl.arange(0, block_d)
    mask = col < dim

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    if s >= prefix:
        ca_row = b * video_len + (s - prefix)
        ca = tl.load(ca_out_ptr + ca_row * dim + col, mask=mask, other=0.0).to(
            tl.float32
        )
        x_new_typed = (x + ca).to(x_out_ptr.dtype.element_ty)
    else:
        x_new_typed = x.to(x_out_ptr.dtype.element_ty)

    tl.store(x_out_ptr + row * dim + col, x_new_typed, mask=mask)

    xf = x_new_typed.to(tl.float32)
    mean = tl.sum(xf, axis=0) / dim
    diff = tl.where(mask, xf - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    mod_base = b * (6 * dim)
    ff_shift = tl.load(table_ptr + 3 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(mod_ptr + mod_base + 3 * dim + col, mask=mask, other=0.0).to(tl.float32)
    ff_scale = tl.load(table_ptr + 4 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(mod_ptr + mod_base + 4 * dim + col, mask=mask, other=0.0).to(tl.float32)
    out = normed * (1.0 + ff_scale) + ff_shift
    tl.store(
        norm_out_ptr + row * dim + col,
        out.to(norm_out_ptr.dtype.element_ty),
        mask=mask,
    )


def iris_ca_res_ln_modulate(
    x: torch.Tensor,
    ca_out: torch.Tensor,
    table: torch.Tensor,
    modulation: torch.Tensor,
    *,
    eps: float = 1e-6,
    prefix: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``x[:, prefix:] += ca_out`` and FFN ``LN(x) * (1 + ff_scale) + ff_shift``."""
    batch, seq_len, dim = x.shape
    video_len = seq_len - prefix
    x_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    norm_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _iris_ca_res_ln_modulate_kernel[(batch * seq_len,)](
        x.contiguous(),
        ca_out.contiguous(),
        table.contiguous(),
        modulation.contiguous(),
        x_out,
        norm_out,
        seq_len,
        prefix,
        video_len,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return x_out, norm_out


@triton.jit
def _iris_res_gate_ln_modulate_kernel(
    x_ptr,
    ffn_out_ptr,
    prev_table_ptr,
    mod_ptr,
    next_table_ptr,
    x_out_ptr,
    norm_out_ptr,
    seq_len,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    col = tl.arange(0, block_d)
    mask = col < dim
    mod_base = b * (6 * dim)

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    ffn = tl.load(ffn_out_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    ff_gate = tl.load(prev_table_ptr + 5 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(mod_ptr + mod_base + 5 * dim + col, mask=mask, other=0.0).to(tl.float32)

    x_new_typed = (x + ff_gate * ffn).to(x_out_ptr.dtype.element_ty)
    tl.store(x_out_ptr + row * dim + col, x_new_typed, mask=mask)

    xf = x_new_typed.to(tl.float32)
    mean = tl.sum(xf, axis=0) / dim
    diff = tl.where(mask, xf - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    shift = tl.load(next_table_ptr + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(mod_ptr + mod_base + col, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(next_table_ptr + dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(mod_ptr + mod_base + dim + col, mask=mask, other=0.0).to(tl.float32)
    out = normed * (1.0 + scale) + shift
    tl.store(
        norm_out_ptr + row * dim + col,
        out.to(norm_out_ptr.dtype.element_ty),
        mask=mask,
    )


def iris_res_gate_ln_modulate(
    x: torch.Tensor,
    ffn_out: torch.Tensor,
    prev_table: torch.Tensor,
    modulation: torch.Tensor,
    next_table: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-block fusion: ``x = x + prev_ff_gate * ffn_out`` + next block ``norm1``."""
    batch, seq_len, dim = x.shape
    x_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    norm_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _iris_res_gate_ln_modulate_kernel[(batch * seq_len,)](
        x.contiguous(),
        ffn_out.contiguous(),
        prev_table.contiguous(),
        modulation.contiguous(),
        next_table.contiguous(),
        x_out,
        norm_out,
        seq_len,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return x_out, norm_out


@triton.jit
def _iris_res_gate_ln_modulate_final_kernel(
    x_ptr,
    ffn_out_ptr,
    prev_table_ptr,
    mod_ptr,
    final_table_ptr,
    temb_ptr,
    out_ptr,
    seq_len,
    prefix,
    video_len,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // video_len
    vs = pid % video_len
    src_row = b * seq_len + (prefix + vs)
    col = tl.arange(0, block_d)
    mask = col < dim

    x = tl.load(x_ptr + src_row * dim + col, mask=mask, other=0.0).to(tl.float32)
    ffn = tl.load(ffn_out_ptr + src_row * dim + col, mask=mask, other=0.0).to(
        tl.float32
    )
    ff_gate = tl.load(prev_table_ptr + 5 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(mod_ptr + b * (6 * dim) + 5 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    )
    xf = (x + ff_gate * ffn).to(out_ptr.dtype.element_ty).to(tl.float32)

    mean = tl.sum(xf, axis=0) / dim
    diff = tl.where(mask, xf - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    t_val = tl.load(temb_ptr + b * dim + col, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(final_table_ptr + col, mask=mask, other=0.0).to(tl.float32) + t_val
    scale = (
        tl.load(final_table_ptr + dim + col, mask=mask, other=0.0).to(tl.float32)
        + t_val
    )
    out = normed * (1.0 + scale) + shift
    tl.store(out_ptr + pid * dim + col, out.to(out_ptr.dtype.element_ty), mask=mask)


def iris_res_gate_ln_modulate_final(
    x: torch.Tensor,
    ffn_out: torch.Tensor,
    prev_table: torch.Tensor,
    modulation: torch.Tensor,
    final_table: torch.Tensor,
    temb: torch.Tensor,
    *,
    eps: float = 1e-6,
    prefix: int = 0,
) -> torch.Tensor:
    """Fuse last block FFN residual + prefix slice + final ``norm_out`` modulation."""
    batch, seq_len, dim = x.shape
    video_len = seq_len - prefix
    out = torch.empty((batch, video_len, dim), dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _iris_res_gate_ln_modulate_final_kernel[(batch * video_len,)](
        x.contiguous(),
        ffn_out.contiguous(),
        prev_table.contiguous(),
        modulation.contiguous(),
        final_table.contiguous(),
        temb.contiguous(),
        out,
        seq_len,
        prefix,
        video_len,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out


__all__ = [
    "can_use_iris_vae_rmsnorm_silu",
    "iris_ca_res_ln_modulate",
    "iris_gather_rope_kv",
    "iris_ln_modulate",
    "iris_qkv_rmsnorm_q_rope",
    "iris_res_gate_ln_modulate",
    "iris_res_gate_ln_modulate_final",
    "iris_sa_res_gate_affine_ln",
    "iris_vae_rmsnorm_silu",
]
