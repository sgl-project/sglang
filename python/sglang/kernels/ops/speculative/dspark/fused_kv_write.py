from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.cache_move import _saturate_to_fp8_range


@triton.jit
def _fp8_source(val, scale, FP8_MAX: tl.constexpr, SCALE_IS_TENSOR: tl.constexpr):
    """The BF16 value an FP8 pool's cast starts from: ``val`` over the layer's
    scale, saturated. The arithmetic of ``set_kv_buffer_prefix_valid_tiled_fp8``
    (the per-layer prefix write), so both store the same bits for one input. The
    plain per-layer store (``set_kv_buffer``) divides the same way but casts
    without saturating: it agrees in range, and where it would overflow this
    stores the FP8 maximum instead."""
    val = val.to(tl.float32)
    if SCALE_IS_TENSOR:
        val = tl.div_rn(val, scale.to(tl.bfloat16).to(tl.float32))
    else:
        val = val * tl.div_rn(1.0, scale)
    val = val.to(tl.bfloat16)
    return _saturate_to_fp8_range(val, FP8_MAX, tl.bfloat16)


@triton.jit
def _fused_kv_norm_rope_write_kernel(
    kv_ptr,
    meta_ptr,
    scale_ptr,
    fp8_ptr,
    knw_ptr,
    cos_sin_ptr,
    pos_ptr,
    loc_ptr,
    commit_lens_ptr,
    locs_row_width,
    KV: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    NH: tl.constexpr,
    L: tl.constexpr,
    EPS: tl.constexpr,
    HAS_COMMIT_LENS: tl.constexpr,
    IS_NEOX: tl.constexpr,
    FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr,
    V_SCALE_IS_TENSOR: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    l = tl.program_id(1).to(tl.int64)
    if HAS_COMMIT_LENS:
        row_b = t // locs_row_width
        col = t - row_b * locs_row_width
        num_commit = tl.load(commit_lens_ptr + row_b).to(tl.int64)
        if col >= num_commit:
            return
    loc = tl.load(loc_ptr + t).to(tl.int64)
    if loc < 0:
        return
    pos = tl.load(pos_ptr + t).to(tl.int64)

    # RoPE rotates the first ROT dims; the cos/sin cache rows are [cos | sin] of
    # ROT // 2 each, and dims ROT..D pass through after the norm.
    HALF: tl.constexpr = ROT // 2
    half_ar = tl.arange(0, HALF)
    d_ar = tl.arange(0, D)
    # Rotation pairing: neox pairs dims (i, i + ROT/2), interleaved (GPT-J style)
    # pairs (2i, 2i + 1). The cos/sin cache layout is the same for both.
    if IS_NEOX:
        off1 = half_ar
        off2 = HALF + half_ar
    else:
        off1 = 2 * half_ar
        off2 = 2 * half_ar + 1
    cos = tl.load(cos_sin_ptr + pos * ROT + half_ar).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * ROT + HALF + half_ar).to(tl.float32)
    knw1 = tl.load(knw_ptr + l * D + off1).to(tl.float32)
    knw2 = tl.load(knw_ptr + l * D + off2).to(tl.float32)
    if ROT < D:
        pass_ar = ROT + tl.arange(0, D - ROT)
        knw_pass = tl.load(knw_ptr + l * D + pass_ar).to(tl.float32)

    # An FP8 pool takes the BF16 K/V this kernel forms, quantized as it stores;
    # fp8_ptr only carries the pool's FP8 element type. A BF16 launch passes
    # None for scale_ptr and fp8_ptr, used only under FP8.
    if FP8:
        k_buf = tl.load(meta_ptr + l * 4 + 0).to(
            tl.pointer_type(fp8_ptr.dtype.element_ty)
        )
        v_buf = tl.load(meta_ptr + l * 4 + 1).to(
            tl.pointer_type(fp8_ptr.dtype.element_ty)
        )
        k_scale = tl.load(scale_ptr + l * 2 + 0)
        v_scale = tl.load(scale_ptr + l * 2 + 1)
    else:
        k_buf = tl.load(meta_ptr + l * 4 + 0).to(tl.pointer_type(tl.bfloat16))
        v_buf = tl.load(meta_ptr + l * 4 + 1).to(tl.pointer_type(tl.bfloat16))
    ks0 = tl.load(meta_ptr + l * 4 + 2)
    vs0 = tl.load(meta_ptr + l * 4 + 3)

    row = kv_ptr + t * (L * 2 * KV) + l * (2 * KV)
    for h in tl.static_range(NH):
        k = tl.load(row + h * D + d_ar).to(tl.float32)
        ms = tl.sum(k * k, 0) / D
        inv = 1.0 / tl.sqrt(ms + EPS)
        k1 = tl.load(row + h * D + off1).to(tl.float32) * inv * knw1
        k2 = tl.load(row + h * D + off2).to(tl.float32) * inv * knw2
        k1 = k1.to(tl.bfloat16).to(tl.float32)
        k2 = k2.to(tl.bfloat16).to(tl.float32)
        o1 = (k1 * cos - k2 * sin).to(tl.bfloat16)
        o2 = (k2 * cos + k1 * sin).to(tl.bfloat16)
        if FP8:
            o1 = _fp8_source(o1, k_scale, FP8_MAX, K_SCALE_IS_TENSOR).to(
                fp8_ptr.dtype.element_ty
            )
            o2 = _fp8_source(o2, k_scale, FP8_MAX, K_SCALE_IS_TENSOR).to(
                fp8_ptr.dtype.element_ty
            )
        tl.store(k_buf + loc * ks0 + h * D + off1, o1)
        tl.store(k_buf + loc * ks0 + h * D + off2, o2)
        if ROT < D:
            kp = tl.load(row + h * D + pass_ar).to(tl.float32) * inv * knw_pass
            kp = kp.to(tl.bfloat16)
            if FP8:
                kp = _fp8_source(kp, k_scale, FP8_MAX, K_SCALE_IS_TENSOR).to(
                    fp8_ptr.dtype.element_ty
                )
            tl.store(k_buf + loc * ks0 + h * D + pass_ar, kp)

        v = tl.load(row + KV + h * D + d_ar)
        if FP8:
            v = _fp8_source(v, v_scale, FP8_MAX, V_SCALE_IS_TENSOR).to(
                fp8_ptr.dtype.element_ty
            )
        tl.store(v_buf + loc * vs0 + h * D + d_ar, v)


def fused_kv_norm_rope_write(
    kv: torch.Tensor,
    meta: torch.Tensor,
    k_norm_weights: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    locs: torch.Tensor,
    num_layers: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    locs_row_width: Optional[int] = None,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
    fp8_scales: Optional[torch.Tensor] = None,
    fp8_pool: Optional[torch.Tensor] = None,
    k_scale_is_tensor: bool = False,
    v_scale_is_tensor: bool = False,
) -> None:
    """Write per-layer normed+roped K and raw V rows into the KV pools.

    Rows with loc < 0 are skipped. When commit_lens is given, locs is the
    flattened [bs, locs_row_width] verify window and only the first
    commit_lens[b] columns of each row are written — the in-kernel
    replacement for masking the tail columns to -1 on the host.

    is_neox_style selects the RoPE rotation pairing (neox or interleaved).
    rotary_dim (default head_dim) rotates only the leading dims; the rest are
    normed and stored unrotated. k_norm_weights are the multipliers the norm
    applies, so a Gemma (1 + w) norm passes 1 + w.

    BF16 pools by default. For FP8 pools pass ``fp8_scales`` (FP32 ``[num_layers,
    2]``, each layer's K and V scale) and ``fp8_pool`` (any tensor of the pools'
    FP8 dtype): K and V are then stored as the per-layer prefix write quantizes
    them, ``x / scale`` saturated to the FP8 range (the plain per-layer store
    agrees in range and overflows where this saturates). ``kv`` must be BF16 for
    an FP8 pool: another dtype would round twice. ``k_scale_is_tensor`` /
    ``v_scale_is_tensor`` select that write's arithmetic for a scale it received
    as a device tensor (the scale is rounded to BF16 and divided by) instead of a
    host number (multiplied by its FP32 reciprocal).
    """
    T = kv.shape[0]
    if T == 0:
        return
    has_commit_lens = commit_lens is not None
    if has_commit_lens != (locs_row_width is not None):
        raise ValueError(
            "commit_lens and locs_row_width must be passed together, got "
            f"commit_lens={'set' if has_commit_lens else None}, "
            f"locs_row_width={locs_row_width}."
        )
    if has_commit_lens:
        if commit_lens.numel() * locs_row_width != locs.numel():
            raise ValueError(
                f"locs must be a flattened [{commit_lens.numel()}, "
                f"{locs_row_width}] window, got numel={locs.numel()}."
            )
        commit_lens_arg = commit_lens.contiguous()
    else:
        locs_row_width = 1
        commit_lens_arg = locs
    fp8 = fp8_scales is not None
    if fp8:
        if kv.dtype != torch.bfloat16:
            raise ValueError(
                f"an FP8 pool write takes BF16 kv (formed in BF16, then quantized), "
                f"got {kv.dtype}."
            )
        if fp8_pool is None or fp8_pool.dtype.itemsize != 1:
            raise ValueError("fp8_scales needs fp8_pool, a tensor of the FP8 dtype")
        if fp8_scales.dtype != torch.float32 or tuple(fp8_scales.shape) != (
            num_layers,
            2,
        ):
            raise ValueError(
                f"fp8_scales must be FP32 [{num_layers}, 2], got "
                f"{fp8_scales.dtype} {tuple(fp8_scales.shape)}."
            )
    grid = (T, num_layers)
    _fused_kv_norm_rope_write_kernel[grid](
        kv,
        meta,
        fp8_scales.contiguous() if fp8 else None,
        fp8_pool if fp8 else None,
        k_norm_weights,
        cos_sin_cache,
        positions.to(torch.int64).contiguous(),
        locs.to(torch.int64).contiguous(),
        commit_lens_arg,
        locs_row_width,
        KV=kv_size,
        D=head_dim,
        ROT=head_dim if rotary_dim is None else rotary_dim,
        NH=kv_size // head_dim,
        L=num_layers,
        EPS=eps,
        HAS_COMMIT_LENS=has_commit_lens,
        IS_NEOX=is_neox_style,
        FP8=fp8,
        FP8_MAX=torch.finfo(fp8_pool.dtype).max if fp8 else 0.0,
        K_SCALE_IS_TENSOR=bool(fp8 and k_scale_is_tensor),
        V_SCALE_IS_TENSOR=bool(fp8 and v_scale_is_tensor),
    )
