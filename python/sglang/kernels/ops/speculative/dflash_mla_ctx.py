"""One launch normalizing every DFLASH MLA draft layer's context-KV latent rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _latent_rmsnorm_kernel(
    lat_ptr,  # [n, L, R + P]
    w_ptr,  # [L, R]
    out_ptr,  # [L, n, R]
    n,
    eps,
    L: tl.constexpr,
    R: tl.constexpr,
    P: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    cols = tl.arange(0, R)
    x = tl.load(lat_ptr + (row * L + layer) * (R + P) + cols).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / R + eps)
    w = tl.load(w_ptr + layer * R + cols).to(tl.float32)
    tl.store(
        out_ptr + (layer * n + row) * R + cols,
        (x * rstd * w).to(out_ptr.dtype.element_ty),
    )


def stacked_latent_rmsnorm(
    lat: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMSNorm layer ``l``'s latent part of ``lat`` [n, L, R + P] with ``weight[l]``
    ([L, R]); returns [L, n, R]. R must be a power of two."""
    n, L, width = lat.shape
    R = weight.shape[1]
    out = torch.empty((L, n, R), dtype=lat.dtype, device=lat.device)
    if n:
        _latent_rmsnorm_kernel[(n, L)](lat, weight, out, n, eps, L=L, R=R, P=width - R)
    return out


@triton.jit
def _ctx_kv_write_fp8_kernel(
    buf_ptrs,  # [L] int64 addresses of the layers' fp8 KV buffers
    k_nope_ptr,  # [L, n, R]
    k_pe_ptr,  # layer l, row i at l * pe_layer_stride + i * pe_row_stride
    loc2d_ptr,  # [bs, W]
    commit_ptr,  # [bs]
    n,
    pe_layer_stride,
    pe_row_stride,
    buffer_stride,
    W: tl.constexpr,
    R: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = 0,
):
    # set_mla_kv_buffer_fp8_quant_kernel (BLOCK 128) for every layer, at
    # set_mla_kv_buffer_prefix_valid's locs: column j of row b is written while
    # j < commit_lens[b]; the rest, like the reserved slot 0, is skipped. A
    # DCP-sharded pool (WORLD > 1) stores loc on rank loc % WORLD, row loc // WORLD.
    row = tl.program_id(0)
    blk = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)
    b = row // W
    j = row % W
    commit = tl.load(commit_ptr + b)
    loc = tl.load(loc2d_ptr + b * W + j).to(tl.int64)
    loc = tl.where(j < commit, loc, 0)
    if (loc != 0) & (loc % WORLD == RANK):
        loc = loc // WORLD
        dst = tl.load(buf_ptrs + layer).to(tl.pointer_type(tl.float8e4nv))
        base = blk * BLOCK
        offs = base + tl.arange(0, BLOCK)
        mask = offs < R + P
        nope_row = k_nope_ptr + (layer * n + row) * R
        pe_row = k_pe_ptr + layer * pe_layer_stride + row * pe_row_stride
        if base + BLOCK <= R:
            src = tl.load(nope_row + offs, mask=mask, other=0.0)
        elif base >= R:
            src = tl.load(pe_row + (offs - R), mask=mask, other=0.0)
        else:
            is_nope = offs < R
            src_nope = tl.load(nope_row + offs, mask=mask & is_nope, other=0.0)
            src_pe = tl.load(pe_row + (offs - R), mask=mask & ~is_nope, other=0.0)
            src = tl.where(is_nope, src_nope, src_pe)
        tl.store(dst + loc * buffer_stride + offs, src, mask=mask)


def write_ctx_kv_fp8(
    buf_ptrs: torch.Tensor,
    buffer_stride: int,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cache_loc_2d: torch.Tensor,
    commit_lens: torch.Tensor,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
) -> None:
    """k_nope [L, n, R] contiguous, k_pe [n, L, P] or [L, n, P] (unit last stride)
    viewed as [L, n, P]; rows i = b * W + j of cache_loc_2d [bs, W]. With
    dcp_world_size > 1 only the locs this rank owns are written (DCP-sharded pool)."""
    L, n, R = k_nope.shape
    P = k_pe.shape[-1]
    W = cache_loc_2d.shape[1]
    assert k_nope.is_contiguous() and k_pe.stride(-1) == 1
    assert cache_loc_2d.is_contiguous() and n == cache_loc_2d.numel()
    if n == 0:
        return
    BLOCK = 128
    _ctx_kv_write_fp8_kernel[(n, triton.cdiv(R + P, BLOCK), L)](
        buf_ptrs,
        k_nope,
        k_pe,
        cache_loc_2d,
        commit_lens,
        n,
        k_pe.stride(0),
        k_pe.stride(1),
        buffer_stride,
        W=W,
        R=R,
        P=P,
        BLOCK=BLOCK,
        WORLD=dcp_world_size,
        RANK=dcp_rank,
    )


@triton.jit
def _fused_norm_rope_write_ctx_kv_fp8_kernel(
    lat_ptr,  # [n, L, R + P] bf16
    w_ptr,  # [L, R] bf16
    cos_ptr,  # [max_pos, ...] fp32/bf16 (stride cs_row_stride, first HALF cols)
    sin_ptr,  # [max_pos, ...] fp32/bf16 (stride cs_row_stride, first HALF cols)
    pos_ptr,  # [n] int32/int64
    buf_ptrs,  # [L] int64 addresses of the layers' fp8 KV buffers
    loc2d_ptr,  # [bs, W]
    commit_ptr,  # [bs]
    eps,
    buffer_stride,
    cs_row_stride,
    L: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    P: tl.constexpr,
    HALF: tl.constexpr,
    IS_NEOX: tl.constexpr,
    FP32_ROPE: tl.constexpr = False,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = 0,
):
    # Gate on committed & DCP-owned rows FIRST so 7/8 of DCP ranks and
    # uncommitted rows exit immediately with zero HBM traffic.
    row = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    b = row // W
    j = row % W
    commit = tl.load(commit_ptr + b)
    loc = tl.load(loc2d_ptr + b * W + j).to(tl.int64)
    loc = tl.where(j < commit, loc, 0)
    if (loc == 0) | (loc % WORLD != RANK):
        return
    loc = loc // WORLD
    dst = tl.load(buf_ptrs + layer).to(tl.pointer_type(tl.float8e4nv))
    dst_row = dst + loc * buffer_stride
    lat_row = lat_ptr + (row * L + layer) * (R + P)

    # 1) RMSNorm k_nope [0..R-1] -> bf16 -> fp8_e4m3fn
    cols = tl.arange(0, R)
    x = tl.load(lat_row + cols).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / R + eps)
    w = tl.load(w_ptr + layer * R + cols).to(tl.float32)
    nope_bf16 = (x * rstd * w).to(lat_ptr.dtype.element_ty)
    tl.store(dst_row + cols, nope_bf16)

    # 2) RoPE k_pe [R..R+P-1] -> bf16 -> fp8_e4m3fn
    pos = tl.load(pos_ptr + row).to(tl.int64)
    h = tl.arange(0, HALF)
    cs_off = pos * cs_row_stride + h
    if FP32_ROPE:
        # Match aiter.rotary_embedding (fp32 cos/sin & fp32 multiply-add)
        cos = tl.load(cos_ptr + cs_off).to(tl.float32)
        sin = tl.load(sin_ptr + cs_off).to(tl.float32)
    else:
        # Match RotaryEmbedding.forward_native / sgl_kernel (bf16 cos/sin)
        cos = tl.load(cos_ptr + cs_off).to(lat_ptr.dtype.element_ty).to(tl.float32)
        sin = tl.load(sin_ptr + cs_off).to(lat_ptr.dtype.element_ty).to(tl.float32)
    pe_in = lat_row + R
    if IS_NEOX:
        x1 = tl.load(pe_in + h).to(tl.float32)
        x2 = tl.load(pe_in + HALF + h).to(tl.float32)
        if FP32_ROPE:
            o1 = (x1 * cos - x2 * sin).to(lat_ptr.dtype.element_ty)
            o2 = (x2 * cos + x1 * sin).to(lat_ptr.dtype.element_ty)
        else:
            o1 = ((x1 * cos).to(lat_ptr.dtype.element_ty).to(tl.float32) - (x2 * sin).to(lat_ptr.dtype.element_ty).to(tl.float32)).to(lat_ptr.dtype.element_ty)
            o2 = ((x2 * cos).to(lat_ptr.dtype.element_ty).to(tl.float32) + (x1 * sin).to(lat_ptr.dtype.element_ty).to(tl.float32)).to(lat_ptr.dtype.element_ty)
        tl.store(dst_row + R + h, o1)
        tl.store(dst_row + R + HALF + h, o2)
    else:
        x1 = tl.load(pe_in + 2 * h).to(tl.float32)
        x2 = tl.load(pe_in + 2 * h + 1).to(tl.float32)
        if FP32_ROPE:
            o1 = (x1 * cos - x2 * sin).to(lat_ptr.dtype.element_ty)
            o2 = (x2 * cos + x1 * sin).to(lat_ptr.dtype.element_ty)
        else:
            o1 = ((x1 * cos).to(lat_ptr.dtype.element_ty).to(tl.float32) - (x2 * sin).to(lat_ptr.dtype.element_ty).to(tl.float32)).to(lat_ptr.dtype.element_ty)
            o2 = ((x2 * cos).to(lat_ptr.dtype.element_ty).to(tl.float32) + (x1 * sin).to(lat_ptr.dtype.element_ty).to(tl.float32)).to(lat_ptr.dtype.element_ty)
        tl.store(dst_row + R + 2 * h, o1)
        tl.store(dst_row + R + 2 * h + 1, o2)


def fused_norm_rope_write_ctx_kv_fp8(
    lat: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    buf_ptrs: torch.Tensor,
    buffer_stride: int,
    cache_loc_2d: torch.Tensor,
    commit_lens: torch.Tensor,
    *,
    is_neox_style: bool,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
    sin_cache: torch.Tensor | None = None,
) -> None:
    """One-launch RMSNorm + RoPE + FP8 cast/store for every draft layer's
    context KV rows, gated on committed prefixes and DCP rank ownership.

    Accepts either a packed ``cos_sin_cache [max_pos, P]`` (``sin_cache=None``)
    or separate contiguous ``cos_cache`` / ``sin_cache`` (``[max_pos, ..., P//2]``).
    """
    n, L, width = lat.shape
    R = norm_weight.shape[1]
    P = width - R
    half = P // 2
    W = cache_loc_2d.shape[1]
    assert lat.is_contiguous() and norm_weight.is_contiguous()
    if sin_cache is None:
        assert cos_sin_cache.is_contiguous() and cos_sin_cache.shape[1] == P
        cos_t = cos_sin_cache[:, :half]
        sin_t = cos_sin_cache[:, half:]
        cs_row_stride = P
    else:
        assert cos_sin_cache.is_contiguous() and sin_cache.is_contiguous()
        assert cos_sin_cache.shape == sin_cache.shape and cos_sin_cache.shape[-1] == half
        cos_t = cos_sin_cache.view(-1, half)
        sin_t = sin_cache.view(-1, half)
        cs_row_stride = half
    assert positions.is_contiguous() and positions.numel() == n
    assert cache_loc_2d.is_contiguous() and n == cache_loc_2d.numel()
    assert R & (R - 1) == 0 and P & (P - 1) == 0 and P >= 2
    if n == 0:
        return
    _fused_norm_rope_write_ctx_kv_fp8_kernel[(n, L)](
        lat,
        norm_weight,
        cos_t,
        sin_t,
        positions,
        buf_ptrs,
        cache_loc_2d,
        commit_lens,
        eps,
        buffer_stride,
        cs_row_stride,
        L=L,
        W=W,
        R=R,
        P=P,
        HALF=half,
        IS_NEOX=is_neox_style,
        FP32_ROPE=(sin_cache is not None),
        WORLD=dcp_world_size,
        RANK=dcp_rank,
        num_warps=4,
    )
