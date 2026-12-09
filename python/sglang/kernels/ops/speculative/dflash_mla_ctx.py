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
    DCP_WORLD_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
):
    # set_mla_kv_buffer_fp8_quant_kernel (BLOCK 128) for every layer, at
    # set_mla_kv_buffer_prefix_valid's locs: column j of row b is written while
    # j < commit_lens[b]; the rest, like the reserved slot 0, is skipped. A
    # DCP-sharded pool stores loc on rank loc % DCP_WORLD_SIZE, row loc // DCP_WORLD_SIZE.
    row = tl.program_id(0)
    blk = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)
    b = row // W
    j = row % W
    commit = tl.load(commit_ptr + b)
    loc = tl.load(loc2d_ptr + b * W + j).to(tl.int64)
    loc = tl.where(j < commit, loc, 0)
    if (loc != 0) & (loc % DCP_WORLD_SIZE == DCP_RANK):
        loc = loc // DCP_WORLD_SIZE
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
        DCP_WORLD_SIZE=dcp_world_size,
        DCP_RANK=dcp_rank,
    )
