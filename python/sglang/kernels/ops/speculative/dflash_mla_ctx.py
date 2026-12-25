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
    buf_ptrs=None,
    pe_ptr=None,
    loc_ptr=None,
    lens_ptr=None,
    W: tl.constexpr = 0,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    if buf_ptrs is not None:
        if row % W >= tl.load(lens_ptr + row // W):
            return
        slot = tl.load(loc_ptr + row).to(tl.int64)
        if slot == 0:
            return
    cols = tl.arange(0, R)
    x = tl.load(lat_ptr + (row * L + layer) * (R + P) + cols).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / R + eps)
    w = tl.load(w_ptr + layer * R + cols).to(tl.float32)
    # Round through the original activation dtype before converting to FP8.
    y = (x * rstd * w).to(lat_ptr.dtype.element_ty)
    if buf_ptrs is None:
        tl.store(out_ptr + (layer * n + row) * R + cols, y)
    else:
        buf = tl.load(buf_ptrs + layer).to(tl.pointer_type(tl.float8e4nv))
        dst = buf + slot * (R + P)
        tl.store(dst + cols, y)
        rope = tl.arange(0, P)
        tl.store(dst + R + rope, tl.load(pe_ptr + (row * L + layer) * P + rope))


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


def write_ctx_kv_fp8(buf_ptrs, lat, weight, eps, pe, loc, lens):
    """Normalize and store committed rows directly in the draft pool's FP8 buffers."""
    n, L, width = lat.shape
    R = weight.shape[1]
    assert lat.is_contiguous() and pe.is_contiguous()
    assert n == loc.numel() and pe.shape == (n, L, width - R)
    if n:
        _latent_rmsnorm_kernel[(n, L)](
            lat,
            weight,
            None,
            n,
            eps,
            L=L,
            R=R,
            P=width - R,
            buf_ptrs=buf_ptrs,
            pe_ptr=pe,
            loc_ptr=loc,
            lens_ptr=lens,
            W=loc.shape[1],
        )
