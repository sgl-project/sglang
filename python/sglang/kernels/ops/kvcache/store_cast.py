"""One launch that casts a step's K and V to the cache dtype and writes them to their
slots, in place of a cast per tensor and a separate store (unscaled caches)."""

import torch
import triton
import triton.language as tl


# Loc is often a view at any offset: not specialized on its alignment.
@triton.jit(do_not_specialize_on_alignment=["Loc"])
def _store_kv_cast_kernel(
    K,
    V,
    K_Cache,
    V_Cache,
    Loc,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    H: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    loc = tl.load(Loc + t).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_k = (offs_h[:, None] < H) & (offs_d[None, :] < D)
    mask_v = (offs_h[:, None] < H) & (offs_dv[None, :] < DV)
    k = tl.load(
        K + t * stride_kt + offs_h[:, None] * stride_kh + offs_d[None, :], mask=mask_k
    )
    v = tl.load(
        V + t * stride_vt + offs_h[:, None] * stride_vh + offs_dv[None, :], mask=mask_v
    )
    tl.store(
        K_Cache + loc * (H * D) + offs_h[:, None] * D + offs_d[None, :],
        k.to(K_Cache.dtype.element_ty),
        mask=mask_k,
    )
    tl.store(
        V_Cache + loc * (H * DV) + offs_h[:, None] * DV + offs_dv[None, :],
        v.to(V_Cache.dtype.element_ty),
        mask=mask_v,
    )


def store_kv_cast(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    loc: torch.Tensor,
) -> None:
    """Write cache_k / cache_v ([tokens, heads, dim], any token and head stride, unit
    dim stride) to rows ``loc`` of k_cache / v_cache ([slots, heads, dim], contiguous,
    in the cache dtype), cast as ``Tensor.to`` casts them (no scales)."""
    n, h, d = cache_k.shape
    dv = cache_v.shape[2]
    if n == 0:
        return
    _store_kv_cast_kernel[(n,)](
        cache_k,
        cache_v,
        k_cache,
        v_cache,
        loc,
        cache_k.stride(0),
        cache_k.stride(1),
        cache_v.stride(0),
        cache_v.stride(1),
        H=h,
        D=d,
        DV=dv,
        BLOCK_H=triton.next_power_of_2(h),
        BLOCK_D=triton.next_power_of_2(d),
        BLOCK_DV=triton.next_power_of_2(dv),
    )
