from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_fused_fp8_qkv_kv_cache_module(dtype: torch.dtype, use_pdl: bool) -> Module:
    if dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {dtype}. Supported: bfloat16, float16")
    args = make_cpp_args(dtype, use_pdl)
    return load_jit(
        "fused_fp8_qkv_kv_cache",
        *args,
        cuda_files=["attention/fused_fp8_qkv_kv_cache.cuh"],
        cuda_wrappers=[("fused_fp8_qkv_kv_cache", f"FusedFp8QkvKvCache<{args}>::run")],
    )


def _scale_to_f32(scale: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    if scale is None:
        return torch.ones(1, dtype=torch.float32, device=device)
    return scale.to(torch.float32).reshape(1)


def _as_2d_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 3:
        return tensor.view(tensor.shape[0], tensor.shape[1] * tensor.shape[2])
    return tensor


def fused_fp8_qkv_kv_cache(
    q: torch.Tensor | None,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    *,
    reserved_skip_index: int = 0,
) -> torch.Tensor | None:
    """Fused FP8 quant of K/V (+ optional Q) + paged KV-cache write.

    ``k_cache``/``v_cache`` are slot rows, or HND pages [pages, heads, page_size, head_dim].

    KV writes targeting ``reserved_skip_index`` are skipped. Slot 0 is reserved
    for CUDA-graph padding by default; pass -1 to disable skipping. Q (when
    given) is still written for every token, padded lanes included.
    """
    module = _jit_fused_fp8_qkv_kv_cache_module(k.dtype, is_arch_support_pdl())

    k2 = _as_2d_rows(k)
    v2 = _as_2d_rows(v)
    kv_dim = k2.shape[1]

    # HND pages [pages, heads, page_size, head_dim], or slot rows.
    if k_cache.dim() == 4 or v_cache.dim() == 4:
        if (
            k_cache.dim() != 4
            or v_cache.dim() != 4
            or k_cache.shape[2:] != v_cache.shape[2:]
        ):
            raise ValueError(
                f"k_cache/v_cache HND shape mismatch: {tuple(k_cache.shape)} vs {tuple(v_cache.shape)}"
            )
        page_size, head_dim = k_cache.shape[2], k_cache.shape[3]
        k_cache2 = k_cache.view(
            k_cache.shape[0] * page_size, k_cache.shape[1] * head_dim
        )
        v_cache2 = v_cache.view(
            v_cache.shape[0] * page_size, v_cache.shape[1] * head_dim
        )
    else:
        page_size, head_dim = 1, kv_dim
        k_cache2 = _as_2d_rows(k_cache)
        v_cache2 = _as_2d_rows(v_cache)

    ks = _scale_to_f32(k_scale, k.device)
    vs = _scale_to_f32(v_scale, k.device)

    q2 = None
    q_out = None
    if q is not None:
        q2 = _as_2d_rows(q)
        q_out = torch.empty(q2.shape, dtype=torch.float8_e4m3fn, device=q.device)

    module.fused_fp8_qkv_kv_cache(
        q2,
        k2,
        v2,
        q_out,
        k_cache2,
        v_cache2,
        cache_loc,
        ks,
        vs,
        page_size,
        head_dim,
        reserved_skip_index,
    )
    return q_out
