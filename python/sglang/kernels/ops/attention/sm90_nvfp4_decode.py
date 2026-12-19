"""Paged decode attention over the SM90 NVFP4 page layout (Hopper).

The cache holds standard NVFP4 numbers (e2m1 codes, one e4m3 scale per 16 values, one fp32 global scale per layer and
K / V), the numbers of ``--kv-cache-dtype nvfp4``, in a page-major layout whose bytes follow the register fragments of
the decode kernel: ``[num_pages, num_kv_heads, 9216]`` uint8 per layer, 64 tokens per page (layout and writer in
``sglang.kernels.ops.kvcache.sm90_nvfp4_pages``). Kernel: ``jit/csrc/attention/sm90_nvfp4_decode.cuh``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 128
PAGE_SIZE = 64
PAGE_BYTES = 9216
_MAX_SPLITS = 16
_LOG2E = 1.4426950408889634
# K and V codes are decoded as value * 2^-14 (see the kernel header); the closing multiplies undo it.
_CODE_SCALE = 16384.0


@cache_once
def _jit_module(group: int) -> Module:
    args = make_cpp_args(group)
    return load_jit(
        "sm90_nvfp4_paged_decode",
        *args,
        cuda_files=["attention/sm90_nvfp4_decode.cuh"],
        cuda_wrappers=[("sm90_nvfp4_paged_decode", f"sm90_nvfp4_paged_decode<{args}>")],
        # wgmma, cp.async.bulk and cvt.rn.f16x2.e4m3x2: sm_90a only.
        cuda_arch_policy="specific",
    )


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def kernel_group(group: int) -> int:
    """Query heads per KV head the kernel runs with: 4 for 1-4, 8 for 5-8 (extra heads are zero)."""
    if not 1 <= group <= 8:
        raise ValueError(
            f"sm90_nvfp4 decode: 1 to 8 query heads per KV head, got {group}"
        )
    return 4 if group <= 4 else 8


def default_num_splits(batch_size: int, num_kv_heads: int, device: torch.device) -> int:
    """Split the KV sequence until about two CTAs per SM are busy (at most 16 splits)."""
    ctas = 2 * _num_sms(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    return max(1, min(_MAX_SPLITS, ctas // max(1, batch_size * num_kv_heads)))


def sm90_nvfp4_paged_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    num_splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    return_lse: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Decode attention of one query token per request over NVFP4 pages.

    :param q: ``[batch, num_qo_heads, 128]`` bf16.
    :param kv_cache: ``[num_pages, num_kv_heads, 9216]`` uint8, one layer.
    :param page_table: ``[batch, max_pages]`` int32 page ids of 64-token pages.
    :param seq_lens: ``[batch]`` int32 KV lengths (each <= 64 * max_pages; a length of 0 gives a zero output
        and LSE -inf).
    :param sm_scale: softmax scale.
    :param k_scale, v_scale: the layer's fp32 global scales (dequantized value = code * block scale * global scale).
    :param num_splits: KV splits per (request, KV head); ``None`` picks by occupancy.
    :param out: optional ``[batch, num_qo_heads, 128]`` bf16 output.
    :param return_lse: also return the base-2 log-sum-exp ``[batch, num_qo_heads]`` fp32.
    """
    batch, num_qo_heads, head_dim = q.shape
    num_kv_heads = kv_cache.shape[1]
    if head_dim != HEAD_DIM:
        raise ValueError(f"sm90_nvfp4 decode: head_dim 128 only, got {head_dim}")
    if num_qo_heads % num_kv_heads:
        raise ValueError(
            f"sm90_nvfp4 decode: {num_qo_heads} query heads are not a multiple of {num_kv_heads} KV heads"
        )
    group = num_qo_heads // num_kv_heads
    gk = kernel_group(group)
    if (
        gk != group
    ):  # zero query heads up to the kernel's group size; their outputs are dropped
        qk = q.new_zeros(batch, num_kv_heads, gk, HEAD_DIM)
        qk[:, :, :group].copy_(q.view(batch, num_kv_heads, group, HEAD_DIM))
        qk = qk.view(batch, num_kv_heads * gk, HEAD_DIM)
        ok = torch.empty_like(qk)
    else:
        qk = q.contiguous()
        ok = out if out is not None else torch.empty_like(qk)
    if num_splits is None:
        num_splits = default_num_splits(batch, num_kv_heads, q.device)
    if num_splits > 1:
        o_partial = torch.empty(
            batch * num_kv_heads * num_splits * gk * HEAD_DIM,
            dtype=torch.float32,
            device=q.device,
        )
        ml_partial = torch.empty(
            batch * num_kv_heads * num_splits * gk * 2,
            dtype=torch.float32,
            device=q.device,
        )
    else:
        o_partial = ml_partial = torch.empty(0, dtype=torch.float32, device=q.device)
    lse = (
        torch.empty(batch, num_kv_heads * gk, dtype=torch.float32, device=q.device)
        if return_lse
        else torch.empty(0, dtype=torch.float32, device=q.device)
    )
    score_mul = sm_scale * _LOG2E * k_scale * _CODE_SCALE
    out_mul = v_scale * _CODE_SCALE
    if not (
        math.isfinite(score_mul)
        and score_mul > 0
        and math.isfinite(out_mul)
        and out_mul > 0
    ):
        raise ValueError(
            "sm90_nvfp4 decode: sm_scale, k_scale and v_scale must be positive and finite"
        )
    _jit_module(gk).sm90_nvfp4_paged_decode(
        qk,
        kv_cache,
        page_table,
        seq_lens,
        o_partial,
        ml_partial,
        ok,
        lse,
        score_mul,
        out_mul,
        num_splits,
    )
    if gk != group:
        res = ok.view(batch, num_kv_heads, gk, HEAD_DIM)[:, :, :group].reshape(
            batch, num_qo_heads, HEAD_DIM
        )
        if out is not None:
            out.copy_(res)
            res = out
        if return_lse:
            lse = lse.view(batch, num_kv_heads, gk)[:, :, :group].reshape(
                batch, num_qo_heads
            )
    else:
        res = ok
    return (res, lse) if return_lse else res
