"""Grouped GemmaRMSNorm + partial RoPE with the NVFP4 K / V / index-K store.

One launch for a MiniMax-M3.1 decode row's projection ``[Q | K | V | index-Q |
index-K]``: the head norms and RoPE of :func:`minimax_qknorm_rope_grouped_fp8`
and the cache writes of :func:`nvfp4_store_kv_index`. The store quantizes the
BF16-rounded K and index-K the norm writes back (and V as projected), so the
six cache buffers, ``qkv`` and the FP8 queries hold the bytes the two-kernel
chain produces.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(pos_dtype, head_dim: int, rope_dim: int) -> Module:
    args = make_cpp_args(pos_dtype, head_dim, rope_dim, is_arch_support_pdl())
    return load_jit(
        "minimax_qknorm_rope_nvfp4_store",
        *args,
        cuda_files=["minimax/qknorm_rope_nvfp4_store.cuh"],
        cuda_wrappers=[("run", f"qknorm_rope_nvfp4_store<{args}>")],
    )


@register_custom_op(
    mutates_args=[
        "qkv",
        "fp8_q",
        "fp8_idx_q",
        "k_payload",
        "k_scale",
        "v_payload",
        "v_scale",
        "idx_k_payload",
        "idx_k_scale",
    ]
)
def _qknorm_rope_nvfp4_store(
    qkv: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_idx_q: torch.Tensor,
    w_idx_k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    fp8_q: torch.Tensor,
    fp8_idx_q: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    v_payload: torch.Tensor,
    v_scale: torch.Tensor,
    idx_k_payload: torch.Tensor,
    idx_k_scale: torch.Tensor,
    indices: torch.Tensor,
    global_scale: torch.Tensor,
    off_q: int,
    cnt_q: int,
    off_k: int,
    cnt_k: int,
    v_head: int,
    off_idx_q: int,
    cnt_idx_q: int,
    off_idx_k: int,
    page_size: int,
    early_release: bool,
    eps: float,
) -> None:
    _jit_module(positions.dtype, 128, 64).run(
        qkv,
        w_q,
        w_k,
        w_idx_q,
        w_idx_k,
        cos_sin_cache,
        positions,
        fp8_q,
        fp8_idx_q,
        k_payload,
        k_scale,
        v_payload,
        v_scale,
        idx_k_payload,
        idx_k_scale,
        indices,
        global_scale,
        off_q,
        cnt_q,
        off_k,
        cnt_k,
        v_head,
        off_idx_q,
        cnt_idx_q,
        off_idx_k,
        page_size,
        early_release,
        eps,
    )


def minimax_qknorm_rope_nvfp4_store(
    qkv: torch.Tensor,
    groups: Sequence[Tuple[torch.Tensor, int, int]],
    v_head: int,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    *,
    fp8_q: torch.Tensor,
    fp8_idx_q: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    v_payload: torch.Tensor,
    v_scale: torch.Tensor,
    idx_k_payload: torch.Tensor,
    idx_k_scale: torch.Tensor,
    indices: torch.Tensor,
    global_scale: torch.Tensor,
    page_size: int,
    early_release: bool = False,
) -> torch.Tensor:
    """Norm + RoPE in place over ``qkv`` and store K, V and index-K.

    ``groups`` are the Q, K, index-Q and index-K ``(norm weight, head offset,
    head count)`` triples, with one index-K head; the V heads (as many as K)
    start at ``v_head`` in the row. ``fp8_q`` / ``fp8_idx_q`` receive the Q
    groups as ``float8_e4m3fn``. The caches are the pool's raw main ``[pages,
    kv heads, rows, .]`` and index ``[pages, rows, .]`` payload and block-scale
    buffers, written at the physical slots ``indices`` (int64).

    The kernel reads ``positions`` and ``indices`` ahead of its PDL wait, so
    they must not be produced by the launch right before this one.
    ``early_release`` lets the next launch start as soon as this kernel does;
    that launch must then wait (PDL) before it reads anything written here.
    """
    (
        (w_q, off_q, cnt_q),
        (w_k, off_k, cnt_k),
        (w_iq, off_iq, cnt_iq),
        (
            w_ik,
            off_ik,
            cnt_ik,
        ),
    ) = groups
    assert cnt_ik == 1, cnt_ik
    assert cnt_q > 0 and cnt_k > 0 and cnt_iq > 0, (cnt_q, cnt_k, cnt_iq)
    assert indices.dtype == torch.int64, indices.dtype
    _qknorm_rope_nvfp4_store(
        qkv,
        w_q,
        w_k,
        w_iq,
        w_ik,
        cos_sin_cache,
        positions,
        fp8_q,
        fp8_idx_q,
        k_payload,
        k_scale,
        v_payload,
        v_scale,
        idx_k_payload,
        idx_k_scale,
        indices,
        global_scale,
        off_q,
        cnt_q,
        off_k,
        cnt_k,
        v_head,
        off_iq,
        cnt_iq,
        off_ik,
        page_size,
        early_release,
        eps,
    )
    return qkv
