"""Top-k over the candidate slabs of the prefill DSA indexer (SM100).

One CTA per row selects the ``k`` largest of at most 12288 candidates (all
``>= thr[row]``) and writes their key indices, unordered, ``-1`` past
``min(k, count[row])``; which copies of the k-th value are taken is
unspecified. fp32 and bf16 slabs run separate kernels:
``kernels/jit/csrc/dsa/litetopk_prefill/topk_candidates_{fp32,bf16}.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TOPK_CANDIDATES_CAP = 12288
SUPPORTED_TOPK = (512, 1024, 2048)


@cache_once
def _jit_topk_candidates_fp32_module(topk: int, deterministic: bool) -> Module:
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    args = make_cpp_args(topk, deterministic)
    return load_jit(
        "dsa_prefill_topk_candidates_fp32",
        *args,
        cuda_files=["dsa/litetopk_prefill/topk_candidates_fp32.cuh"],
        cuda_wrappers=[("run", f"TopKCandidatesFP32Kernel<{args}>::run")],
    )


@cache_once
def _jit_topk_candidates_bf16_module(topk: int, deterministic: bool) -> Module:
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    args = make_cpp_args(topk, deterministic)
    return load_jit(
        "dsa_prefill_topk_candidates_bf16",
        *args,
        cuda_files=["dsa/litetopk_prefill/topk_candidates_bf16.cuh"],
        cuda_wrappers=[("run", f"TopKCandidatesBF16Kernel<{args}>::run")],
    )


def topk_candidates_fp32(
    scores: torch.Tensor,
    indices: torch.Tensor,
    count: torch.Tensor,
    thr: torch.Tensor,
    out: torch.Tensor,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    """``scores`` fp32 ``[rows, cap]`` and ``indices`` int32 ``[rows, cap]``
    (only the first ``min(count[row], cap)`` entries are read: an overflowing
    row is clipped), ``thr`` fp32 ``[rows]`` (a per-row threshold <= every
    candidate, ``-inf`` keeps every key), ``out`` int32 ``[rows, k]``, ``k``
    in {512, 1024, 2048}; ``out_offsets[row]`` is added to every emitted index.
    When ``deterministic`` is True, ties break by smallest key index and each
    row of ``out`` is sorted ascending."""
    _jit_topk_candidates_fp32_module(out.shape[1], deterministic).run(
        scores, indices, count, thr, out_offsets, out
    )


def topk_candidates_bf16(
    scores: torch.Tensor,
    indices: torch.Tensor,
    count: torch.Tensor,
    thr: torch.Tensor,
    out: torch.Tensor,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    layout: Optional[torch.Tensor] = None,
    meta: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    """``scores`` bf16 ``[rows, cap]`` and ``indices`` int32 ``[rows, cap]``
    (only the first ``min(count[row], cap)`` entries are read: an overflowing
    row is clipped), unless ``layout`` / ``meta`` (the fp4 indexer's) mark
    banked rows; ``thr`` fp32 ``[rows]`` (a per-row threshold <= every
    candidate, ``-inf`` keeps every key), ``out`` int32 ``[rows, k]``, ``k``
    in {512, 1024, 2048}; a ``-inf`` row holds every key in key order and its
    ``indices`` are not read (the index of slot ``s`` is ``s``);
    ``out_offsets[row]`` is added to every emitted index. Needs ``cap`` in
    [4096, 12288], a multiple of 8. When ``deterministic`` is True, ties break
    by smallest key index and each row of ``out`` is sorted ascending."""
    _jit_topk_candidates_bf16_module(out.shape[1], deterministic).run(
        scores, indices, count, layout, meta, thr, out_offsets, out
    )
