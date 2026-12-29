"""Top-k over the candidate slabs of the prefill DSA indexer (SM100).

One CTA per row selects the ``k`` largest of at most 12288 candidates (all
``>= thr[row]``) and writes their key indices, unordered by default (or sorted
ascending with deterministic smallest-index tie-breaking when ``deterministic``
or exactness-fallback tensors are passed on fp32 slabs), ``-1`` past
``min(k, count[row])``. fp32 and bf16 slabs run separate kernels with the same
interface:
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
_KERNELS = {
    torch.float32: ("fp32", "TopKCandidatesFP32Kernel"),
    torch.bfloat16: ("bf16", "TopKCandidatesBF16Kernel"),
}


@cache_once
def _jit_topk_candidates_module(
    topk: int, dtype: torch.dtype, deterministic: bool = False
) -> Module:
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    if dtype not in _KERNELS:
        raise RuntimeError(f"scores must be fp32 or bf16, got {dtype}")
    name, kernel = _KERNELS[dtype]
    args = (
        make_cpp_args(topk, deterministic)
        if dtype == torch.float32
        else make_cpp_args(topk)
    )
    return load_jit(
        f"dsa_prefill_topk_candidates_{name}",
        *args,
        cuda_files=[f"dsa/litetopk_prefill/topk_candidates_{name}.cuh"],
        cuda_wrappers=[("run", f"{kernel}<{args}>::run")],
    )


def topk_candidates(
    scores: torch.Tensor,
    indices: torch.Tensor,
    count: torch.Tensor,
    thr: torch.Tensor,
    out: torch.Tensor,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    overflow: Optional[torch.Tensor] = None,
    any_overflow: Optional[torch.Tensor] = None,
    bad_rows: Optional[torch.Tensor] = None,
    bad_count: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    """``scores`` fp32 or bf16 ``[rows, cap]`` and ``indices`` int32
    ``[rows, cap]`` (only the first ``min(count[row], cap)`` entries are read: an overflowing row is clipped), ``thr``
    fp32 ``[rows]`` (a per-row threshold <= every candidate, ``-inf`` keeps
    every key), ``out`` int32 ``[rows, k]``, ``k`` in {512, 1024, 2048};
    a bf16 slab's ``-inf`` row holds every key in key order and its
    ``indices`` are not read (the index of slot ``s`` is ``s``);
    ``out_offsets[row]`` is added to every emitted index. bf16 slabs need
    ``cap`` in [4096, 12288], a multiple of 8."""
    has_exact_flags = (
        overflow is not None
        or any_overflow is not None
        or bad_rows is not None
        or bad_count is not None
    )
    if scores.dtype == torch.float32:
        use_det = deterministic or has_exact_flags
        module = _jit_topk_candidates_module(out.shape[1], scores.dtype, use_det)
        if use_det:
            module.run(
                scores,
                indices,
                count,
                thr,
                out_offsets,
                out,
                overflow,
                any_overflow,
                bad_rows,
                bad_count,
            )
        else:
            module.run(scores, indices, count, thr, out_offsets, out)
    else:
        if deterministic or has_exact_flags:
            raise ValueError(
                "deterministic / overflow flags are only supported for fp32 candidate slabs"
            )
        module = _jit_topk_candidates_module(out.shape[1], scores.dtype, False)
        module.run(scores, indices, count, thr, out_offsets, out)
