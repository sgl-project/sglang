"""Top-p renormalization of fp32 probability rows by radix selection, one CTA per row.

Same contract as FlashInfer's ``top_p_renorm_probs``: keep the shortest descending
prefix whose mass reaches ``top_p`` times the row's mass (ties kept), zero the rest,
divide by the kept mass. Serves CUDA fp32 ``[rows, vocab]`` with unit stride along the
vocabulary and per-row fp32 ``top_p``. Repeated calls on the same input return the same
bits: histogram masses are integer sums, float sums run in a fixed order, and candidates
are sorted before they are summed. It is not batch-invariant: the block size follows the
row count, so a row's output can change in the last bits with the number of rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_top_p_renorm_module(threads: int) -> Module:
    args = make_cpp_args(is_arch_support_pdl(), threads)
    return load_jit(
        "sampling_top_p_renorm",
        *args,
        cuda_files=["sampling/top_p_renorm.cuh"],
        cuda_wrappers=[
            ("top_p_renorm", f"TopPRenormKernel<{args}>::run"),
            ("occupancy", f"TopPRenormKernel<{args}>::occupancy"),
        ],
    )


def can_top_p_renorm(probs: torch.Tensor, top_p: torch.Tensor) -> bool:
    return (
        torch.version.cuda is not None
        and probs.is_cuda
        and probs.dtype == torch.float32
        and probs.ndim == 2
        and probs.stride(1) == 1
        # Each histogram lane sums at most 4095 per entry in uint32.
        and 0 < probs.shape[1] <= 2**20
        and top_p.device == probs.device
        and top_p.ndim == 1
        and top_p.numel() == probs.shape[0]
    )


def _threads_for(rows: int) -> int:
    # One CTA per row. Up to one row per SM, 1024 threads finish each row soonest; past that, two
    # 512-thread CTAs per SM overlap one row's reductions with the other's loads (measured on Rubin,
    # whose SMs hold 1024 threads).
    return 1024 if rows <= current_arch().num_sms else 512


def top_p_renorm_probs(
    probs: torch.Tensor, top_p: torch.Tensor, *, threads: Optional[int] = None
) -> torch.Tensor:
    """Renormalized copy of ``probs`` [rows, vocab] fp32 under per-row ``top_p`` [rows]."""
    if threads is None:
        threads = _threads_for(probs.shape[0])
    top_p = top_p.to(torch.float32).contiguous()
    out = torch.empty(probs.shape, dtype=torch.float32, device=probs.device)
    _jit_top_p_renorm_module(threads).top_p_renorm(probs, top_p, out)
    return out
