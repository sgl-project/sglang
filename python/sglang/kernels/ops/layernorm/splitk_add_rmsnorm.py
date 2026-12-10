"""Split-K sum + residual add + RMSNorm in one launch (SGLANG_OPT_SPLITK_SUM_ADD_RMSNORM).

``splitk_add_rmsnorm`` takes a BF16 linear's FP32 split-K partials ``[S, T, H]``,
sums them in index order and rounds once, as ``_splitk_sum_kernel`` does, then
runs the residual add and RMSNorm in the arithmetic, reduction order and
schedule of RMSNorm's JIT fused add (``elementwise/rmsnorm.cuh``, FUSED_ADD), so
the residual and the normalized rows equal the unfused chain's bit for bit.
One CTA per token, one 32-byte BF16 vector per thread
(``kernels/jit/csrc/elementwise/splitk_add_rmsnorm.cuh``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.moe.megamoe_epilogue import (
    _jit_fused_add_max_tokens,
    _rows_aligned,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_SPLIT_K = 4


@cache_once
def _jit_module(hidden: int, split_k: int) -> Module:
    args = make_cpp_args(hidden, split_k, is_arch_support_pdl())
    return load_jit(
        "splitk_add_rmsnorm",
        *args,
        cuda_files=["elementwise/splitk_add_rmsnorm.cuh"],
        cuda_wrappers=[
            ("splitk_add_rmsnorm", f"SplitKAddRMSNormKernel<{args}>::run")
        ],
    )


def can_use_splitk_add_rmsnorm(
    partials: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether the fused kernel takes these operands."""
    if partials.dim() != 3:
        return False
    split_k, num_tokens, hidden = partials.shape
    max_tokens = _jit_fused_add_max_tokens(hidden)
    return (
        max_tokens is not None
        and 0 < num_tokens <= max_tokens
        and 2 <= split_k <= _MAX_SPLIT_K
        and partials.dtype == torch.float32
        and partials.is_contiguous()
        and partials.data_ptr() % 32 == 0
        and residual.shape == (num_tokens, hidden)
        and weight.shape == (hidden,)
        and weight.is_contiguous()
        and _rows_aligned(residual, weight)
    )


def splitk_add_rmsnorm(
    partials: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``x = bf16(sum_s partials[s])``, then the fused add + RMSNorm:
    ``residual += x`` in place, and the normalized rows are returned."""
    split_k, num_tokens, hidden = partials.shape
    out = residual.new_empty((num_tokens, hidden))
    _jit_module(hidden, split_k).splitk_add_rmsnorm(
        partials, residual, weight, out, eps
    )
    return out
