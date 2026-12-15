"""Per-group union of adjacent tokens' DSA top-k rows, with per-row ownership masks.

Builds the gathered row set of the union path of ``triton_sparse_mla_prefill``:
for each group of ``group`` adjacent tokens, the distinct rows they selected and,
per row, a bitmask of the tokens that selected it. CUDA only. Rows must be unique
within a token and below ``MAX_ROWS``; the output order is not significant and
may differ between runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The row shares an int32 table word with the owner bits, which start at bit 26.
MAX_ROWS = 1 << 26
_MAX_GROUP = 4
# Swept on H20 with real GLM-5.3 indices (K=2048): a table of twice the selections
# and 32 slots per thread was fastest at both G=2 and G=4.
_SLOTS_PER_THREAD = 32
_MIN_THREADS = 64


# (threads, log2 table) for a group of `group` tokens with `topk` rows each.
def _launch_shape(group: int, topk: int) -> Tuple[int, int]:
    log_table = max((2 * group * topk - 1).bit_length(), 11)
    threads = max((1 << log_table) // _SLOTS_PER_THREAD, _MIN_THREADS)
    return threads, log_table


def union_dedup_supported(*, group: int, topk: int, num_rows: int) -> bool:
    """Whether :func:`union_dedup` takes this shape on the current device."""
    from sglang.kernels.arch import current_arch

    arch = current_arch()
    if arch.cuda is None or not 2 <= group <= _MAX_GROUP or topk < 1:
        return False
    if num_rows > MAX_ROWS:
        return False
    threads, log_table = _launch_shape(group, topk)
    return threads <= 1024 and (4 << log_table) <= arch.smem_per_block_optin


@cache_once
def _jit_module(group: int, threads: int, log_table: int) -> Module:
    args = make_cpp_args(group, threads, log_table)
    return load_jit(
        "dsa_union_dedup",
        *args,
        cuda_files=["dsa/union_dedup.cuh"],
        cuda_wrappers=[("union_dedup", f"dsa_union_dedup<{args}>")],
    )


def union_dedup(
    indices: torch.Tensor, group: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Union the rows of each ``group`` adjacent tokens of ``indices`` [T, topk] int32.

    Returns ``uidx`` [T // group, group * topk] int32 holding each group's
    distinct rows in its first ``ulen[g]`` slots (the rest unspecified),
    ``ubits`` of the same shape with bit i set when token i selected the row,
    and ``ulen`` [T // group] int32. Trailing ``T % group`` rows are ignored.
    Call only where :func:`union_dedup_supported` holds.
    """
    num_groups = indices.shape[0] // group
    topk = indices.shape[1]
    uidx = indices.new_empty((num_groups, group * topk))
    ubits = torch.empty_like(uidx)
    ulen = indices.new_empty((num_groups,))
    threads, log_table = _launch_shape(group, topk)
    _jit_module(group, threads, log_table).union_dedup(indices, uidx, ubits, ulen)
    return uidx, ubits, ulen
