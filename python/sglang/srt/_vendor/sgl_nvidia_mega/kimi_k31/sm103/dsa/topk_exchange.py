# SPDX-License-Identifier: Apache-2.0
# Adapted from radixark/sglang-k31#307 (ae49e67d51d5,
# python/sglang/kernels/ops/attention/dsa/dcp_topk_exchange.py).
"""DSA DCP decode top-k as a local top-k with an NVLink push and a PDL-early exact
merge (topk_exchange.cuh). Same selected set as SGLang's candidate top-k +
``DcpTopKMerge`` + ``dcp_localize_compact``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import sglang
import torch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "cache_once",
        "load_jit",
        "make_cpp_args",
    ),
}

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The kernels' limits (topk_exchange.cuh): one warp group per source rank in the
# 1024-thread merge, 24-bit global positions in an entry, top-k a multiple of the
# merge's threads.
RANKS = (8, 16)
TOPK = 2048
MAX_POSITIONS = 0xFFFFFF


@cache_once
def _jit_module(num_ranks: int, topk: int, cand_k: int) -> Module:
    args = make_cpp_args(num_ranks, topk, cand_k)
    return load_jit(
        "k31_dcp_topk_exchange",
        *args,
        cuda_files=[_cuh_file()],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
        cuda_wrappers=[
            ("local_push", f"DcpTopKExchangeKernel<{args}>::local_push"),
            ("merge", f"DcpTopKExchangeKernel<{args}>::merge"),
        ],
    )


def compile_exchange(num_ranks: int, topk: int, cand_k: int) -> None:
    """Build the two kernels now (at load, before the KV cache is sized)."""
    _jit_module(num_ranks, topk, cand_k)


def buffer_numel(num_ranks: int, max_rows: int, topk: int, cand_k: int) -> int:
    """int64 entries of the symmetric buffer: two parities of max_rows row slots of
    every rank's candidates (a 16-byte count header + its top-cand_k entries), then
    two parities of this rank's rescue slots (its full local top-k, written only when
    a certificate fails)."""
    return 2 * max_rows * (num_ranks * (cand_k + 2) + topk)


def dcp_topk_exchange(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    buffer: torch.Tensor,
    multicast_ptr: int,
    peer_ptrs: torch.Tensor,
    counters: torch.Tensor,
    union_scratch: torch.Tensor,
    out_slots: torch.Tensor,
    out_local: torch.Tensor,
    out_lens: torch.Tensor,
    out_fallback: torch.Tensor,
    rank: int,
    page_size: int,
    max_rows: int,
    cand_k: int,
    deadline_ns: int,
    rows_per_table_row: int = 1,
) -> None:
    """One batch of decode rows; every rank of the group calls it with the same rows,
    in the same order (two kernels on the current stream, both launched with PDL).

    ``logits``: [rows, width] fp32, row i scores this rank's local positions 0 ..
    local_lens[i] - 1 (global position l * num_ranks + rank). ``global_lens``: [rows]
    int32 visible keys of each row. ``page_table``: [pages] int32 rows of this rank's
    page ids; row i reads table row i // ``rows_per_table_row`` (a request's query rows
    share its row). ``buffer``: the int64 symmetric buffer
    (``buffer_numel``), ``multicast_ptr`` its multicast address, ``peer_ptrs``:
    [num_ranks] int64 its address on every rank, ``counters``: [max_rows] int64 calls
    per row slot, zeroed together with the buffer on every rank. ``union_scratch``:
    [>= rows, num_ranks * topk] int64. Outputs: ``out_slots`` [rows, topk] int32 this
    rank's selected keys as widened slots ``page_table[p // span] * span + p % span``
    (span = page_size * num_ranks), -1 after them (DcpTopKMerge's output);
    ``out_local`` [rows, topk] int32 the same keys as local KV rows (slot //
    num_ranks), -1 after; ``out_lens`` [rows] int32 their count
    (``dcp_localize_compact``'s outputs); ``out_fallback`` [rows] int32, 1 where a
    certificate failed. A peer that has not pushed within ``deadline_ns`` faults the
    rank.
    """
    num_ranks = peer_ptrs.shape[0]
    topk = out_slots.shape[1]
    module = _jit_module(num_ranks, topk, cand_k)
    module.local_push(logits, local_lens, counters, multicast_ptr, rank, max_rows)
    module.merge(
        buffer,
        peer_ptrs,
        counters,
        global_lens,
        local_lens,
        logits,
        page_table,
        out_slots,
        out_local,
        out_lens,
        out_fallback,
        union_scratch,
        rank,
        page_size * num_ranks,
        page_size,
        max_rows,
        rows_per_table_row,
        deadline_ns,
    )


def _cuh_file() -> str:
    """topk_exchange.cuh, written from its vendored string constant (``topk_exchange_cuh``) for load_jit."""
    from . import topk_exchange_cuh
    from ._cuh import materialize

    return materialize(topk_exchange_cuh)
