"""Exact global top-k merge for DSA decode context parallelism; the algorithm
is described in ``jit/csrc/dsa/dcp_topk_merge.cuh``."""

from __future__ import annotations

import hashlib
import os
import pathlib
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# DCP groups of 2 and 4 (#53024) need 64-bit poll masks: a thread then polls up
# to 2 * topk / (32 * ranks) = 32 (DCP4) or 64 (DCP2) slots, past a 32-bit
# ``1u << n``. These edits widen the masks and admit 2 and 4 ranks; they are
# applied to a generated copy of the in-tree source, which keeps 8/16 as is.
_WIDE_MASK_EDITS = (
    (
        "// v[j] = *addr(j) for every bit j of `pending`, once each carries `tag`\n",
        "SGL_DEVICE uint64_t low_mask(int n) {\n"
        "  return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1;\n"
        "}\n\n"
        "// v[j] = *addr(j) for every bit j of `pending`, once each carries `tag`\n",
    ),
    (
        "uint64_t (&v)[kPer], unsigned pending = (1u << kPer) - 1) {",
        "uint64_t (&v)[kPer], uint64_t pending = low_mask(kPer)) {",
    ),
    (
        "if ((v[j] & 255) == tag) pending &= ~(1u << j);",
        "if ((v[j] & 255) == tag) pending &= ~(uint64_t{1} << j);",
    ),
    (
        "(1u << (two ? 2 * kPerThread : kPerThread)) - 1);",
        "low_mask(two ? 2 * kPerThread : kPerThread));",
    ),
    (
        'static_assert(kNumRanks == 8 || kNumRanks == 16, "one warp per rank: 8 or 16 ranks");',
        "static_assert(\n"
        "      kNumRanks == 2 || kNumRanks == 4 || kNumRanks == 8 || kNumRanks == 16, "
        '"one warp per rank: 2, 4, 8 or 16 ranks");\n'
        '  static_assert(kCandK / 32 <= 64 && 2 * kTopK / (32 * kNumRanks) <= 64, '
        '"poll masks are 64 bits");',
    ),
)


def _wide_mask_source() -> str:
    """Absolute path of the 64-bit-mask merge source, written once per content
    into the JIT cache root (the build cache keys on its digest)."""
    from sglang.kernels.jit.utils.compile.cache import cache_root
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    text = (KERNEL_PATH / "csrc" / "dsa" / "dcp_topk_merge.cuh").read_text()
    for old, new in _WIDE_MASK_EDITS:
        if text.count(old) != 1:
            raise RuntimeError(
                "dcp_topk_merge.cuh does not match the DCP2/4 mask edits; "
                f"expected exactly one {old.strip()!r}"
            )
        text = text.replace(old, new)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    out_dir = pathlib.Path(cache_root()) / "_generated_src" / "dsa"
    out = out_dir / f"dcp_topk_merge_w64_{digest}.cuh"
    if not out.is_file() or out.read_text() != text:
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / f".{out.name}.{os.getpid()}"
        tmp.write_text(text)
        os.replace(tmp, out)
    return str(out)


@cache_once
def _jit_dcp_topk_merge_module(num_ranks: int, topk: int, cand_k: int) -> Module:
    args = make_cpp_args(num_ranks, topk, cand_k)
    if num_ranks in (2, 4):
        return load_jit(
            "dcp_topk_merge_w64",
            *args,
            cuda_files=[_wide_mask_source()],
            cuda_wrappers=[("dcp_topk_merge", f"DcpTopKMergeKernel<{args}>::run")],
        )
    return load_jit(
        "dcp_topk_merge",
        *args,
        cuda_files=["dsa/dcp_topk_merge.cuh"],
        cuda_wrappers=[("dcp_topk_merge", f"DcpTopKMergeKernel<{args}>::run")],
    )


def dcp_topk_merge_buffer_numel(
    num_ranks: int, max_rows: int, topk: int, cand_k: int
) -> int:
    """int64 entries of the symmetric buffer: two parities of max_rows row slots,
    each holding every rank's candidates and this rank's full local top-k."""
    return 2 * max_rows * (num_ranks * cand_k + topk)


def dcp_topk_merge(
    candidates: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    buffer: torch.Tensor,
    multicast_ptr: int,
    peer_ptrs: torch.Tensor,
    counters: torch.Tensor,
    union_scratch: torch.Tensor,
    out_slots: torch.Tensor,
    out_fallback: torch.Tensor,
    dcp_rank: int,
    span: int,
    cand_k: int,
) -> None:
    """Merge one batch of rows; every rank of the group must call it with the
    same rows, in the same order.

    ``candidates``: [rows, topk, 2] int32 (fp32 score bits, global position or
    -1), this rank's local top-k. ``global_lens``: [rows] int32 visible keys of
    each row. ``page_table``: [>= rows, pages] int32 widened page ids, row i
    for row i. ``buffer``: the int64 symmetric buffer
    (``dcp_topk_merge_buffer_numel``), ``multicast_ptr`` its multicast address,
    ``peer_ptrs``: [num_ranks] int64 its address on every rank. ``counters``:
    [max_rows] int64 calls per row slot, zero-initialized together with the
    buffer on every rank. ``union_scratch``: [max_rows, num_ranks * topk] int64
    working space of the fallback. ``out_slots``: [rows, topk] int32, this
    rank's selected keys as widened slots ``page_table[p // span] * span + p %
    span``, -1 after them. ``out_fallback``: [rows] int32, 1 where a
    certificate failed.
    """
    num_ranks = peer_ptrs.shape[0]
    module = _jit_dcp_topk_merge_module(num_ranks, candidates.shape[1], cand_k)
    module.dcp_topk_merge(
        candidates,
        buffer,
        multicast_ptr,
        peer_ptrs,
        counters,
        global_lens,
        page_table,
        out_slots,
        out_fallback,
        union_scratch,
        dcp_rank,
        span,
    )
