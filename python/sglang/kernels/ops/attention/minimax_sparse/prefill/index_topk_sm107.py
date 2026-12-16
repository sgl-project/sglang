"""SM107 prefill index top-k through FlashInfer's fused block-score indexer.

FlashInfer scores per-request contiguous key blocks, while the index-K cache is
paged, so each call gathers the batch's pages first. A plan holds what is the
same for every sparse layer of one forward: the page of each key block and the
metadata of each FlashInfer call.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from importlib.util import find_spec
from typing import Optional

import msgspec
import torch

from ..common.utils import batch_invariant_prefill

logger = logging.getLogger(__name__)

_BLOCK = 128
_TOPK = 16
_HEAD_DIM = 128
# FlashInfer's score plane holds this many floats (rows x key blocks of one call);
# past it the call runs a per-query fallback, measured slower than the Triton indexer.
_SCORE_PLANE_FLOATS = 48 * 1024 * 1024
# Most calls per batch measured faster than Triton on SM107; more is untested.
_MAX_CALLS = 8
# Key blocks of the warm-up call. With at most _TOPK blocks FlashInfer only fills
# consecutive ids, so more are needed to launch its score and select kernels.
_WARMUP_BLOCKS = 2 * _TOPK
_WARMUP_ROWS = 256
_KILL_SWITCH = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"


class IndexTopkCall(msgspec.Struct, frozen=True):
    """One FlashInfer call over query rows [q_start, q_end) of the batch."""

    q_start: int
    q_end: int
    # Key blocks [block_start, block_end) of the gathered, request-major buffer.
    block_start: int
    block_end: int
    cu_seqlens: torch.Tensor  # [calls' batch + 1] int32
    kv_base: torch.Tensor  # [calls' batch] int32, first key block per request
    seq_lens: torch.Tensor  # [calls' batch] int32
    prefix_lens: torch.Tensor  # [calls' batch] int32


class IndexTopkPlan(msgspec.Struct, frozen=True):
    pages: torch.Tensor  # [key blocks of the batch] int64, physical page per block
    total_q: int
    calls: tuple[IndexTopkCall, ...]


@lru_cache(maxsize=None)
def _device_supported(device_index: int) -> bool:
    # This runs in the backend constructor, which the ROCm backend inherits, and
    # FlashInfer is an optional dependency there. No FlashInfer, a FlashInfer
    # without msa_ops or without the indexer, and a probe that fails must all
    # mean "not available", never an exception.
    try:
        # find_spec on a dotted name imports the parents and raises
        # ModuleNotFoundError when one of them does not exist.
        if find_spec("flashinfer") is None:
            return False
        if find_spec("flashinfer.msa_ops.blockscore_indexer") is None:
            return False
        from flashinfer.msa_ops import is_msa_blockscore_indexer_supported

        return bool(
            is_msa_blockscore_indexer_supported(torch.device("cuda", device_index))
        )
    except Exception as err:
        logger.debug("FlashInfer index top-k is not available: %r", err)
        return False


def index_topk_available(device: torch.device) -> bool:
    """FlashInfer ships the indexer, the GPU is SM107, and the kill switch is off."""
    if device.type != "cuda" or os.environ.get(_KILL_SWITCH, "0") == "1":
        return False
    try:
        index = torch.cuda.current_device() if device.index is None else device.index
    except Exception as err:
        logger.debug("FlashInfer index top-k is not available: %r", err)
        return False
    return _device_supported(index)


def supports_index_topk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    *,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    block_size_q: int,
    block_size_k: int,
    page_size: int,
) -> bool:
    """The contract FlashInfer implements: one BF16 index head, own block plus top-15."""
    return (
        q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and q.shape[1] == 1
        and k_cache.shape[1] == 1
        and q.shape[2] == _HEAD_DIM
        and k_cache.is_contiguous()
        # FlashInfer feeds TMA descriptors, which need 16-byte aligned addresses.
        # A strided q is copied before the call, so only a contiguous one can be misaligned.
        and (not q.is_contiguous() or q.data_ptr() % 16 == 0)
        and k_cache.data_ptr() % 16 == 0
        and topk == _TOPK
        and init_blocks == 0
        and local_blocks == 1
        and block_size_q == 1
        and block_size_k == _BLOCK
        # One page per key block, so a request's blocks are whole pages.
        and page_size == _BLOCK
    )


def _blocks(num_tokens: int) -> int:
    return (num_tokens + _BLOCK - 1) // _BLOCK


def _score_plane(num_q: int, num_blocks: int) -> int:
    return num_q * ((num_blocks + 7) & ~7)


def _split_calls(
    q_lens: list[int], seq_lens: list[int], block_starts: list[int]
) -> Optional[list[tuple[int, int, int, int, int, int]]]:
    """Per-request calls whose score planes fit, as host tuples
    (q_start, q_end, block_start, block_end, seq_len, prefix_len)."""
    calls = []
    q_start = 0
    for q_len, seq_len, block_start in zip(q_lens, seq_lens, block_starts):
        prefix_len = seq_len - q_len
        rows = _SCORE_PLANE_FLOATS // _score_plane(1, _blocks(seq_len))
        pieces = -(-q_len // rows) if rows > 0 else _MAX_CALLS + 1
        if len(calls) + pieces > _MAX_CALLS:
            return None
        step = -(-q_len // pieces)
        for lo in range(0, q_len, step):
            hi = min(q_len, lo + step)
            # A call sees the request's keys up to its last query row.
            calls.append(
                (
                    q_start + lo,
                    q_start + hi,
                    block_start,
                    block_start + _blocks(prefix_len + hi),
                    prefix_len + hi,
                    prefix_len + lo,
                )
            )
        q_start += q_len
    return calls


def _to_device(values: list[int], device: torch.device) -> torch.Tensor:
    """int32 values on ``device``; on a GPU, without waiting for its stream.

    A copy from pageable memory makes the host wait until the stream drains.
    """
    if device.type != "cuda":
        return torch.tensor(values, dtype=torch.int32, device=device)
    host = torch.tensor(values, dtype=torch.int32, pin_memory=True)
    return host.to(device, non_blocking=True)


def build_index_topk_plan(
    req_to_token: torch.Tensor,  # [max_reqs, max_kv_len], physical slot per position
    slot_ids: torch.Tensor,  # [batch]
    cu_seqlens: torch.Tensor,  # [batch + 1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    prefix_lens: torch.Tensor,  # [batch] int32
    q_lens_cpu: list[int],
    seq_lens_cpu: list[int],
) -> Optional[IndexTopkPlan]:
    """Plan the FlashInfer calls of one forward from host lengths.

    Nothing here waits for the GPU: the one-call path derives its metadata on the
    device, and the split path sends its metadata in one non-blocking copy.

    None keeps the Triton indexer for the whole forward: the batch is outside what
    was measured faster on FlashInfer, or the route would make a request's
    selection depend on its batch (deterministic inference).
    """
    # Whether a request is routed follows the rest of its batch (row count, call
    # count), and the two indexers can rank fp32 near-ties differently.
    if batch_invariant_prefill():
        return None
    # A one-token extend is a decode row (DP attention under MAX_LEN padding,
    # mixed chunk) or a fully cached prompt. Routing it would gather the whole
    # context of every request for one row each; that case is not measured.
    # FlashInfer's tiled descriptors also need at least two query rows per call.
    if min(q_lens_cpu) < 2:
        return None
    total_q = sum(q_lens_cpu)
    device = req_to_token.device
    num_blocks = [_blocks(s) for s in seq_lens_cpu]
    block_starts = [0]
    for n in num_blocks:
        block_starts.append(block_starts[-1] + n)
    total_blocks = block_starts[-1]

    if _score_plane(total_q, total_blocks) <= _SCORE_PLANE_FLOATS:
        # First key block of each request in the gathered buffer.
        blocks = torch.div(seq_lens + (_BLOCK - 1), _BLOCK, rounding_mode="floor")
        kv_base = torch.cumsum(blocks, dim=0, dtype=torch.int32) - blocks
        calls = (
            IndexTopkCall(
                q_start=0,
                q_end=total_q,
                block_start=0,
                block_end=total_blocks,
                cu_seqlens=cu_seqlens,
                kv_base=kv_base,
                seq_lens=seq_lens,
                prefix_lens=prefix_lens,
            ),
        )
    else:
        split = _split_calls(q_lens_cpu, seq_lens_cpu, block_starts)
        if split is None or any(hi - lo < 2 for lo, hi, *_ in split):
            return None
        # Per call [0, rows, seq_len, prefix_len]: one buffer, sliced below. The
        # leading 0 is both cu_seqlens[0] and the call's kv_base.
        meta = _to_device(
            [v for lo, hi, _, _, seq_len, prefix_len in split
             for v in (0, hi - lo, seq_len, prefix_len)],
            device,
        )  # fmt: skip
        calls = tuple(
            IndexTopkCall(
                q_start=lo,
                q_end=hi,
                block_start=b0,
                block_end=b1,
                cu_seqlens=meta[4 * i : 4 * i + 2],
                kv_base=meta[4 * i : 4 * i + 1],
                seq_lens=meta[4 * i + 2 : 4 * i + 3],
                prefix_lens=meta[4 * i + 3 : 4 * i + 4],
            )
            for i, (lo, hi, b0, b1, _, _) in enumerate(split)
        )

    # The paged allocator keeps a page's slots contiguous, so the first slot of
    # each block names its page (same reading as the MSA page table).
    first_slots = req_to_token[:, : max(num_blocks) * _BLOCK : _BLOCK][slot_ids.long()]
    if len(num_blocks) == 1:
        pages = first_slots[0]
    else:
        pages = torch.cat([first_slots[r, :n] for r, n in enumerate(num_blocks)])
    pages = torch.div(pages, _BLOCK, rounding_mode="floor").long()
    return IndexTopkPlan(pages=pages, total_q=total_q, calls=calls)


def flashinfer_index_topk(
    q: torch.Tensor,  # [total_q, 1, 128] bf16, any stride
    k_cache: torch.Tensor,  # [max_slots, 1, 128] bf16, paged
    plan: IndexTopkPlan,
) -> torch.Tensor:
    """Top-k block ids per query, [1, total_q, 16] int32.

    The ids ascend with a -1 tail, like ``_topk_index_kernel`` with ``block_size_q == 1``.
    Raises NotImplementedError when FlashInfer cannot serve the call.
    """
    from flashinfer.msa_ops import msa_blockscore_topk_indexer

    # The model's index Q is a column slice of the fused QKV projection output.
    q = q.contiguous()
    num_pages = k_cache.shape[0] // _BLOCK
    paged = k_cache[: num_pages * _BLOCK].view(num_pages, _BLOCK * _HEAD_DIM)
    keys = paged.index_select(0, plan.pages).view(-1, 1, _HEAD_DIM)
    if len(plan.calls) == 1:
        call = plan.calls[0]
        topk_idx = msa_blockscore_topk_indexer(
            q, keys, call.cu_seqlens, call.kv_base, call.seq_lens, call.prefix_lens
        )
        return topk_idx.unsqueeze(0)
    topk_idx = torch.empty(plan.total_q, _TOPK, dtype=torch.int32, device=q.device)
    for call in plan.calls:
        msa_blockscore_topk_indexer(
            q[call.q_start : call.q_end],
            keys[call.block_start * _BLOCK : call.block_end * _BLOCK],
            call.cu_seqlens,
            call.kv_base,
            call.seq_lens,
            call.prefix_lens,
            output=topk_idx[call.q_start : call.q_end],
        )
    return topk_idx.unsqueeze(0)


def warmup_index_topk(device: torch.device) -> None:
    """Build FlashInfer's JIT module and launch its kernels once, at start-up.

    Call it on the stream that serves forwards: FlashInfer gives the first stream
    that calls it the unguarded score workspace. Raises when the build or a launch
    fails, so the caller can keep the Triton indexer.
    """
    from flashinfer.msa_ops import msa_blockscore_topk_indexer

    seq_len = _WARMUP_BLOCKS * _BLOCK
    q = torch.zeros(_WARMUP_ROWS, 1, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    keys = torch.zeros(seq_len, 1, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    meta = torch.tensor(
        [0, _WARMUP_ROWS, seq_len, seq_len - _WARMUP_ROWS],
        dtype=torch.int32,
        device=device,
    )
    msa_blockscore_topk_indexer(q, keys, meta[0:2], meta[0:1], meta[2:3], meta[3:4])
    # A kernel that faults reports it at the next synchronization: take it here.
    torch.cuda.current_stream(device).synchronize()
