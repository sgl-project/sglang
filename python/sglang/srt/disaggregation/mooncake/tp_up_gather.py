"""Head-sliced Mooncake sends to a decode rank with a larger attention TP size.

A decode rank holds a slice of the heads of each prefill item, so sending it
straight from the prefill pool writes one strided block per token per entry.
These helpers gather the slice on the prefill GPU into a registered scratch laid
out as the decode items, then send one block per run of consecutive decode items.
"""

from __future__ import annotations

import enum
import logging
import threading
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType

logger = logging.getLogger(__name__)

# Smallest scratch a thread allocates, so the usual state sends need one
# allocation per thread. Measured on GB300 (Muse Spark PD); retune freely.
STATE_SCRATCH_MIN_BYTES = 64 << 20
# Scratch one direct KV gather fills before it sends, so a long prompt needs a
# bounded scratch. Measured on GB300 (Muse Spark PD); retune freely.
DIRECT_KV_BATCH_BYTES = 128 << 20
# Fresh RDMA scratch allocations tried before giving up on stale overlaps.
_MAX_SCRATCH_ALLOCATIONS = 4

# A sticky CUDA fault leaves the context unusable; the other launch errors fail
# only the request.
_CUDA_STICKY_ERRORS = (
    "illegal memory access",
    "device-side assert",
    "unspecified launch failure",
    "misaligned address",
    "an illegal instruction",
    "hardware stack error",
    "uncorrectable ecc",
)
_CUDA_RECOVERABLE_ERRORS = (
    "out of memory",
    "invalid argument",
    "invalid configuration",
    "too many resources requested",
)

# Scratches retired after a failed send: the shared engine may still be reading
# a timed-out batch out of them, so they stay allocated and registered for the
# life of the process, past a PD role switch that tears the manager down.
_RETIRED_SCRATCH: List = []
_RETIRED_SCRATCH_LOCK = threading.Lock()


class StateSendFailure(enum.IntEnum):
    # A layout check or scratch allocation failed before anything reached the
    # decode session: only the request fails, the session stays usable.
    REQUEST_LOCAL = -1


def is_cuda_fatal(exc: BaseException) -> bool:
    """Whether `exc` is a sticky CUDA fault the transfer worker must not swallow."""
    msg = str(exc).lower()
    if any(s in msg for s in _CUDA_STICKY_ERRORS):
        return True
    # torch.AcceleratorError only exists in newer torch releases.
    accelerator_error = getattr(torch, "AcceleratorError", None)
    return (
        accelerator_error is not None
        and isinstance(exc, accelerator_error)
        and not any(s in msg for s in _CUDA_RECOVERABLE_ERRORS)
    )


def state_total_heads(
    *,
    st: StateType,
    src_item: int,
    dst_item: int,
    tokens_per_item: int,
    src_tp: int,
    dst_tp: int,
    target_total_heads: int,
    ring_heads_per_rank: int,
) -> int:
    """Global KV heads of a state: the target's for SWA, the draft's for the ring.

    The ring's count is this rank's ring heads times the attention TP size; the
    decode item length has to be that count's head slice of the prefill item.
    """
    if st == StateType.SWA:
        return target_total_heads
    if not ring_heads_per_rank:
        raise RuntimeError("the draft KV ring does not publish its KV heads")
    total = ring_heads_per_rank * src_tp
    head_bytes, rem = divmod(src_item, tokens_per_item * ring_heads_per_rank)
    dst_heads = max(1, total // dst_tp)
    if rem or dst_item != tokens_per_item * dst_heads * head_bytes:
        raise RuntimeError(
            f"draft KV ring items of {src_item} -> {dst_item} B do not split "
            f"{total} heads from attention TP {src_tp} to {dst_tp}"
        )
    return total


class GatherScratchPool:
    """Per-thread registered GPU scratch the TP-up gathers write into.

    Under a custom memory pool (NVLink) a scratch registers through the
    transport like a staging ring. Under RDMA it comes from the caching
    allocator, which can place a later, larger scratch inside a freed region
    that is still registered; the engine refuses that overlapping registration,
    and every send touching the unregistered tail fails. So the RDMA path
    deregisters a scratch before freeing it and checks each new registration.
    """

    def __init__(
        self,
        *,
        engine,
        gpu_id: int,
        rdma_min_bytes: int,
        register_tracked: Callable[[int, int], None],
        release_tracked: Callable[[int], None],
    ):
        self._engine = engine
        self._gpu_id = gpu_id
        self._rdma_min_bytes = rdma_min_bytes
        self._register_tracked = register_tracked
        self._release_tracked = release_tracked
        self._lock = threading.Lock()
        self._by_thread: Dict[int, object] = {}
        # Scratches whose range may still be registered: freeing one would let
        # the allocator hand the range out again.
        self._held: List = []

    def get(self, nbytes: int):
        """This thread's scratch, grown to at least `nbytes`."""
        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
        from sglang.srt.disaggregation.common.staging_handler import (
            _get_custom_mem_pool,
        )

        tid = threading.get_ident()
        scratch = self._by_thread.get(tid)
        if scratch is not None and scratch.get_size() >= nbytes:
            return scratch
        size = max(nbytes, STATE_SCRATCH_MIN_BYTES)
        device = f"cuda:{self._gpu_id}"
        mem_pool, _ = _get_custom_mem_pool(device)
        with self._lock:
            if mem_pool is None:
                size = max(size, self._rdma_min_bytes)
                scratch = self._regrow_rdma(tid, size, device)
            else:
                scratch = StagingBuffer(
                    size, device, self._gpu_id, custom_mem_pool=mem_pool
                )
                self._register_tracked(scratch.get_ptr(), scratch.get_size())
                self._by_thread[tid] = scratch
        logger.info(
            "TP-up gather scratch %.0f MB on %s (thread %s)", size / 2**20, device, tid
        )
        return scratch

    def _regrow_rdma(self, tid: int, size: int, device: str):
        """Replace this thread's RDMA scratch by a fresh `size`-byte one.

        The caller holds the lock. The old scratch is idle: its thread's gathers
        synchronize and its sends are synchronous."""
        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer

        old = self._by_thread.pop(tid, None)
        if old is not None:
            ret = self._engine.batch_deregister([old.get_ptr()])
            if ret != 0:
                self._held.append(old)
            logger.warning(
                "TP-up gather scratch on %s (thread %s) grows %.0f -> %.0f MB; "
                "deregistering the old one returned %d",
                device,
                tid,
                old.get_size() / 2**20,
                size / 2**20,
                ret,
            )
        for attempt in range(_MAX_SCRATCH_ALLOCATIONS):
            scratch = StagingBuffer(size, device, self._gpu_id, custom_mem_pool=None)
            if self._engine.try_register(scratch.get_ptr(), scratch.get_size()):
                self._by_thread[tid] = scratch
                return scratch
            logger.error(
                "TP-up gather scratch [%#x, +%d) overlaps a stale Mooncake region "
                "(attempt %d); holding it and allocating another",
                scratch.get_ptr(),
                scratch.get_size(),
                attempt,
            )
            self._held.append(scratch)
        raise RuntimeError(
            f"TP-up gather scratch overlaps stale Mooncake regions after "
            f"{_MAX_SCRATCH_ALLOCATIONS} allocations"
        )

    def send(
        self,
        session_id: str,
        scratch,
        blocks: List[Tuple[int, int, int]],
        write: Callable[[str, List[Tuple[int, int, int]]], int],
    ) -> int:
        """Write `blocks` out of `scratch`; retire the scratch if that fails.

        A failed write can return on its timeout while the batch still reads
        the scratch, so the scratch is never reused or freed. A raise other than
        a sticky CUDA fault is a failed write."""
        try:
            ret = write(session_id, blocks)
        except Exception as exc:
            self.retire(scratch)
            if is_cuda_fatal(exc):
                raise
            logger.exception("TP-up gather send to session %s raised", session_id)
            return -1
        if ret != 0:
            self.retire(scratch)
        return ret

    def retire(self, scratch) -> None:
        tid = threading.get_ident()
        if self._by_thread.get(tid) is scratch:
            del self._by_thread[tid]
        self._release_tracked(scratch.get_ptr())
        with _RETIRED_SCRATCH_LOCK:
            _RETIRED_SCRATCH.append(scratch)
            count = len(_RETIRED_SCRATCH)
            total = sum(s.get_size() for s in _RETIRED_SCRATCH)
        logger.warning(
            "TP-up gather scratch [%#x, +%d) retired after a failed send "
            "(%d retired, %.0f MB)",
            scratch.get_ptr(),
            scratch.get_size(),
            count,
            total / 2**20,
        )


def _gather(
    scratch,
    *,
    src_ptrs: Sequence[int],
    src_items: np.ndarray,
    tokens_per_item: int,
    src_token_bytes: int,
    head_offset_bytes: int,
    token_bytes: int,
    lane_bytes: int,
) -> int:
    """Gather the head slice of `src_items` of every entry into `scratch`, entry
    by entry as [item][token][slice]; return the bytes per entry."""
    from sglang.kernels.ops.memory.ptr_table import make_ptr_table
    from sglang.srt.disaggregation.common.staging_buffer import (
        gather_head_slices_by_ptr,
    )

    num_tokens = len(src_items) * tokens_per_item
    per_entry = num_tokens * token_bytes
    lane = {1: torch.int8, 8: torch.int64}[lane_bytes]
    device_module = scratch.device_module
    with device_module.device(scratch.device):
        stream = scratch.get_gather_stream()
        stream.wait_stream(scratch.producer_stream())
        with device_module.stream(stream):
            entry_ptrs = make_ptr_table(list(src_ptrs), device=scratch.device)
            items = torch.from_numpy(src_items).to(scratch.device, non_blocking=True)
            out = scratch.buffer[: per_entry * len(src_ptrs)].view(lane)
            gather_head_slices_by_ptr(
                entry_ptrs,
                items,
                out,
                num_tokens=num_tokens,
                stride_pool_token=src_token_bytes // lane_bytes,
                head_offset=head_offset_bytes // lane_bytes,
                per_entry_elems=per_entry // lane_bytes,
                elems_per_token=token_bytes // lane_bytes,
                page_size=tokens_per_item,
            )
        stream.synchronize()
    return per_entry


def _scratch_blocks(
    scratch_ptr: int,
    per_entry: int,
    dst_ptrs: Sequence[int],
    dst_items: np.ndarray,
    dst_item: int,
) -> List[Tuple[int, int, int]]:
    """One block per entry per run of consecutive decode items."""
    breaks = np.flatnonzero(np.diff(dst_items) != 1) + 1
    starts = np.concatenate(([0], breaks)).tolist()
    ends = np.concatenate((breaks, [len(dst_items)])).tolist()
    return [
        (
            scratch_ptr + e * per_entry + a * dst_item,
            dst_ptr + int(dst_items[a]) * dst_item,
            (b - a) * dst_item,
        )
        for e, dst_ptr in enumerate(dst_ptrs)
        for a, b in zip(starts, ends)
    ]


def send_head_slices(
    pool: GatherScratchPool,
    write: Callable[[str, List[Tuple[int, int, int]]], int],
    session_id: str,
    *,
    src_ptrs: Sequence[int],
    dst_ptrs: Sequence[int],
    src_items: np.ndarray,
    dst_items: np.ndarray,
    tokens_per_item: int,
    src_heads: int,
    head_bytes: int,
    src_head_start: int,
    num_heads: int,
    dst_item: int,
    lane_bytes: int = 1,
    batch_bytes: int = 0,
) -> int:
    """Gather heads [src_head_start, +num_heads) of `src_items` for one decode rank
    and write them to `dst_items`; a decode item is that slice of a prefill item.

    `batch_bytes` > 0 bounds the scratch one gather fills; 0 gathers everything
    at once. Returns the first nonzero write result, else 0."""
    token_bytes = num_heads * head_bytes
    if tokens_per_item * token_bytes != dst_item:
        raise RuntimeError(
            f"TP-up gather: {num_heads} heads x {head_bytes} B x {tokens_per_item} "
            f"tokens do not fill a {dst_item} B decode item"
        )
    num_items = len(src_items)
    if num_items == 0:
        return 0
    item_bytes_all_entries = dst_item * len(src_ptrs)
    items_per_batch = (
        max(1, batch_bytes // item_bytes_all_entries) if batch_bytes else num_items
    )
    scratch = pool.get(min(num_items, items_per_batch) * item_bytes_all_entries)
    for a in range(0, num_items, items_per_batch):
        b = min(num_items, a + items_per_batch)
        per_entry = _gather(
            scratch,
            src_ptrs=src_ptrs,
            src_items=src_items[a:b],
            tokens_per_item=tokens_per_item,
            src_token_bytes=src_heads * head_bytes,
            head_offset_bytes=src_head_start * head_bytes,
            token_bytes=token_bytes,
            lane_bytes=lane_bytes,
        )
        blocks = _scratch_blocks(
            scratch.get_ptr(), per_entry, dst_ptrs, dst_items[a:b], dst_item
        )
        ret = pool.send(session_id, scratch, blocks, write)
        if ret != 0:
            return ret
    return 0
