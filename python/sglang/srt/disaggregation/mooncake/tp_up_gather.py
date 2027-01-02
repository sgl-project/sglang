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
# Pinned scratch at which TP-up KV takes the per-token path;
# each failed direct write pins a batch scratch. Arbitrary; retune freely.
DIRECT_KV_MAX_PINNED_BYTES = 8 * DIRECT_KV_BATCH_BYTES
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

# Scratches whose engine registration may outlive their pool: a failed send's
# (the engine may still read a timed-out batch), a failed deregistration's, or
# one overlapping a stale region. They stay allocated for the process lifetime,
# past a PD role switch that discards the pool.
_PINNED_SCRATCH: List = []
_PINNED_SCRATCH_LOCK = threading.Lock()


def _pin(scratch, reason: str) -> None:
    with _PINNED_SCRATCH_LOCK:
        _PINNED_SCRATCH.append(scratch)
        count = len(_PINNED_SCRATCH)
        total = sum(s.get_size() for s in _PINNED_SCRATCH)
    logger.warning(
        "TP-up gather scratch [%#x, +%d) pinned: %s (%d pinned, %.0f MB)",
        scratch.get_ptr(),
        scratch.get_size(),
        reason,
        count,
        total / 2**20,
    )
    if total - scratch.get_size() < DIRECT_KV_MAX_PINNED_BYTES <= total:
        logger.warning(
            "TP-up gather pinned %.0f MB; TP-up KV now takes the per-token path",
            total / 2**20,
        )


def direct_kv_pin_cap_reached() -> bool:
    with _PINNED_SCRATCH_LOCK:
        total = sum(s.get_size() for s in _PINNED_SCRATCH)
    return total >= DIRECT_KV_MAX_PINNED_BYTES


class StateSendFailure(enum.IntEnum):
    # A local failure that does not show the decode session is dead:
    # only the request fails, the session stays usable.
    REQUEST_LOCAL = -1


def is_cuda_fatal(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(s in msg for s in _CUDA_STICKY_ERRORS):
        return True
    return isinstance(exc, torch.AcceleratorError) and not any(
        s in msg for s in _CUDA_RECOVERABLE_ERRORS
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
    if st == StateType.SWA:
        return target_total_heads
    if not ring_heads_per_rank:
        raise RuntimeError("the draft KV ring does not publish its KV heads")
    # A ring row holds this rank's shard of the draft's KV heads.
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
    """Per-thread GPU scratch the TP-up gathers write into, registered with the
    engine directly. The caching allocator can place a larger scratch inside a
    freed, still registered range, which the engine refuses to register; so a
    scratch is deregistered before it is freed, and each registration is checked.
    """

    def __init__(self, *, engine, gpu_id: int, min_bytes: int = 0):
        self._engine = engine
        self._gpu_id = gpu_id
        self._min_bytes = min_bytes
        self._lock = threading.Lock()
        self._by_thread: Dict[int, object] = {}
        self._abandoned = False

    def get(self, nbytes: int):
        from sglang.srt.disaggregation.common.staging_handler import (
            _get_custom_mem_pool,
        )

        tid = threading.get_ident()
        scratch = self._by_thread.get(tid)
        if scratch is not None and scratch.get_size() >= nbytes:
            return scratch
        size = max(nbytes, STATE_SCRATCH_MIN_BYTES, self._min_bytes)
        device = f"cuda:{self._gpu_id}"
        mem_pool, _ = _get_custom_mem_pool(device)
        with self._lock:
            if self._abandoned:
                raise RuntimeError("TP-up gather scratch pool was torn down")
            # The old scratch is idle: its thread's gathers and sends are synchronous.
            old = self._by_thread.pop(tid, None)
            if old is not None:
                self._free(old)
            scratch = self._allocate(size, device, mem_pool)
            self._by_thread[tid] = scratch
        logger.info(
            "TP-up gather scratch %.0f MB on %s (thread %s)", size / 2**20, device, tid
        )
        return scratch

    def close(self) -> None:
        """Deregister the cached scratches; call once the transfer workers stop."""
        with self._lock:
            scratches = list(self._by_thread.values())
            self._by_thread.clear()
            for scratch in scratches:
                self._free(scratch)

    def abandon(self) -> None:
        """Pin the cached scratches for the process lifetime; for a teardown that
        a transfer worker outlives, since it may still read them."""
        with self._lock:
            self._abandoned = True
            scratches = list(self._by_thread.values())
            self._by_thread.clear()
        for scratch in scratches:
            _pin(scratch, "a transfer worker outlived teardown")

    def _free(self, scratch) -> None:
        ret = self._engine.batch_deregister([scratch.get_ptr()])
        if ret != 0:
            _pin(scratch, f"deregistering it returned {ret}")

    def _allocate(self, size: int, device: str, mem_pool):
        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer

        for attempt in range(_MAX_SCRATCH_ALLOCATIONS):
            scratch = StagingBuffer(
                size, device, self._gpu_id, custom_mem_pool=mem_pool
            )
            if self._engine.try_register(scratch.get_ptr(), scratch.get_size()):
                return scratch
            _pin(scratch, f"it overlaps a stale Mooncake region (attempt {attempt})")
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
        # A failed write can return on its timeout while the batch still reads
        # the scratch, so that scratch is never reused or freed.
        try:
            ret = write(session_id, blocks)
        except Exception as exc:
            self._retire(scratch)
            if is_cuda_fatal(exc):
                raise
            logger.exception("TP-up gather send to session %s raised", session_id)
            return -1
        if ret != 0:
            self._retire(scratch)
        return ret

    def _retire(self, scratch) -> None:
        with self._lock:
            tid = threading.get_ident()
            if self._by_thread.get(tid) is scratch:
                del self._by_thread[tid]
        _pin(scratch, "a send out of it failed")


def _launch_gather(
    entry_ptrs: torch.Tensor,
    page_indices: torch.Tensor,
    out: torch.Tensor,
    *,
    num_tokens: int,
    stride_pool_token: int,
    head_offset: int,
    per_entry_elems: int,
    elems_per_token: int,
    page_size: int,
) -> None:
    # Token t of entry e lands at out[e * per_entry_elems + t * elems_per_token:];
    # sizes count elements of out.dtype.
    import triton

    from sglang.srt.disaggregation.common.staging_buffer import (
        _fused_gather_to_staging_kernel,
    )

    block_size = 1024
    grid = (entry_ptrs.numel(), triton.cdiv(per_entry_elems, block_size))
    _fused_gather_to_staging_kernel[grid](
        entry_ptrs,
        page_indices,
        out,
        num_tokens,
        stride_pool_token,
        head_offset,
        per_entry_elems,
        elems_per_token,
        page_size,
        block_size,
        16 // out.element_size(),
        False,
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
    # scratch: [entry][item][token][head slice]; returns the bytes per entry.
    from sglang.kernels.ops.memory.ptr_table import make_ptr_table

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
            _launch_gather(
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
    """Write heads [src_head_start, +num_heads) of `src_items` to `dst_items`.

    `batch_bytes` > 0 bounds the scratch one gather fills; 0 gathers at once.
    """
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
