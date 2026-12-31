# SPDX-License-Identifier: Apache-2.0
"""File-backed BF16 experts for MAGI-2 on shared-memory CUDA devices."""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Lock
from typing import TYPE_CHECKING

import torch

from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    DIRECT_IO_ALIGN,
    open_for_read,
    round_up,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    host_memory_available_bytes,
    host_pin_reserve_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mapped import (
    _pinned_empty,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils.device import map_pinned_host_tensor

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
        _ExpertRead,
    )

logger = init_logger(__name__)


class Magi2ExpertStream:
    """One ordered pass over the expert heads per DiT forward."""

    def __init__(
        self,
        pairs: list[tuple[_ExpertRead, _ExpertRead]],
        *,
        device: torch.device,
        direct_io: str,
        heads_per_slot: int | None,
        num_slots: int | None,
    ):
        if direct_io not in ("never", "auto", "always"):
            raise ValueError(f"Unsupported SGLANG_MAGI2_LOAD_DIRECT_IO={direct_io!r}")
        self._direct_io = direct_io
        self._device = device
        num_heads = pairs[0][0].experts.num_heads
        if heads_per_slot is None:
            heads_per_slot = 1
        if num_slots is None:
            num_slots = 2
        if type(heads_per_slot) is not int or not 1 <= heads_per_slot <= num_heads:
            raise ValueError(
                f"--magi2-expert-heads-per-slot must be an integer in [1, {num_heads}]"
            )
        self._heads_per_slot = heads_per_slot
        # A read can span consecutive heads of one table, never a layer boundary.
        self._plan = tuple(
            (pair, head, min(heads_per_slot, num_heads - head))
            for pair in pairs
            for head in range(0, num_heads, heads_per_slot)
        )
        if type(num_slots) is not int or not 1 <= num_slots <= len(self._plan):
            raise ValueError(
                f"--magi2-expert-slots must be an integer in [1, {len(self._plan)}]"
            )
        self._num_slots = num_slots
        paths = {item.path for pair in pairs for item in pair}
        self._shards = {path: os.stat(path) for path in sorted(paths)}
        # Both tables can start partway through an aligned block.
        self._sizes = tuple(
            round_up(
                heads_per_slot * max(item.head_bytes for item in column),
                DIRECT_IO_ALIGN,
            )
            + DIRECT_IO_ALIGN
            for column in zip(*pairs, strict=True)
        )
        self._lock = Lock()
        self._pending = deque()
        self._slots = []
        self._files = {}

    def _allocate_slot(self):
        size = sum(self._sizes)
        with torch.device("cpu"):
            host = _pinned_empty(size + DIRECT_IO_ALIGN, dtype=torch.uint8)
        start = -host.data_ptr() % DIRECT_IO_ALIGN
        slot = map_pinned_host_tensor(host[start : start + size], device=self._device)
        return slot, torch.cuda.Event()

    @contextmanager
    def session(self):
        """Reuse the slots across denoising steps and release them before decode."""
        with self._lock, ExitStack() as stack:
            required = self._num_slots * (sum(self._sizes) + DIRECT_IO_ALIGN)
            available = host_memory_available_bytes()
            budget = max(0, available - host_pin_reserve_bytes(available))
            if required > budget:
                raise ValueError(
                    f"MAGI-2 expert slots need {required / 2**30:.2f} GiB of shared "
                    f"memory, only {budget / 2**30:.2f} GiB available after reserve. "
                    "Reduce --magi2-expert-slots or --magi2-expert-heads-per-slot."
                )
            stack.callback(self._files.clear)
            for path, expected in self._shards.items():
                fd, direct = open_for_read(path, self._direct_io != "never")
                stack.callback(os.close, fd)
                actual = os.fstat(fd)
                if (
                    not os.path.samestat(expected, actual)
                    or expected.st_size != actual.st_size
                    or expected.st_mtime_ns != actual.st_mtime_ns
                ):
                    raise OSError(f"MAGI-2 shard changed, reload the model: {path}")
                if self._direct_io == "always" and not direct:
                    raise OSError(f"Cannot open {path} for direct I/O")
                self._files[path] = (fd, direct)
            self._slots = [self._allocate_slot() for _ in range(self._num_slots)]
            stack.callback(self._slots.clear)
            logger.info(
                "[magi2] streaming %d BF16 expert heads, heads_per_slot=%d, "
                "%d x %.2f GiB, direct=%d/%d files",
                sum(count for _, _, count in self._plan),
                self._heads_per_slot,
                self._num_slots,
                sum(self._sizes) / 2**30,
                sum(direct for _, direct in self._files.values()),
                len(self._files),
            )
            stack.callback(self._pending.clear)
            for _, event in self._slots:
                stack.callback(event.synchronize)
            self._io = stack.enter_context(ThreadPoolExecutor(max_workers=2))
            self._worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            yield

    @contextmanager
    def run(self, device: torch.device):
        if not self._slots or self._pending:
            raise RuntimeError("MAGI-2 expert stream is not ready for a forward")
        buffer, _ = self._slots[0]
        if device.index is not None and buffer.device.device != device:
            raise RuntimeError(
                "MAGI-2 expert slots must be mapped on the compute device"
            )
        self._cursor = iter(self._plan)
        for slot in self._slots:
            self._submit(slot)

        yield
        if self._pending:
            raise RuntimeError("MAGI-2 forward skipped streamed expert heads")

    def _submit(self, slot):
        item = next(self._cursor, None)
        if item is not None:
            pair, head, count = item
            future = self._worker.submit(self._read, slot, pair, head, count)
            for index in range(count):
                self._pending.append(
                    (pair[0].experts, head + index, slot, future, index)
                )

    def _read(self, slot, pair, head, count):
        buffer, last_use = slot
        # The CPU overwrites the mapped storage, so a CUDA stream wait is insufficient.
        last_use.synchronize()
        offset = 0
        reads = []
        for item, size in zip(pair, self._sizes, strict=True):
            fd, direct = self._files[item.path]
            # A buffered retry must read the same inode even if the path was replaced.
            fallback = f"/proc/self/fd/{fd}" if self._direct_io == "auto" else None
            tasks, data = item.submit(
                self._io,
                fd,
                direct,
                head,
                buffer.host[offset : offset + size],
                fallback_path=fallback,
                head_count=count,
            )
            reads.append((tasks, data, offset, item.shape))
            offset += size

        weights = []
        for tasks, data, offset, shape in reads:
            # A failed future keeps its traceback, including this frame and the slot.
            while tasks:
                tasks.pop().result()
            start = data.data_ptr() - buffer.host.data_ptr()
            if start % 16:
                # Keep BF16 GEMM alignment when a shard header ends on an 8-byte boundary.
                view = memoryview(buffer.host.numpy())
                view[offset : offset + data.nbytes] = view[start : start + data.nbytes]
                start = offset
            raw = buffer.device.narrow(0, start, data.nbytes)
            weights.append(raw.view(torch.bfloat16).view(count, *shape))
        return weights

    @contextmanager
    def acquire(self, experts, head: int):
        """Borrow one head on the current compute stream until its last projection."""
        if not self._pending:
            raise RuntimeError("Unexpected MAGI-2 expert read")
        expected, expected_head, slot, future, index = self._pending.popleft()
        if experts is not expected or head != expected_head:
            raise RuntimeError("Unexpected MAGI-2 expert execution order")
        try:
            w13, w2 = future.result()
        finally:
            # Break the same traceback cycle at the prefetch queue boundary.
            del future
        compute = torch.cuda.current_stream(self._device)
        try:
            yield w13[index], w2[index]
        finally:
            # The slot's last use must cover earlier heads even across CUDA streams.
            last_use = slot[1]
            if index:
                compute.wait_event(last_use)
            last_use.record(compute)
        if index + 1 == len(w13):
            self._submit(slot)
