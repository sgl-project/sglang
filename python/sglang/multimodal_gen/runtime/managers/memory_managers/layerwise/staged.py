# SPDX-License-Identifier: Apache-2.0
"""Copy unpinned host weights to the device from a background thread.

The driver copies an unpinned source on the calling thread, so a prefetch of
such a layer stalls compute. One thread per worker fills a small pinned ring
instead and issues asynchronous copies from it.
"""

import itertools
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor, wait

import torch

_SLOT_BYTES = 64 << 20
# Two slots keep the host and the device copying at once, two more absorb jitter.
_NUM_SLOTS = 4

# Every streamed component of a worker shares one ring, freed with its last manager.
_copiers: weakref.WeakValueDictionary[torch.device, "StagedCopier"] = (
    weakref.WeakValueDictionary()
)


class StagedCopy:
    """A layer copy in progress on the background thread."""

    def __init__(self, *, issued: Future, cancelled: threading.Event) -> None:
        self._issued = issued
        self._cancelled = cancelled

    def cancel(self) -> None:
        """Stop at the next slot, once earlier copies are issued, and ignore any failure."""
        self._cancelled.set()
        wait([self._issued])

    def wait(self) -> torch.cuda.Event:
        """Block until every device copy is issued and return the event of the last one."""
        return self._issued.result()


class StagedCopier:
    def __init__(self, device: torch.device) -> None:
        # A blocking event lets the thread sleep while the device catches up.
        self._ring = itertools.cycle(
            [
                (
                    torch.empty(_SLOT_BYTES, dtype=torch.uint8, pin_memory=True),
                    torch.cuda.Event(blocking=True),
                )
                for _ in range(_NUM_SLOTS)
            ]
        )
        self._stream = torch.cuda.Stream(device)
        # The interpreter joins executor threads before it tears down CUDA.
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="layerwise-background-copy",
            initializer=torch.cuda.set_device,
            initargs=(device,),
        )

    def submit(
        self,
        copies: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        stream: torch.cuda.Stream,
    ) -> StagedCopy:
        """Copy (host, device) tensor pairs of equal layout, cast to the device dtype.

        ``stream`` allocated the device tensors. The writes follow its earlier
        work, and work it gets after the copy was waited for or cancelled
        follows the writes.
        """
        cancelled = threading.Event()
        issued = self._executor.submit(
            self._copy, copies, stream, stream.record_event(), cancelled
        )
        return StagedCopy(issued=issued, cancelled=cancelled)

    def _copy(
        self,
        copies: list[tuple[torch.Tensor, torch.Tensor]],
        stream: torch.cuda.Stream,
        free: torch.cuda.Event,
        cancelled: threading.Event,
    ) -> torch.cuda.Event:
        # the task outlives this call, so it must not keep the buffers of a released layer
        pending = tuple(copies)
        copies.clear()
        self._stream.wait_event(free)
        try:
            # the ring is an inference tensor when the first copy starts in that mode
            with torch.inference_mode(), torch.cuda.stream(self._stream):
                for source, target in pending:
                    slot_numel = _SLOT_BYTES // source.element_size()
                    chunks = zip(
                        _flat_storage(source).split(slot_numel),
                        _flat_storage(target).split(slot_numel),
                        strict=True,
                    )
                    for host_chunk, device_chunk in chunks:
                        if cancelled.is_set():
                            return self._stream.record_event()
                        slot, landed = next(self._ring)
                        landed.synchronize()
                        staged = slot[: host_chunk.nbytes].view(host_chunk.dtype)
                        staged.copy_(host_chunk)
                        device_chunk.copy_(staged, non_blocking=True)
                        landed.record(self._stream)
            return self._stream.record_event()
        finally:
            # the allocator orders a reuse or unmap by this stream alone
            stream.wait_stream(self._stream)


def shared_copier(device: torch.device) -> StagedCopier:
    copier = _copiers.get(device)
    if copier is None:
        copier = _copiers[device] = StagedCopier(device)
    return copier


def _flat_storage(tensor: torch.Tensor) -> torch.Tensor:
    # copying the whole storage keeps a strided layout intact
    return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
        tensor.untyped_storage()
    )
