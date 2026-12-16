"""Rotating pinned host staging ring for ephemeral async H2D transfers.

Per-batch ``torch.tensor(..., pin_memory=True).to(device, non_blocking=True)``
allocates fresh pinned host buffers (or misses PyTorch's CachingHostAllocator
on varying batch / token lengths), triggering driver ``cudaHostAlloc`` /
``cudaPointerGetAttributes`` stalls and cross-rank TP skew during prefill host
preparation.

Each tag has a fixed ring of growing host buffers. A pinned slot remains busy
until its CUDA copy completes. If every slot is busy, the transfer uses a
fresh allocation. CPU tensors returned for use outside the transfer own their
storage, including input IDs whose H2D is deferred to the forward stream.
"""

from __future__ import annotations

import threading
from array import array
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

DEFAULT_RING_SLOTS: int = 8
DEFAULT_META_MIN_CAPACITY: int = 64
DEFAULT_TOKEN_MIN_CAPACITY: int = 4096


def _copy_int64_parts_into_numpy(parts: Sequence, dst_np: np.ndarray) -> None:
    """Single-pass memcpy of int64 array/buffer parts into ``dst_np``."""
    offset = 0
    for part in parts:
        n = len(part)
        if n == 0:
            continue
        if isinstance(part, array) and part.typecode == "q" and part.itemsize == 8:
            src = np.frombuffer(part, dtype=np.int64)
        elif (
            isinstance(part, np.ndarray) and part.dtype == np.int64 and part.ndim == 1
        ):
            src = part
        else:
            try:
                src = np.frombuffer(part, dtype=np.int64)
            except TypeError:
                src = np.asarray(part, dtype=np.int64)
        dst_np[offset : offset + n] = src
        offset += n


def _copy_sequence(values: Union[torch.Tensor, Sequence], dst: torch.Tensor) -> None:
    if isinstance(values, torch.Tensor):
        dst.copy_(values.reshape(-1))
    else:
        try:
            dst.numpy()[:] = values
        except (TypeError, RuntimeError):
            dst.copy_(torch.tensor(values, dtype=dst.dtype, device="cpu"))


class PinnedStagingRing:
    """Fixed-depth rotating ring of monotonically-growing 1-D host buffers."""

    __slots__ = (
        "dtype",
        "pin_memory",
        "num_slots",
        "min_capacity",
        "_slots",
        "_events",
        "_cursor",
        "_lock",
    )

    def __init__(
        self,
        dtype: torch.dtype,
        *,
        pin_memory: bool,
        num_slots: int = DEFAULT_RING_SLOTS,
        min_capacity: int = DEFAULT_META_MIN_CAPACITY,
    ) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        if min_capacity < 1:
            raise ValueError(f"min_capacity must be >= 1, got {min_capacity}")
        self.dtype = dtype
        self.pin_memory = bool(pin_memory)
        self.num_slots = int(num_slots)
        self.min_capacity = int(min_capacity)
        self._slots: List[Optional[torch.Tensor]] = [None] * self.num_slots
        self._events: List[Optional[torch.cuda.Event]] = [None] * self.num_slots
        self._cursor: int = 0
        self._lock = threading.Lock()

    def _empty(self, n: int) -> torch.Tensor:
        return torch.empty(n, dtype=self.dtype, device="cpu", pin_memory=self.pin_memory)

    def _acquire_slot(self, n: int) -> Tuple[Optional[int], torch.Tensor]:
        # The caller holds _lock through filling the slot and recording its copy.
        for offset in range(self.num_slots):
            idx = (self._cursor + offset) % self.num_slots
            event = self._events[idx]
            if event is not None and not event.query():
                continue
            self._cursor = (idx + 1) % self.num_slots
            buf = self._slots[idx]
            if buf is None or buf.numel() < n:
                old_cap = 0 if buf is None else buf.numel()
                buf = self._empty(max(n, old_cap * 2, self.min_capacity))
                self._slots[idx] = buf
            return idx, buf[:n]
        # PyTorch's pinned allocator tracks the one-off buffer's copy lifetime.
        return None, self._empty(n)

    def stage_sequence(self, values: Union[torch.Tensor, Sequence]) -> torch.Tensor:
        """Fill a borrowed slot for immediate, synchronous host use."""
        n = values.numel() if isinstance(values, torch.Tensor) else len(values)
        with self._lock:
            _, dst = self._acquire_slot(n)
            _copy_sequence(values, dst)
            return dst

    def stage_int64_arrays(self, parts: Sequence) -> torch.Tensor:
        """Flatten int64 parts into a borrowed slot for synchronous host use."""
        assert self.dtype == torch.int64, (
            f"stage_int64_arrays requires torch.int64 ring, got {self.dtype}"
        )
        with self._lock:
            _, dst = self._acquire_slot(sum(len(p) for p in parts))
            _copy_int64_parts_into_numpy(parts, dst.numpy())
            return dst

    def h2d(
        self,
        values: Union[torch.Tensor, Sequence],
        device: Union[torch.device, str],
    ) -> torch.Tensor:
        """Stage host values and enqueue the copy on the target's current stream."""
        target = torch.device(device)
        if isinstance(values, torch.Tensor) and not values.is_cpu:
            return values.reshape(-1).to(
                device=target, dtype=self.dtype, non_blocking=self.pin_memory
            )
        n = values.numel() if isinstance(values, torch.Tensor) else len(values)
        if n == 0:
            return torch.empty(0, dtype=self.dtype, device=target)
        if target.type == "cpu" or (self.pin_memory and target.type != "cuda"):
            # CPU .to() aliases its input. Other accelerators have no CUDA event
            # to protect a ring slot, so give their allocator ownership as well.
            dst = self._empty(n)
            _copy_sequence(values, dst)
            return dst.to(target, non_blocking=self.pin_memory)
        with self._lock:
            idx, dst = self._acquire_slot(n)
            _copy_sequence(values, dst)
            if idx is None or not self.pin_memory:
                return dst.to(target, non_blocking=self.pin_memory)
            stream = torch.cuda.current_stream(target)
            event = self._events[idx]
            if event is None or event.device != stream.device:
                event = torch.cuda.Event()
            try:
                result = dst.to(target, non_blocking=True)
                event.record(stream)
            except BaseException:
                # A copy may have been submitted before recording failed. Retire
                # this allocation so only PyTorch's allocator can recycle it.
                self._slots[idx] = None
                self._events[idx] = None
                raise
            self._events[idx] = event
            return result

    def stage_and_h2d(
        self,
        values: Union[torch.Tensor, Sequence],
        device: Union[torch.device, str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return an owned host tensor and its device copy."""
        n = values.numel() if isinstance(values, torch.Tensor) else len(values)
        # A caller may read the host result or enqueue a second copy later.
        # PyTorch's allocator tracks transfers from this separately owned buffer.
        host = self._empty(n)
        _copy_sequence(values, host)
        return host, host.to(device=device, non_blocking=self.pin_memory)


_RINGS_LOCK = threading.Lock()
_RINGS: Dict[Tuple[str, torch.dtype, bool], PinnedStagingRing] = {}


def get_pinned_staging_ring(
    tag: str,
    dtype: torch.dtype,
    *,
    pin: bool,
    num_slots: int = DEFAULT_RING_SLOTS,
    min_capacity: int = DEFAULT_META_MIN_CAPACITY,
) -> PinnedStagingRing:
    key = (tag, dtype, bool(pin))
    ring = _RINGS.get(key)
    if ring is not None:
        return ring
    with _RINGS_LOCK:
        ring = _RINGS.get(key)
        if ring is None:
            ring = PinnedStagingRing(
                dtype,
                pin_memory=bool(pin),
                num_slots=num_slots,
                min_capacity=min_capacity,
            )
            _RINGS[key] = ring
        return ring


def reset_pinned_staging_rings() -> None:
    """Clear all process-global staging rings (for unit tests)."""
    with _RINGS_LOCK:
        _RINGS.clear()


def staged_h2d_1d(
    tag: str,
    values: Union[torch.Tensor, Sequence],
    *,
    dtype: torch.dtype,
    device: Union[torch.device, str],
    pin: bool,
    min_capacity: int = DEFAULT_META_MIN_CAPACITY,
) -> torch.Tensor:
    """Copy a 1-D host sequence/tensor to ``device`` via a rotating pinned ring."""
    ring = get_pinned_staging_ring(
        tag, dtype, pin=pin, min_capacity=min_capacity
    )
    return ring.h2d(values, device)


def stage_and_h2d_1d(
    tag: str,
    values: Union[torch.Tensor, Sequence],
    *,
    dtype: torch.dtype,
    device: Union[torch.device, str],
    pin: bool,
    min_capacity: int = DEFAULT_META_MIN_CAPACITY,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return an owned 1-D host tensor and its device copy."""
    ring = get_pinned_staging_ring(
        tag, dtype, pin=pin, min_capacity=min_capacity
    )
    return ring.stage_and_h2d(values, device)


def stage_arrays_to_pinned_cpu(
    tag: str,
    parts: Sequence,
    *,
    pin: bool,
    min_capacity: int = DEFAULT_TOKEN_MIN_CAPACITY,
) -> torch.Tensor:
    """Flatten parts into an owned CPU tensor for a deferred transfer.

    The tag and minimum capacity remain accepted for compatibility with ring callers.
    """
    total = sum(len(p) for p in parts)
    out = torch.empty(total, dtype=torch.int64, device="cpu", pin_memory=pin)
    _copy_int64_parts_into_numpy(parts, out.numpy())
    return out
