"""GPU buffers registered with the transfer engine, shared by the PD packers."""

from __future__ import annotations

import logging
import threading
from typing import Callable, List

import torch

logger = logging.getLogger(__name__)


class RegisteredBuffer:
    def __init__(self, *, nbytes: int, device: torch.device):
        self.data = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.stream = torch.cuda.Stream(device=device)


# Mooncake may retry a timed-out batch after the caller has lost its handle
# (ADR #44186). Keep these allocations registered and out of the allocator
# even across manager teardown. Only process exit can retire them safely.
_QUARANTINED: list[RegisteredBuffer] = []


class RegisteredBufferPool:
    """Lends each buffer to one sender at a time. A buffer whose write may still
    be running is never lent again nor deregistered."""

    def __init__(
        self,
        *,
        count: int,
        nbytes: int,
        device: torch.device,
        register: Callable[[List[int], List[int]], None],
        deregister: Callable[[List[int]], int] | None = None,
    ):
        self._count = count
        self._condition = threading.Condition()
        self._closed = False
        self._failed_ptrs = set()
        self._deregister = deregister
        buffers = [RegisteredBuffer(nbytes=nbytes, device=device) for _ in range(count)]
        # The engine raises when it rejects a region; there is no status to check.
        self._ptrs = [b.data.data_ptr() for b in buffers]
        register(self._ptrs, [nbytes] * count)
        self._free = buffers

    def _acquire(self) -> RegisteredBuffer | None:
        """A free buffer, or None after close() or once every buffer is quarantined."""
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._closed or self._free or len(self._failed_ptrs) == self._count
                )
            )
            if self._closed or not self._free:
                return None
            return self._free.pop()

    def _release(self, buffer: RegisteredBuffer, *, unsettled: bool) -> None:
        with self._condition:
            if unsettled or (self._closed and self._deregister is None):
                self._failed_ptrs.add(buffer.data.data_ptr())
                _QUARANTINED.append(buffer)
                logger.error(
                    "A Mooncake write from a packed buffer failed or outlived teardown; "
                    "keeping the buffer for the process lifetime (%d/%d retired)",
                    len(self._failed_ptrs),
                    self._count,
                )
            else:
                self._free.append(buffer)
            self._condition.notify_all()

    def close(self, timeout: float = 3.0) -> None:
        """Deregister idle MRs only, bounded by the manager's worker join budget."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            drained = self._condition.wait_for(
                lambda: (
                    self._deregister is None
                    or len(self._free) + len(self._failed_ptrs) == self._count
                ),
                timeout=timeout,
            )
            if self._deregister is None:
                return
            # The timeout is only a teardown budget. A late sender owns its
            # buffer until it returns and then quarantines it in _release().
            if not drained:
                logger.error("Packed sends remain active, retaining their buffers")
            idle = {b.data.data_ptr() for b in self._free}
            ptrs = [p for p in self._ptrs if p in idle]
            try:
                if ptrs and self._deregister(ptrs) not in (None, 0):
                    raise RuntimeError("Mooncake packed buffer deregistration failed")
            except Exception:
                # A partially successful batch may leave some MRs live.
                _QUARANTINED.extend(self._free)
                raise
            finally:
                self._deregister = None
                self._free.clear()
                self._condition.notify_all()
