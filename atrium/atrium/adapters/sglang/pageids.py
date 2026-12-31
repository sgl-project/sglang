"""Stage a request's page indices on the scheduler stream; the load worker waits for their host copy."""
import collections

import numpy as np


class _HostIds:
    """Page ids already on the host (tests, CPU tensors)."""

    __slots__ = ("pages",)

    def __init__(self, pages: np.ndarray):
        self.pages = pages

    def get(self) -> np.ndarray:
        return self.pages


class _DeviceIds:
    """Page ids copied to pinned memory on the scheduler's stream without a sync. The load thread waits (interpreter
    lock released) for the copy and, with ``fence``, for the forwards already launched on the forward stream: the
    rule of SGLang's own linkers (``UnifiedCacheLinker.record_transfer_ready``)."""

    __slots__ = ("pages", "host", "events")

    def __init__(self, slots, ps: int, fence=None):
        import torch

        self.pages = slots[::ps] // ps
        self.host = torch.empty(self.pages.shape, dtype=torch.int64, pin_memory=True)
        self.host.copy_(self.pages, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.events = [ev]
        if fence is not None:
            ev = torch.cuda.Event()
            ev.record(fence)
            self.events.append(ev)

    def get(self) -> np.ndarray:
        for ev in self.events:
            ev.synchronize()
        return self.host.numpy()


def page_ids(slots, ps: int, fence=None):
    if isinstance(slots, np.ndarray):
        return _HostIds(slots[::ps].astype(np.int64) // ps)
    if not slots.is_cuda:
        return _HostIds(slots[::ps].numpy().astype(np.int64) // ps)
    return _DeviceIds(slots, ps, fence)


class HostPages:
    """ATRIUM_SGL_P_NATIVE_POST: page ids [a, b) of a request's array in host memory (pinned for device slots, copied
    at its load without a sync); ``ptr`` is the address of the first. The native poster reads them once the batch's
    copy word says they landed. ``[i:j]`` is a part of them, ``[i]`` one id (read when the request is released)."""

    __slots__ = ("arr", "keep", "a", "b")

    def __init__(self, arr: np.ndarray, keep, a: int, b: int):
        self.arr, self.keep, self.a, self.b = arr, keep, a, b

    def __len__(self) -> int:
        return self.b - self.a

    def __getitem__(self, k):
        if isinstance(k, slice):
            i, j, _ = k.indices(self.b - self.a)
            return HostPages(self.arr, self.keep, self.a + i, self.a + j)
        return int(self.arr[self.a + k])

    @property
    def ptr(self) -> int:
        return self.arr.ctypes.data + 8 * self.a


class RingFull(Exception):
    """No room in the page-id ring for a request's ids (``BatchCopies`` gives them an array of their own)."""


class IdRing:
    """ATRIUM_SGL_P_NATIVE_POST: every load's page ids in one host buffer made at boot (pinned with ``pinned``: the
    device copies land there without a sync), so no load allocates pinned memory. Runs are handed out in order
    (scheduler thread) and come back per load batch once its ``BatchCopies.ids_read`` byte is set: by the native poster
    once its job has read them (or ended without), at once for a batch refused at its start. A run is reused only after
    every older batch is back; a later copy into it is ordered behind the earlier ones on the ring's stream. A
    process's slots are all on one device: CPU ids (tests) are written at once, CUDA ids only by copies."""

    def __init__(self, n: int, pinned: bool):
        self.n = int(n)
        if pinned:
            import torch

            self.t = torch.empty(self.n, dtype=torch.int64, pin_memory=True)
            self.arr = self.t.numpy()
        else:
            self.t, self.arr = None, np.zeros(self.n, np.int64)
        self.base = self.arr.ctypes.data  # startup address, reused when binding native grants
        self.head = self.tail = 0  # (positions that only grow: the run at p is at p % n)
        self.spans = collections.deque()  # BatchCopies not yet back, oldest first
        self.stream = None  # the stream of the copies so far

    def take(self, owner, k: int) -> int:
        """Scheduler thread: the start of a run of ``k`` ids for ``owner`` (a ``BatchCopies``); raises RingFull."""
        while self.spans and self.spans[0].ids_read[0]:
            self.spans.popleft()
        if not self.spans:  # (empty: the next run starts at the buffer's start)
            self.head = -(-self.head // self.n) * self.n
        self.tail = self.spans[0].lo if self.spans else self.head
        p = self.head % self.n
        skip = self.n - p if p + k > self.n else 0  # (a run never wraps: the end of the buffer is skipped)
        if self.head + skip + k - self.tail > self.n:
            raise RingFull(f"{k} ids: {self.head - self.tail} of {self.n} in use")
        if owner.lo is None:
            owner.lo = self.head
            self.spans.append(owner)
        self.head += skip + k
        return 0 if skip else p


class BatchCopies:
    """ATRIUM_SGL_P_NATIVE_POST: the page-id copies of one load batch, each request's at its load on the scheduler's
    stream, without an event: into the stage's ``IdRing`` (``ring``), or into a pinned array of their own when ``ring``
    is None (``ATRIUM_SGL_CHECKSUM``, which reads the ids again at the request's release) or full (``full``: runs it
    had no room for); each such array is counted (``allocs``). ``ids_read``: the byte the native poster sets once
    nothing reads the batch's ids.
    ``stream`` is where they went, the stream its copy word is written on at the batch's start (None: host page ids
    only, nothing to wait for). A load on another stream (not seen in SGLang: a batch's loads and its start run in one
    scheduler pass) makes that stream wait for the ring's, and the batch's stream wait for it."""

    __slots__ = ("stream", "ring", "lo", "ids_read", "allocs", "full")

    def __init__(self, ring=None):
        self.stream, self.ring, self.lo, self.allocs, self.full = None, ring, None, 0, 0
        self.ids_read = np.zeros(1, np.uint8)

    def take(self, slots, ps: int) -> HostPages:
        cpu = isinstance(slots, np.ndarray) or not slots.is_cuda
        pages = page_ids(slots, ps).pages if cpu else slots[::ps] // ps
        k = len(pages) if cpu else pages.numel()
        a = None
        if self.ring is not None and (cpu or self.ring.t is not None):  # (an unpinned ring takes CPU ids only)
            try:
                a = self.ring.take(self, k)
            except RingFull:  # (never another answer at the load: an array of their own)
                self.full += 1
        if cpu:
            if a is None:
                return HostPages(pages, None, 0, k)
            self.ring.arr[a: a + k] = pages
            return HostPages(self.ring.arr, None, a, a + k)
        import torch

        s = torch.cuda.current_stream()
        if a is None:
            host = torch.empty(pages.shape, dtype=torch.int64, pin_memory=True)
            self.allocs += 1
            host.copy_(pages, non_blocking=True)
            arr, keep, a = host.numpy(), host, 0
        else:
            r = self.ring
            if r.stream is not None and s != r.stream:
                s.wait_stream(r.stream)
            r.stream = s
            r.t[a: a + k].copy_(pages, non_blocking=True)
            arr, keep = r.arr, None
        if self.stream is None:
            self.stream = s
        elif s != self.stream:
            ev = torch.cuda.Event()
            ev.record(s)
            self.stream.wait_event(ev)
        return HostPages(arr, keep, a, a + k)

    def handle(self):
        """The raw stream (a CUstream) for the copy word, or None."""
        return None if self.stream is None else self.stream.cuda_stream


class _TierDeviceIds(_DeviceIds):
    """A tier pull's page ids (``PagePool.take``): its background waiter sleeps in the driver instead of spinning a
    core."""

    __slots__ = ()

    def __init__(self, pages, fence=None):
        import torch

        self.pages = pages
        self.host = torch.empty(self.pages.shape, dtype=torch.int64, pin_memory=True)
        self.host.copy_(self.pages, non_blocking=True)
        ev = torch.cuda.Event(blocking=True)
        ev.record()
        self.events = [ev]
        if fence is not None:
            ev = torch.cuda.Event(blocking=True)
            ev.record(fence)
            self.events.append(ev)


def tier_page_ids(pages, fence=None):
    """A tier pull's page ids (``PagePool.take``: ids, not token slots); request reads keep ``page_ids``."""
    if isinstance(pages, np.ndarray):
        return _HostIds(pages)
    if not pages.is_cuda:
        return _HostIds(pages.numpy().astype(np.int64))
    return _TierDeviceIds(pages, fence)
