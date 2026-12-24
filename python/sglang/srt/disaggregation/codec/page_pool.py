"""P-side codec page pools.

A small anonymous host-DRAM page pool (fixed pages, non-contiguous, no data
movement) backs each component's conversion staging ring: page size = that
component's payload for one chunk (e.g. the MLA unit at a 4096-token chunk),
page count from the PD contract's handoff.ring_slots.

A message (one chunk x component x target rank) occupies exactly one granted
page: envelopes are packed sequentially inside the page's writable span
(64B header + payload each), and the send descriptor is the pool's own Grant
shape - (src_addrs, dst_addrs, lengths) positionally paired with the D-side
grant, which is exactly ``batch_transfer_sync_write``'s argument list.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from typing import Optional, Sequence

from sglang.srt.disaggregation.codec.pack import (
    FLAG_PAYLOAD_CRC,
    HEADER_SIZE,
    build_header,
    compute_checksum,
)
logger = logging.getLogger(__name__)


class PagePoolError(RuntimeError):
    """Base class for page-pool failures."""


class PagePoolExhausted(PagePoolError):
    """Fewer free pages than requested; the caller retries later."""

    def __init__(self, requested: int, available: int):
        self.requested = requested
        self.available = available
        super().__init__(
            f"cannot allocate {requested} page(s); {available} free"
        )


class PageOverflowError(PagePoolError):
    """A write exceeded the granted page capacity."""

    def __init__(
        self,
        message: str,
        *,
        page_id: int = -1,
        written: int = -1,
        capacity: int = -1,
    ):
        self.page_id = page_id
        self.written = written
        self.capacity = capacity
        super().__init__(message)


class PagePoolConfig:
    """Fixed-page host pool geometry."""

    __slots__ = ("total_bytes", "page_bytes", "guard_bytes")

    def __init__(self, *, total_bytes: int, page_bytes: int, guard_bytes: int = 0):
        if page_bytes <= 0 or total_bytes <= 0 or guard_bytes < 0:
            raise ValueError(
                f"invalid pool geometry: total={total_bytes} "
                f"page={page_bytes} guard={guard_bytes}"
            )
        stride = page_bytes + guard_bytes
        if total_bytes % stride:
            raise ValueError(
                f"total_bytes ({total_bytes}) must be a multiple of "
                f"page_bytes + guard_bytes ({stride})"
            )
        self.total_bytes = total_bytes
        self.page_bytes = page_bytes
        self.guard_bytes = guard_bytes

    @property
    def page_stride(self) -> int:
        return self.page_bytes + self.guard_bytes

    @property
    def page_count(self) -> int:
        return self.total_bytes // self.page_stride


class Grant:
    """One page acquisition: positional page ids, filled addresses, lengths."""

    __slots__ = ("page_ids", "addrs", "lengths")

    def __init__(self, page_ids, addrs, lengths):
        self.page_ids = tuple(page_ids)
        self.addrs = tuple(addrs)
        self.lengths = tuple(lengths)
        if not (len(self.page_ids) == len(self.addrs) == len(self.lengths)):
            raise ValueError("grant shape mismatch")

    def __len__(self):
        return len(self.page_ids)

    @property
    def total_bytes(self) -> int:
        return sum(self.lengths)


class HostDramPagePool:
    """Anonymous host-DRAM page pool backing the codec wire pages.

    One contiguous anonymous mapping is registered with the transport once;
    pages are non-contiguous fixed-size grants addressed by absolute address.
    """

    def __init__(self, config: PagePoolConfig, *, name: str = "host_page_pool"):
        import mmap

        self.config = config
        self._name = name
        self._lock = threading.Lock()
        self._free_stack = list(range(config.page_count - 1, -1, -1))
        self._held = set()
        self._closed = False
        self._mm = mmap.mmap(
            -1, config.total_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        self._buffer = (ctypes.c_char * config.total_bytes).from_buffer(self._mm)
        self._base = ctypes.addressof(self._buffer)
        if config.guard_bytes:
            pattern = (b"\xa5\x5a" * (config.guard_bytes // 2 + 1))[
                : config.guard_bytes
            ]
            for page_id in range(config.page_count):
                ctypes.memmove(
                    self._page_addr(page_id) + config.page_bytes,
                    pattern,
                    config.guard_bytes,
                )
            self._guard = pattern
        else:
            self._guard = b""

    def _page_addr(self, page_id: int) -> int:
        return self._base + page_id * self.config.page_stride

    def registration_region(self):
        return self._base, self.config.total_bytes

    def acquire(self, count: int = 1):
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        with self._lock:
            if self._closed:
                raise PagePoolError(f"[{self._name}] pool is closed")
            if len(self._free_stack) < count:
                raise PagePoolExhausted(count, len(self._free_stack))
            page_ids = tuple(self._free_stack.pop() for _ in range(count))
            self._held.update(page_ids)
            return Grant(
                page_ids=page_ids,
                addrs=tuple(self._page_addr(p) for p in page_ids),
                lengths=(self.config.page_bytes,) * count,
            )

    def release(self, grant: Grant) -> None:
        with self._lock:
            for page_id in grant.page_ids:
                if page_id not in self._held:
                    raise PagePoolError(
                        f"[{self._name}] page {page_id} not allocated"
                    )
            self._held.difference_update(grant.page_ids)
            self._free_stack.extend(grant.page_ids)

    def free_pages(self) -> int:
        with self._lock:
            return len(self._free_stack)

    def check_overrun(self, grant: Grant, *, written_bytes=None) -> None:
        if written_bytes is not None and written_bytes > grant.total_bytes:
            raise PageOverflowError(
                f"[{self._name}] grant allowed {grant.total_bytes} B, "
                f"wrote {written_bytes} B",
                written=written_bytes,
                capacity=grant.total_bytes,
            )
        if self.config.guard_bytes:
            for page_id in grant.page_ids:
                off = self._page_addr(page_id) + self.config.page_bytes
                if ctypes.string_at(off, self.config.guard_bytes) != self._guard:
                    raise PageOverflowError(
                        f"[{self._name}] guard behind page {page_id} overwritten",
                        page_id=page_id,
                        capacity=self.config.page_bytes,
                    )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._buffer = None
            if self._mm is not None:
                self._mm.close()
                self._mm = None

PAYLOAD_ALIGN = HEADER_SIZE   # 64: PDW2 has no pad between header and payload


class PageMessage:
    """One granted page being filled with envelopes for one chunk component.

    ``view`` is the writable span of the page (grant length). Envelopes are
    reserved with a 64B header prefix; the payload area of a reservation is
    handed to the backend, and ``pack_header`` writes the prefix in place
    after conversion.
    """

    __slots__ = ("component", "grant", "view", "_array", "_used", "_envelopes",
                 "declared_payload_bytes", "request_id", "epoch", "borrow_id",
                 "payload_digest", "payload_crc32c", "dst_rank", "wire_seq")

    def __init__(self, component, grant: Grant, writable, view):
        self.component = component
        self.grant = grant
        self._array = writable          # keeps the ctypes buffer alive
        self.view = view
        self._used = 0
        self._envelopes = []            # (offset, payload_len, flags)
        self.declared_payload_bytes = None
        # Owning request, set by the worker before the sink handoff; the sink
        # routes on it and the receiver uses it to pick the matching page.
        self.request_id = ""
        self.epoch = 0
        # Target decode rank from the message descriptor; the sink uses it to
        # pick the rank-scoped grant queue when the decode spans dst_tp > 1.
        self.dst_rank = 0
        # zlib.crc32 of the payload region, computed once at pack time; the
        # registration protocol's KV_STATUS carries these per-frame digests
        # (the D harness verifies them byte-for-byte).
        self.payload_digest = 0
        # CRC32C written into the PDW2 header when FLAG_PAYLOAD_CRC is set.
        self.payload_crc32c = 0
        # Wire header seq (per-request, contract-continuous from 0), stamped
        # by the worker next to request_id/epoch; the sink tracks landed seqs
        # per (request_id, dst_rank) to expose the highest contiguous one -
        # the hook chunk-level arrival notification (R6) hangs on.
        self.wire_seq = -1
        # Unique per (component, page) borrow, set by CodecPagePools.acquire;
        # a release whose borrow_id is not the page's live one is stale
        # (e.g. a late completion for an already-returned grant) and must
        # not free the page the next borrower is using.
        self.borrow_id = 0

    def reserve_payload(self, payload_len: int) -> tuple:
        """Reserve the whole message payload; returns (payload_offset, view).

        The page holds exactly ONE envelope: [64B header][payload]. Frames
        write contiguous slices at offsets inside the payload region, and a
        single header is packed over the whole message afterwards."""
        """Reserve one envelope; returns the writable payload area."""
        if payload_len <= 0 or payload_len % PAYLOAD_ALIGN:
            # Wire payloads are 128B multiples (1.5MiB, 384KiB, ...); a
            # non-multiple would misalign every following envelope.
            raise ValueError(
                f"payload_len {payload_len} must be a positive multiple of "
                f"{PAYLOAD_ALIGN}"
            )
        offset = self._used
        slot = PAYLOAD_ALIGN + payload_len
        if offset + slot > len(self.view):
            raise PagePoolExhausted(1, 0)
        self._used = offset + slot
        self._envelopes.append([offset, payload_len, 0])
        return offset, self.view[offset + PAYLOAD_ALIGN:offset + slot]

    def reserve(self, payload_len: int) -> tuple:
        """Alias kept for compatibility; see reserve_payload."""
        return self.reserve_payload(payload_len)

    def pack_header(self, offset: int, block, payload_len: int, flags: int = 0) -> None:
        """Write the PDW2 header + 64B pad for a reserved envelope.

        The payload CRC32C is opt-in via FLAG_PAYLOAD_CRC: the decode
        contract disables it, and the pure-Python implementation would
        dominate the export path on multi-MiB frames."""
        payload_crc = 0
        if flags & FLAG_PAYLOAD_CRC:
            payload_crc = compute_checksum(
                bytes(self.view[offset + PAYLOAD_ALIGN:
                                offset + PAYLOAD_ALIGN + payload_len])
            )
        prefix = build_header(block, payload_len, payload_crc, flags)
        self.view[offset:offset + PAYLOAD_ALIGN] = prefix
        self.payload_crc32c = payload_crc & 0xFFFFFFFF
        import zlib

        self.payload_digest = zlib.crc32(
            self.view[offset + PAYLOAD_ALIGN:
                      offset + PAYLOAD_ALIGN + payload_len]
        ) & 0xFFFFFFFF
        self.declared_payload_bytes = payload_len
        for entry in self._envelopes:
            if entry[0] == offset:
                entry[2] = flags
                return
        raise KeyError(f"no reservation at offset {offset}")

    @property
    def envelopes(self) -> tuple:
        return tuple(tuple(e) for e in self._envelopes)

    def wire_bytes(self) -> int:
        """Prefix + declared payload (never the page capacity)."""
        if self.declared_payload_bytes is None:
            raise RuntimeError("pack_header must run before sending")
        return HEADER_SIZE + self.declared_payload_bytes

    @property
    def used_bytes(self) -> int:
        return self._used

    def send_descriptor(self, dst_addrs: Sequence[int], dst_lengths: Sequence[int]) -> list:
        """(src, dst, len) triples paired with the D grant, positionally.

        Fails closed when the used bytes exceed the D grant capacity:
        silently truncating the transfer would corrupt the payload.
        """
        if len(self.grant.addrs) != len(dst_addrs) or len(dst_addrs) != len(dst_lengths):
            raise ValueError("grant shape mismatch")
        triples = []
        for src, dst, length in zip(self.grant.addrs, dst_addrs, dst_lengths):
            if self._used > length:
                raise ValueError(
                    f"message payload {self._used}B exceeds the D-side grant "
                    f"capacity {length}B"
                )
            triples.append((src, int(dst), self._used))
        return triples


class CodecPagePools:
    """One HostDramPagePool per component; a message takes one page.

    Pages whose export failed are quarantined (``discard`` does not return
    them to the free list): a backend that kept writing after its cancel
    would corrupt a reused page. Quarantine is permanent in-process; a
    session restart rebuilds the pools.
    """

    def __init__(self, rings: dict, name: str = "codec-p"):
        if not rings:
            raise ValueError("rings must not be empty")
        self._pools = {}
        self._release_cond = threading.Condition()
        self._quarantine = {}
        self._closed = set()
        # Live borrow per (component, page_id); the vendor pool's release
        # does not check the grant, so a stale double-release would hand a
        # page in use to the next acquirer. We check the borrow ourselves.
        self._live_borrows = {}
        self._borrow_seq = 0
        self._borrow_lock = threading.Lock()
        self.stale_releases = 0
        for component, (page_count, page_bytes) in rings.items():
            if page_count <= 0 or page_bytes <= 0:
                raise ValueError(
                    f"{component!r}: bad ring ({page_count}, {page_bytes})"
                )
            self._pools[component] = HostDramPagePool(
                PagePoolConfig(total_bytes=page_count * page_bytes,
                               page_bytes=page_bytes),
                name=f"{name}-{component}",
            )

    def pool_for(self, component) -> HostDramPagePool:
        return self._pools[component]

    def components(self):
        return tuple(self._pools.keys())

    def acquire(self, component, timeout: Optional[float] = None) -> Optional[PageMessage]:
        """Take one page; blocks up to ``timeout`` seconds when the component's
        ring is momentarily full (backpressure), waking on release. Returns
        None on timeout so the caller applies its own policy.

        Backpressure lives here (our layer), not in the vendor pool: we retry
        the vendor's non-blocking ``acquire`` under our own condition variable
        and let ``release`` wake waiters. The underlying HostDramPagePool API
        is unchanged.
        """
        pool = self._pools.get(component)
        if pool is None:
            raise KeyError(f"no page pool for component {component!r}")
        grant = None
        if timeout is None:
            grant = pool.acquire(1)
        else:
            deadline = time.monotonic() + timeout
            with self._release_cond:
                while grant is None:
                    try:
                        grant = pool.acquire(1)
                    except Exception:
                        pass
                    if grant is not None:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._release_cond.wait(timeout=min(remaining, 0.05))
        length = grant.lengths[0]
        writable = (ctypes.c_char * length).from_address(grant.addrs[0])
        # Cast to bytes so slicing accepts byte assignment from backends.
        message = PageMessage(component, grant, writable,
                              memoryview(writable).cast("B"))
        with self._borrow_lock:
            self._borrow_seq += 1
            message.borrow_id = self._borrow_seq
            self._live_borrows.setdefault(component, {})[grant.page_ids[0]] = \
                message.borrow_id
        return message

    def _settle_borrow(self, message: PageMessage, what: str) -> bool:
        """Take the page out of the live table iff this message is its live
        borrow; a stale release/discard is ignored so it cannot free the
        page the next borrower is using."""
        page_id = message.grant.page_ids[0]
        with self._borrow_lock:
            live = self._live_borrows.get(message.component, {})
            if live.get(page_id) != message.borrow_id:
                self.stale_releases += 1
                logger.warning(
                    "codec pool: stale %s ignored (component=%r page=%s "
                    "borrow=%s live=%s)",
                    what, message.component, page_id, message.borrow_id,
                    live.get(page_id),
                )
                return False
            del live[page_id]
            return True

    def release(self, message: PageMessage) -> None:
        """Release after a completed send; checks the used span first and
        wakes any acquire-waiters parked on this component's pool."""
        if not self._settle_borrow(message, "release"):
            return
        pool = self._pools[message.component]
        pool.check_overrun(message.grant, written_bytes=message.used_bytes)
        pool.release(message.grant)
        with self._release_cond:
            self._release_cond.notify_all()

    def discard(self, message: PageMessage) -> None:
        """Quarantine a failed message's page: it is NOT returned to the free
        list. A backend that kept writing after its cancel would corrupt a
        reused page, so a failed page is taken out of circulation instead.
        """
        if not self._settle_borrow(message, "discard"):
            return
        self._quarantine[message.grant.addrs[0]] = message
        # The grant stays held (not released) -> the page is never reused.

    def registration_region(self, component) -> tuple:
        return self._pools[component].registration_region()

    def page_bytes(self, component) -> int:
        return self._pools[component].config.page_bytes

    def page_count(self, component) -> int:
        return self._pools[component].config.page_count

    def free_pages(self, component) -> int:
        return len(self._pools[component]._free_stack)

    def close(self, timeout_s: float = 30.0) -> dict:
        """Close every component's pool and report any page still held.

        A pool whose pages are still held (transfer or export in flight) is
        NOT closed: its mapping and registration must stay valid until the
        accessor finishes, or shutdown would free memory in use. Such a
        component is reported with ``kept_open`` and closed by a later
        ``close()`` call once its pages come back.
        """
        report = {}
        for component, pool in self._pools.items():
            if component in self._closed:
                continue
            held = sorted(pool._held)
            free = pool.free_pages()
            total = pool.config.page_count
            report[component] = {
                "total": total, "free": free, "held": len(held),
                "held_pages": held,
            }
            if held:
                report[component]["kept_open"] = True
                continue
            try:
                pool.close()
                self._closed.add(component)
            except Exception as exc:  # noqa: BLE001
                report[component]["error"] = f"{type(exc).__name__}: {exc}"
        return report
