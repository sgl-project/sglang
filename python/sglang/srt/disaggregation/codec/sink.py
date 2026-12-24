"""Mooncake sink: register the pool, send packed pages async, release on completion.

One sink per P process owns one TransferEngine. At start it registers every
pool region once (not per page). Each message from the export worker becomes
one ``batch_transfer_async_write`` call; a poller thread tracks completion
and returns the page to the pool exactly once, even when completions arrive
out of order or a stale/duplicate callback fires.

- the export worker owns a page from acquire to send-complete;
- completion status comes from ``transfer_check_status`` (per handle);
  ``get_batch_transfer_status`` segfaults in the installed build and must
  not be called; only a finished message's own page is released;
- on failure the page is quarantined (``pools.discard``), not reused;
- ``close()`` drains completions, then unregisters regions; with transfers
  still in flight it keeps regions registered and the poller running, so a
  later close finishes the cleanup.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from typing import Optional, Sequence

from sglang.srt.disaggregation.codec.page_pool import CodecPagePools, PageMessage

logger = logging.getLogger(__name__)


class MooncakeSink:
    """Async Mooncake sink with completion-driven page release."""

    def __init__(
        self,
        pools: CodecPagePools,
        session_id: str,
        dst_addrs: Sequence[int],
        dst_lengths: Sequence[int],
        ib_device: str = "",
        hostname: str = "",
        poll_interval_s: float = 0.01,
        register_at_start: bool = True,
        metadata_server: str = "P2PHANDSHAKE",
        protocol: str = "rdma",
        session_ids_by_rank: Optional[dict] = None,
        session_ids_by_request: Optional[dict] = None,
        sync: bool = False,
    ):
        self._pools = pools
        self._session_id = session_id
        # dst_tp > 1: each decode rank owns its own Mooncake segment, so a
        # pack must be written with the session named by its dst_rank.
        self._session_ids = {
            int(rank): name
            for rank, name in (session_ids_by_rank or {}).items()
        }
        # Decode data-parallel replicas: one request is routed to one DP
        # replica, so the target Mooncake segment is keyed by request id.
        self._session_ids_by_request = {
            str(rid): sid for rid, sid in (session_ids_by_request or {}).items()
        }
        self._dst_addrs = list(dst_addrs)
        self._dst_lengths = list(dst_lengths)
        self._ib_device = ib_device
        self._hostname = hostname
        self._poll_interval = poll_interval_s
        # Registration-path engine: the decode segment lives in its metadata
        # server (MC_TCP_BIND_ADDRESS host), so name resolution needs that URL
        # and the matching transport protocol instead of P2PHANDSHAKE/rdma.
        self._metadata_server = metadata_server
        self._protocol = protocol

        self._engine = None
        self._registered_regions: list[tuple[int, int]] = []
        self._poller: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        # Serializes engine status queries; see _drain_completions.
        self._drain_lock = threading.Lock()
        # keyed by (mooncake handle, our monotonically increasing seq) so a
        # reused Mooncake handle cannot free another request's page
        self._inflight: dict[tuple[int, int], tuple[PageMessage, dict]] = {}
        self._next_seq = 1
        self._handle_collisions = 0
        self._messages_sent = 0
        self._bytes_sent = 0
        self._messages_failed = 0
        # Per-request receiver grants (request_id -> (addrs, lengths)); the
        # constructor grant is the fallback route until real grants attach.
        self._grants: dict = {}
        self._route_fallbacks = 0
        # Landed (successfully transferred) wire seqs per (request_id,
        # dst_rank), plus the highest contiguous one - the hook chunk-level
        # arrival notification (R6) and the slot credit ring hang on. A
        # failed/quarantined frame is never marked, so contiguity stalls at
        # it instead of skipping data.
        self._landed_seqs: dict = {}
        self._contiguous: dict = {}
        # Per-(request, dst_rank) pack accounting for request-level
        # completion: submitted at handoff, settled on success, failed on
        # quarantine. ``on_settle`` lets the native data plane conclude a
        # room once every planned pack has settled.
        self._submitted_counts: dict = {}
        self._settled_counts: dict = {}
        self._failed_counts: dict = {}
        self._on_settle = None
        # Staging uses one synchronous write per pack: Mooncake's
        # transfer_check_status segfaults on a handle the engine already
        # recycled, which async completion polling can hit under N-way
        # concurrency. The staging worker is serial anyway.
        self._sync = bool(sync)

        if register_at_start:
            self._register_all_regions()
        if not self._sync:
            self._start_poller()

    # ---- engine ----------------------------------------------------------
    def _engine_instance(self):
        if self._engine is None:
            import os
            import uuid

            from mooncake.engine import TransferEngine

            self._engine = TransferEngine()
            metadata_server = self._metadata_server
            protocol = self._protocol
            if metadata_server == "P2PHANDSHAKE":
                # P2P handshake: the local segment name IS the address peers
                # dial (host:rpc_port), so it must be a reachable host - a
                # unique per-process name would be parsed as a hostname and
                # die in DNS on the peer side.
                hostname = self._hostname
                if not hostname:
                    from sglang.srt.utils.network import get_local_ip_auto

                    hostname = get_local_ip_auto()
                name = hostname
                protocol = (
                    os.environ.get("MC_PROTOCOL")
                    or os.environ.get("MOONCAKE_PROTOCOL")
                    or protocol
                )
                if os.environ.get("MC_FORCE_TCP") == "1":
                    protocol = "tcp"
            else:
                # The metadata server keys one rpc_meta entry per segment name
                # and refuses duplicates, so a crashed/restarted process must
                # not re-register the same name (a run that did leaves every
                # transfer returning -1). Mirror the harness: one unique name
                # per process.
                hostname = self._hostname or self._session_id.split(":", 1)[0]
                name = f"{hostname}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
            logger.info(
                "Mooncake sink engine: name=%s metadata=%s protocol=%s "
                "ib_device=%s",
                name, metadata_server, protocol, self._ib_device or "-",
            )
            ret = self._engine.initialize(
                name, metadata_server, protocol, self._ib_device
            )
            if ret != 0:
                raise RuntimeError(f"Mooncake TransferEngine initialize failed: {ret}")
        return self._engine

    def _register_all_regions(self) -> None:
        engine = self._engine_instance()
        # Register every pool's whole region once. Peers write into pages
        # inside these regions via the grant addresses.
        for comp in self._pools.components():
            base, length = self._pools.registration_region(comp)
            ret = engine.register_memory(base, length)
            if ret != 0:
                raise RuntimeError(
                    f"Mooncake register_memory failed for {comp!r}: {ret}"
                )
            self._registered_regions.append((base, length))
        logger.info("Mooncake sink: registered %d pool regions",
                    len(self._registered_regions))

    # ---- poller ----------------------------------------------------------
    def _start_poller(self) -> None:
        if self._poller is not None:
            return
        self._poller = threading.Thread(
            target=self._poll_loop, name="codec-mooncake-poller", daemon=True
        )
        self._poller.start()

    def _poll_loop(self) -> None:
        while not self._stopping.is_set() or self._inflight:
            self._drain_completions()
            time.sleep(self._poll_interval)

    def _drain_completions(self) -> None:
        engine = self._engine
        if engine is None or not self._inflight:
            return
        # Status queries are single-threaded: transfer_check_status segfaults
        # on a handle the engine no longer knows, and a concurrent drain
        # could pop (finish) a handle between our snapshot and our query.
        # get_batch_transfer_status is not used: it segfaults on any input
        # in mooncake-transfer-engine-cuda13 0.3.13.post1.
        with self._drain_lock:
            with self._lock:
                entries = list(self._inflight.items())
            for (handle, seq), (message, _credential) in entries:
                try:
                    status = engine.transfer_check_status(handle)
                except Exception as exc:  # noqa: BLE001 - logged, keep page
                    logger.error("transfer status check failed: %s", exc)
                    continue
                if status == 0:                    # pending
                    continue
                with self._lock:
                    popped = self._inflight.pop((handle, seq), None)
                if popped is None:
                    # A stale/duplicate callback for an already-removed or
                    # reused handle: drop it, never release another page.
                    continue
                popped_message, _cred = popped
                if status < 0:
                    self._messages_failed += 1
                    logger.warning_once(
                        "codec sink: mooncake transfer failed (handle %s) -- "
                        "check the decode mooncake session/metadata server "
                        "and data port; the room fails via the completion path",
                        handle,
                    )
                    self._pools.discard(popped_message)
                    self._settle(popped_message, ok=False,
                                 reason="mooncake transfer failed")
                else:
                    self._pools.release(popped_message)
                    self._mark_landed(popped_message)
                    self._settle(popped_message, ok=True)

    def _await_handle_free(self, handle: int, timeout_s: float = 30.0) -> None:
        """Block until no inflight entry uses this Mooncake handle.

        Status is per handle, so accepting a second live transfer on it is
        unsafe; wait (drain) instead of racing.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                used = any(h == handle for (h, _seq) in self._inflight)
            if not used:
                return
            if time.monotonic() > deadline:
                self._handle_collisions += 1
                raise TimeoutError(
                    f"mooncake handle {handle} still in flight after {timeout_s}s"
                )
            self._drain_completions()
            time.sleep(self._poll_interval)

    # ---- routing ---------------------------------------------------------
    def attach_grant(self, request_id: str, dst_addrs: Sequence[int],
                     dst_lengths: Sequence[int]) -> None:
        """Register the receiver pages for one request. Each pack of this
        request consumes the next page FIFO - two packs never share a
        destination, so an empty queue is a hard error, not an overwrite."""
        if len(dst_addrs) != len(dst_lengths):
            raise ValueError("grant addrs/lengths mismatch")
        with self._lock:
            self._grants[request_id] = deque(zip(dst_addrs, dst_lengths))

    def detach_grant(self, request_id: str) -> None:
        with self._lock:
            self._grants.pop(request_id, None)

    def _mark_landed(self, message) -> None:
        """Record one successful transfer for contiguous-seq tracking. Only
        the (request_id, dst_rank, wire_seq) identity is read."""
        key = (message.request_id, int(message.dst_rank))
        seq = int(getattr(message, "wire_seq", -1))
        if seq < 0:
            return
        with self._lock:
            landed = self._landed_seqs.setdefault(key, set())
            landed.add(seq)
            top = self._contiguous.get(key, -1)
            while top + 1 in landed:
                top += 1
                landed.discard(top)
            self._contiguous[key] = top

    def contiguous_seq(self, request_id: str, dst_rank: int) -> int:
        """Highest wire seq s such that every seq 0..s of this
        (request, rank) landed successfully; -1 when none has."""
        with self._lock:
            return self._contiguous.get((request_id, int(dst_rank)), -1)

    def drop_request(self, request_id: str) -> None:
        """Forget per-request tracking state (sender.clear())."""
        with self._lock:
            for key in [k for k in self._landed_seqs if k[0] == request_id]:
                self._landed_seqs.pop(key, None)
                self._contiguous.pop(key, None)
            for table in (
                self._submitted_counts, self._settled_counts,
                self._failed_counts,
            ):
                for key in [k for k in table if k[0] == request_id]:
                    table.pop(key, None)

    def set_settle_callback(self, callback) -> None:
        """Called as callback(request_id, dst_rank, ok, reason) once per
        message settles (success or quarantine)."""
        self._on_settle = callback

    def _settle(self, message, ok: bool, reason=None) -> None:
        key = (message.request_id, int(message.dst_rank))
        with self._lock:
            table = self._settled_counts if ok else self._failed_counts
            table[key] = table.get(key, 0) + 1
            callback = self._on_settle
        if callback is not None:
            try:
                callback(message.request_id, int(message.dst_rank), ok, reason)
            except Exception:  # noqa: BLE001 - bookkeeping must not kill poller
                logger.exception("codec sink settle callback failed")

    def room_counts(self, request_id: str, dst_rank: int) -> dict:
        """(submitted, settled, failed) for one (request, rank)."""
        key = (request_id, int(dst_rank))
        with self._lock:
            return {
                "submitted": self._submitted_counts.get(key, 0),
                "settled": self._settled_counts.get(key, 0),
                "failed": self._failed_counts.get(key, 0),
            }

    def _route(self, message: PageMessage) -> tuple:
        with self._lock:
            # attach_grant keys the queue by the bare request id string.
            key = message.request_id
            pages = self._grants.get(key)
            if pages is not None:
                if not pages:
                    logger.warning_once(
                        "codec sink: receiver grant exhausted for %r -- "
                        "decode staging slots are not being freed fast "
                        "enough; raise the decode ring_slots/staging slot "
                        "count or reduce --chunked-prefill-size",
                        key,
                    )
                    raise RuntimeError(
                        f"codec sink: receiver grant exhausted for "
                        f"{key!r}"
                    )
                addr, length = pages.popleft()
                return [addr], [length]
        # No per-request grant attached yet: the fixed session grant is the
        # route. Counted so concurrent-request corruption is visible instead
        # of silent.
        self._route_fallbacks += 1
        return self._dst_addrs, self._dst_lengths

    # ---- sink interface --------------------------------------------------
    def __call__(self, message: PageMessage) -> None:
        """Submit one wire message for async transfer.

        The worker hands the message over; the sink owns it until the
        transfer reports completion (success -> release, failure ->
        quarantine). On any raise the sink has already settled the page
        (quarantined before submit, or registered inflight after submit), so
        the worker must not touch it again.
        """
        dst_addrs, dst_lengths = self._route(message)
        try:
            engine = self._engine_instance()
            descs = message.send_descriptor(dst_addrs, dst_lengths)
            srcs = [s for s, _, _ in descs]
            dsts = [d for _, d, _ in descs]
            lens = [n for _, _, n in descs]
            if self._sync:
                ret = engine.batch_transfer_sync_write(
                    self._session_for(message), srcs, dsts, lens
                )
                if ret != 0:
                    self._messages_failed += 1
                    self._pools.discard(message)
                    self._settle(message, ok=False,
                                 reason="mooncake transfer failed")
                    raise RuntimeError(
                        f"batch_transfer_sync_write failed: {ret}")
                with self._lock:
                    self._messages_sent += 1
                    self._bytes_sent += sum(lens)
                self._pools.release(message)
                self._mark_landed(message)
                self._settle(message, ok=True)
                return
            handle = engine.batch_transfer_async_write(
                self._session_for(message), srcs, dsts, lens
            )
        except Exception:
            # The engine never took the page: quarantine it ourselves.
            self._messages_failed += 1
            self._pools.discard(message)
            self._settle(message, ok=False, reason="mooncake submit failed")
            raise
        # Mooncake's transfer status is handle-scoped: two live transfers on
        # one handle are indistinguishable, so a reused handle must first
        # drain before we accept the new message.
        try:
            self._await_handle_free(handle)
        except TimeoutError:
            # The engine already owns the transfer; register it so the
            # poller eventually settles the page instead of leaking it.
            self._track(handle, message, lens)
            raise
        self._track(handle, message, lens)

    def _session_for(self, message) -> str:
        rid = getattr(message, "request_id", None)
        if rid is not None and str(rid) in self._session_ids_by_request:
            return self._session_ids_by_request[str(rid)]
        return self._session_ids.get(int(message.dst_rank), self._session_id)

    def register_request_session(self, request_id: str, session_id: str) -> None:
        """Route one request (decode data-parallel replica) to its segment."""
        with self._lock:
            self._session_ids_by_request[str(request_id)] = session_id

    def register_session(self, dst_rank: int, session_id: str) -> None:
        """Bind one decode rank to its Mooncake segment. The staging data
        plane discovers ranks incrementally (one TransferInfo per decode
        session), so sessions are registered as they arrive."""
        with self._lock:
            self._session_ids[int(dst_rank)] = session_id

    def _track(self, handle: int, message: PageMessage, lens: list) -> None:
        with self._lock:
            seq = self._next_seq
            self._next_seq += 1
            credential = {
                "seq": seq,
                "request_id": message.request_id,
                "epoch": message.epoch,
            }
            self._inflight[(handle, seq)] = (message, credential)
            key = (message.request_id, int(message.dst_rank))
            self._submitted_counts[key] = self._submitted_counts.get(key, 0) + 1
            self._messages_sent += 1
            self._bytes_sent += sum(lens)

    # ---- stats / lifecycle -----------------------------------------------
    def stats(self) -> dict:
        with self._lock:
            return {
                "messages_sent": self._messages_sent,
                "bytes_sent": self._bytes_sent,
                "messages_failed": self._messages_failed,
                "inflight": len(self._inflight),
                "handle_collisions": self._handle_collisions,
                "route_fallbacks": self._route_fallbacks,
            }

    def close(self, timeout_s: float = 30.0) -> dict:
        """Stop accepting, drain completions, unregister regions.

        Regions stay registered while transfers are still in flight:
        unregistering memory the NIC is writing would free it in use. The
        poller keeps running in that case so late completions still release
        their pages; a later close() finishes the cleanup. Returns a report.
        """
        self._stopping.set()
        deadline = time.monotonic() + timeout_s
        while self._inflight and time.monotonic() < deadline:
            self._drain_completions()
            if self._inflight:
                time.sleep(self._poll_interval)
        report = {"inflight_left": len(self._inflight),
                  "unregistered": 0, "kept_registered": 0}
        if self._inflight:
            logger.warning(
                "close: %d messages still in flight after %.1fs; regions stay "
                "registered until they complete",
                len(self._inflight), timeout_s,
            )
        elif self._poller is not None:
            self._poller.join(timeout_s)
            if not self._poller.is_alive():
                self._poller = None
        if self._engine is not None and self._registered_regions:
            if self._inflight:
                report["kept_registered"] = len(self._registered_regions)
            else:
                for base, length in self._registered_regions:
                    try:
                        # TransferEngine takes list[int] here as well.
                        ret = self._engine.batch_unregister_memory([base])
                        if ret != 0:
                            raise RuntimeError(f"ret={ret}")
                        report["unregistered"] += 1
                    except Exception as exc:  # noqa: BLE001
                        logger.error("unregister %x failed: %s", base, exc)
                        report["kept_registered"] += 1
                if report["kept_registered"] == 0:
                    self._registered_regions = []
        return report


class DumpSink:
    """Offline sink: write each packed envelope to disk instead of sending.

    Used when the H200 <-> decode network is unavailable: the P-side
    conversion runs unchanged, and every wire envelope is dumped with a
    JSONL manifest so the decode host can import the exact bytes locally.
    """

    def __init__(self, pools: CodecPagePools, dump_dir: str):
        self._pools = pools
        self._dir = dump_dir
        os.makedirs(dump_dir, exist_ok=True)
        self._manifest_path = os.path.join(dump_dir, "manifest.jsonl")
        self._lock = threading.Lock()
        self._messages_sent = 0
        self._bytes_sent = 0

    def attach_grant(self, request_id, dst_addrs, dst_lengths) -> None:
        # The dump does not need receiver addresses; the file order carries
        # all the information.
        return

    def set_settle_callback(self, callback) -> None:
        self._settle = callback

    def __call__(self, message: PageMessage) -> None:
        from sglang.srt.disaggregation.codec.pack import HEADER_SIZE, unpack_header

        raw = bytes(message.view[:message.used_bytes])
        desc, payload_bytes, payload_crc, flags = unpack_header(
            memoryview(raw[:HEADER_SIZE])
        )
        comp = int(desc.component)
        seq = int(desc.seq)
        name = f"room{int(desc.request_id)}_seq{seq:03d}_comp{comp:02d}.bin"
        path = os.path.join(self._dir, name)
        with open(path, "wb") as f:
            f.write(raw)
        entry = {
            "file": name,
            "room": int(desc.request_id),
            "seq": seq,
            "comp_id": comp,
            "layer_first": int(desc.layer_id),
            "layer_count": int(getattr(desc, "layer_count", 0)),
            "page_first": int(desc.page_first),
            "n_pages": int(desc.n_pages),
            "payload_bytes": int(payload_bytes),
            "flags": int(flags),
            "dst_rank": int(desc.dst_rank),
            "epoch": int(desc.epoch),
            "src_rank": int(desc.src_rank),
            "payload_crc32c": int(payload_crc),
            "payload_digest": int(message.payload_digest),
            "wire_bytes": len(raw),
        }
        with self._lock:
            with open(self._manifest_path, "a") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")
            self._messages_sent += 1
            self._bytes_sent += len(raw)
        logger.info("codec dump: %s (%d bytes)", name, len(raw))
        self._pools.release(message)

    def stats(self) -> dict:
        with self._lock:
            return {"messages_sent": self._messages_sent,
                    "bytes_sent": self._bytes_sent, "inflight": 0,
                    "route_fallbacks": 0}

    def close(self, timeout_s: float = 30.0) -> dict:
        return {"inflight_left": 0, "unregistered": 0,
                "kept_registered": 0}
