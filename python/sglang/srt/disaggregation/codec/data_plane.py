"""Codec staging data plane: the per-rank grant/submit/completion state.

``CodecStagingDataPlane`` maps a stock staging grant (STAGING_RSP offset/end)
to sequential codec pack addresses, starts the Mooncake sink on first use and
drives chunk completion from the sink's settle callback. ``codec/backend.py``
holds the ``get_kv_class``-visible manager/sender.
"""

from __future__ import annotations

import logging
import os
import threading

from sglang.srt.disaggregation.codec.pack import HEADER_SIZE
from sglang.srt.disaggregation.codec.service import CodecService
from sglang.srt.disaggregation.codec.sink import MooncakeSink
from sglang.srt.utils.network import get_local_ip_auto

logger = logging.getLogger(__name__)


class CodecStagingDataPlane:
    """Staging-control codec plane: stock allocator/CHUNK_READY/watermark,
    codec writes the frames directly into the granted decode staging range.

    The grant is one
    contiguous staging range per chunk, handed out by STAGING_RSP. Each pack
    is placed sequentially inside that range; the stock staging worker then
    sends CHUNK_READY after this class confirms every pack landed.
    """

    def __init__(self, manager, service: CodecService):
        self._mgr = manager
        self.service = service
        self._sink = None
        self._session = None
        self._chunks: dict = {}
        self._lock = threading.Lock()

    def clear_request(self, room: int) -> None:
        with self._lock:
            prefix = f"{int(room)}:"
            for key in [k for k in self._chunks if k.startswith(prefix)]:
                self._chunks.pop(key, None)
        self.service.clear_request(str(room))

    def cancel(self, req_pool_idx: int) -> dict:
        return self.service.cancel_request(req_pool_idx)

    def _ensure_sink(self, session: str, dst_rank: int) -> bool:
        with self._lock:
            if self._sink is None:
                # Default P2P handshake: the session is the decode engine's
                # dialable address (host:rpc_port), no metadata server needed.
                # Setting SGLANG_PD_CODEC_METADATA_SERVER switches back to
                # resolving a named segment through that server.
                metadata_server = (
                    os.environ.get("SGLANG_PD_CODEC_METADATA_SERVER")
                    or "P2PHANDSHAKE"
                )
                protocol = os.environ.get("MOONCAKE_PROTOCOL", "rdma")
                sink = MooncakeSink(
                    self.service.pools,
                    session_id=session,
                    dst_addrs=[0],
                    dst_lengths=[0],
                    ib_device=getattr(self._mgr.kv_args, "ib_device", "") or "",
                    hostname=get_local_ip_auto(),
                    metadata_server=metadata_server,
                    protocol=protocol,
                    sync=True,
                )
                logger.info(
                    "codec staging sink: session=%s metadata=%s protocol=%s",
                    session, metadata_server, protocol,
                )
                sink.set_settle_callback(self._on_settle)
                self.service.start(sink)
                self._sink = sink
            # Each decode rank owns its own segment; register it as its
            # TransferInfo is first seen so packs route by dst_rank.
            self._sink.register_session(dst_rank, session)
            return True

    @staticmethod
    def _grant_plan(dst_addr: int, capacity: int, packs) -> tuple:
        """Sequential (addr, len) grants for one chunk's packs."""
        addrs, lengths, off = [], [], 0
        for msg in packs:
            used = HEADER_SIZE + int(msg.payload_bytes)
            if used > capacity - off:
                return None
            addrs.append(dst_addr + off)
            lengths.append(used)
            off += used
        return addrs, lengths

    def submit_staging(
        self,
        *,
        room: int,
        req_pool_idx: int,
        chunk_idx: int,
        chunk_start: int,
        chunk_end: int,
        last_chunk: bool,
        dst_addr: int,
        dst_capacity: int,
        dst_rank: int,
        session: str,
        src_rank: int = 0,
        timeout_s: float = 1800.0,
    ) -> bool:
        if not self._ensure_sink(session, dst_rank):
            return False
        chunk_key = f"{int(room)}:{int(chunk_idx)}:{int(dst_rank)}"
        event = threading.Event()
        state = {"remaining": None, "failed": False, "reason": None,
                 "event": event}
        with self._lock:
            self._chunks[chunk_key] = state

        def on_planned(packs_by_rank):
            packs = packs_by_rank.get(int(dst_rank))
            if not packs:
                packs = [m for group in packs_by_rank.values() for m in group]
            plan = self._grant_plan(dst_addr, dst_capacity, packs)
            if plan is None:
                state["failed"] = True
                state["reason"] = "codec chunk exceeds the staging range"
                state["remaining"] = 0
                event.set()
                return False
            addrs, lengths = plan
            self._sink.attach_grant(chunk_key, addrs, lengths)
            state["remaining"] = len(addrs)
            return True

        ok = self.service.submit_chunk(
            request_id=chunk_key,
            chunk_start=chunk_start,
            chunk_end=chunk_end,
            last_chunk=last_chunk,
            req_pool_idx=req_pool_idx,
            src_rank=src_rank,
            room=room,
            on_planned=on_planned,
            dst_rank_filter=dst_rank,
        )
        if not ok:
            with self._lock:
                self._chunks.pop(chunk_key, None)
            return False
        event.wait(timeout_s)
        with self._lock:
            failed = state["failed"] or state["remaining"] not in (0,)
            reason = state["reason"]
            self._chunks.pop(chunk_key, None)
        if failed:
            logger.warning("codec staging chunk failed room=%s chunk=%s: %s",
                           room, chunk_idx, reason)
            return False
        return True

    def _on_settle(self, request_id: str, dst_rank: int, ok: bool,
                   reason=None) -> None:
        with self._lock:
            state = self._chunks.get(request_id)
            if state is None:
                return
            if not ok:
                state["failed"] = True
                state["reason"] = reason or "mooncake transfer failed"
            if state["remaining"] is not None:
                state["remaining"] -= 1
                if state["remaining"] <= 0:
                    state["event"].set()
