from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
import uuid
from queue import Full, Queue
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec
import numpy as np
import numpy.typing as npt
import zmq

from sglang.srt.disaggregation.base.conn import (
    KV_CANARY_STATE_TYPES,
    KVArgs,
    KVPoll,
    StateType,
)
from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.dcp.plan import build_dcp_token_transfer_plan
from sglang.srt.disaggregation.common.header import has_wire_header
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AckTarget,
    AuxData,
    Inbound,
    KvStatus,
    WireAuxData,
    WireRegister,
    WireTransfer,
)
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.common.utils import (
    AuxDataCodec,
    FastQueue,
    TransferKVChunk,
    group_concurrent_contiguous,
    run_on_device,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mori.buffers import (
    BufferKeys,
    BufferKind,
    MoriBufferKey,
    copy_ranges,
)
from sglang.srt.disaggregation.mori.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mori.transport import (
    MoriHandle,
    MoriRemoteBuffers,
    MoriTransport,
)
from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy
from sglang.srt.disaggregation.mori.wire import v1 as mori_v1
from sglang.srt.disaggregation.mori.wire import v2 as mori_v2
from sglang.srt.disaggregation.mori.wire.legacy import (
    DecodeInbound,
    PrefillInbound,
)
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.transport.base import Copy, Status
from sglang.srt.disaggregation.utils import (
    align_state_indices,
    build_transfer_entry_pairs,
    compute_mamba_state_slice_byte_blocks,
    is_elided_entry,
    resolve_dcp_dst_entry_indices,
    should_send_replicated_state,
)
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_gfx95_supported
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

logger = logging.getLogger(__name__)

# State types handled by _send_swa_dsa_state. Mamba has its own sender.
_SWA_DSA_STATE_TYPES = frozenset(
    {
        StateType.SWA,
        StateType.DSA,
        StateType.QSA_PENDING,
        StateType.QSA_COMPRESSED,
        StateType.SWA_RING,
        StateType.DSV4_REQUEST_STATE,
        StateType.MINIMAX_INDEX_K,
        StateType.MINIMAX_DENSE_KV,
        *KV_CANARY_STATE_TYPES,
    }
)


def _normalize_state_indices_per_component(
    state_indices: Optional[List],
) -> Optional[List[Optional[npt.NDArray[np.int32]]]]:
    if state_indices is None:
        return None
    out: List[Optional[npt.NDArray[np.int32]]] = []
    for entry in state_indices:
        if entry is None:
            out.append(None)
        else:
            out.append(np.asarray(entry, dtype=np.int32).ravel())
    return out


@dataclasses.dataclass
class TPSliceConfig:
    page_size: int
    src_item_len: int
    dst_item_len: int
    bytes_per_token_src: int
    bytes_per_token_dst: int
    src_head_slice_offset: int
    dst_head_slice_offset: int
    heads_bytes_per_token_to_send: int


@dataclasses.dataclass(frozen=True)
class GroupedIndexPlan:
    src_starts: List[int]
    dst_starts: List[int]
    counts: List[int]

    @classmethod
    def from_groups(
        cls, src_groups: List[List[int]], dst_groups: List[List[int]]
    ) -> GroupedIndexPlan:
        if len(src_groups) != len(dst_groups):
            raise ValueError("Source and destination groups must have the same length")
        return cls(
            src_starts=[int(group[0]) for group in src_groups],
            dst_starts=[int(group[0]) for group in dst_groups],
            counts=[len(group) for group in src_groups],
        )

    @classmethod
    def from_indices(
        cls,
        src_indices: npt.NDArray[np.int64],
        dst_indices: npt.NDArray[np.int64],
    ) -> GroupedIndexPlan:
        if src_indices.size != dst_indices.size:
            raise ValueError("Source and destination indices must have the same length")
        if src_indices.size == 0:
            return cls([], [], [])
        breaks = (
            np.flatnonzero((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))
            + 1
        )
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [src_indices.size]))
        return cls(
            src_starts=src_indices[starts].tolist(),
            dst_starts=dst_indices[starts].tolist(),
            counts=(ends - starts).tolist(),
        )

    def materialize(self, item_len: int) -> npt.NDArray[np.uint64]:
        return copy_ranges(
            (src * item_len, dst * item_len, count * item_len)
            for src, dst, count in zip(self.src_starts, self.dst_starts, self.counts)
        )


@dataclasses.dataclass(frozen=True)
class TransferTarget:
    info: TransferInfo
    peer_info: KVArgsRegisterInfo


class PeerBuffers(msgspec.Struct, frozen=True):
    """A decode peer as imported from its registration: the transport's handle
    and the keys of its buffers."""

    remote: MoriRemoteBuffers
    keys: BufferKeys


class _MoriTransferSubmissionError(RuntimeError):
    def __init__(self, message: str, statuses: List[MoriHandle]):
        super().__init__(message)
        self.statuses = statuses


class _SubmissionLocal(threading.local):
    """Per-thread sink for statuses issued by a submission still in progress.

    `statuses` is None outside a tracked submission, so a leaf that records
    into it is a no-op on threads that are not submitting.
    """

    statuses: Optional[List[MoriHandle]] = None


class MoriKVManager(CommonKVManager):
    # Implements teardown() below, so runtime PD role switching is supported.
    supports_role_switch = True
    # The ABORT ack is held until the transfer worker or drainer quiesces the room.
    supports_deferred_decode_kv_release = True

    # The bootstrap socket carries several message kinds, so the status message
    # is tagged. Mori has always shipped the failure reason with it.
    kv_status_msg_tag = mori_legacy.GUARD
    kv_status_msg_carries_reason = True
    supported_versions = {0: (0, 0), 1: (1, 2)}
    wire_bodies = {**mori_v1.BODIES, **mori_v2.BODIES}

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.init_engine()
        self._local_keys = BufferKeys.for_buffers(
            self.kv_args.kv_data_ptrs,
            self.kv_args.aux_data_ptrs,
            self.kv_args.state_data_ptrs,
        )
        # Prefill only: decode peers by engine key.
        self._peers: Dict[str, PeerBuffers] = {}
        # Prefill control thread only: the engine key each decode rank (host, port)
        # registered in hv1, whose messages name the rank by that address.
        self._peer_engines: Dict[Tuple[str, int], str] = {}
        self.transfer_lock = threading.Lock()
        self._submission_local = _SubmissionLocal()
        self._packing_enabled = envs.SGLANG_MORI_KV_PACKING.get()
        self._packed_local = threading.local()
        self._packed_senders = []
        self._packed_senders_lock = threading.Lock()
        self._quarantined_transfer_drains = []
        self._zmq_ctx = zmq.Context()
        # Set by teardown() to make worker threads exit (PoC: P<->D role switch).
        self._stopped = False
        self._worker_threads: List[threading.Thread] = []
        self._send_aux_rdma = envs.SGLANG_MORI_SEND_AUX_RDMA.get()
        self._register_local_buffers()
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._num_shards = max(1, envs.SGLANG_MORI_TRANSFER_SHARDS.get())
            self._transfer_queues: List[FastQueue] = [
                FastQueue() for _ in range(self._num_shards)
            ]
            self._wait_poll_ms = envs.SGLANG_MORI_WAIT_POLL_MS.get()
            self._transfer_timeout_ms = envs.SGLANG_MORI_TRANSFER_TIMEOUT_MS.get()
            self._abort_ack_lock = threading.Lock()
            if self.enable_deferred_decode_kv_release:
                self._drain_queue: Queue[
                    Optional[Tuple[TransferKVChunk, List[MoriHandle]]]
                ] = Queue(maxsize=self._num_shards)
            for shard, queue in enumerate(self._transfer_queues):
                # Track the thread so teardown() can join it: otherwise every
                # P->D->P flip that re-enters PREFILL leaks _num_shards threads
                # (each parked forever in FastQueue.get()).
                # Bind to this rank's device: _transfer_worker makes device calls
                # (wait_event.synchronize()) that would otherwise use device 0.
                t = threading.Thread(
                    target=run_on_device,
                    args=(self.kv_args.gpu_id, self._transfer_worker, queue),
                    daemon=True,
                    name=(
                        f"mori-xfer-dp{self.system_dp_rank}-"
                        f"tp{self.attn_tp_rank}-s{shard}"
                    ),
                )
                t.start()
                self._worker_threads.append(t)
                if self.enable_deferred_decode_kv_release:
                    t = threading.Thread(
                        target=self._drain_worker,
                        daemon=True,
                        name=(
                            f"mori-drain-dp{self.system_dp_rank}-"
                            f"tp{self.attn_tp_rank}-s{shard}"
                        ),
                    )
                    t.start()
                    self._worker_threads.append(t)
            self._start_bootstrap_thread()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self._start_decode_thread()
            self._start_heartbeat_checker_thread()

    def init_engine(self) -> None:
        self.local_ip = get_local_ip_auto()
        engine_key = (
            f"io-{self.disaggregation_mode.value}-"
            f"dp{self.system_dp_rank}-tp{self.attn_tp_rank}-"
            f"pid{os.getpid()}-{self.local_ip}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        self.transport = MoriTransport.create(
            engine_key=engine_key,
            host=self.local_ip,
            ib_device=self.kv_args.ib_device,
            init_timeout_s=envs.SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT.get(),
        )

    def _register_local_buffers(self) -> None:
        keyed_ptrs = self._local_keys.pair(
            self.kv_args.kv_data_ptrs,
            self.kv_args.aux_data_ptrs,
            self.kv_args.state_data_ptrs,
        )
        lens = dict(
            self._local_keys.pair(
                self.kv_args.kv_data_lens,
                self.kv_args.aux_data_lens,
                self.kv_args.state_data_lens,
            )
        )
        for key, ptr in keyed_ptrs:
            if lens[key] == 0 and key.kind != BufferKind.STATE:
                # Only a state buffer may be empty: peers accept a None slot only in
                # the state list of the registration message.
                raise ValueError(f"MoRI cannot register a zero-length buffer {key!r}")
            self.transport.register(
                key=key,
                ptr=ptr,
                length=lens[key],
                device=-1 if key.kind == BufferKind.AUX else self.kv_args.gpu_id,
            )

    def _transfer_worker(self, queue: FastQueue) -> None:
        while True:
            kv_chunk = queue.get()
            # teardown() pushes a None sentinel to unblock get() and stop the
            # worker: FastQueue.get() blocks indefinitely, so checking _stopped
            # alone can never wake a parked worker during a role switch.
            if kv_chunk is None:
                break
            self._mark_transfer_started(kv_chunk)
            try:
                is_quiescent = self._process_transfer_chunk(kv_chunk)
            except _MoriTransferSubmissionError as exc:
                logger.exception(
                    "Mori transfer submission failed for room %s",
                    kv_chunk.room,
                )
                self._handle_submission_failure(kv_chunk, exc)
                continue
            except Exception as exc:
                failure_reason = f"transfer worker raised: {exc!r}"
                try:
                    logger.exception(
                        "Mori transfer worker failed for room %s",
                        kv_chunk.room,
                    )
                except Exception:
                    pass
                try:
                    self.conclude_failure(
                        bootstrap_room=kv_chunk.room, failure_reason=failure_reason
                    )
                except Exception:
                    try:
                        logger.exception(
                            "Mori transfer worker failover failed for room %s",
                            kv_chunk.room,
                        )
                    except Exception:
                        pass
                self._mark_transfer_quiescent(kv_chunk)
                continue

            if is_quiescent:
                self._mark_transfer_quiescent(kv_chunk)

    def _handle_submission_failure(
        self, kv_chunk: TransferKVChunk, exc: _MoriTransferSubmissionError
    ) -> None:
        failure_reason = str(exc)
        if exc.statuses:
            self._enqueue_transfer_drain(kv_chunk, exc.statuses, failure_reason)
            return
        self._mark_transfer_quiescent(kv_chunk)
        self.conclude_failure(
            bootstrap_room=kv_chunk.room, failure_reason=failure_reason
        )

    def _mark_transfer_started(self, kv_chunk: TransferKVChunk) -> None:
        if not self.enable_deferred_decode_kv_release:
            return
        with self._abort_ack_lock:
            self._add_staging_outstanding(kv_chunk.room, 1)

    def _mark_transfer_quiescent(self, kv_chunk: TransferKVChunk) -> None:
        if not self.enable_deferred_decode_kv_release:
            return

        room = kv_chunk.room
        targets = None
        with self._abort_ack_lock:
            if self._add_staging_outstanding(room, -1) <= 0:
                self._pop_staging_outstanding(room)
                if room not in self._deferred_ack_poisoned_rooms:
                    targets = self._deferred_ack_targets.pop(room, None)
        self._send_abort_acks(room, targets)

    def _poison_failed_transfer(self, room: int, statuses: List[MoriHandle]) -> None:
        # FAILED makes no claim on what the write still puts into the decode's
        # pages, so the room never acks and decode falls back to its timeout.
        if (
            self.enable_deferred_decode_kv_release
            and self.transport.status_all(statuses).status is Status.FAILED
        ):
            with self._abort_ack_lock:
                self.poison_deferred_ack_room(room)

    def _process_transfer_chunk(self, kv_chunk: TransferKVChunk) -> bool:
        room = kv_chunk.room
        if self._should_skip_transfer(room):
            return True

        if kv_chunk.wait_event is not None:
            kv_chunk.wait_event.synchronize()

        if self._should_skip_transfer(room):
            return True

        statuses = self._submit_transfer_chunk(kv_chunk)

        if self._should_skip_transfer(room):
            if not self.enable_deferred_decode_kv_release:
                return True
            # Aborted after submit: the writes must still quiesce before the ACK,
            # but that wait belongs to the drainer, not this shard worker.
            self._enqueue_transfer_drain(kv_chunk, statuses, None)
            return False

        failure_reason, is_quiescent = self._wait_for_chunk_completion(
            kv_chunk, statuses
        )
        if not is_quiescent:
            # The drainer now owns the decrement.
            return False
        self._poison_failed_transfer(room, statuses)
        if self._should_skip_transfer(room):
            return True
        if failure_reason is not None:
            self.conclude_failure(bootstrap_room=room, failure_reason=failure_reason)
            return True

        if kv_chunk.is_last_chunk:
            # conclude_transfer downgrades to Failed when a failure was recorded
            # while this chunk was in flight, and applies the same status locally
            # and on the wire.
            self.conclude_transfer(bootstrap_room=room, status=KVPoll.Success)
        return True

    def _wait_for_chunk_completion(
        self, kv_chunk: TransferKVChunk, statuses: List[MoriHandle]
    ) -> Tuple[Optional[str], bool]:
        try:
            failure_reason = self._wait_transfer_completion(statuses)
            is_quiescent = not self.enable_deferred_decode_kv_release or not any(
                self.transport.status(handle).status is Status.PENDING
                for handle in statuses
            )
        except Exception as exc:
            if not self.enable_deferred_decode_kv_release:
                raise
            failure_reason = f"Transfer completion failed: {exc!r}"
            is_quiescent = False

        if not is_quiescent:
            self._enqueue_transfer_drain(kv_chunk, statuses, failure_reason)
        return failure_reason, is_quiescent

    def _submit_transfer_chunk(self, kv_chunk: TransferKVChunk) -> List[MoriHandle]:
        if not self.enable_deferred_decode_kv_release:
            return self._submit_kv_transfer(
                kv_chunk.room,
                kv_chunk.prefill_kv_indices,
                kv_chunk.index_slice,
                kv_chunk.is_last_chunk,
                aux_index=kv_chunk.prefill_aux_index,
                state_indices=kv_chunk.state_indices,
                num_kv_tokens=kv_chunk.num_kv_tokens,
            )

        self._submission_local.statuses = []
        try:
            return self._submit_kv_transfer(
                kv_chunk.room,
                kv_chunk.prefill_kv_indices,
                kv_chunk.index_slice,
                kv_chunk.is_last_chunk,
                aux_index=kv_chunk.prefill_aux_index,
                state_indices=kv_chunk.state_indices,
                num_kv_tokens=kv_chunk.num_kv_tokens,
            )
        except Exception as exc:
            raise _MoriTransferSubmissionError(
                f"Transfer submission failed: {exc}",
                list(self._submission_local.statuses),
            ) from exc
        finally:
            self._submission_local.statuses = None

    def _enqueue_transfer_drain(
        self,
        kv_chunk: TransferKVChunk,
        statuses: List[MoriHandle],
        failure_reason: Optional[str],
    ) -> None:
        # Conclude before the handoff so decode hears now and later chunks skip;
        # only the ACK waits for the drain.
        if failure_reason is not None:
            self.conclude_failure(
                bootstrap_room=kv_chunk.room, failure_reason=failure_reason
            )
        self._drain_queue.put((kv_chunk, statuses))

    def _drain_worker(self) -> None:
        while True:
            item = self._drain_queue.get()
            # teardown() pushes a None sentinel, as for the transfer workers.
            if item is None:
                break
            kv_chunk, statuses = item
            if any(
                getattr(status, "untracked_submission", False) is True
                for status in statuses
            ):
                # No status can prove these writes drained. Keep the room's
                # outstanding hold and never ACK it, but do not retry/log at
                # polling frequency forever or starve unrelated rooms.
                self._quarantined_transfer_drains.append((kv_chunk, statuses))
                logger.error(
                    "Quarantining MoRI room %s after an untracked packed submission; "
                    "remote KV release requires transport recovery",
                    kv_chunk.room,
                )
                continue
            while True:
                try:
                    self._drain_transfer_statuses(kv_chunk, statuses)
                    break
                except Exception:
                    logger.exception(
                        "Mori transfer drainer failed for room %s; retrying",
                        kv_chunk.room,
                    )
                    time.sleep(max(self._wait_poll_ms, 1) / 1000)

    def _drain_transfer_statuses(
        self, kv_chunk: TransferKVChunk, statuses: List[MoriHandle]
    ) -> None:
        self.transport.wait(statuses)
        self._poison_failed_transfer(kv_chunk.room, statuses)
        self._mark_transfer_quiescent(kv_chunk)

    def _should_skip_transfer(self, room: int) -> bool:
        # Single read: clear() may pop the room concurrently.
        status = self.request_status.get(room)
        if status is None or status == KVPoll.Failed:
            logger.debug(
                "Skipping chunk for room %s because it has already failed or been aborted",
                room,
            )
            return True
        return False

    def _wait_transfer_completion(self, statuses: List[MoriHandle]) -> Optional[str]:
        if not statuses:
            return None

        start = time.perf_counter()
        sla_ms = self._transfer_timeout_ms

        while True:
            result = self.transport.wait_all(statuses, timeout_ms=self._wait_poll_ms)
            if result.status is not Status.PENDING:
                if result.status is Status.DONE:
                    return None
                return result.reason
            if sla_ms > 0 and (time.perf_counter() - start) * 1000 >= sla_ms:
                return f"KV transfer exceeded SLA {sla_ms}ms"

    def prepare_send_state_indices(
        self, state_indices: Optional[List]
    ) -> Optional[List]:
        if self._should_skip_cp_replicated_state_transfer():
            return None
        return _normalize_state_indices_per_component(state_indices)

    def add_transfer_request(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last_chunk: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        *,
        wait_event: Optional[object] = None,
        indices_event: Optional[object] = None,
        trace_ctx=None,
    ) -> None:
        assert self.disaggregation_mode == DisaggregationMode.PREFILL
        assert not is_last_chunk or (is_last_chunk and aux_index is not None)

        if (
            bootstrap_room not in self.request_status
            or self.check_status(bootstrap_room) == KVPoll.Failed
        ):
            logger.debug(
                "Request with bootstrap_room=%s already failed", bootstrap_room
            )
            return

        if bootstrap_room not in self.transfer_infos:
            return

        shard_idx = bootstrap_room % self._num_shards
        self._transfer_queues[shard_idx].put(
            TransferKVChunk(
                room=bootstrap_room,
                prefill_kv_indices=kv_indices,
                index_slice=index_slice,
                is_last_chunk=is_last_chunk,
                prefill_aux_index=aux_index,
                state_indices=state_indices,
                num_kv_tokens=num_kv_tokens,
                wait_event=wait_event,
            )
        )

    def _on_transfer(self, transfer_info: TransferInfo) -> None:
        with self.transfer_lock:
            with self._status_lock:
                # Accept metadata when room is not yet created (None) or
                # in Bootstrapping. Reject for active/terminal states where
                # the worker may already be using transfer_infos.
                # None is allowed because metadata can arrive from decode
                # before the prefill scheduler creates the MoriKVSender.
                current = self.request_status.get(transfer_info.room)
                if current is not None and current != KVPoll.Bootstrapping:
                    logger.debug(
                        "Ignoring stale transfer info for room %s (status=%s)",
                        transfer_info.room,
                        current,
                    )
                    return
                chosen_prefix_len = self._record_transfer_info_locked(
                    transfer_info.room,
                    transfer_info.engine_key,
                    transfer_info,
                    transfer_info.required_dst_info_num,
                )
                if chosen_prefix_len is None:
                    return
                num_infos = len(self.transfer_infos[transfer_info.room])

            # 0 means "no prefix hit", which is the same as "feature off".
            if chosen_prefix_len > 0:
                # Surface incremental KV transfer at INFO so it's
                # visible without bumping the global log level.
                logger.info(
                    "MoriKV incremental: room=%s prefix_len=%s peers=%s",
                    transfer_info.room,
                    chosen_prefix_len,
                    num_infos,
                )
            else:
                logger.debug(
                    "Bootstrap room %s got enough transfer info (%s), "
                    "decode_prefix_len=0",
                    transfer_info.room,
                    num_infos,
                )

    def _on_abort_notification(self, notification: AbortNotification) -> None:
        """Handle ABORT and defer its ACK until this rank's writes drain."""
        bootstrap_room = notification.room

        with self.transfer_lock:
            current = self.request_status.get(bootstrap_room)
            room_active = current is not None and current != KVPoll.Success
            if room_active and current != KVPoll.Failed:
                self.update_status(bootstrap_room, KVPoll.Failed)

        if room_active:
            logger.debug("Room %s marked Failed via ABORT from decode", bootstrap_room)
        else:
            logger.debug(
                "ABORT for room %s is already complete or not tracked",
                bootstrap_room,
            )

        self._arm_abort_ack(bootstrap_room, notification)

    def _arm_abort_ack(
        self,
        bootstrap_room: int,
        notification: AbortNotification,
    ) -> None:
        if not self.enable_deferred_decode_kv_release:
            return
        ack_target: Optional[AckTarget] = notification.deferred_ack_target()
        if ack_target is None:
            return

        with self._abort_ack_lock:
            if bootstrap_room in self._deferred_ack_poisoned_rooms:
                return
            if self._staging_outstanding.get(bootstrap_room, 0) > 0:
                self.register_deferred_ack_target(bootstrap_room, ack_target)
                return
        self._send_abort_ack(bootstrap_room, ack_target)

    def _serve_control_messages(self, recv, parse, handle) -> None:
        """Overrides CommonKVManager: log handler errors and keep serving,
        since _add_remote_peer rejects incompatible peers by raising."""
        while not self._stopped:
            try:
                msg = recv()
                if msg is None:
                    continue
                try:
                    parsed = parse(msg)
                except ValueError as e:
                    # WireError, msgspec.DecodeError, and the UnicodeDecodeError
                    # msgspec before 0.23 raises for a str field that is not UTF-8.
                    logger.error("Dropping a PD control message: %s", e)
                    continue
                if parsed is not None:
                    handle(parsed)
            except Exception:
                if self._stopped:
                    break
                logger.exception("Failed to handle a PD control message")

    def _parse_prefill_inbound(self, msg: List[bytes]) -> Optional[PrefillInbound]:
        """A message to this prefill rank, as the handlers take it; None or
        ValueError when it is to be dropped. Notes the version the sending
        decode rank speaks, which replies to it use."""
        if not msg or not has_wire_header(msg[0]):
            body = mori_legacy.parse_to_prefill(msg)
            self._note_sender_wire_version(body, LEGACY_WIRE)
            return body
        inbound = self.wire_codec.decode(msg)
        self._note_sender_wire_version(inbound.body, inbound.version)
        return self._from_versioned_to_prefill(inbound)

    def _note_sender_wire_version(self, body, version: WireVersion) -> None:
        if isinstance(body, (WireRegister, WireTransfer)):
            self.note_peer_wire_version(host=body.host, port=body.port, version=version)
        elif isinstance(body, (KVArgsRegisterInfo, TransferInfo)):
            self.note_peer_wire_version(
                host=body.endpoint, port=body.dst_port, version=version
            )
        elif isinstance(body, AbortNotification):
            # An ABORT can precede the decode rank's REGISTER.
            if body.decode_ip is not None and body.decode_port is not None:
                self.note_peer_wire_version(
                    host=body.decode_ip, port=body.decode_port, version=version
                )

    def _from_versioned_to_prefill(self, inbound: Inbound) -> Optional[PrefillInbound]:
        """An hv1 message to this prefill rank as its legacy parse would give
        it; a decode rank's address stands in for its engine key."""
        body = inbound.body
        if isinstance(body, WireRegister):
            if inbound.version.transport_ver == mori_v2.TRANSPORT_VER:
                return mori_v2.parse_register(inbound)
            return mori_v1.parse_register(inbound)
        if isinstance(body, WireTransfer):
            engine_key = self._peer_engines.get((body.host, body.port))
            if engine_key is None:
                self.drop_from_unregistered(body)
                return None
            return mori_v1.parse_transfer(inbound, engine_key=engine_key)
        return body

    def _on_prefill_inbound(self, body: PrefillInbound) -> None:
        if isinstance(body, AbortNotification):
            self._on_abort_notification(body)
        elif isinstance(body, KVArgsRegisterInfo):
            self._add_remote_peer(body)
            addr = (body.endpoint, body.dst_port)
            if (
                self.peer_wire_version(
                    host=body.endpoint, port=body.dst_port
                ).header_ver
                > 0
            ):
                self._peer_engines[addr] = body.engine_key
            else:
                self._peer_engines.pop(addr, None)
        elif isinstance(body, TransferInfo):
            self._on_transfer(body)
        else:
            logger.error(
                "Dropping unexpected %s on a prefill rank", type(body).__name__
            )

    def _parse_decode_inbound(self, msg: List[bytes]) -> Optional[DecodeInbound]:
        """A message to this decode rank, as the handlers take it; None or
        ValueError when it is to be dropped."""
        if msg and has_wire_header(msg[0]):
            return self._from_versioned_to_decode(self.wire_codec.decode(msg))
        return mori_legacy.parse_to_decode(
            msg,
            accept_abort_ack=self.enable_deferred_decode_kv_release,
            parse_kv_status=self.parse_legacy_kv_status,
        )

    def _from_versioned_to_decode(self, inbound: Inbound) -> Optional[DecodeInbound]:
        """An hv1 message to this decode rank as its legacy parse would give it."""
        if isinstance(inbound.body, WireAuxData):
            return mori_v1.parse_aux_data(inbound)
        return inbound.body

    def _on_decode_inbound(self, body: DecodeInbound) -> None:
        if isinstance(body, AuxData):
            self._on_aux_data(body)
        elif isinstance(body, AbortAck):
            self.on_abort_ack(body)
        elif isinstance(body, KvStatus):
            self.apply_kv_status(body)
        else:
            logger.error("Dropping unexpected %s on a decode rank", type(body).__name__)

    def _start_bootstrap_thread(self) -> None:
        t = threading.Thread(
            target=self._serve_control_messages,
            args=(
                self._make_worker_recv(self.server_socket),
                self._parse_prefill_inbound,
                self._on_prefill_inbound,
            ),
            daemon=True,
        )
        t.start()
        self._worker_threads.append(t)

    def _start_decode_thread(self) -> None:
        t = threading.Thread(
            target=self._serve_control_messages,
            args=(
                self._make_worker_recv(self.server_socket),
                self._parse_decode_inbound,
                self._on_decode_inbound,
            ),
            daemon=True,
        )
        t.start()
        self._worker_threads.append(t)

    def teardown(self) -> None:
        """Stop worker threads and release transport resources so this
        KVManager can be discarded during a P<->D role switch.

        The KV cache pool memory is owned by the scheduler and is NOT freed
        here; only mori-side registrations / sockets / engine are released.
        """
        self._stopped = True
        # Transfer workers (PREFILL role) park in FastQueue.get(), which has no
        # timeout; push a None sentinel per shard to wake and stop them so the
        # join below returns instead of leaking the thread.
        for queue in getattr(self, "_transfer_queues", []):
            try:
                queue.put(None)
            except Exception:
                logger.exception("Failed to signal mori transfer worker on teardown")
        # Drain workers park in Queue.get() the same way. A full queue means a
        # drainer is stuck in status.Wait(); its join below times out.
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and self.enable_deferred_decode_kv_release
        ):
            for _ in range(self._num_shards):
                try:
                    self._drain_queue.put_nowait(None)
                except Full:
                    break
        # Join workers before touching their sockets: ZMQ sockets aren't
        # thread-safe, so don't close server_socket while a worker may poll it.
        for t in self._worker_threads:
            t.join(timeout=3.0)
        self._worker_threads = []
        # Drop the queues so their buffered tasks/senders are released too.
        self._transfer_queues = []
        try:
            self.server_socket.close(linger=0)
        except Exception:
            logger.exception("Failed to close mori server_socket during teardown")
        # destroy() force-closes every socket in the context (incl. cached PUSH
        # sockets); plain term() would block waiting on them.
        try:
            self._zmq_ctx.destroy(linger=0)
        except Exception:
            logger.exception("Failed to destroy mori zmq context during teardown")
        # Close bounded per-worker staging registrations only after workers stop.
        # A timed-out/ambiguous sender retains its buffer and engine in quarantine.
        with self._packed_senders_lock:
            for sender in self._packed_senders:
                sender.close()
            self._packed_senders.clear()
        # Deregister RDMA memory and drop the IOEngine reference.
        self.transport.close()
        if isinstance(self.request_status, PPConsensusStore):
            self.request_status.close()
        logger.info(
            "MoriKVManager torn down (was role=%s)", self.disaggregation_mode.value
        )

    def requires_dcp_relayout(self, dst_dcp_size: int, dst_dcp_rank: int) -> bool:
        relayout = super().requires_dcp_relayout(dst_dcp_size, dst_dcp_rank)
        if (
            relayout
            and is_gfx95_supported()
            and getattr(self.kv_args, "dsa_index_k_token_bytes", None)
        ):
            raise RuntimeError(
                f"MoRI PD cannot relayout a DSA index-K from DCP-{self.dcp_size} "
                f"to DCP-{dst_dcp_size}; use the same --dcp-size or Mooncake."
            )
        return relayout

    def _add_remote_peer(self, register_info: KVArgsRegisterInfo) -> None:
        engine_key = register_info.engine_key
        if engine_key in self.decode_kv_args_table:
            logger.debug("Remote peer %s already registered. Skipping.", engine_key)
            return
        register_info.requires_dcp_relayout = self.requires_dcp_relayout(
            register_info.dst_dcp_size, register_info.dst_dcp_rank
        )
        if register_info.requires_dcp_relayout:
            num_entries = len(self.kv_args.kv_item_lens)
            num_draft = self.kv_args.num_draft_entries
            # The wire format registers only the target page item length.
            dst_item_lens = [register_info.dst_kv_item_len] * (
                num_entries - num_draft
            ) + [None] * num_draft
            register_info.dcp_token_item_lens = self.prepare_dcp_token_item_lens(
                dst_item_lens, register_info.dst_dcp_size
            )
        self._peers[engine_key] = self._import_peer(register_info)
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.check_peer_aux_buffer_count(
                engine_key, len(register_info.dst_aux_mem_descs)
            )
            try:
                self.validate_aux_buffers(
                    register_info.dst_aux_mem_descs, register_info.dst_aux_item_lens
                )
            except ValueError as exc:
                register_info.aux_layout_error = str(exc)
        self.decode_kv_args_table[engine_key] = register_info
        logger.debug(
            "Registered decode peer %s (%s:%s)",
            engine_key,
            register_info.endpoint,
            register_info.dst_port,
        )

    def _import_peer(self, register_info: KVArgsRegisterInfo) -> PeerBuffers:
        # Keys follow the registration message's field order, as on decode.
        descs = (
            register_info.dst_kv_mem_descs,
            register_info.dst_aux_mem_descs,
            register_info.dst_state_mem_descs,
        )
        keys = BufferKeys.for_buffers(*descs)
        remote = self.transport.import_registration(
            engine_desc=register_info.engine_desc, descs=dict(keys.pair(*descs))
        )
        return PeerBuffers(remote=remote, keys=keys)

    def _get_mha_kv_key_slices(
        self,
        dst_keys: Sequence[MoriBufferKey],
        dst_kv_layer_ids: Optional[List[int]] = None,
    ) -> tuple[
        Sequence[MoriBufferKey],
        Sequence[MoriBufferKey],
        Sequence[MoriBufferKey],
        Sequence[MoriBufferKey],
        int,
    ]:
        src_keys = self._local_keys.kv
        if not src_keys:
            raise RuntimeError("KV memory descriptors are empty on prefill side")

        num_local_layers = len(src_keys) // 2
        src_k_keys = src_keys[:num_local_layers]
        src_v_keys = src_keys[num_local_layers:]

        # Both peers expose the same PP-local layout. Their descriptor indices
        # are already aligned, so applying the Prefill rank's global layer
        # offset would incorrectly index into a local list.
        if len(src_keys) == len(dst_keys):
            dst_k_keys = dst_keys[:num_local_layers]
            dst_v_keys = dst_keys[num_local_layers:]
            return (
                src_k_keys,
                src_v_keys,
                dst_k_keys,
                dst_v_keys,
                num_local_layers,
            )

        src_layer_ids = getattr(self.kv_args, "kv_layer_ids", None) or []
        if src_layer_ids or dst_kv_layer_ids:
            dst_indices = resolve_dcp_dst_entry_indices(
                src_layer_ids,
                dst_kv_layer_ids or [],
                len(src_keys),
                len(dst_keys),
            )
            dst_k_keys = [dst_keys[dst_indices[i]] for i in range(num_local_layers)]
            dst_v_keys = [
                dst_keys[dst_indices[num_local_layers + i]]
                for i in range(num_local_layers)
            ]
            return (
                src_k_keys,
                src_v_keys,
                dst_k_keys,
                dst_v_keys,
                num_local_layers,
            )

        start_layer = self.kv_args.prefill_start_layer
        end_layer = start_layer + num_local_layers
        dst_total_layers = len(dst_keys) // 2
        if len(dst_keys) < 2 or end_layer > dst_total_layers:
            raise ValueError(
                "Destination KV descriptors do not match prefill pp configuration"
            )
        dst_k_keys = dst_keys[start_layer:end_layer]
        # Decode layout: [K_main..., V_main..., draft_K..., draft_V...]. V_main starts
        # after the model's layers, which a PP stage cannot count from its own keys.
        num_main_layers = (
            num_local_layers if self.pp_size == 1 else self.kv_args.hidden_kv_layers
        )
        # An SWA-hybrid pool lists full-attention layers only, fewer than the model
        # has: with no decode draft, V_main starts at the list's midpoint.
        dst_v_offset = min(num_main_layers, dst_total_layers)
        dst_v_keys = dst_keys[dst_v_offset + start_layer : dst_v_offset + end_layer]
        return src_k_keys, src_v_keys, dst_k_keys, dst_v_keys, num_local_layers

    def _get_mla_kv_key_slices(
        self,
        dst_keys: Sequence[MoriBufferKey],
        dst_kv_layer_ids: Optional[List[int]] = None,
    ) -> tuple[Sequence[MoriBufferKey], Sequence[MoriBufferKey], int]:
        src_keys = self._local_keys.kv
        num_local_layers = len(src_keys)
        # Same-PP peers register matching local descriptor lists.
        if len(src_keys) == len(dst_keys):
            return src_keys, dst_keys, num_local_layers

        src_layer_ids = getattr(self.kv_args, "kv_layer_ids", None) or []
        if src_layer_ids or dst_kv_layer_ids:
            dst_indices = resolve_dcp_dst_entry_indices(
                src_layer_ids,
                dst_kv_layer_ids or [],
                num_local_layers,
                len(dst_keys),
            )
            return (
                src_keys,
                [dst_keys[i] for i in dst_indices],
                num_local_layers,
            )

        start_layer = self.kv_args.prefill_start_layer
        end_layer = start_layer + num_local_layers
        if end_layer > len(dst_keys):
            raise ValueError(
                "Destination MLA KV descriptors do not match prefill pp configuration"
            )
        dst_slice = dst_keys[start_layer:end_layer]
        return src_keys, dst_slice, num_local_layers

    def _submit_batch_transfer_plan(
        self,
        remote: MoriRemoteBuffers,
        src: MoriBufferKey,
        dst: MoriBufferKey,
        plan: npt.NDArray[np.uint64],
    ) -> List[MoriHandle]:
        if not len(plan):
            return []

        statuses = [self.transport.write(remote=remote, src=src, dst=dst, ranges=plan)]
        self._record_submitted_statuses(statuses)
        return statuses

    def _record_submitted_statuses(self, statuses: List[MoriHandle]) -> None:
        active_statuses = self._submission_local.statuses
        if active_statuses is not None:
            active_statuses.extend(statuses)

    def _build_contiguous_transfer_plan(
        self, grouped_plan: GroupedIndexPlan, item_len: int
    ) -> npt.NDArray[np.uint64]:
        # Reuse grouped indices across all layers/tensors that share the same item length.
        return grouped_plan.materialize(item_len)

    def _get_proven_gqa_transfer_layout(
        self,
        peer_info,
        component,
        src_ptrs,
        dst_descs,
        src_pages,
        dst_pages,
        src_item_lens,
        dst_item_lens,
        src_layer_ids,
        dst_layer_ids,
    ):
        """Prove byte geometry for packed or direct P<D NHD head-slice writes.

        Independent of the packing flag: direct SWA transfer and the packed
        optimization must enforce the same negotiated schema and bounds.
        """
        if (
            not self.enable_deferred_decode_kv_release
            or self.is_mla_backend
            or self.is_hybrid_mla_backend
            or self.pp_size != 1
            or self.attn_cp_size != 1
            or self.dcp_size != 1
            or peer_info.requires_dcp_relayout
            or peer_info.dst_dcp_size != 1
            or getattr(self.kv_args, "num_draft_entries", 0)
            or list(getattr(self.kv_args, "state_types", [])) not in ([], ["swa"])
            or peer_info.decode_tp_size <= 0
        ):
            return None
        from sglang.srt.disaggregation.mori.packed import (
            negotiate_packed_slice,
        )

        local = getattr(self.kv_args, "mori_pack_layout", None)
        remote = peer_info.pack_layout
        layout = negotiate_packed_slice(
            local,
            remote,
            component,
            src_tp=self.attn_tp_size,
            dst_tp=peer_info.decode_tp_size,
            src_rank=self.attn_tp_rank,
            dst_rank=peer_info.decode_tp_rank % peer_info.decode_tp_size,
            total_heads=getattr(self.kv_args, "total_kv_head_num", 0),
        )
        if layout is None:
            return None
        source, destination = local[component], remote[component]
        count = len(src_ptrs)
        if (
            not count
            or count != len(dst_descs)
            or len(src_item_lens) != count
            or len(dst_item_lens) != count
            or list(src_layer_ids) != list(dst_layer_ids)
            or len(source["page_capacities"]) != count
            or len(destination["page_capacities"]) != count
            or any(n != layout.src_page_bytes for n in src_item_lens)
            or any(n != layout.dst_page_bytes for n in dst_item_lens)
        ):
            return None
        if len(src_pages) != len(dst_pages):
            raise ValueError("MoRI packed transfer requires paired page indices")
        if len(src_pages) == 0:
            return layout
        for pages, capacities in (
            (src_pages, source["page_capacities"]),
            (dst_pages, destination["page_capacities"]),
        ):
            if min(pages) < 0 or max(pages) >= min(capacities):
                raise ValueError("MoRI packed page index exceeds registered KV storage")
        return layout

    def _try_send_packed(
        self,
        peer_info,
        component,
        src_ptrs,
        dst_descs,
        src_pages,
        dst_pages,
        src_item_lens,
        dst_item_lens,
        src_layer_ids,
        dst_layer_ids,
    ):
        """Return None for an unsupported layout; never fall back after submit."""
        if not getattr(self, "_packing_enabled", False):
            return None
        layout = self._get_proven_gqa_transfer_layout(
            peer_info,
            component,
            src_ptrs,
            dst_descs,
            src_pages,
            dst_pages,
            src_item_lens,
            dst_item_lens,
            src_layer_ids,
            dst_layer_ids,
        )
        if layout is None:
            return None
        if len(src_pages) == 0:
            return []
        count = len(src_ptrs)
        size_bytes = envs.SGLANG_MORI_KV_PACK_BUFFER_SIZE_MB.get() * 1024 * 1024
        if size_bytes < count * layout.dst_page_bytes:
            return None
        sender = getattr(self._packed_local, "sender", None)
        if sender is None:
            sender = self.transport.create_packed_sender(
                gpu_id=self.kv_args.gpu_id,
                size_bytes=size_bytes,
                wait_completion=self._wait_transfer_completion,
                record_statuses=self._record_submitted_statuses,
            )
            self._packed_local.sender = sender
            with self._packed_senders_lock:
                self._packed_senders.append(sender)
        return self.transport.write_packed(
            sender=sender,
            remote=self._peers[peer_info.engine_key].remote,
            src_ptrs=src_ptrs,
            dst_keys=dst_descs,
            src_pages=src_pages,
            dst_pages=dst_pages,
            src_page_bytes=layout.src_page_bytes,
            dst_page_bytes=layout.dst_page_bytes,
            page_size=layout.page_size,
            head_offset_bytes=layout.head_offset_bytes,
        )

    def _build_tp_slice_config(self, peer_info: KVArgsRegisterInfo) -> TPSliceConfig:
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )

        page_size = self.kv_args.page_size

        src_item_len = self.kv_args.kv_item_lens[0]
        dst_item_len = peer_info.dst_kv_item_len

        bytes_per_token_src = src_item_len // page_size
        bytes_per_token_dst = dst_item_len // page_size

        prefill_tp_size = self.attn_tp_size
        decode_tp_size = peer_info.decode_tp_size

        total_kv_heads = getattr(self.kv_args, "total_kv_head_num", 0)
        if total_kv_heads <= 0:
            total_kv_heads = self.kv_args.kv_head_num * prefill_tp_size

        dst_heads_per_rank = max(1, total_kv_heads // decode_tp_size)

        bytes_per_head_slice = bytes_per_token_dst // dst_heads_per_rank
        if bytes_per_head_slice == 0:
            raise ValueError("Head slice size evaluates to zero")

        src_head_start, num_heads_to_send, dst_head_start, _ = (
            compute_head_slice_params(
                prefill_tp_size,
                decode_tp_size,
                self.kv_args.engine_rank,
                peer_info.decode_tp_rank,
                total_kv_heads,
            )
        )

        src_head_slice_offset = src_head_start * bytes_per_head_slice
        dst_head_slice_offset = dst_head_start * bytes_per_head_slice
        heads_bytes_per_token = num_heads_to_send * bytes_per_head_slice

        if heads_bytes_per_token > bytes_per_token_dst:
            raise ValueError(
                "Slice size exceeds destination token capacity for TP slice transfer"
            )

        return TPSliceConfig(
            page_size=page_size,
            src_item_len=src_item_len,
            dst_item_len=dst_item_len,
            bytes_per_token_src=bytes_per_token_src,
            bytes_per_token_dst=bytes_per_token_dst,
            src_head_slice_offset=src_head_slice_offset,
            dst_head_slice_offset=dst_head_slice_offset,
            heads_bytes_per_token_to_send=heads_bytes_per_token,
        )

    def _build_tp_slice_transfer_plan(
        self,
        kv_indices: npt.NDArray[np.int32],
        dst_indices: npt.NDArray[np.int32],
        tp_cfg: TPSliceConfig,
    ) -> npt.NDArray[np.uint64]:
        if kv_indices.size == 0 or dst_indices.size == 0:
            return np.empty((0, 3), dtype=np.uint64)

        limit = min(kv_indices.size, dst_indices.size)
        if not limit:
            return np.empty((0, 3), dtype=np.uint64)

        src_pages = kv_indices[:limit].astype(np.int64)
        dst_pages = dst_indices[:limit].astype(np.int64)
        token_slots = np.arange(tp_cfg.page_size, dtype=np.int64)

        src_page_bases = src_pages * tp_cfg.src_item_len
        dst_page_bases = dst_pages * tp_cfg.dst_item_len

        src_token_offsets = token_slots * tp_cfg.bytes_per_token_src
        dst_token_offsets = token_slots * tp_cfg.bytes_per_token_dst

        local_offsets = (
            src_page_bases[:, np.newaxis]
            + src_token_offsets
            + tp_cfg.src_head_slice_offset
        ).flatten()
        remote_offsets = (
            dst_page_bases[:, np.newaxis]
            + dst_token_offsets
            + tp_cfg.dst_head_slice_offset
        ).flatten()

        num_transfers = limit * tp_cfg.page_size

        if not local_offsets.size:
            return np.empty((0, 3), dtype=np.uint64)

        plan = np.empty((num_transfers, 3), dtype=np.uint64)
        plan[:, 0] = local_offsets
        plan[:, 1] = remote_offsets
        plan[:, 2] = tp_cfg.heads_bytes_per_token_to_send
        return plan

    def send_kvcache(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
    ) -> List[MoriHandle]:
        grouped_plan = GroupedIndexPlan.from_groups(
            *group_concurrent_contiguous(
                prefill_kv_indices,
                dst_kv_indices,
            )
        )
        statuses: List[MoriHandle] = []
        kv_item_len = self.kv_args.kv_item_lens[0]
        peer = self._peers[peer_info.engine_key]

        if self.is_mla_backend or self.is_hybrid_mla_backend:
            src_keys, dst_keys, layers_current_pp_stage = self._get_mla_kv_key_slices(
                peer.keys.kv, peer_info.dst_kv_layer_ids
            )
            for layer_id in range(layers_current_pp_stage):
                layer_plan = self._build_contiguous_transfer_plan(
                    grouped_plan, self.kv_args.kv_item_lens[layer_id]
                )
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=peer.remote,
                        src=src_keys[layer_id],
                        dst=dst_keys[layer_id],
                        plan=layer_plan,
                    )
                )
            return statuses

        (
            src_k_keys,
            src_v_keys,
            dst_k_keys,
            dst_v_keys,
            layers_current_pp_stage,
        ) = self._get_mha_kv_key_slices(peer.keys.kv, peer_info.dst_kv_layer_ids)

        if peer_info.decode_tp_size != self.attn_tp_size:
            if getattr(self, "_packing_enabled", False):
                packed_statuses = self._try_send_packed(
                    peer_info,
                    "full",
                    self.kv_args.kv_data_ptrs,
                    [*dst_k_keys, *dst_v_keys],
                    prefill_kv_indices,
                    dst_kv_indices,
                    self.kv_args.kv_item_lens,
                    [peer_info.dst_kv_item_len] * len(self.kv_args.kv_data_ptrs),
                    self.kv_args.kv_layer_ids,
                    peer_info.dst_kv_layer_ids,
                )
                if packed_statuses is not None:
                    return packed_statuses
            tp_cfg = self._build_tp_slice_config(peer_info)
            slice_plan = self._build_tp_slice_transfer_plan(
                prefill_kv_indices, dst_kv_indices, tp_cfg
            )
            for layer_id in range(layers_current_pp_stage):
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=peer.remote,
                        src=src_k_keys[layer_id],
                        dst=dst_k_keys[layer_id],
                        plan=slice_plan,
                    )
                )
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=peer.remote,
                        src=src_v_keys[layer_id],
                        dst=dst_v_keys[layer_id],
                        plan=slice_plan,
                    )
                )
            return statuses

        layer_plan = self._build_contiguous_transfer_plan(grouped_plan, kv_item_len)
        for layer_id in range(layers_current_pp_stage):
            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=peer.remote,
                    src=src_k_keys[layer_id],
                    dst=dst_k_keys[layer_id],
                    plan=layer_plan,
                )
            )
            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=peer.remote,
                    src=src_v_keys[layer_id],
                    dst=dst_v_keys[layer_id],
                    plan=layer_plan,
                )
            )
        return statuses

    def send_kvcache_dcp(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
        *,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: Optional[int],
    ) -> List[MoriHandle]:
        if num_kv_tokens is None:
            raise ValueError("PD DCP transfer requires num_kv_tokens")

        plan = build_dcp_token_transfer_plan(
            prefill_kv_indices,
            dst_kv_indices,
            physical_page_size=self.kv_args.page_size,
            dcp_size=peer_info.dst_dcp_size,
            dcp_rank=peer_info.dst_dcp_rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_kv_tokens,
        )
        target_plan = GroupedIndexPlan.from_indices(
            plan.target_src_token_indices, plan.target_dst_token_indices
        )
        num_draft = self.kv_args.num_draft_entries
        num_target = len(self.kv_args.kv_item_lens) - num_draft
        draft_plan = (
            GroupedIndexPlan.from_indices(
                plan.draft_src_token_indices, plan.draft_dst_token_indices
            )
            if num_draft
            else None
        )
        token_item_lens = peer_info.dcp_token_item_lens
        if token_item_lens is None:
            raise RuntimeError("Missing Mori DCP token item lengths")

        # DCP relayout supports MLA and hybrid MLA, both with latent KV entries.
        peer = self._peers[peer_info.engine_key]
        src_keys, dst_keys, num_layers = self._get_mla_kv_key_slices(
            peer.keys.kv, peer_info.dst_kv_layer_ids
        )
        key_pairs = zip(src_keys[:num_layers], dst_keys[:num_layers])

        statuses: List[MoriHandle] = []
        plan_cache: Dict[tuple[bool, int], npt.NDArray[np.uint64]] = {}
        for entry_idx, (src_key, dst_key) in enumerate(key_pairs):
            item_len = token_item_lens[entry_idx]
            is_draft = entry_idx >= num_target
            cache_key = (is_draft, item_len)
            if cache_key not in plan_cache:
                grouped_plan = draft_plan if is_draft else target_plan
                plan_cache[cache_key] = grouped_plan.materialize(item_len)
            transfer_plan = plan_cache[cache_key]
            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=peer.remote, src=src_key, dst=dst_key, plan=transfer_plan
                )
            )
        return statuses

    def send_aux(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_aux_index: int,
        dst_aux_index: int,
        room: int,
    ) -> List[MoriHandle]:
        if self._send_aux_rdma:
            return self.send_aux_rdma(peer_info, prefill_aux_index, dst_aux_index, room)
        return self.send_aux_tcp(peer_info, prefill_aux_index, dst_aux_index, room)

    def send_aux_rdma(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_aux_index: int,
        dst_aux_index: int,
        room: int,
    ) -> List[MoriHandle]:
        if (
            not self._local_keys.aux
            or len(self._local_keys.aux) != len(peer_info.dst_aux_mem_descs)
            or peer_info.dst_aux_item_lens is None
        ):
            return self.send_aux_tcp(peer_info, prefill_aux_index, dst_aux_index, room)

        peer = self._peers[peer_info.engine_key]
        copies = []
        # validate_aux_buffers admits a decode whose hidden-states row is longer
        # than ours.
        dst_item_lens = peer_info.dst_aux_item_lens
        for i in range(len(self._local_keys.aux)):
            item_len = self.kv_args.aux_item_lens[i]
            copies.append(
                Copy(
                    src=self._local_keys.aux[i],
                    dst=peer.keys.aux[i],
                    ranges=copy_ranges(
                        [
                            (
                                prefill_aux_index * item_len,
                                dst_aux_index * dst_item_lens[i],
                                item_len,
                            )
                        ]
                    ),
                )
            )
        statuses = self.transport.write_all(remote=peer.remote, copies=copies)
        self._record_submitted_statuses(statuses)
        return statuses

    def send_aux_tcp(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_aux_index: int,
        dst_aux_index: int,
        room: int,
    ) -> List[MoriHandle]:
        # Stop at the shorter list; see check_peer_aux_buffer_count.
        num_bufs = min(
            len(self.kv_args.aux_data_ptrs), len(peer_info.dst_aux_mem_descs)
        )
        for i in range(num_bufs):
            length = self.kv_args.aux_item_lens[i]
            src_addr = self.kv_args.aux_data_ptrs[i] + length * prefill_aux_index
            data = AuxDataCodec.serialize_data_from_buffer(src_addr, length)
            self._send_aux_data_to_endpoint(
                remote=peer_info.endpoint,
                dst_port=peer_info.dst_port,
                room=room,
                buffer_index=i,
                aux_index=dst_aux_index,
                data=data,
            )
        return []  # TCP path has no TransferStatus to poll

    def _send_aux_data_to_endpoint(
        self, remote, dst_port, room, buffer_index, aux_index, data
    ):
        na = NetworkAddress(remote, dst_port)
        aux = AuxData(
            room=room, buffer_index=buffer_index, aux_index=aux_index, data=data
        )
        version = self.peer_wire_version(host=remote, port=dst_port)
        if version.header_ver == 0:
            frames = mori_legacy.encode_aux_data(aux)
        else:
            body, blobs = mori_v1.encode_aux_data(aux)
            frames = self.wire_codec.encode(body, version=version, blobs=blobs)
        # Share the status PUSH socket so AUX_DATA stays ordered before Success.
        self._send_multipart_locked(na.to_tcp(), frames, is_ipv6=na.is_ipv6)

    def send_state(
        self,
        peer_info: KVArgsRegisterInfo,
        src_state_indices: List[npt.NDArray[np.int32]],
        dst_state_indices: List[npt.NDArray[np.int32]],
    ) -> List[MoriHandle]:
        # Guard: no local state tensors -> no-op (e.g. SWA layers=0 on this PP rank)
        if not self._local_keys.state:
            return []

        state_types = self.kv_args.state_types
        if not state_types:
            raise RuntimeError(
                "PD state transfer failed: kv_args.state_types is empty but "
                "state_indices were provided"
            )

        if len(peer_info.dst_state_mem_descs) != len(self._local_keys.state):
            raise RuntimeError(
                f"PD state transfer failed: state component count mismatch "
                f"(local={len(self._local_keys.state)}, "
                f"remote={len(peer_info.dst_state_mem_descs)})"
            )

        src_state_indices = align_state_indices(
            self.kv_args, src_state_indices, dst_state_indices
        )
        src_state_item_lens = self.kv_args.state_item_lens
        src_state_dim_per_tensor = self.kv_args.state_dim_per_tensor
        peer_state_keys = self._peers[peer_info.engine_key].keys.state

        statuses: List[MoriHandle] = []
        for i, st in enumerate(state_types):
            src_indices = src_state_indices[i] if i < len(src_state_indices) else None
            dst_indices = dst_state_indices[i] if i < len(dst_state_indices) else None
            if src_indices is None or src_indices.size == 0:
                continue
            if dst_indices is None or dst_indices.size == 0:
                continue

            src_keys = self._local_keys.state[i]
            dst_keys = peer_state_keys[i]
            src_lens = src_state_item_lens[i] if i < len(src_state_item_lens) else []
            dst_lens = (
                peer_info.dst_state_item_lens[i]
                if i < len(peer_info.dst_state_item_lens)
                else []
            )
            src_dims = (
                src_state_dim_per_tensor[i] if i < len(src_state_dim_per_tensor) else []
            )
            dst_dims = (
                peer_info.dst_state_dim_per_tensor[i]
                if i < len(peer_info.dst_state_dim_per_tensor)
                else []
            )
            src_layer_ids = (
                self.kv_args.state_layer_ids[i]
                if i < len(self.kv_args.state_layer_ids)
                else []
            )
            dst_layer_ids = (
                peer_info.dst_state_layer_ids[i]
                if i < len(peer_info.dst_state_layer_ids)
                else []
            )

            if st == StateType.MAMBA:
                if peer_info.decode_tp_size != self.state_tp_size and 0 in src_dims:
                    raise RuntimeError(
                        "Replicated Mamba PD state transfer currently requires "
                        "matching prefill/decode attention TP sizes"
                    )
                statuses.extend(
                    self._send_mamba_state(
                        peer_info,
                        src_indices,
                        dst_indices,
                        src_keys,
                        dst_keys,
                        src_lens,
                        dst_lens,
                        src_dims,
                        dst_dims,
                        self.kv_args.state_conv_shard_groups[i],
                        self.kv_args.state_slice_outer_counts[i],
                        src_layer_ids,
                        dst_layer_ids,
                    )
                )
            elif st in _SWA_DSA_STATE_TYPES:
                if (
                    st in KV_CANARY_STATE_TYPES
                    and self.attn_tp_size != peer_info.decode_tp_size
                    and not should_send_replicated_state(
                        src_attn_tp_size=self.attn_tp_size,
                        dst_attn_tp_size=peer_info.decode_tp_size,
                        local_tp_rank_in_group=(
                            self.kv_args.engine_rank % self.attn_tp_size
                        ),
                    )
                ):
                    continue
                statuses.extend(
                    self._send_swa_dsa_state(
                        peer_info,
                        src_indices,
                        dst_indices,
                        src_keys,
                        src_lens,
                        dst_keys,
                        dst_lens,
                        st,
                        src_layer_ids,
                        dst_layer_ids,
                    )
                )
            else:
                raise RuntimeError(f"PD state transfer failed: unknown state_type={st}")

        return statuses

    def _send_mamba_state(
        self,
        peer_info: KVArgsRegisterInfo,
        src_state_indices: npt.NDArray[np.int32],
        dst_state_indices: npt.NDArray[np.int32],
        src_keys: Sequence[MoriBufferKey],
        dst_keys: Sequence[MoriBufferKey],
        src_state_item_lens: List[int],
        dst_state_item_lens: List[int],
        src_state_dim_per_tensor: List[int],
        dst_state_dim_per_tensor: List[int],
        src_state_conv_shard_groups: List[Optional[List[int]]],
        src_state_slice_outer_counts: List[int],
        src_layer_ids: List[int],
        dst_layer_ids: List[int],
    ) -> List[MoriHandle]:
        if src_state_indices.size != 1 or dst_state_indices.size != 1:
            raise RuntimeError(
                f"PD state transfer failed: mamba requires single state index, "
                f"got src={src_state_indices.size}, dst={dst_state_indices.size}"
            )

        tp_mismatch = peer_info.decode_tp_size != self.state_tp_size

        # If dim info missing, silently degrade to whole-item copy (Mooncake compat)
        if tp_mismatch and (
            not src_state_dim_per_tensor or not dst_state_dim_per_tensor
        ):
            tp_mismatch = False

        if tp_mismatch:
            logger.warning_once(
                "Using Mamba state slice transfer for different TP sizes between prefill and decode. "
                f"Prefill attn_tp_size={self.state_tp_size}, Decode attn_tp_size={peer_info.decode_tp_size}. "
                "Performance may be affected."
            )

        src_idx = int(src_state_indices[0])
        dst_idx = int(dst_state_indices[0])
        statuses: List[MoriHandle] = []
        remote = self._peers[peer_info.engine_key].remote

        local_tp_rank = self.kv_args.engine_rank % self.state_tp_size
        dst_tp_rank = peer_info.decode_tp_rank % peer_info.decode_tp_size

        pairs = build_transfer_entry_pairs(
            src_layer_ids,
            dst_layer_ids,
            len(src_keys),
            len(dst_keys),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            src_item_len = src_state_item_lens[i]

            if not tp_mismatch:
                # same-TP: whole item copy
                blocks = [
                    (src_idx * src_item_len, dst_idx * src_item_len, src_item_len)
                ]
            else:
                dst_item_len = dst_state_item_lens[j]
                src_dim = src_state_dim_per_tensor[i]
                dst_dim = dst_state_dim_per_tensor[j]
                conv_shard_groups = (
                    src_state_conv_shard_groups[i]
                    if i < len(src_state_conv_shard_groups)
                    else None
                )
                outer_count = (
                    src_state_slice_outer_counts[i]
                    if i < len(src_state_slice_outer_counts)
                    else 1
                )
                blocks = [
                    (
                        src_idx * src_item_len + src_offset,
                        dst_idx * dst_item_len + dst_offset,
                        size,
                    )
                    for src_offset, dst_offset, size in compute_mamba_state_slice_byte_blocks(
                        src_item_len=src_item_len,
                        dst_item_len=dst_item_len,
                        src_dim=src_dim,
                        dst_dim=dst_dim,
                        outer_count=outer_count,
                        src_attn_tp_size=self.state_tp_size,
                        dst_attn_tp_size=peer_info.decode_tp_size,
                        dst_tp_rank_in_group=dst_tp_rank,
                        local_tp_rank_in_group=local_tp_rank,
                        conv_shard_groups=conv_shard_groups,
                    )
                ]

            for src_offset, dst_offset, size in blocks:
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=remote,
                        src=src_keys[i],
                        dst=dst_keys[j],
                        plan=copy_ranges([(src_offset, dst_offset, size)]),
                    )
                )

        return statuses

    def _try_send_direct_swa_slice(
        self,
        peer_info,
        src_indices,
        dst_indices,
        src_descs,
        src_lens,
        dst_descs,
        dst_lens,
        src_layer_ids,
        dst_layer_ids,
    ):
        """Direct per-token SWA head slices for the proven P<D NHD contract.

        This enables a previously unsupported transfer configuration. It is the
        unpacked reference for measuring packing, not an upstream performance
        baseline or a relaxation of the existing unsupported-layout guard.
        """
        if (
            getattr(self.kv_args, "mori_pack_layout", None) is None
            or getattr(peer_info, "pack_layout", None) is None
        ):
            return None
        state_types = list(getattr(self.kv_args, "state_types", []))
        state_ptrs = getattr(self.kv_args, "state_data_ptrs", [])
        if "swa" not in state_types:
            return None
        component = state_types.index("swa")
        if component >= len(state_ptrs) or len(state_ptrs[component]) != len(src_descs):
            return None
        layout = self._get_proven_gqa_transfer_layout(
            peer_info,
            "swa",
            state_ptrs[component],
            dst_descs,
            src_indices,
            dst_indices,
            src_lens,
            dst_lens,
            src_layer_ids,
            dst_layer_ids,
        )
        if layout is None:
            return None
        if not len(src_indices):
            return []
        cfg = TPSliceConfig(
            page_size=layout.page_size,
            src_item_len=layout.src_page_bytes,
            dst_item_len=layout.dst_page_bytes,
            bytes_per_token_src=layout.src_page_bytes // layout.page_size,
            bytes_per_token_dst=layout.dst_page_bytes // layout.page_size,
            src_head_slice_offset=layout.head_offset_bytes,
            dst_head_slice_offset=0,
            heads_bytes_per_token_to_send=layout.dst_page_bytes // layout.page_size,
        )
        plan = self._build_tp_slice_transfer_plan(
            np.asarray(src_indices, dtype=np.int64),
            np.asarray(dst_indices, dtype=np.int64),
            cfg,
        )
        statuses = []
        remote = self._peers[peer_info.engine_key].remote
        for src, dst in zip(src_descs, dst_descs):
            statuses.extend(self._submit_batch_transfer_plan(remote, src, dst, plan))
        return statuses

    def _send_swa_dsa_state(
        self,
        peer_info: KVArgsRegisterInfo,
        src_state_indices: npt.NDArray[np.int32],
        dst_state_indices: npt.NDArray[np.int32],
        src_keys: Sequence[MoriBufferKey],
        src_state_item_lens: List[int],
        dst_keys: Sequence[MoriBufferKey],
        dst_state_item_lens: List[int],
        state_type: str,
        src_layer_ids: List[int],
        dst_layer_ids: List[int],
    ) -> List[MoriHandle]:
        # TP mismatch check for non-MLA SWA
        if (
            state_type == "swa"
            and not self.is_mla_backend
            and peer_info.decode_tp_size != self.attn_tp_size
        ):
            if getattr(self, "_packing_enabled", False):
                component = list(self.kv_args.state_types).index("swa")
                packed_statuses = self._try_send_packed(
                    peer_info,
                    "swa",
                    self.kv_args.state_data_ptrs[component],
                    dst_keys,
                    src_state_indices,
                    dst_state_indices,
                    src_state_item_lens,
                    dst_state_item_lens,
                    src_layer_ids,
                    dst_layer_ids,
                )
                if packed_statuses is not None:
                    return packed_statuses
            direct_statuses = self._try_send_direct_swa_slice(
                peer_info,
                src_state_indices,
                dst_state_indices,
                src_keys,
                src_state_item_lens,
                dst_keys,
                dst_state_item_lens,
                src_layer_ids,
                dst_layer_ids,
            )
            if direct_statuses is not None:
                return direct_statuses
            raise RuntimeError(
                f"PD state transfer does not support TP-mismatched non-MLA SWA models "
                f"(prefill_tp_size={self.attn_tp_size}, decode_tp_size={peer_info.decode_tp_size})"
            )
        if state_type in (
            "qsa_pending",
            "qsa_compressed",
            "minimax_index_k",
            "minimax_dense_kv",
        ):
            if self.pp_size is not None and self.pp_size > 1:
                # MORI registration does not exchange state_layer_ids. Compact
                # sparse-state lists therefore cannot be paired safely across
                # pipeline stages until that metadata is added to its protocol.
                raise RuntimeError(
                    f"MORI PD disaggregation requires PP=1 for {state_type}; "
                    "PP>1 needs peer state_layer_ids for global-layer descriptor "
                    "pairing."
                )
            # QSA state is whole on every rank, so it pairs by state TP.
            src_tp_size = (
                self.state_tp_size
                if state_type in ("qsa_pending", "qsa_compressed")
                else self.attn_tp_size
            )
            if peer_info.decode_tp_size != src_tp_size:
                raise RuntimeError(
                    f"PD disagg: heterogeneous TP not supported for {state_type} yet."
                )

        common_len = min(src_state_indices.size, dst_state_indices.size)
        if (
            state_type == "c128_state"
            and common_len == 0
            and src_state_indices.size == 0
            and dst_state_indices.size == 0
        ):
            return []
        if common_len == 0 and max(src_state_indices.size, dst_state_indices.size) > 0:
            raise RuntimeError(
                f"No overlapping state indices for state_type={state_type}"
            )
        if src_state_indices.size != dst_state_indices.size:
            # These components are position- or request-indexed: truncating
            # silently misaligns rows and corrupts KV. Paged swa/dsa tolerate
            # a 1-page drift -> keep truncation.
            if state_type in (
                "qsa_pending",
                "qsa_compressed",
                "swa_ring",
                "c128_state",
                "minimax_dense_kv",
            ):
                raise RuntimeError(
                    f"{state_type.upper()} state index length mismatch: "
                    f"src={src_state_indices.size}, dst={dst_state_indices.size}"
                )
            logger.warning(
                "State index length mismatch for %s: src=%d dst=%d; truncating to common prefix=%d",
                state_type,
                src_state_indices.size,
                dst_state_indices.size,
                common_len,
            )
            src_state_indices = src_state_indices[:common_len]
            dst_state_indices = dst_state_indices[:common_len]

        # Group contiguous indices and issue per-tensor transfers
        grouped_plan = GroupedIndexPlan.from_groups(
            *group_concurrent_contiguous(src_state_indices, dst_state_indices)
        )

        statuses: List[MoriHandle] = []
        remote = self._peers[peer_info.engine_key].remote
        n_src, n_dst = len(src_keys), len(dst_keys)
        if (
            state_type == StateType.DSA
            and self.pp_size is not None
            and self.pp_size > 1
            and not src_layer_ids
            and not dst_layer_ids
            and n_src != n_dst
            # A hybrid linear+DSA pool lists only its full-attention layers, so a
            # model-layer slice would mispair them; it still needs layer ids.
            and not self.is_hybrid_mla_backend
        ):
            # DSA state is registered without layer ids; slice the decode entries for
            # this PP stage the same way Mooncake's no-layer-id path does.
            src_entries, dst_entries, n_stage = self.get_mla_kv_ptrs_with_pp(
                list(range(n_src)), list(range(n_dst)), StateType.DSA
            )
            if len(dst_entries) < n_stage:
                raise RuntimeError(
                    "Destination DSA state descriptors do not match prefill pp "
                    f"configuration: start={self.kv_args.prefill_start_layer} "
                    f"src={n_src} dst={n_dst}"
                )
            pairs = list(zip(src_entries[:n_stage], dst_entries[:n_stage]))
        else:
            pairs = build_transfer_entry_pairs(
                src_layer_ids,
                dst_layer_ids,
                n_src,
                n_dst,
                allow_positional_fallback=self.pp_size == 1,
            )
        if state_type == StateType.QSA_PENDING:
            # Each peer sizes its ring from its own speculative width, and both
            # offsets use the source item length: reject a mismatch before any
            # entry can overwrite another request's rows.
            if len(src_state_item_lens) != n_src or len(dst_state_item_lens) != n_dst:
                raise RuntimeError(
                    f"{state_type.upper()} item-length metadata is inconsistent"
                )
            mismatches = [
                (i, j, src_state_item_lens[i], dst_state_item_lens[j])
                for i, j in pairs
                if src_state_item_lens[i] != dst_state_item_lens[j]
            ]
            if mismatches:
                raise RuntimeError(
                    f"{state_type.upper()} layout differs between mapped "
                    f"prefill and decode entries: {mismatches}"
                )
        for i, j in pairs:
            state_item_len = src_state_item_lens[i]
            if is_elided_entry(
                state_item_len,
                dst_state_item_lens,
                j,
                allow_dst_elision=state_type == StateType.DSA,
            ):
                # DSA index-K elision gives every shared-topk layer a 0-row
                # buffer; either peer eliding it means nothing moves, and the
                # descriptor describes an empty allocation. Skipping keeps the
                # index alignment with the state keys that registration relies on.
                continue

            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=remote,
                    src=src_keys[i],
                    dst=dst_keys[j],
                    plan=self._build_contiguous_transfer_plan(
                        grouped_plan, state_item_len
                    ),
                )
            )

        return statuses

    def _on_aux_data(self, aux: AuxData) -> None:
        self._store_aux_row(
            room=aux.room,
            buffer_index=aux.buffer_index,
            aux_index=aux.aux_index,
            data=aux.data,
        )

    def _submit_kv_transfer(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last_chunk: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List[npt.NDArray[np.int32]]] = None,
        num_kv_tokens: Optional[int] = None,
    ) -> List[MoriHandle]:
        assert self.disaggregation_mode == DisaggregationMode.PREFILL

        if (
            bootstrap_room not in self.request_status
            or self.request_status.get(bootstrap_room) == KVPoll.Failed
        ):
            return []

        targets: List[TransferTarget] = []
        with self.transfer_lock:
            current = self.request_status.get(bootstrap_room)
            if current is None or current == KVPoll.Failed:
                return []

            transfer_infos = self.transfer_infos.get(bootstrap_room)
            if not transfer_infos:
                raise RuntimeError(
                    f"No transfer info found for bootstrap_room={bootstrap_room}"
                )

            self.update_status(bootstrap_room, KVPoll.Transferring)
            for info in transfer_infos.values():
                peer_info = self.decode_kv_args_table.get(info.engine_key)
                if not peer_info:
                    raise RuntimeError(
                        f"Peer info missing for engine {info.engine_key}"
                    )
                if peer_info.aux_layout_error is not None:
                    raise ValueError(peer_info.aux_layout_error)
                targets.append(TransferTarget(info=info, peer_info=peer_info))

        result_statuses: List[MoriHandle] = []
        for target in targets:
            info = target.info
            peer_info = target.peer_info

            if not info.is_dummy:
                if peer_info.requires_dcp_relayout:
                    result_statuses.extend(
                        self.send_kvcache_dcp(
                            peer_info,
                            kv_indices,
                            info.dst_kv_indices,
                            src_page_offset=index_slice.start or 0,
                            decode_prefix_len=info.decode_prefix_len or 0,
                            num_kv_tokens=num_kv_tokens,
                        )
                    )
                else:
                    result_statuses.extend(
                        self.send_kvcache(
                            peer_info,
                            kv_indices,
                            info.dst_kv_indices[index_slice],
                        )
                    )

            if (
                is_last_chunk
                and state_indices is not None
                and not info.is_dummy
                and self._local_keys.state
            ):
                result_statuses.extend(
                    self.send_state(peer_info, state_indices, info.dst_state_indices)
                )

            if (
                is_last_chunk
                and aux_index is not None
                and info.dst_aux_index >= 0
                and self.pp_group.is_last_rank
                # One rank per decode slot writes the aux row.
                and self._is_aux_writer(
                    dst_tp_rank=peer_info.decode_tp_rank,
                    dst_attn_tp_size=peer_info.decode_tp_size,
                )
            ):
                result_statuses.extend(
                    self.send_aux(
                        peer_info, aux_index, info.dst_aux_index, bootstrap_room
                    )
                )

        return result_statuses

    def _registration(self) -> KVArgsRegisterInfo:
        """This decode rank's own REGISTER contents."""
        kv_args = self.kv_args
        transport = self.transport
        return KVArgsRegisterInfo(
            endpoint=self.local_ip,
            dst_port=self.rank_port,
            engine_key=transport.engine_key,
            engine_desc=transport.engine_desc_blob,
            dst_kv_mem_descs=transport.mem_desc_blobs(self._local_keys.kv),
            dst_aux_mem_descs=transport.mem_desc_blobs(self._local_keys.aux),
            dst_state_mem_descs=[
                transport.mem_desc_blobs(keys) for keys in self._local_keys.state
            ],
            gpu_id=kv_args.gpu_id,
            decode_tp_size=self.attn_tp_size,
            decode_tp_rank=kv_args.engine_rank,
            dst_kv_item_len=kv_args.kv_item_lens[0],
            dst_state_item_lens=kv_args.state_item_lens,
            dst_state_dim_per_tensor=kv_args.state_dim_per_tensor,
            dst_dcp_size=self.dcp_size,
            dst_dcp_rank=self.dcp_rank,
            dst_state_layer_ids=kv_args.state_layer_ids,
            dst_kv_layer_ids=kv_args.kv_layer_ids,
            dst_aux_item_lens=list(kv_args.aux_item_lens),
            pack_layout=getattr(kv_args, "mori_pack_layout", None),
        )

    def build_receiver_registration_message(self) -> List[bytes]:
        return mori_legacy.encode_register(self._registration())

    def build_registration_frames(self, *, version: WireVersion) -> List[bytes]:
        if version.header_ver == 0:
            return self.build_receiver_registration_message()
        codec = mori_v2 if version.transport_ver == mori_v2.TRANSPORT_VER else mori_v1
        body, blobs = codec.encode_register(self._registration())
        return self.wire_codec.encode(body, version=version, blobs=blobs)

    def build_transfer_frames(
        self,
        *,
        version: WireVersion,
        bootstrap_room: int,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        **fields,
    ) -> List[bytes]:
        # Mori prefill never reads device KV indices, so neither format sends them.
        if version.header_ver == 0:
            return self.build_receiver_metadata_message(
                bootstrap_room=bootstrap_room, **fields
            )
        body, blobs = common_v1.encode_transfer(
            room=bootstrap_room, host=self.local_ip, port=self.rank_port, **fields
        )
        return self.wire_codec.encode(body, version=version, blobs=blobs)

    def build_receiver_metadata_message(
        self,
        *,
        bootstrap_room: int,
        required_dst_info_num: int,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int],
        state_indices: Optional[List],
        decode_prefix_len: Optional[int],
        is_dummy: bool,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
    ) -> List[bytes]:
        return mori_legacy.encode_transfer(
            room=bootstrap_room,
            host=self.local_ip,
            port=self.rank_port,
            engine_key=self.transport.engine_key,
            kv_indices=kv_indices,
            aux_index=aux_index,
            state_indices=(
                None
                if is_dummy
                else _normalize_state_indices_per_component(state_indices)
            ),
            required_dst_info_num=required_dst_info_num,
            decode_prefix_len=decode_prefix_len,
            is_dummy=is_dummy,
        )


class MoriKVSender(CommonKVSender):
    def clear(self) -> None:
        if self.kv_mgr.enable_deferred_decode_kv_release:
            with self.kv_mgr._abort_ack_lock:
                super().clear()
        else:
            super().clear()


class MoriKVReceiver(CommonKVReceiver):
    pass


class MoriKVBootstrapServer(CommonKVBootstrapServer):
    pass
