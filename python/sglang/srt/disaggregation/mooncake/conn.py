from __future__ import annotations

import concurrent.futures
import dataclasses
import itertools
import logging
import os
import threading
import time
import weakref
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import msgspec
import numpy as np
import numpy.typing as npt
import torch
from prometheus_client import Counter

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.dcp.plan import (
    build_dcp_token_transfer_plan,
    dcp_pack_windows,
)
from sglang.srt.disaggregation.common.head_slice_layout import (
    draft_window_chunk_start,
    paged_segment_ranges,
    token_major_head_segments,
)
from sglang.srt.disaggregation.common.header import has_wire_header
from sglang.srt.disaggregation.common.legacy import (
    ABORT_ACK_TAG,
    ABORT_TAG,
)
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    ChunkReady,
    Inbound,
    KvStatus,
    StagingReq,
    StagingRsp,
    Watermark,
    WireAuxData,
    WireRegister,
    WireStagingRsp,
    WireTransfer,
    WireWatermark,
)
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.common.staging_handler import (
    STAGING_COPY_BUFFERS_ALIGNED_16_KEY,
    STAGING_WATERMARK_WAIT_S,
    DecodeStagingContext,
    PrefillStagingContext,
    StagingManagerMixin,
    handle_staging_rsp,
    handle_watermark_msg,
)
from sglang.srt.disaggregation.common.utils import (
    AuxDataCodec,
    FastQueue,
    TransferKVChunk,
    bind_thread_to_device,
    contiguous_runs,
    contiguous_units,
    run_on_device,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake import tp_up_gather
from sglang.srt.disaggregation.mooncake.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    BufferKind,
    MooncakeBufferKey,
    copy_ranges,
)
from sglang.srt.disaggregation.mooncake.peer import MooncakePeer
from sglang.srt.disaggregation.mooncake.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mooncake.tp_up_gather import (
    StateSendFailure,
    is_cuda_fatal,
)
from sglang.srt.disaggregation.mooncake.transport import (
    MooncakeRemoteBuffers,
    MooncakeTransport,
    Registration,
)
from sglang.srt.disaggregation.mooncake.utils import (
    _validate_efa_allocator_compatibility,
    check_mooncake_custom_mem_pool_enabled,
)
from sglang.srt.disaggregation.mooncake.wire import legacy as mooncake_legacy
from sglang.srt.disaggregation.mooncake.wire import v1 as mooncake_v1
from sglang.srt.disaggregation.mooncake.wire import v2 as mooncake_v2
from sglang.srt.disaggregation.mooncake.wire.legacy import (
    AuxData,
    DecodeInbound,
    PrefillInbound,
)
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.transport.base import Copy, Status
from sglang.srt.disaggregation.utils import (
    align_window_tails,
    allows_dst_elision,
    build_dsa_tail_transfer_blocks,
    build_transfer_entry_pairs,
    compute_mamba_state_slice_byte_blocks,
    draft_kv_ring_row_pairs,
    first_kv_item_len,
    is_elided_entry,
    pp_local_result_key,
    resolve_dcp_dst_entry_indices,
    should_send_replicated_state,
    slice_dsa_tail_dst_ptrs_for_pp,
)
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.distributed.parallel_state import get_mooncake_transfer_engine
from sglang.srt.environ import envs
from sglang.srt.observability.mooncake_trace import (
    MooncakeRequestStage,
    mooncake_trace_func,
    mooncake_trace_slice,
)
from sglang.srt.observability.trace import (
    TraceNullContext,
    TraceReqContext,
    trace_set_thread_info,
)
from sglang.srt.runtime_context import (
    get_device,
    get_memory,
    get_observability,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.device import is_cuda, is_npu
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

_REPLICATED_STATE_TYPES = frozenset(
    {
        StateType.QSA_PENDING,
        StateType.QSA_COMPRESSED,
        StateType.DRAFT_RING,
        StateType.CORRECTOR_RING,
        StateType.REQUEST_ROW,
        StateType.DSA,
        StateType.DSA_TAIL,
    }
)

FAILED_SESSION_RECOVERIES = Counter(
    "sglang:failed_session_recoveries_total",
    "Number of mooncake_session_ids un-blacklisted via probe.",
)

_UINT64_MASK = (1 << 64) - 1


def _mix_room_id(room: int) -> int:
    """Return the SplitMix64 hash of an integer room ID."""
    mixed = (room + 0x9E3779B97F4A7C15) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return (mixed ^ (mixed >> 31)) & _UINT64_MASK


@dataclasses.dataclass
class FailedSessionProbe:
    """Probe schedule of one blacklisted session, in time.monotonic()."""

    last_requested: float
    next_probe_at: float
    interval: float


class _DcpEntryCopy(msgspec.Struct, frozen=True):
    """One KV entry copied token by token over shared token groups."""

    src: MooncakeBufferKey
    src_offset: int
    dst: MooncakeBufferKey
    dst_offset: int
    token_bytes: int
    # contiguous_units() rows of (first src token, first dst token, token count).
    units: np.ndarray

    def to_copy(self) -> Copy:
        offsets = np.array([self.src_offset, self.dst_offset, 0], dtype=np.uint64)
        return Copy(
            src=self.src, dst=self.dst, ranges=self.units * self.token_bytes + offsets
        )


class _DcpDraftSlice(msgspec.Struct, frozen=True):
    """A draft entry whose per-token width differs between peers: each token
    copies `copy_bytes` of heads from `src_offset` to `dst_offset`."""

    entry: int
    src_offset: int
    dst_offset: int
    src_token_bytes: int
    dst_token_bytes: int
    copy_bytes: int


class _DcpIndexK(msgspec.Struct, frozen=True):
    """DSA index-K buffers paired with the peer's, for DCP token relayout."""

    src_keys: Tuple[MooncakeBufferKey, ...]
    dst_keys: Tuple[MooncakeBufferKey, ...]
    # Local base addresses, for packing into the pack buffer.
    src_ptrs: Tuple[int, ...]
    page_bytes: int


def _dcp_draft_slice_copies(
    slices: Sequence[_DcpDraftSlice],
    *,
    src_indices: npt.NDArray[np.int64],
    dst_indices: npt.NDArray[np.int64],
    src_keys: Sequence[MooncakeBufferKey],
    dst_keys: Sequence[MooncakeBufferKey],
) -> List[Copy]:
    """One Copy per sliced draft entry over a batch of token pairs."""
    copies = []
    for s in slices:
        ranges = np.empty((src_indices.size, 3), dtype=np.uint64)
        ranges[:, 0] = s.src_offset + src_indices * s.src_token_bytes
        ranges[:, 1] = s.dst_offset + dst_indices * s.dst_token_bytes
        ranges[:, 2] = s.copy_bytes
        copies.append(Copy(src=src_keys[s.entry], dst=dst_keys[s.entry], ranges=ranges))
    return copies


def _uses_flat_entry_layout(
    *,
    mla_backend: bool,
    force_flat: bool,
    has_layer_ids: bool,
    state_type: Optional[StateType],
    num_src_entries: int,
    num_dst_entries: int,
) -> bool:
    """One region per transfer entry, as opposed to plain MHA's K-then-V split.

    Shared by the transfer and the registration-time stride check so both
    judge the same entries. Unified SWA publishes one page-envelope region
    even on an MHA backend.
    """
    is_single_region_swa = (
        state_type == StateType.SWA and num_src_entries == 1 and num_dst_entries == 1
    )
    return mla_backend or force_flat or has_layer_ids or is_single_region_swa


def _positional_kv_entries(mla_backend: bool, num_layers: int) -> int:
    """Entries a pool that pairs by position registers for num_layers layers when
    it holds nothing but each layer's K and V (one region with MLA)."""
    return (1 if mla_backend else 2) * num_layers


def _valid_mamba_slots(source, destination, position: int) -> bool:
    """Require exactly one live state row per peer before sending KV."""
    try:
        src, dst = source[position], destination[position]
        return len(src) == len(dst) == 1 and int(src[0]) >= 0 and int(dst[0]) >= 0
    except (TypeError, ValueError, IndexError, OverflowError):
        return False


class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
    kvserve = None
    kvserve_enabled = False
    _kvserve_quiescing = False
    sender_trace_module = "mooncake"
    supported_versions = {0: (0, 0), 1: (1, 1)}
    wire_bodies = mooncake_v1.BODIES

    # Implements teardown() below, so runtime PD role switching is supported.
    supports_role_switch = True
    # Bootstrap thread defers the ABORT ack until the transfer worker drains.
    supports_deferred_decode_kv_release = True

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        enable_custom_mem_pool, custom_mem_pool_type = (
            check_mooncake_custom_mem_pool_enabled()
        )
        _validate_efa_allocator_compatibility(
            enable_custom_mem_pool, custom_mem_pool_type
        )
        from sglang.srt.disaggregation.kvserve_runtime import is_enabled

        self.kvserve_enabled = is_enabled()
        if self.kvserve_enabled:
            # Do not negotiate a raw fallback: a compressed peer owns restore slots.
            self.supported_versions = mooncake_v2.VERSIONS
            self.wire_bodies = mooncake_v2.BODIES
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.init_engine()
        self.transport = MooncakeTransport(engine=self.engine)
        # Staging rings and DCP pack buffers by base address: they reach
        # register_fn as bare (ptr, size), and their senders hold that base.
        self._staging_keys: Dict[int, MooncakeBufferKey] = {}
        # STAGING key indices, never reused: memory freed after a rejected
        # registration can come back at the same address under a new key.
        self._staging_key_indices = itertools.count()
        self._local_keys = BufferKeys.for_buffers(
            self.kv_args.kv_data_ptrs or [],
            self.kv_args.aux_data_ptrs or [],
            self.kv_args.state_data_ptrs or [],
        )
        # Prefill only: decode peers by mooncake session id.
        self._peers: Dict[str, MooncakePeer] = {}
        # Prefill only: the session id each decode rank (host, port) registered
        # in hv1, whose messages name the rank by that address.
        self._peer_sessions: Dict[Tuple[str, int], str] = {}
        self.register_buffer_to_engine()
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        self.enable_room_queue_sharding = (
            envs.SGLANG_MOONCAKE_ENABLE_ROOM_QUEUE_SHARDING.get()
        )
        self.draft_kv_tensors = None
        self._draft_head_packer = None
        self._draft_head_packer_lock = threading.Lock()
        # PP and CP-TP group sharing keep the per-token TP-up path.
        self._gathers_tp_up_state = (
            is_cuda()
            and self.pp_size == 1
            and not get_parallel().enable_cp_tp_group_sharing
        )
        self._tp_up_scratch = tp_up_gather.GatherScratchPool(
            engine=self.engine, gpu_id=self.kv_args.gpu_id
        )
        self.max_transfer_batch_indices = (
            envs.SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES.get()
        )
        self.enable_trace = get_observability().enable_trace
        # Set by teardown() to make worker threads exit (P<->D role switch).
        self._stopped = False
        self._worker_threads: List[threading.Thread] = []
        # Checked in every role, so a bad value fails startup rather than a
        # later decode -> prefill role switch.
        self.enable_failed_session_probe = envs.SGLANG_ENABLE_FAILED_SESSION_PROBE.get()
        if self.enable_failed_session_probe:
            self.failed_session_probe_interval = (
                envs.SGLANG_FAILED_SESSION_PROBE_INTERVAL_S.get()
            )
            self.failed_session_probe_max_interval = (
                envs.SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S.get()
            )
            self.failed_session_idle_timeout = (
                envs.SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S.get()
            )
            if not (
                0
                < self.failed_session_probe_interval
                <= self.failed_session_probe_max_interval
            ):
                raise ValueError(
                    "Need 0 < SGLANG_FAILED_SESSION_PROBE_INTERVAL_S <= "
                    "SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S"
                )
            if self.failed_session_idle_timeout <= 0:
                raise ValueError(
                    "SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S must be positive"
                )
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # Weak, like fan_in_rejections: rooms still bound to a replaced Peer
            # keep failing fast, and its entries go when the last such room does.
            self.peer_failures: weakref.WeakKeyDictionary[MooncakePeer, int] = (
                weakref.WeakKeyDictionary()
            )
            self.failed_peers: weakref.WeakSet[MooncakePeer] = weakref.WeakSet()
            # Only the probe loop fills this, for current Peers; empty when the
            # probe is off.
            self.failed_peer_probes: Dict[MooncakePeer, FailedSessionProbe] = {}
            # KV-shard pairing rejections (see _reject_decode_without_fan_in).
            # Unlike failed_peers, a successful probe does not lift these.
            self.fan_in_rejections: weakref.WeakKeyDictionary[MooncakePeer, str] = (
                weakref.WeakKeyDictionary()
            )
            self.session_lock = threading.Lock()
            self.start_prefill_thread()
            # Determine the number of threads to use for kv sender
            cpu_count = os.cpu_count()
            transfer_thread_pool_size = (
                envs.SGLANG_DISAGGREGATION_THREAD_POOL_SIZE.get()
            )
            if transfer_thread_pool_size is None:
                transfer_thread_pool_size = min(max(4, int(0.5 * cpu_count) // 8), 12)
            transfer_queue_size = envs.SGLANG_DISAGGREGATION_QUEUE_SIZE.get()
            self.transfer_queues: List[FastQueue] = [
                FastQueue() for _ in range(transfer_queue_size)
            ]
            assert transfer_thread_pool_size >= transfer_queue_size, (
                f"The environment variable SGLANG_DISAGGREGATION_THREAD_POOL_SIZE={transfer_thread_pool_size} must be "
                f"greater than or equal to SGLANG_DISAGGREGATION_QUEUE_SIZE={transfer_queue_size}."
            )
            self.executors = [
                concurrent.futures.ThreadPoolExecutor(
                    transfer_thread_pool_size // transfer_queue_size,
                    initializer=bind_thread_to_device,
                    initargs=(self.kv_args.gpu_id,),
                )
                for _ in range(transfer_queue_size)
            ]
            self.enable_custom_mem_pool, self.custom_mem_pool_type = (
                check_mooncake_custom_mem_pool_enabled()
            )
            self._staging_ctx = PrefillStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_buffers(len(self.transfer_queues))
            for i, (queue, executor) in enumerate(
                zip(self.transfer_queues, self.executors)
            ):
                # Track the thread so teardown() can join it: otherwise every
                # P->D->P flip that re-enters PREFILL leaks threads
                # (each parked forever in FastQueue.get()).
                # transfer_worker makes device calls (wait_event.synchronize());
                # a thread without a current device would run them on device 0
                # and open a second context on another rank's GPU.
                t = threading.Thread(
                    target=run_on_device,
                    args=(
                        self.kv_args.gpu_id,
                        self.transfer_worker,
                        queue,
                        executor,
                        (
                            self._staging_ctx.buffers[i]
                            if self.enable_staging and self._staging_ctx.buffers
                            else None
                        ),
                        i,
                    ),
                    daemon=True,
                )
                t.start()
                self._worker_threads.append(t)
            if self.enable_failed_session_probe:
                self._failed_session_probe_shutdown = threading.Event()
                t = threading.Thread(
                    target=self._failed_session_probe_loop,
                    name="MooncakeFailedSessionProbe",
                    daemon=True,
                )
                t.start()
                self._worker_threads.append(t)
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self._staging_ctx = DecodeStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_allocator()
            self.start_decode_thread()

    def init_engine(self):
        self.engine = get_mooncake_transfer_engine()

    def _kv_args_registrations(self) -> List[Registration]:
        """KV, aux and state buffers; the transport dedups regions the unified
        pool reports as both KV and mamba state."""
        keyed_ptrs = self._local_keys.pair(
            self.kv_args.kv_data_ptrs or [],
            self.kv_args.aux_data_ptrs or [],
            self.kv_args.state_data_ptrs or [],
        )
        lens = dict(
            self._local_keys.pair(
                self.kv_args.kv_data_lens or [],
                self.kv_args.aux_data_lens or [],
                self.kv_args.state_data_lens or [],
            )
        )
        return [
            Registration(
                key=key,
                ptr=ptr,
                length=lens[key],
                device=-1 if key.kind == BufferKind.AUX else self.kv_args.gpu_id,
            )
            for key, ptr in keyed_ptrs
        ]

    def register_buffer_to_engine(self):
        self.transport.register_all(self._kv_args_registrations())

    def deregister_buffer_to_engine(self):
        self.transport.deregister([r.key for r in self._kv_args_registrations()])

        if hasattr(self, "connection_pool"):
            with self.connection_lock:
                self.connection_pool.clear()

    def teardown(self) -> None:
        """Stop worker threads and release transport resources so this
        KVManager can be discarded during a P<->D role switch.

        The KV cache pool memory is owned by the scheduler and is NOT freed
        here; only mooncake-side registrations / sockets are released.
        """
        # Codec/TX drain still needs the ACK/READY listeners and sockets. Never
        # stop that control plane first. Failed drain deliberately leaves its
        # registered arenas and owner alive rather than freeing unsettled work.
        if self.kvserve is not None:
            self.kvserve.assert_close_owner()
            self._kvserve_quiescing = True
            self.kvserve.close()
            self.kvserve = None
        self._stopped = True

        # Stop the failed-session probe loop (PREFILL role) if running.
        probe_shutdown = getattr(self, "_failed_session_probe_shutdown", None)
        if probe_shutdown is not None:
            probe_shutdown.set()

        # Stop the heartbeat checker thread (DECODE role) if running.
        heartbeat_shutdown = getattr(self, "_heartbeat_shutdown", None)
        if heartbeat_shutdown is not None:
            heartbeat_shutdown.set()

        # Transfer workers (PREFILL role) park in FastQueue.get(), which has no
        # timeout; push a None sentinel per shard to wake and stop them so the
        # join below returns instead of leaking the thread.
        for queue in getattr(self, "transfer_queues", []):
            try:
                queue.put(None)
            except Exception:
                logger.exception(
                    "Failed to signal mooncake transfer worker on teardown"
                )

        # Shutdown thread pool executors (PREFILL role).
        for executor in getattr(self, "executors", []):
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                # Python < 3.9 does not support cancel_futures
                executor.shutdown(wait=False)
            except Exception:
                logger.exception("Failed to shutdown executor on teardown")
        self.executors = []

        # Join workers before touching their sockets: ZMQ sockets aren't
        # thread-safe, so don't close server_socket while a worker may poll it.
        workers_alive = False
        for t in self._worker_threads:
            t.join(timeout=3.0)
            workers_alive |= t.is_alive()
        self._worker_threads = []

        # Drop the queues so their buffered tasks/senders are released too.
        self.transfer_queues = []

        # Close cached PUSH sockets (used by _connect for status sync).
        with self._socket_lock:
            for sock in self._socket_cache.values():
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
            for monitor in self._monitor_cache.values():
                try:
                    monitor.close()
                except Exception:
                    pass
            self._socket_cache.clear()
            self._monitor_cache.clear()

        try:
            self.server_socket.close(linger=0)
        except Exception:
            logger.exception("Failed to close mooncake server_socket during teardown")

        # destroy() force-closes every socket in the context; plain term()
        # would block waiting on them.
        try:
            self._zmq_ctx.destroy(linger=0)
        except Exception:
            logger.exception("Failed to destroy mooncake zmq context during teardown")

        try:
            if workers_alive:
                self._tp_up_scratch.abandon()
            else:
                self._tp_up_scratch.close()
        except Exception:
            logger.exception("Failed to release TP-up gather scratch on teardown")
        # Deregister memory from the transfer engine, staging buffers included.
        try:
            self.transport.close()
        except Exception:
            logger.exception("Failed to deregister buffers during teardown")
        if hasattr(self, "connection_pool"):
            with self.connection_lock:
                self.connection_pool.clear()

        if isinstance(self.request_status, PPConsensusStore):
            self.request_status.close()

        logger.info(
            "MooncakeKVManager torn down (was role=%s)",
            self.disaggregation_mode.value,
        )

    # ------------------------------------------------------------------
    # Staging buffer methods (all delegate to staging_handler.py)
    # ------------------------------------------------------------------

    def register_staging_room_bootstrap(self, room, bootstrap_infos, receiver):
        self._staging_ctx.room_bootstrap[room] = bootstrap_infos
        self._staging_ctx.room_receivers[room] = receiver

    def _new_staging_key(self) -> MooncakeBufferKey:
        return MooncakeBufferKey(BufferKind.STAGING, next(self._staging_key_indices))

    def set_kv_buffer_tensors(
        self,
        k_buffers: list,
        v_buffers: list,
        page_size: int,
        slot_layer_ids: Optional[List[int]] = None,
    ):
        super().set_kv_buffer_tensors(k_buffers, v_buffers, page_size, slot_layer_ids)
        if self.kvserve_enabled:
            from sglang.srt.disaggregation.mooncake.kvserve_optimized import (
                OptimizedKVServeAdapter,
            )

            self.kvserve = OptimizedKVServeAdapter(
                self, k_buffers, v_buffers, page_size, slot_layer_ids
            )

    def _register_staging_memory(self, ptr: int, size: int) -> None:
        key = self._new_staging_key()
        self.transport.register(key, ptr, size, self.kv_args.gpu_id)
        self._staging_keys[ptr] = key

    def _register_draft_staging(
        self, regions: List[Tuple[int, int]]
    ) -> List[MooncakeBufferKey]:
        """Register the draft head packer's buffers in one batch; returns
        their keys. The packer addresses them by key, never by pointer."""
        keys = [self._new_staging_key() for _ in regions]
        self.transport.register_all(
            [
                Registration(key=key, ptr=ptr, length=size, device=self.kv_args.gpu_id)
                for key, (ptr, size) in zip(keys, regions)
            ]
        )
        return keys

    def _init_staging_buffers(self, count: int):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_buffers,
        )

        self._staging_ctx.buffers = init_staging_buffers(
            self._register_staging_memory,
            self.kv_args,
            count,
            get_schedule().chunked_prefill_size,
            device_type=get_device().device,
        )
        self.kv_buffer_tensors = None

    def _init_staging_allocator(self):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_allocator,
        )

        self._staging_ctx.allocator = init_staging_allocator(
            self._register_staging_memory,
            self.kv_args,
            device_type=get_device().device,
        )
        self.kv_buffer_tensors = None

    def _try_create_staging_strategy(self, staging_buffer):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return None
        from sglang.srt.disaggregation.common.staging_handler import (
            PrefillStagingStrategy,
        )

        return PrefillStagingStrategy(self, staging_buffer)

    def _do_staging_transfer(
        self,
        staging_strategy,
        kv_chunk,
        req,
        peer: MooncakePeer,
        chunked_dst_kv_indice,
        executor,
        queue,
    ):
        """Execute staging transfer for one chunk. Returns (ret, deferred).

        Handles readiness check, transfer, and CHUNK_READY notification; a chunk
        that cannot fit returns -1 (the caller fails only this room) instead of
        falling back to the slice path, which would leak the decode-side
        allocation. deferred=True means caller should re-enqueue and break.
        """
        # Watermarks describe the decode's staging ring, which a re-registration
        # of the same decode keeps: look them up by session id, not by Peer.
        ready, chunk_idx, c_offset, _, _ = staging_strategy.check_ready(
            req,
            kv_chunk.index_slice.start,
            len(kv_chunk.prefill_kv_indices),
            peer.session_id,
        )
        if not ready:
            from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

            if c_offset == StagingAllocator.ALLOC_OVERSIZED:
                # Fail this room, not the worker thread: the same prefill still
                # serves other (same-TP, non-staging) decode instances.
                logger.warning_once(
                    "[Staging] a chunk exceeds the staging ring; failing affected "
                    "requests. Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB or "
                    "reduce chunked_prefill_size."
                )
                return (-1, False)
            # Not ready yet: wait (bounded) for a watermark advance, then
            # re-enqueue to retry. A plain block-until-ready would head-of-line
            # block other rooms on this single worker thread.
            with self._staging_ctx.watermark_cv:
                self._staging_ctx.watermark_cv.wait(STAGING_WATERMARK_WAIT_S)
            queue.put(kv_chunk)
            return (-1, True)

        ret = staging_strategy.transfer(
            peer,
            kv_chunk.prefill_kv_indices,
            c_offset,
            peer.layout.staging_total_size - c_offset,
        )
        if ret == -1:
            # Doesn't fit the ring: fail this room (caller's ret != 0 path), do
            # not fall back to the slice path (leaks the decode-side allocation).
            logger.warning_once(
                "[Staging] a chunk does not fit the staging ring; failing affected "
                "requests. Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB or "
                "reduce chunked_prefill_size."
            )
            return (-1, False)
        if ret == 0:
            logger.info_once("[Staging] Sending KV through the decode staging buffer")
            self.send_chunk_ready(
                room=req.room,
                chunk_idx=chunk_idx,
                page_start=kv_chunk.index_slice.start,
                num_pages=len(kv_chunk.prefill_kv_indices),
                writer_id=req.mooncake_session_id,
                targets=[(req.endpoint, req.dst_port)],
            )
        return (ret, False)

    def _prefetch_staging_reqs(self, room: int, upto_tokens: Optional[int] = None):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return

        # The scheduler thread reads while _on_transfer adds the room's other peers.
        room_infos = list(self.transfer_infos.get(room, {}).items())
        needs_staging = any(
            not tinfo.is_dummy and peer.layout.attn_tp_size != self.attn_tp_size
            for peer, tinfo in room_infos
        )
        if not needs_staging:
            return

        from sglang.srt.disaggregation.common.staging_handler import (
            prefetch_staging_reqs,
        )

        prefetch_staging_reqs(
            room,
            self._staging_infos(room),
            self.kv_buffer_tensors,
            get_schedule().chunked_prefill_size,
            self._staging_ctx.prefetch_requested,
            self._staging_ctx.prefetch_sockets,
            requester_pp_rank=self.pp_rank,
            upto_tokens=upto_tokens,
            encode_request=self.encode_to_decode,
        )

    def send_kvcache_staged(
        self,
        peer: MooncakePeer,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_staging_offset: int,
        dst_staging_size: int,
        staging_buffer=None,
    ) -> int:
        """Transfer KV cache via staging buffers (gather -> bulk RDMA -> scatter on decode)."""
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            compute_staging_layout,
            resolve_total_kv_heads,
        )

        if self.kv_buffer_tensors is None or staging_buffer is None:
            return -1

        layout = peer.layout
        k_buffers = self.kv_buffer_tensors["k_buffers"]
        v_buffers = self.kv_buffer_tensors["v_buffers"]
        page_size = self.kv_buffer_tensors["page_size"]
        num_layers = len(k_buffers)
        head_dim = k_buffers[0].shape[-1]
        dtype_size = k_buffers[0].element_size()

        total_kv_heads = resolve_total_kv_heads(self.kv_args, self.attn_tp_size)

        local_tp_rank = self.kv_args.engine_rank % self.attn_tp_size
        src_head_start, num_heads_to_send, _, _ = compute_head_slice_params(
            self.attn_tp_size,
            layout.attn_tp_size,
            local_tp_rank,
            layout.tp_rank,
            total_kv_heads,
        )

        num_tokens = len(prefill_kv_indices) * page_size
        per_layer_bytes = num_tokens * num_heads_to_send * head_dim * dtype_size
        local_bytes = per_layer_bytes * num_layers * 2

        if self.pp_size > 1:
            # Pair staging slots in [all K, all V] order; draft buffers make
            # kv_data_ptrs diverge from this layout.
            src_slot_ids = (
                self.kv_buffer_tensors.get("slot_layer_ids")
                or self.kv_args.kv_layer_ids
            )
            dst_slot_ids = layout.staging_slot_layer_ids or layout.kv_layer_ids
            if src_slot_ids or dst_slot_ids:
                pairs = build_transfer_entry_pairs(
                    src_slot_ids,
                    dst_slot_ids,
                    num_layers * 2,
                    len(dst_slot_ids),
                )
                dst_num_layers = len(dst_slot_ids) // 2
            else:
                # Without layer ids (plain MHA) pair as get_mha_kv_ptrs_with_pp does:
                # a decode holding every layer takes this stage's slots from its start.
                dst_num_layers = len(peer.keys.kv) // 2
                start = (
                    0
                    if dst_num_layers == num_layers
                    else self.kv_args.prefill_start_layer
                )
                # A decode's draft entries need not have staging slots, so they would
                # shift the V offset; refuse them rather than write a wrong slot.
                if layout.num_draft_entries or start + num_layers > dst_num_layers:
                    raise RuntimeError(
                        "Positional staging pairing does not cover this layout: "
                        f"stage has {num_layers} layers from layer {start}, decode "
                        f"has {dst_num_layers} layers and "
                        f"{layout.num_draft_entries} draft entries"
                    )
                pairs = [(i, start + i) for i in range(num_layers)] + [
                    (num_layers + i, dst_num_layers + start + i)
                    for i in range(num_layers)
                ]
        else:
            pairs = None
            dst_num_layers = num_layers

        num_writers, writer_rank_bytes, total_staging_needed = compute_staging_layout(
            self.attn_tp_size,
            layout.attn_tp_size,
            layout.tp_rank,
            total_kv_heads,
            num_tokens,
            head_dim * dtype_size,
            dst_num_layers,
        )
        writer_idx = local_tp_rank % num_writers if num_writers > 1 else 0
        rank_offset = sum(writer_rank_bytes[:writer_idx])

        if not staging_buffer.fits(local_bytes):
            logger.warning(
                f"Prefill staging too small for {local_bytes} bytes, falling back"
            )
            return -1
        if dst_staging_size < total_staging_needed:
            logger.warning(
                f"Decode staging too small: need {total_staging_needed} bytes "
                f"for {dst_num_layers} layers, have {dst_staging_size}, falling back"
            )
            return -1

        from sglang.srt.disaggregation.common.staging_buffer import (
            gather_all_layers_to_staging,
        )

        gather_all_layers_to_staging(
            k_buffers,
            v_buffers,
            prefill_kv_indices,
            staging_buffer,
            src_head_start,
            num_heads_to_send,
            page_size,
            buffers_aligned_16=self.kv_buffer_tensors.get(
                STAGING_COPY_BUFFERS_ALIGNED_16_KEY, False
            ),
        )

        # The chunk's offset in the peer's single staging ring.
        dst_start = dst_staging_offset + rank_offset
        if pairs is None:
            blocks = [(0, dst_start, local_bytes)]
        else:
            blocks = [
                (
                    src_idx * per_layer_bytes,
                    dst_start + dst_idx * per_layer_bytes,
                    per_layer_bytes,
                )
                for src_idx, dst_idx in pairs
            ]
        ret = self._transfer_copies(
            peer,
            [
                Copy(
                    src=self._staging_keys[staging_buffer.get_ptr()],
                    dst=PEER_STAGING_KEY,
                    ranges=copy_ranges(blocks),
                )
            ],
        )
        if ret != 0:
            raise RuntimeError(
                f"[Staging] Bulk RDMA transfer failed with ret={ret}. "
                f"src_ptr=0x{staging_buffer.get_ptr():x}, "
                f"dst_offset={dst_start}, size={local_bytes}. "
                f"The decode staging buffer may not be properly registered."
            )
        return ret

    def _transfer_copies(self, peer: MooncakePeer, copies: List[Copy]) -> int:
        """Write `copies` to a decode peer through the transport; 0 on success."""
        if not any(len(c.ranges) for c in copies):
            return 0
        result = self.transport.status_all(
            self.transport.write_all(peer.remote, copies)
        )
        if result.status is not Status.DONE:
            logger.error(
                "Transfer to session %s did not complete (%s): %s",
                peer.session_id,
                result.status.name,
                result.reason,
            )
            return -1
        return 0

    def _send_raw_blocks(self, session_id: str, transfer_blocks) -> int:
        # A gather scratch has no transport buffer key, so this calls the engine
        # the way the transport does for keyed writes.
        if not transfer_blocks:
            return 0
        src_addrs, dst_addrs, lengths = zip(*transfer_blocks)
        # The decode side is blocked on this KV, so it rides the foreground lane.
        return self.engine.batch_transfer_sync(
            session_id,
            list(src_addrs),
            list(dst_addrs),
            list(lengths),
            TransferIntent.FOREGROUND,
        )

    def _gathers_state_to(self, dst_attn_tp_size: int) -> bool:
        return self.attn_tp_size < dst_attn_tp_size and self._gathers_tp_up_state

    def _draft_ring_rows_replicated(self, i: int, layout: PeerLayout) -> bool:
        """Only copy full-head rows directly when both peers agree on every stride."""
        if not getattr(self.kv_args, "draft_kv_ring_whole_heads", False):
            return False
        if i >= len(layout.state_item_lens):
            return False
        src = self.kv_args.state_item_lens[i]
        return bool(src) and list(src) == list(layout.state_item_lens[i])

    def _gathers_head_slices_of(
        self, i: int, st: StateType, layout: PeerLayout
    ) -> bool:
        if st not in (StateType.SWA, StateType.DRAFT_RING):
            return False
        if self.is_mla_backend or self.is_hybrid_mla_backend:
            return False
        if not self._gathers_state_to(layout.attn_tp_size):
            return False
        # Replicated rows are sent whole by one rank.
        if st == StateType.DRAFT_RING and (
            not self.kv_args.draft_kv_ring_paged
            or self._draft_ring_rows_replicated(i, layout)
        ):
            return False
        # The gather kernel copies one width for every entry.
        src_lens = self.kv_args.state_item_lens[i]
        dst_lens = layout.state_item_lens[i] if i < len(layout.state_item_lens) else []
        return (
            len(src_lens) == len(dst_lens)
            and len(set(src_lens)) == 1
            and len(set(dst_lens)) == 1
        )

    def _state_stride_mismatch(
        self,
        *,
        num_src_entries: int,
        num_dst_entries: int,
        item_lens: list[int],
        dst_item_lens: list[int],
        state_type: Optional[StateType] = None,
        force_flat: bool = False,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
    ) -> Optional[str]:
        """First entry whose decode stride differs from prefill's, else None.

        The destination is addressed as ``dst_ptr + dst_index * src_item_len``,
        so mapped entries must agree on the stride or the write lands in the
        wrong slot.
        """
        label = "KV" if state_type is None else state_type
        has_layer_ids = bool(src_layer_ids or dst_layer_ids)
        if not _uses_flat_entry_layout(
            mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
            force_flat=force_flat,
            has_layer_ids=has_layer_ids,
            state_type=state_type,
            num_src_entries=num_src_entries,
            num_dst_entries=num_dst_entries,
        ):
            # The MHA branch splits the entries into K/V and is not covered.
            return None
        allow_dst_elision = allows_dst_elision(
            state_type,
            is_mla_backend=self.is_mla_backend,
            is_hybrid_mla_backend=self.is_hybrid_mla_backend,
        )
        if has_layer_ids:
            pairs = build_transfer_entry_pairs(
                src_layer_ids or [],
                dst_layer_ids or [],
                num_src_entries,
                num_dst_entries,
                allow_positional_fallback=self.pp_size == 1,
            )
            for i, j in pairs:
                if j >= len(dst_item_lens):
                    return (
                        f"{label} decode published {len(dst_item_lens)} item "
                        f"lengths but paired entry dst[{j}] needs one"
                    )
                if is_elided_entry(
                    item_lens[i],
                    dst_item_lens,
                    j,
                    allow_dst_elision=allow_dst_elision,
                ):
                    # One peer elided this entry (a shared-topk index-K or a shared-KV
                    # consumer's latent rows); no bytes move, so no stride to match.
                    continue
                if item_lens[i] != dst_item_lens[j]:
                    return (
                        f"{label} item length mismatch for paired "
                        f"entries src[{i}]={item_lens[i]} "
                        f"dst[{j}]={dst_item_lens[j]}"
                    )
            return None
        # The PP helper only selects by position: slice entry indices.
        _, _, layers_current_pp_stage = self.get_mla_kv_ptrs_with_pp(
            list(range(num_src_entries)), list(range(num_dst_entries)), state_type
        )
        # Lens are parallel to pointers, so the same slice gives each entry's
        # decode stride.
        _, mapped_dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
            item_lens, dst_item_lens, state_type
        )
        if len(mapped_dst_lens) < layers_current_pp_stage:
            return (
                f"{label} decode published {len(mapped_dst_lens)} item "
                f"lengths for this stage's {layers_current_pp_stage} entries"
            )
        for layer_id in range(layers_current_pp_stage):
            if is_elided_entry(
                item_lens[layer_id],
                mapped_dst_lens,
                layer_id,
                allow_dst_elision=allow_dst_elision,
            ):
                continue  # Elided by one peer; see the paired loop above.
            if item_lens[layer_id] != mapped_dst_lens[layer_id]:
                return (
                    f"{label} item length mismatch for positional "
                    f"entry {layer_id}: prefill={item_lens[layer_id]} "
                    f"decode={mapped_dst_lens[layer_id]}"
                )
        return None

    def _reject_decode_without_fan_in(
        self, peer: MooncakePeer, required_dst_info_num: int
    ) -> None:
        """Reject a decode that does not pull from every KV-sharded prefill
        rank, as for a layout mismatch: every request from it fails instead of
        finishing with only some of its KV pages."""
        mismatch = self._kv_shard_fan_in_mismatch(required_dst_info_num)
        if mismatch is None:
            return
        with self.session_lock:
            if peer.layout_rejection is not None or peer in self.fan_in_rejections:
                return
            self.fan_in_rejections[peer] = mismatch
        logger.error(
            "Rejecting transfers to decode session %s: %s",
            peer.session_id,
            mismatch,
        )

    def _on_register(self, registration: KVArgsRegisterInfo) -> None:
        peer = self._import_peer(registration)
        peer = self._validate_peer(peer)
        self._publish_peer(peer)

        if peer.layout_rejection is not None:
            logger.error(
                "Rejecting transfers to decode session %s: %s",
                peer.session_id,
                peer.layout_rejection,
            )
        else:
            logger.debug("Registered KVArgs from %s", peer.session_id)

    def _import_peer(self, registration: KVArgsRegisterInfo) -> MooncakePeer:
        layout = registration.layout
        dcp_token_item_lens = self._prepare_dcp_layout(layout)
        remote = self.transport.import_buffers(
            registration.desc, registration.export_keys
        )
        return MooncakePeer(
            addr=registration.addr,
            kvserve=registration.kvserve,
            session_id=registration.session_id,
            remote=remote,
            keys=registration.keys,
            layout=layout,
            has_elided_kv=0 in layout.kv_item_lens,
            dcp_token_item_lens=dcp_token_item_lens,
            layout_rejection=None,
            state_strides_validated=False,
        )

    def _validate_peer(self, peer: MooncakePeer) -> MooncakePeer:
        """Keep the layout verdict on the registration used by each room."""
        kv_mismatch = self._kv_layout_mismatch(peer)
        fully_checked, state_mismatch = self._validate_peer_state_layout(peer)
        mismatch = kv_mismatch or state_mismatch
        if self.kvserve_enabled != (peer.kvserve is not None):
            mismatch = "Both peers must agree on KVServe compression"
        self.check_peer_aux_buffer_count(peer.session_id, len(peer.keys.aux))
        return msgspec.structs.replace(
            peer,
            layout_rejection=mismatch,
            state_strides_validated=mismatch is None and fully_checked,
        )

    def _publish_peer(self, peer: MooncakePeer) -> None:
        with self.session_lock:
            previous = self._peers.get(peer.session_id)
            self._peers[peer.session_id] = peer
            # Rooms still bound to the previous Peer keep its failure and
            # rejection state; only probing it stops.
            if previous is not None:
                self.failed_peer_probes.pop(previous, None)

        # Versioned TRANSFER and staging messages look up the session by address.
        if self.peer_wire_version(*peer.addr).header_ver:
            self._peer_sessions[peer.addr] = peer.session_id
        else:
            self._peer_sessions.pop(peer.addr, None)

    def _prepare_dcp_layout(self, layout: PeerLayout) -> Optional[List[int]]:
        """Return token widths in prefill entry order when decode needs relayout."""
        if not self.requires_dcp_relayout(layout.dcp_size, layout.dcp_rank):
            return None

        num_entries = len(self.kv_args.kv_item_lens)
        dst_item_lens: List[Optional[int]]
        if is_npu() and layout.kv_item_lens:
            if self.kv_args.kv_layer_ids or layout.kv_layer_ids:
                dst_indices = resolve_dcp_dst_entry_indices(
                    self.kv_args.kv_layer_ids,
                    layout.kv_layer_ids,
                    num_entries,
                    len(layout.kv_item_lens),
                )
                dst_item_lens = [layout.kv_item_lens[j] for j in dst_indices]
            else:
                _, dst_item_lens, _ = self.get_mla_kv_ptrs_with_pp(
                    self.kv_args.kv_item_lens, layout.kv_item_lens
                )
        else:
            num_draft = self.kv_args.num_draft_entries
            num_target = num_entries - num_draft
            dst_item_lens = [layout.kv_item_len] * num_target + [None] * num_draft

        token_item_lens = self.prepare_dcp_token_item_lens(
            dst_item_lens,
            layout.dcp_size,
            draft_rows_collapsed=layout.draft_rows_dcp_collapsed,
        )
        self._init_dcp_pack_buffers_once(layout.dcp_size, include_draft=True)
        return token_item_lens

    def _kv_layout_mismatch(self, peer: MooncakePeer) -> Optional[str]:
        """Reject a decode peer whose KV page stride differs from ours.

        ``send_kvcache`` addresses the decode pool as ``dst_ptr + page *
        item_len`` with OUR ``item_len``. If the roles allocated different KV
        layouts (e.g. a DSA model whose prefill and decode pick different
        attention backends, or a different ``--kv-cache-dtype``), every page
        lands at the wrong offset and the last pages run past the peer's buffer.

        Checked for MLA pools, pools that publish KV layer ids, and plain MHA
        pools at the same attn TP size; not for TP-sliced MHA.
        """
        layout = peer.layout
        if (
            not self.kv_args.kv_item_lens
            or not layout.kv_item_lens
            or peer.requires_dcp_relayout
            # `_validate_envelope_kv_layout` checks the unified-memory envelope.
            or get_memory().enable_unified_memory
            or get_parallel().enable_dsa_cache_layer_split
            # TP-sliced MHA (`send_kvcache_slice`) has a different stride by design.
            or not (
                self.is_mla_backend
                or self.is_hybrid_mla_backend
                or self.attn_tp_size == layout.attn_tp_size
            )
        ):
            return None
        try:
            if self._slices_draft_heads(layout):
                mismatch = self._sliced_draft_kv_mismatch(peer)
            elif _uses_flat_entry_layout(
                mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
                force_flat=False,
                has_layer_ids=bool(self.kv_args.kv_layer_ids or layout.kv_layer_ids),
                state_type=None,
                num_src_entries=len(self.kv_args.kv_data_ptrs),
                num_dst_entries=len(peer.keys.kv),
            ):
                mismatch = self._state_stride_mismatch(
                    num_src_entries=len(self.kv_args.kv_data_ptrs),
                    num_dst_entries=len(peer.keys.kv),
                    item_lens=self.kv_args.kv_item_lens,
                    dst_item_lens=layout.kv_item_lens,
                    src_layer_ids=self.kv_args.kv_layer_ids,
                    dst_layer_ids=layout.kv_layer_ids,
                )
            else:
                mismatch = self._mha_kv_stride_mismatch(peer)
        except Exception as e:
            # Same policy as the state check: never kill the bootstrap thread.
            logger.warning(
                "Could not pre-check the KV layout for session %s: %s",
                peer.session_id,
                e,
            )
            return None
        if mismatch is None:
            return None
        return (
            f"PD KV layout mismatch ({mismatch}, page_size="
            f"{self.kv_args.page_size}). Prefill and decode allocated different "
            "KV cache layouts, e.g. different DSA attention backends "
            "(--dsa-prefill-backend / --dsa-decode-backend) or --kv-cache-dtype; "
            "use the same settings on both roles."
        )

    def _slices_draft_heads(self, layout: PeerLayout) -> bool:
        """Whether ``send_kvcache`` head-slices the MHA draft K/V appended to a
        hybrid-MLA pool. Drafts without a head count, or as wide on both sides
        (one replicated head per rank), keep whole pages as on main."""
        return (
            self.is_hybrid_mla_backend
            and layout.attn_tp_size != self.attn_tp_size
            and self.kv_args.draft_kv_head_num > 0
            and layout.kv_item_lens[-1:] != self.kv_args.kv_item_lens[-1:]
        )

    def _skips_replicated_target_kv(self, layout: PeerLayout) -> bool:
        """Hybrid-MLA target KV is the same on every prefill rank that feeds one
        decode rank of a smaller attention TP; only the first of them sends it."""
        return (
            self.attn_tp_size > layout.attn_tp_size
            and (self.kv_args.engine_rank % self.attn_tp_size)
            % (self.attn_tp_size // layout.attn_tp_size)
            != 0
            and self.is_hybrid_mla_backend
        )

    def _draft_head_slice_copies(
        self,
        peer: MooncakePeer,
        src_pages: npt.NDArray[np.int32],
        dst_pages: npt.NDArray[np.int32],
    ) -> List[Copy]:
        """One head-sliced copy per draft K/V entry, paired by layer id. Raises
        ValueError or RuntimeError if the draft does not split into whole heads."""
        kv_args, layout = self.kv_args, peer.layout
        if not (kv_args.kv_layer_ids and layout.kv_layer_ids) or len(
            layout.kv_item_lens
        ) != len(peer.keys.kv):
            raise ValueError("needs layer IDs on both peers and decode item lengths")
        num_target = len(kv_args.kv_data_ptrs) - kv_args.num_draft_entries
        ranges, copies = {}, []
        for i, j in build_transfer_entry_pairs(
            kv_args.kv_layer_ids,
            layout.kv_layer_ids,
            len(kv_args.kv_data_ptrs),
            len(peer.keys.kv),
        ):
            if i < num_target:
                continue
            lens = (kv_args.kv_item_lens[i], layout.kv_item_lens[j])
            if lens not in ranges:
                ranges[lens] = paged_segment_ranges(
                    src_page_indices=src_pages,
                    dst_page_indices=dst_pages,
                    src_page_bytes=lens[0],
                    dst_page_bytes=lens[1],
                    segments=token_major_head_segments(
                        total_kv_heads=kv_args.draft_kv_head_num * self.attn_tp_size,
                        src_item_len=lens[0],
                        dst_item_len=lens[1],
                        page_size=kv_args.page_size,
                        src_attn_tp_size=self.attn_tp_size,
                        dst_attn_tp_size=layout.attn_tp_size,
                        src_tp_rank=kv_args.engine_rank,
                        dst_tp_rank=layout.tp_rank,
                    ),
                )
            copies.append(
                Copy(
                    src=self._local_keys.kv[i], dst=peer.keys.kv[j], ranges=ranges[lens]
                )
            )
        return copies

    def _sliced_draft_kv_mismatch(self, peer: MooncakePeer) -> Optional[str]:
        """Target entries are copied whole, so their strides must match; draft
        entries must split into the heads ``send_kvcache`` sends."""
        no_pages = np.empty(0, dtype=np.int32)
        try:
            self._draft_head_slice_copies(peer, no_pages, no_pages)
        except (ValueError, RuntimeError) as e:
            # The caller admits the peer on an exception, so return the reason.
            return f"head-sliced draft KV: {e}"
        num_target = len(self.kv_args.kv_data_ptrs) - self.kv_args.num_draft_entries
        return self._state_stride_mismatch(
            num_src_entries=num_target,
            num_dst_entries=len(peer.keys.kv),
            item_lens=self.kv_args.kv_item_lens[:num_target],
            dst_item_lens=peer.layout.kv_item_lens,
            src_layer_ids=self.kv_args.kv_layer_ids[:num_target],
            dst_layer_ids=peer.layout.kv_layer_ids,
        )

    def _mha_kv_stride_mismatch(self, peer: MooncakePeer) -> Optional[str]:
        """Plain MHA K/V entries, paired as ``_send_kvcache_generic`` pairs them.

        Item lengths are parallel to pointers, so slicing them with
        ``get_mha_kv_ptrs_with_pp`` gives each sent entry's decode stride.
        """
        src_lens, dst_lens = self.kv_args.kv_item_lens, peer.layout.kv_item_lens
        if len(src_lens) != len(self.kv_args.kv_data_ptrs) or len(dst_lens) != len(
            peer.keys.kv
        ):
            return None  # Lengths not parallel to the pointers: cannot pair them.
        if self.pp_size == 1 and len(src_lens) != len(dst_lens):
            # E.g. a decode-only draft KV: Ascend's PP1 sender pairs entries
            # positionally here, unlike the generic K/V split. Leave it unchecked.
            return None
        src_k, src_v, dst_k, dst_v, num_layers = self.get_mha_kv_ptrs_with_pp(
            src_lens, dst_lens
        )
        if num_layers > min(len(dst_k), len(dst_v)):
            return None  # The transfer rejects this layer count itself.
        start_layer = self.kv_args.prefill_start_layer
        for kind, src, dst in (("K", src_k, dst_k), ("V", src_v, dst_v)):
            for i in range(num_layers):
                if src[i] != dst[i]:
                    return (
                        f"KV {kind} item length mismatch for decode entry "
                        f"{start_layer + i}: prefill={src[i]} decode={dst[i]}"
                    )
        return None

    def _validate_peer_state_layout(
        self, peer: MooncakePeer
    ) -> Tuple[bool, Optional[str]]:
        """Check every generic state component against one decode peer.

        Neither side changes its entry sizes after registering, so one verdict
        covers the whole session. Returns ``(fully_checked, mismatch_reason)``:
        a reason rejects the peer, ``fully_checked`` retires the per-transfer
        check.
        """
        layout = peer.layout
        if self.kv_shard_state_peer_only:
            mismatch = self._kv_shard_peer_mismatch(layout.attn_tp_size)
            if mismatch is not None:
                return False, mismatch
        if (
            get_spec().speculative_algorithm == "DFLASH"
            # Bootstrap runs concurrently with temporary draft TP scopes.
            # Use the manager's captured target layout, not scoped CP flags.
            and self.state_tp_size != self.attn_tp_size
            and layout.attn_tp_size != self.state_tp_size
            and not layout.draft_rows_dcp_collapsed
            # A DFLASH draft KV ring has no draft KV entries to reslice: it
            # sends its replicated window rows as a DRAFT_RING state instead.
            and StateType.DRAFT_RING not in self.kv_args.state_types
        ):
            # Appended draft MHA KV uses physical TP shards, while target MLA
            # KV is replicated. The draft transfer cannot reslice those shards.
            # MLA drafts instead register one complete KV row per layer. Allow
            # those only when both peers publish the same single-entry layout
            # and token widths; equal widths alone can also occur for MHA.
            num_draft = self.kv_args.num_draft_entries
            draft_ids = self.kv_args.kv_layer_ids[-num_draft:]
            src_lens = self.kv_args.kv_item_lens[-num_draft:]
            dst_lens = layout.kv_item_lens[-num_draft:]
            dst_page_scale = layout.dcp_size if peer.requires_dcp_relayout else 1
            replicated_draft = (
                num_draft > 0
                and len(draft_ids) == len(set(draft_ids)) == num_draft
                and layout.kv_layer_ids[-num_draft:] == draft_ids
                and not set(draft_ids).intersection(layout.kv_layer_ids[:-num_draft])
                and len(src_lens) == len(dst_lens) == num_draft
                and all(
                    src > 0 and dst == src * dst_page_scale
                    for src, dst in zip(src_lens, dst_lens)
                )
            )
            if not replicated_draft:
                return False, (
                    "CP/TP-sharing DFLASH PD requires the same physical TP size: "
                    f"prefill={self.state_tp_size}, "
                    f"decode={layout.attn_tp_size}"
                )
        state_types = getattr(self.kv_args, "state_types", [])
        if StateType.DRAFT_RING in state_types and self.kv_args.draft_kv_ring_paged:
            ring_index = state_types.index(StateType.DRAFT_RING)
            # Under CP-TP group sharing the registered TP is the CP size: decode
            # pairs its TP rank r with CP rank r, whose plain-TP draft holds
            # head shard r.
            registered_attn_tp_size = self.attn_tp_size
            if layout.attn_tp_size != registered_attn_tp_size:
                (registered_attn_tp_size, _), _ = self._registered_attn_tp_cp()
            if (
                layout.attn_tp_size != registered_attn_tp_size
                and not self._draft_ring_rows_replicated(ring_index, layout)
                and not self._gathers_head_slices_of(
                    ring_index, StateType.DRAFT_RING, layout
                )
            ):
                return False, (
                    "A DFLASH MHA draft KV ring needs the same attention TP size: "
                    f"prefill={registered_attn_tp_size}, "
                    f"decode={layout.attn_tp_size}"
                )
        fully_checked = True
        for i, st in enumerate(state_types):
            if not self._is_generic_kvcache_state_type(st):
                # Mamba, DSA tail and MiniMax send paths check their own layout.
                continue
            dst_keys = peer.keys.state[i] if i < len(peer.keys.state) else ()
            dst_item_lens = (
                layout.state_item_lens[i] if i < len(layout.state_item_lens) else []
            )
            if not dst_keys or not dst_item_lens:
                # Nothing published for this component; let the send path report it.
                fully_checked = False
                continue
            if self._gathers_head_slices_of(i, st, layout):
                # A decode item is a head slice of a prefill item; a ring's
                # heads are the draft's, so check they split.
                if st == StateType.DRAFT_RING:
                    try:
                        tp_up_gather.state_total_heads(
                            st=st,
                            src_item=self.kv_args.state_item_lens[i][0],
                            dst_item=dst_item_lens[0],
                            tokens_per_item=1,
                            src_tp=self.attn_tp_size,
                            dst_tp=layout.attn_tp_size,
                            target_total_heads=0,
                            ring_heads_per_rank=self.kv_args.draft_kv_ring_head_num,
                        )
                    except RuntimeError as e:
                        return False, f"{st} head-sliced ring layout: {e}"
                continue
            try:
                mismatch = self._state_stride_mismatch(
                    num_src_entries=len(self.kv_args.state_data_ptrs[i]),
                    num_dst_entries=len(dst_keys),
                    item_lens=self.kv_args.state_item_lens[i],
                    dst_item_lens=dst_item_lens,
                    state_type=st,
                    force_flat=(
                        st in _REPLICATED_STATE_TYPES
                        or get_memory().enable_unified_memory
                    ),
                    src_layer_ids=(
                        self.kv_args.state_layer_ids[i]
                        if i < len(self.kv_args.state_layer_ids)
                        else []
                    ),
                    dst_layer_ids=(
                        layout.state_layer_ids[i]
                        if i < len(layout.state_layer_ids)
                        else []
                    ),
                )
            except Exception as e:
                # Pairing can reject a layout on its own; never let that kill
                # the bootstrap thread. Fall back to the send path's check.
                logger.warning(
                    "Could not pre-check %s layout for session %s: %s",
                    st,
                    peer.session_id,
                    e,
                )
                fully_checked = False
                continue
            if mismatch is not None:
                return False, mismatch
        return fully_checked, None

    def _send_kvcache_generic(
        self,
        peer: MooncakePeer,
        item_lens: list[int],
        prefill_data_indices: npt.NDArray[np.int32],
        dst_data_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        state_type: Optional[StateType] = None,
        force_flat: bool = False,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        dst_device_data_indices: Optional[npt.NDArray[np.int32]] = None,
        dst_device_entries: Optional[Set[int]] = None,
        dst_item_lens: list[int] | None = None,
        bootstrap_room: Optional[int] = None,
        *,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> int:
        """
        Generic KV cache transfer supporting both MHA and MLA architectures.
        This method is used by both send_kvcache (full pool) and maybe_send_extra.

        ``force_flat`` uses the MLA-style flat (single-buffer-per-layer) layout
        even on a non-MLA backend, for K-only state buffers (e.g. MiniMax sparse
        index) whose per-layer list must not be half-split into K/V.
        ``src_keys`` / ``dst_keys`` name the source and destination entries;
        ``dst_device_entries`` lists the destination entries that use
        ``dst_device_data_indices``.
        """

        # Scattered pages yield one run per page, so list grouping causes GC churn.
        def units_for(index_slice: slice) -> tuple:
            def to_units(src_indices, dst_indices) -> npt.NDArray[np.uint64]:
                runs = contiguous_runs(src_indices, dst_indices)
                return np.stack(runs, axis=1).astype(np.uint64)

            # Host and device buffers may use different destination page spaces.
            kv_units = to_units(
                prefill_data_indices[index_slice], dst_data_indices[index_slice]
            )
            device_kv_units = None
            if dst_device_data_indices is not None:
                device_kv_units = to_units(
                    prefill_data_indices[index_slice],
                    dst_device_data_indices[index_slice],
                )
            return kv_units, device_kv_units

        # Build both transfer plans once, then select per destination buffer.
        units = units_for(slice(None))

        # Skipped once registration has cleared this peer's layout.
        if dst_item_lens is not None and not peer.state_strides_validated:
            mismatch = self._state_stride_mismatch(
                num_src_entries=len(src_keys),
                num_dst_entries=len(dst_keys),
                item_lens=item_lens,
                dst_item_lens=dst_item_lens,
                state_type=state_type,
                force_flat=force_flat,
                src_layer_ids=src_layer_ids,
                dst_layer_ids=dst_layer_ids,
            )
            if mismatch is not None:
                assert bootstrap_room is not None
                logger.error(mismatch)
                self.conclude_failure(
                    bootstrap_room=bootstrap_room,
                    failure_reason=mismatch,
                )
                return -1

        layers_params = self._generic_entry_pairs(
            num_src_entries=len(src_keys),
            num_dst_entries=len(dst_keys),
            item_lens=item_lens,
            dst_item_lens=dst_item_lens,
            state_type=state_type,
            force_flat=force_flat,
            src_layer_ids=src_layer_ids,
            dst_layer_ids=dst_layer_ids,
        )
        if layers_params is None:
            return -1
        # A negative page id would wrap to a huge uint64 offset.
        for dst_indices in (dst_data_indices, dst_device_data_indices):
            if (
                dst_indices is not None
                and prefill_data_indices.size
                and dst_indices.size
                and min(prefill_data_indices.min(), dst_indices.min()) < 0
            ):
                raise OverflowError("negative page index in a KV transfer")

        def make_layer_copy(
            src_entry: int, dst_entry: int, item_len: int, units: tuple
        ) -> Copy:
            kv_units, device_kv_units = units
            if dst_device_entries and dst_entry in dst_device_entries:
                assert device_kv_units is not None
                kv_units = device_kv_units
            return Copy(
                src=src_keys[src_entry],
                dst=dst_keys[dst_entry],
                ranges=kv_units * item_len,
            )

        # Worker function for processing a single layer
        def process_layer(
            src_entry: int, dst_entry: int, item_len: int, units: tuple
        ) -> int:
            return self._transfer_copies(
                peer,
                [make_layer_copy(src_entry, dst_entry, item_len, units)],
            )

        # Worker function for processing all layers in a batch
        def process_layers(
            layers_params: List[Tuple[int, int, int]], units: tuple
        ) -> int:
            return self._transfer_copies(
                peer,
                [make_layer_copy(*params, units) for params in layers_params],
            )

        if (
            self.enable_custom_mem_pool
            and self.custom_mem_pool_type != "INTRA_NODE_NVLINK"
        ):
            futures = [
                executor.submit(process_layer, *params, units)
                for params in layers_params
            ]
            return self._await_transfer_futures(futures)
        else:
            # Combining all layers' params in one batch transfer is more efficient
            # compared to using multiple threads. Preserve this legacy path unless
            # users explicitly opt in to bounded index batches.
            max_batch_indices = self.max_transfer_batch_indices
            if max_batch_indices <= 0 or prefill_data_indices.size <= max_batch_indices:
                return process_layers(layers_params, units)

            for start in range(
                0,
                prefill_data_indices.size,
                max_batch_indices,
            ):
                ret = process_layers(
                    layers_params,
                    units_for(slice(start, start + max_batch_indices)),
                )
                if ret != 0:
                    return ret
            return 0

    def _generic_entry_pairs(
        self,
        *,
        num_src_entries: int,
        num_dst_entries: int,
        item_lens: list[int],
        dst_item_lens: list[int] | None,
        state_type: Optional[StateType],
        force_flat: bool,
        src_layer_ids: Optional[List[int]],
        dst_layer_ids: Optional[List[int]],
    ) -> Optional[List[Tuple[int, int, int]]]:
        """(src entry, dst entry, item_len) to copy, or None on a layout error."""
        src_entries = list(range(num_src_entries))
        dst_entries = list(range(num_dst_entries))
        # Decode pp size should be equal to prefill pp size or 1
        has_layer_ids = bool(src_layer_ids or dst_layer_ids)
        if _uses_flat_entry_layout(
            mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
            force_flat=force_flat,
            has_layer_ids=has_layer_ids,
            state_type=state_type,
            num_src_entries=num_src_entries,
            num_dst_entries=num_dst_entries,
        ):
            allow_dst_elision = allows_dst_elision(
                state_type,
                is_mla_backend=self.is_mla_backend,
                is_hybrid_mla_backend=self.is_hybrid_mla_backend,
            )
            # Layer IDs map PP-local buffers to global decode entries.
            # Registrations without them retain the existing PP mapping.
            if has_layer_ids:
                pairs = build_transfer_entry_pairs(
                    src_layer_ids,
                    dst_layer_ids,
                    num_src_entries,
                    num_dst_entries,
                    allow_positional_fallback=self.pp_size == 1,
                )
                # An entry elided on either side moves no bytes and has no
                # registered buffer to write into.
                return [
                    (i, j, item_lens[i])
                    for i, j in pairs
                    if not is_elided_entry(
                        item_lens[i],
                        dst_item_lens,
                        j,
                        allow_dst_elision=allow_dst_elision,
                    )
                ]
            src_layers, dst_layers, layers_current_pp_stage = (
                self.get_mla_kv_ptrs_with_pp(src_entries, dst_entries, state_type)
            )
            mapped_dst_lens = None
            if dst_item_lens is not None:
                _, mapped_dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
                    item_lens, dst_item_lens, state_type
                )
            return [
                (src_layers[layer_id], dst_layers[layer_id], item_lens[layer_id])
                for layer_id in range(layers_current_pp_stage)
                if not is_elided_entry(
                    item_lens[layer_id],
                    mapped_dst_lens,
                    layer_id,
                    allow_dst_elision=allow_dst_elision,
                )
            ]
        src_k, src_v, dst_k, dst_v, layers_current_pp_stage = (
            self.get_mha_kv_ptrs_with_pp(src_entries, dst_entries, state_type)
        )
        # item_lens stores all K layers followed by all V layers.
        if layers_current_pp_stage > len(dst_k):
            logger.error(
                "Prefill transfer kvcache error, layers_current_pp_stage is out of range: "
                f"layers_current_pp_stage={layers_current_pp_stage}, len(dst_k_ptrs)={len(dst_k)}"
            )
            return None
        return [
            (src_k[layer_id], dst_k[layer_id], item_lens[layer_id])
            for layer_id in range(layers_current_pp_stage)
        ] + [
            (
                src_v[layer_id],
                dst_v[layer_id],
                item_lens[layers_current_pp_stage + layer_id],
            )
            for layer_id in range(layers_current_pp_stage)
        ]

    def _validate_envelope_kv_layout(
        self,
        num_dst_kv_entries: int,
        dst_kv_item_len: Optional[int],
        dst_attn_tp_size: Optional[int] = None,
    ) -> None:
        """Reject a peer whose KV registration shape differs from ours.

        The unified memory pool registers ONE whole-envelope region and
        addresses the destination as ``dst_ptr + page_id * item_len`` using OUR
        ``item_len``, so a peer on a different page size / spec, or without
        unified memory, would take envelope-sized blocks at the wrong offsets.
        Must run before the first RDMA write.

        Scoped to unified memory by config, not by region count: a non-unified
        PP stage owning a single full-attention layer also registers one region,
        and `_send_kvcache_generic` pairs that with the peer by layer id.
        """
        if not get_memory().enable_unified_memory:
            return
        if dst_attn_tp_size is not None and self.attn_tp_size != dst_attn_tp_size:
            # The unified mamba state ships as one whole-slot envelope with no
            # per-tensor dims, so `_send_mamba_state_slice` cannot reslice it and
            # silently falls back to an unsliced copy. Reject here, before any KV
            # is written, rather than in `maybe_send_extra` afterwards.
            raise RuntimeError(
                "--enable-unified-memory does not support different prefill / "
                f"decode attention TP sizes (prefill={self.attn_tp_size}, "
                f"decode={dst_attn_tp_size}): the whole-envelope state cannot "
                "be TP-resliced."
            )
        src_item_lens = self.kv_args.kv_item_lens
        if (
            len(src_item_lens) != 1
            or num_dst_kv_entries != 1
            or dst_kv_item_len is None
            or src_item_lens[0] != dst_kv_item_len
        ):
            raise RuntimeError(
                "PD KV layout mismatch on the whole-envelope path: prefill has "
                f"{len(src_item_lens)} KV region(s) with item_lens="
                f"{src_item_lens}, decode has {num_dst_kv_entries} with item_len="
                f"{dst_kv_item_len}. With --enable-unified-memory both sides "
                "must enable it and use the same page size and model spec."
            )

    def _await_transfer_futures(self, futures) -> int:
        """Await a chunk's per-layer RDMA writes; return the first non-zero status.
        cancel() is a no-op for a running future, so with deferred release on we
        still drain the running ones before returning (no write may outlive this
        call, which the drain-ack relies on). Off: original early-return."""
        ret = 0
        for future in concurrent.futures.as_completed(futures):
            try:
                status = future.result()
            except concurrent.futures.CancelledError:
                continue
            if status != 0 and ret == 0:
                ret = status
                for f in futures:
                    f.cancel()
                if not self.enable_deferred_decode_kv_release:
                    return ret
        return ret

    def send_kvcache(
        self,
        peer: MooncakePeer,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
    ):
        layout = peer.layout
        num_dst_kv_entries = len(peer.keys.kv)
        self._validate_envelope_kv_layout(
            num_dst_kv_entries, layout.kv_item_len, layout.attn_tp_size
        )
        dst_device_entries = None
        if dst_device_kv_indices is not None:
            compression_ratios = self.kv_args.mla_compression_ratios
            if compression_ratios is not None:
                if num_dst_kv_entries == len(self.kv_args.kv_data_ptrs):
                    start = self.kv_args.prefill_start_layer
                    end = self.kv_args.prefill_end_layer
                    assert end is not None
                    compression_ratios = compression_ratios[start:end]
                host_backed_kv_count = sum(ratio == 4 for ratio in compression_ratios)
            else:
                # The remote target prefix is host-backed, even across PP stages;
                # only the draft suffix uses logical device page IDs. Only the
                # last prefill PP stage owns a draft runner, so a non-last stage
                # registers no local draft entries and must take the boundary
                # from the destination's registration.
                num_draft_entries = (
                    layout.num_draft_entries
                    if layout.num_draft_entries is not None
                    else self.kv_args.num_draft_entries
                )
                if not 0 < num_draft_entries < num_dst_kv_entries:
                    raise ValueError(
                        "HiSparse spec PD transfer requires an appended device-only "
                        "draft KV buffer"
                    )
                host_backed_kv_count = num_dst_kv_entries - num_draft_entries
            dst_device_entries = set(range(host_backed_kv_count, num_dst_kv_entries))
        num_target = len(self.kv_args.kv_data_ptrs)
        draft_copies = []
        if self._slices_draft_heads(layout):
            try:
                draft_copies = self._draft_head_slice_copies(
                    peer,
                    prefill_kv_indices,
                    dst_kv_indices
                    if dst_device_kv_indices is None
                    else dst_device_kv_indices,
                )
            except (ValueError, RuntimeError) as e:
                logger.error(f"[{peer.session_id}] head-sliced draft KV: {e}")
                return -1
            num_target -= self.kv_args.num_draft_entries
        ret = 0
        if not (draft_copies and self._skips_replicated_target_kv(layout)):
            ret = self._send_kvcache_generic(
                peer=peer,
                item_lens=self.kv_args.kv_item_lens[:num_target],
                prefill_data_indices=prefill_kv_indices,
                dst_data_indices=dst_kv_indices,
                executor=executor,
                force_flat=get_memory().enable_unified_memory,
                src_layer_ids=self.kv_args.kv_layer_ids[:num_target],
                dst_layer_ids=layout.kv_layer_ids,
                dst_item_lens=layout.kv_item_lens if peer.has_elided_kv else None,
                dst_device_data_indices=dst_device_kv_indices,
                dst_device_entries=dst_device_entries,
                src_keys=self._local_keys.kv[:num_target],
                dst_keys=peer.keys.kv,
            )
        if ret != 0 or not draft_copies:
            return ret
        return self._await_transfer_futures(
            [executor.submit(self._transfer_copies, peer, [c]) for c in draft_copies]
        )

    def _dsa_index_k_dcp_copies(
        self,
        index_k: _DcpIndexK,
        src_rows: npt.NDArray[np.int64],
        dst_rows: npt.NDArray[np.int64],
        pack_buffer,
        pack_offset_bytes: int,
    ) -> List[_DcpEntryCopy]:
        page_bytes = index_k.page_bytes
        page_size = self.kv_args.page_size
        value_bytes, scale_bytes = self.kv_args.dsa_index_k_token_bytes
        if (
            page_bytes != page_size * (value_bytes + scale_bytes)
            or (page_size * value_bytes) % scale_bytes
        ):
            raise ValueError(
                f"DSA index-K page of {page_bytes} bytes does not split into "
                f"{value_bytes}-byte keys and {scale_bytes}-byte scales"
            )
        copies = []
        # NOTE(kpham-sgl): a page holds its tokens' keys, then their scales;
        # each part is addressed in units of its own width.
        for width, offset in ((value_bytes, 0), (scale_bytes, page_size * value_bytes)):
            units_per_page = page_bytes // width
            src_units = (
                src_rows // page_size * units_per_page
                + (offset // width)
                + src_rows % page_size
            )
            dst_units = (
                dst_rows // page_size * units_per_page
                + (offset // width)
                + dst_rows % page_size
            )
            sources = [(key, 0) for key in index_k.src_keys]
            if pack_buffer is not None:
                from sglang.srt.disaggregation.common.dcp.pack import try_pack_dcp_src

                packed = try_pack_dcp_src(
                    pack_buffer=pack_buffer,
                    kv_data_ptrs=list(index_k.src_ptrs),
                    src_token_indices=src_units,
                    token_item_lens=[width] * len(index_k.src_ptrs),
                    pack_offset_bytes=pack_offset_bytes,
                )
                if packed is not None:
                    packed_ptrs, src_units = packed
                    sources = self._dcp_pack_sources(pack_buffer, packed_ptrs)
                    pack_offset_bytes += src_rows.size * width * len(index_k.src_ptrs)
            units = contiguous_units(src_units, dst_units)
            copies += [
                _DcpEntryCopy(
                    src=src,
                    src_offset=src_offset,
                    dst=dst,
                    dst_offset=0,
                    token_bytes=width,
                    units=units,
                )
                for (src, src_offset), dst in zip(sources, index_k.dst_keys)
            ]
        return copies

    @property
    def _dsa_index_k_relayout(self) -> bool:
        return not self.kv_args.dsa_index_k_replicated_on_decode

    def dsa_index_k_dcp_entries(self, peer: MooncakePeer) -> Optional[_DcpIndexK]:
        if not self._dsa_index_k_relayout:
            return None
        state_types = self.kv_args.state_types
        if StateType.DSA not in state_types:
            return None
        if self.kv_args.dsa_index_k_token_bytes is None:
            raise RuntimeError("PD DCP needs a token-shardable DSA index-K (no kpool)")
        i = state_types.index(StateType.DSA)
        src_entries, dst_entries, _ = self.get_mla_kv_ptrs_with_pp(
            list(range(len(self.kv_args.state_data_ptrs[i]))),
            list(range(len(peer.keys.state[i]))),
            StateType.DSA,
        )
        src_lens, dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
            self.kv_args.state_item_lens[i],
            peer.layout.state_item_lens[i],
            StateType.DSA,
        )
        pairs = [
            (src, dst, src_len)
            for src, dst, src_len, dst_len in zip(
                src_entries, dst_entries, src_lens, dst_lens
            )
            if src_len and dst_len
        ]
        if not pairs:
            return None
        page_bytes = {src_len for _, _, src_len in pairs}
        dst_page_bytes = {
            dst_len
            for src_len, dst_len in zip(src_lens, dst_lens)
            if src_len and dst_len
        }
        if len(page_bytes) != 1 or page_bytes != dst_page_bytes:
            raise RuntimeError(
                "PD DCP needs one DSA index-K page geometry on both peers, got "
                f"src={sorted(page_bytes)}, dst={sorted(dst_page_bytes)}"
            )
        local_keys = self._local_keys.state[i]
        peer_keys = peer.keys.state[i]
        return _DcpIndexK(
            src_keys=tuple(local_keys[src] for src, _, _ in pairs),
            dst_keys=tuple(peer_keys[dst] for _, dst, _ in pairs),
            src_ptrs=tuple(self.kv_args.state_data_ptrs[i][src] for src, _, _ in pairs),
            page_bytes=page_bytes.pop(),
        )

    def send_kvcache_dcp(
        self,
        peer: MooncakePeer,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
        *,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        pack_buffer=None,
        dsa_index_k: Optional[_DcpIndexK] = None,
    ) -> int:
        layout = peer.layout
        dcp_token_item_lens = peer.dcp_token_item_lens
        physical_page_size = self.kv_args.page_size
        num_dst_kv_entries = len(peer.keys.kv)

        if layout.kv_item_lens and len(layout.kv_item_lens) != num_dst_kv_entries:
            raise ValueError("PD DCP destination KV lengths must match its buffers")
        mapped_kv_item_lens = layout.kv_item_lens
        src_layer_ids = self.kv_args.kv_layer_ids
        if src_layer_ids or layout.kv_layer_ids:
            dst_entries = resolve_dcp_dst_entry_indices(
                src_layer_ids,
                layout.kv_layer_ids,
                len(self.kv_args.kv_data_ptrs),
                num_dst_kv_entries,
            )
            src_entries = list(range(len(self.kv_args.kv_data_ptrs)))
            if mapped_kv_item_lens:
                mapped_kv_item_lens = [layout.kv_item_lens[j] for j in dst_entries]
        else:
            src_entries, dst_entries, _ = self.get_mla_kv_ptrs_with_pp(
                list(range(len(self.kv_args.kv_data_ptrs))),
                list(range(num_dst_kv_entries)),
            )
            if mapped_kv_item_lens:
                _, mapped_kv_item_lens, _ = self.get_mla_kv_ptrs_with_pp(
                    self.kv_args.kv_item_lens, mapped_kv_item_lens
                )
        src_kv_ptrs = [self.kv_args.kv_data_ptrs[i] for i in src_entries]
        src_keys = [self._local_keys.kv[i] for i in src_entries]
        dst_keys = [peer.keys.kv[j] for j in dst_entries]
        num_draft = self.kv_args.num_draft_entries
        num_target = len(src_kv_ptrs) - num_draft

        plan = build_dcp_token_transfer_plan(
            prefill_kv_indices,
            dst_kv_indices,
            physical_page_size=physical_page_size,
            dcp_size=layout.dcp_size,
            dcp_rank=layout.dcp_rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_kv_tokens,
            draft_rows_collapsed=layout.draft_rows_dcp_collapsed,
        )
        if plan.empty():
            return 0

        # Other ranks of a TP-down group come here only for their draft heads.
        skip_target = num_draft > 0 and self._skips_replicated_target_kv(layout)
        entry_copies = (
            []
            if skip_target
            else self._dcp_target_copies(
                plan=plan,
                pack_buffer=pack_buffer,
                src_ptrs=src_kv_ptrs[:num_target],
                token_bytes=dcp_token_item_lens[:num_target],
                src_keys=src_keys[:num_target],
                dst_keys=dst_keys[:num_target],
            )
        )
        if (
            dsa_index_k is not None
            and plan.target_src_token_indices.size
            and not skip_target
        ):
            entry_copies += self._dsa_index_k_dcp_copies(
                dsa_index_k,
                plan.target_src_token_indices,
                plan.target_dst_token_indices,
                pack_buffer,
                pack_offset_bytes=(
                    plan.target_src_token_indices.size
                    * sum(dcp_token_item_lens[:num_target])
                    + plan.draft_src_token_indices.size
                    * sum(dcp_token_item_lens[num_target:])
                ),
            )
        draft_slices: List[_DcpDraftSlice] = []
        if num_draft > 0 and plan.draft_src_token_indices.size:
            draft_copies, draft_slices = self._dcp_draft_plan(
                plan=plan,
                draft_entries=range(num_target, num_target + num_draft),
                token_bytes=dcp_token_item_lens,
                mapped_kv_item_lens=mapped_kv_item_lens,
                layout=layout,
                src_keys=src_keys,
                dst_keys=dst_keys,
                pack_collapsed=layout.draft_rows_dcp_collapsed
                and pack_buffer is not None,
            )
            entry_copies += draft_copies
            # Equal-width slices only exist to be packed (collapsed draft).
            to_pack = [
                s for s in draft_slices if s.src_token_bytes >= s.dst_token_bytes
            ]
            if pack_buffer is not None and to_pack:
                packed = self._pack_dcp_draft(
                    plan=plan,
                    pack_buffer=pack_buffer,
                    slices=to_pack,
                    src_ptrs=src_kv_ptrs,
                    dst_keys=dst_keys,
                    pack_offset_bytes=plan.target_src_token_indices.size
                    * sum(dcp_token_item_lens[:num_target]),
                )
                if packed:
                    entry_copies += packed
                    draft_slices = [
                        s for s in draft_slices if s.src_token_bytes < s.dst_token_bytes
                    ]

        def send_draft_slices(slices: List[_DcpDraftSlice]) -> int:
            batch_size = self.max_transfer_batch_indices
            if batch_size <= 0:
                batch_size = 4096
            for start in range(0, plan.draft_src_token_indices.size, batch_size):
                copies = _dcp_draft_slice_copies(
                    slices,
                    src_indices=plan.draft_src_token_indices[
                        start : start + batch_size
                    ],
                    dst_indices=plan.draft_dst_token_indices[
                        start : start + batch_size
                    ],
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                )
                ret = self._transfer_copies(peer, copies)
                if ret != 0:
                    return ret
            return 0

        if self.enable_custom_mem_pool:
            futures = [
                executor.submit(self._transfer_copies, peer, [c.to_copy()])
                for c in entry_copies
            ]
            futures.extend(
                executor.submit(send_draft_slices, [s]) for s in draft_slices
            )
            try:
                return self._await_transfer_futures(futures)
            finally:
                if pack_buffer is not None:
                    concurrent.futures.wait(futures)

        ret = self._transfer_copies(peer, [c.to_copy() for c in entry_copies])
        if ret != 0 or not draft_slices:
            return ret
        return send_draft_slices(draft_slices)

    def _dcp_pack_sources(
        self, pack_buffer, packed_ptrs: Sequence[int]
    ) -> List[Tuple[MooncakeBufferKey, int]]:
        """(key, offset) of each packed entry inside the registered pack buffer."""
        pack_base = pack_buffer.get_ptr()
        pack_key = self._staging_keys[pack_base]
        return [(pack_key, ptr - pack_base) for ptr in packed_ptrs]

    def _dcp_target_copies(
        self,
        *,
        plan,
        pack_buffer,
        src_ptrs: Sequence[int],
        token_bytes: Sequence[int],
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> List[_DcpEntryCopy]:
        """Copies of the target entries, read from the pack buffer when they fit."""
        src_token_indices = plan.target_src_token_indices
        if not src_token_indices.size:
            return []
        sources = [(key, 0) for key in src_keys]
        if pack_buffer is not None:
            from sglang.srt.disaggregation.common.dcp.pack import try_pack_dcp_src

            packed = try_pack_dcp_src(
                pack_buffer=pack_buffer,
                kv_data_ptrs=src_ptrs,
                src_token_indices=src_token_indices,
                token_item_lens=token_bytes,
            )
            if packed is not None:
                packed_ptrs, src_token_indices = packed
                sources = self._dcp_pack_sources(pack_buffer, packed_ptrs)
        units = contiguous_units(src_token_indices, plan.target_dst_token_indices)
        return [
            _DcpEntryCopy(
                src=src,
                src_offset=src_offset,
                dst=dst,
                dst_offset=0,
                token_bytes=width,
                units=units,
            )
            for (src, src_offset), dst, width in zip(sources, dst_keys, token_bytes)
            if width
        ]

    def _dcp_draft_plan(
        self,
        *,
        plan,
        draft_entries: Sequence[int],
        token_bytes: Sequence[int],
        mapped_kv_item_lens: Optional[List[int]],
        layout: PeerLayout,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
        pack_collapsed: bool = False,
    ) -> Tuple[List[_DcpEntryCopy], List[_DcpDraftSlice]]:
        """Draft entries with equal token widths copy whole tokens; the rest copy
        the head slice the two attention TP layouts share. With pack_collapsed,
        equal-width entries become full-width slices so a collapsed draft, which
        takes the target's strided rows, packs with the target instead of
        copying one block per token."""
        if not mapped_kv_item_lens and layout.attn_tp_size not in (
            None,
            self.attn_tp_size,
        ):
            raise ValueError(
                "PD DCP with different draft TP sizes requires destination KV lengths"
            )
        units = contiguous_units(
            plan.draft_src_token_indices, plan.draft_dst_token_indices
        )
        copies, slices = [], []
        for entry in draft_entries:
            src_width = token_bytes[entry]
            dst_width = src_width
            if mapped_kv_item_lens:
                draft_page_scale = self.kv_args.page_size * (
                    1 if layout.draft_rows_dcp_collapsed else layout.dcp_size
                )
                dst_width, remainder = divmod(
                    mapped_kv_item_lens[entry], draft_page_scale
                )
                if remainder or dst_width <= 0:
                    raise ValueError("Invalid PD DCP draft destination token width")
            if src_width == dst_width:
                if pack_collapsed:
                    slices.append(
                        _DcpDraftSlice(
                            entry=entry,
                            src_offset=0,
                            dst_offset=0,
                            src_token_bytes=src_width,
                            dst_token_bytes=dst_width,
                            copy_bytes=src_width,
                        )
                    )
                else:
                    copies.append(
                        _DcpEntryCopy(
                            src=src_keys[entry],
                            src_offset=0,
                            dst=dst_keys[entry],
                            dst_offset=0,
                            token_bytes=src_width,
                            units=units,
                        )
                    )
                continue
            if self.is_mla_backend:
                raise ValueError(
                    "PD DCP draft head slicing is unsupported for pure MLA: "
                    "dummy prefill senders may omit draft head shards"
                )
            copy_width = min(src_width, dst_width)
            if max(src_width, dst_width) % copy_width:
                raise ValueError("PD DCP draft KV head shards must divide evenly")
            if layout.attn_tp_size is None:
                raise ValueError(
                    "PD DCP draft head slicing requires destination TP size"
                )
            src_span = src_width * self.attn_tp_size
            dst_span = dst_width * layout.attn_tp_size
            src_rank = (self.kv_args.engine_rank % self.attn_tp_size) // max(
                1, src_span // dst_span
            )
            dst_rank = layout.tp_rank // max(1, dst_span // src_span)
            slices.append(
                _DcpDraftSlice(
                    entry=entry,
                    src_offset=(dst_rank * dst_width) % src_width,
                    dst_offset=(src_rank * src_width) % dst_width,
                    src_token_bytes=src_width,
                    dst_token_bytes=dst_width,
                    copy_bytes=copy_width,
                )
            )
        return copies, slices

    def _pack_dcp_draft(
        self,
        *,
        plan,
        pack_buffer,
        slices: Sequence[_DcpDraftSlice],
        src_ptrs: Sequence[int],
        dst_keys: Sequence[MooncakeBufferKey],
        pack_offset_bytes: int,
    ) -> Optional[List[_DcpEntryCopy]]:
        """Gather the draft head slices behind the packed target tokens, or None
        when they do not fit."""
        from sglang.srt.disaggregation.common.dcp.pack import try_pack_dcp_src

        packed = try_pack_dcp_src(
            pack_buffer=pack_buffer,
            kv_data_ptrs=[src_ptrs[s.entry] + s.src_offset for s in slices],
            src_token_indices=plan.draft_src_token_indices,
            token_item_lens=[s.copy_bytes for s in slices],
            src_token_item_lens=[s.src_token_bytes for s in slices],
            pack_offset_bytes=pack_offset_bytes,
        )
        if packed is None:
            return None
        packed_ptrs, packed_indices = packed
        units = contiguous_units(packed_indices, plan.draft_dst_token_indices)
        return [
            _DcpEntryCopy(
                src=src,
                src_offset=src_offset,
                dst=dst_keys[s.entry],
                dst_offset=s.dst_offset,
                token_bytes=s.copy_bytes,
                units=units,
            )
            for (src, src_offset), s in zip(
                self._dcp_pack_sources(pack_buffer, packed_ptrs), slices
            )
        ]

    def send_kvcache_slice(
        self,
        peer: MooncakePeer,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
    ):
        """
        Sends KV cache slices from this Prefill rank to a target Decode rank,
        supporting generic M-to-N TP size configurations.

        NOTE: This implementation calls the transfer engine for each token slot within
        each page to ensure correctness for any page_size and head-slicing configuration.
        This may introduce performance overhead (increased TTFT) for long sequences.
        """
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )

        layout = peer.layout
        src_kv_item_len = self.kv_args.kv_item_lens[0]
        page_size = self.kv_args.page_size

        # Use total KV head count (not per-rank) for correct head distribution.
        # Per-rank kv_head_num is max(1, total//tp) which loses info when total < tp.
        total_kv_heads = getattr(self.kv_args, "total_kv_head_num", 0)
        if total_kv_heads <= 0:
            total_kv_heads = self.kv_args.kv_head_num * self.attn_tp_size

        dst_heads_per_rank = max(1, total_kv_heads // layout.attn_tp_size)
        bytes_per_token_on_decode = layout.kv_item_len // page_size
        bytes_per_head_slice_to_send = bytes_per_token_on_decode // dst_heads_per_rank

        (
            src_head_start_offset,
            num_heads_to_send,
            dst_head_start_offset,
            _,
        ) = compute_head_slice_params(
            self.attn_tp_size,
            layout.attn_tp_size,
            self.kv_args.engine_rank,
            layout.tp_rank,
            total_kv_heads,
        )

        src_data_ptrs = self.kv_args.kv_data_ptrs
        src_layer_ids = self.kv_args.kv_layer_ids
        if src_layer_ids or layout.kv_layer_ids:
            # Draft buffers break the flat [K block, V block] layout, so pair by
            # layer ID instead of the half-split used by get_mha_kv_ptrs_with_pp.
            if any(
                item_len != src_kv_item_len for item_len in self.kv_args.kv_item_lens
            ):
                logger.error(
                    f"[{peer.session_id}] head-sliced transfer assumes one item "
                    f"length for every KV entry, got {set(self.kv_args.kv_item_lens)}"
                )
                return -1
            entry_pairs = build_transfer_entry_pairs(
                src_layer_ids,
                layout.kv_layer_ids or [],
                len(src_data_ptrs),
                len(peer.keys.kv),
                allow_positional_fallback=self.pp_size == 1,
            )
        else:
            src_k, src_v, dst_k, dst_v, layers_current_pp_stage = (
                self.get_mha_kv_ptrs_with_pp(
                    list(range(len(src_data_ptrs))), list(range(len(peer.keys.kv)))
                )
            )
            entry_pairs = [
                (src_k[i], dst_k[i]) for i in range(layers_current_pp_stage)
            ] + [(src_v[i], dst_v[i]) for i in range(layers_current_pp_stage)]

        # Calculate precise byte offset and length for the sub-slice within the token
        src_head_slice_offset = src_head_start_offset * bytes_per_head_slice_to_send
        dst_head_slice_offset = dst_head_start_offset * bytes_per_head_slice_to_send
        heads_bytes_per_token_to_send = num_heads_to_send * bytes_per_head_slice_to_send

        if heads_bytes_per_token_to_send > bytes_per_token_on_decode:
            logger.error(
                f"[{peer.session_id}] slice size ({heads_bytes_per_token_to_send}) exceeds "
                f"target token slot size ({bytes_per_token_on_decode})"
            )
            return -1

        prefill_page_indices = prefill_kv_indices.reshape(-1, 1).astype(np.int64)
        decode_page_indices = dst_kv_indices.reshape(-1, 1).astype(np.int64)
        tokens_per_page = np.arange(page_size, dtype=np.int64).reshape(1, -1)
        bytes_per_token_on_prefill = src_kv_item_len // page_size
        src_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_prefill + src_head_slice_offset
        )
        dst_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_decode + dst_head_slice_offset
        )

        src_slice_offsets = (
            prefill_page_indices * src_kv_item_len + src_token_slot_offsets
        ).reshape(-1)
        dst_slice_offsets = (
            decode_page_indices * layout.kv_item_len + dst_token_slot_offsets
        ).reshape(-1)
        slice_ranges = np.empty((src_slice_offsets.size, 3), dtype=np.uint64)
        slice_ranges[:, 0] = src_slice_offsets
        slice_ranges[:, 1] = dst_slice_offsets
        slice_ranges[:, 2] = heads_bytes_per_token_to_send

        def process_layer_tp_aware(src_entry: int, dst_entry: int) -> int:
            return self._transfer_copies(
                peer,
                [
                    Copy(
                        src=self._local_keys.kv[src_entry],
                        dst=peer.keys.kv[dst_entry],
                        ranges=slice_ranges,
                    )
                ],
            )

        futures = [
            executor.submit(process_layer_tp_aware, src_entry, dst_entry)
            for src_entry, dst_entry in entry_pairs
        ]

        return self._await_transfer_futures(futures)

    def set_draft_kv_tensors(self, tensors: List[torch.Tensor]) -> None:
        """Draft K/V tensors in kv_data_ptrs order, for packing head slices on GPU."""
        self.draft_kv_tensors = tensors

    def _get_draft_head_packer(self):
        # Built on the first heterogeneous-TP send, so same-TP serving holds no staging.
        from sglang.srt.disaggregation.mooncake.draft_head_packer import (
            DraftHeadPacker,
        )

        with self._draft_head_packer_lock:
            if self._draft_head_packer is None:
                self._draft_head_packer = DraftHeadPacker(
                    tensors=self.draft_kv_tensors,
                    page_size=self.kv_args.page_size,
                    window_pages=self.kv_args.draft_window_pages,
                    register=self._register_draft_staging,
                )
            return self._draft_head_packer

    def send_kvcache_page_row_slice(
        self,
        *,
        peer: MooncakePeer,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        draft_start: int = 0,
    ) -> int:
        """Head-sliced send for the MSA-v1 NVFP4 page-row main KV and its draft KV.

        Draft KV is sent only for this chunk's pages from `draft_start` on.
        """
        from sglang.srt.disaggregation.common.head_slice_layout import (
            paged_segment_ranges,
        )

        try:
            segment_jobs, draft_segment_jobs, draft_jobs = (
                self._plan_head_sliced_entries(
                    dst_keys=peer.keys.kv, layout=peer.layout
                )
            )
            # Built lazily: its staging allocation and registration can fail,
            # and a raise from this thread would stop the transfer worker.
            draft_head_packer = self._get_draft_head_packer() if draft_jobs else None
        except (ValueError, RuntimeError) as e:
            logger.error(f"[{peer.session_id}] head-sliced KV send: {e}")
            return -1

        def transfer(copies: List[Copy]) -> int:
            return self._transfer_copies(peer, copies)

        def transfer_segments(job, src_pages, dst_pages) -> int:
            ranges = paged_segment_ranges(
                src_page_indices=src_pages,
                dst_page_indices=dst_pages,
                src_page_bytes=job["src_page_bytes"],
                dst_page_bytes=job["dst_page_bytes"],
                segments=job["segments"],
            )
            return transfer(
                [Copy(src=job["src_key"], dst=job["dst_key"], ranges=ranges)]
            )

        futures = [
            executor.submit(transfer_segments, job, prefill_kv_indices, dst_kv_indices)
            for job in segment_jobs
        ]
        draft_src_pages = prefill_kv_indices[draft_start:]
        draft_dst_pages = dst_kv_indices[draft_start:]
        if len(draft_src_pages) > 0:
            futures += [
                executor.submit(
                    transfer_segments, job, draft_src_pages, draft_dst_pages
                )
                for job in draft_segment_jobs
            ]
            if draft_head_packer is not None:
                futures.append(
                    executor.submit(
                        draft_head_packer.send,
                        src_page_indices=draft_src_pages,
                        dst_page_indices=draft_dst_pages,
                        jobs=draft_jobs,
                        transfer=transfer,
                    )
                )
        return self._await_transfer_futures(futures)

    def _plan_head_sliced_entries(
        self,
        *,
        dst_keys: Sequence[MooncakeBufferKey],
        layout: PeerLayout,
    ):
        """Byte segments for target entries, and for draft entries either GPU pack
        jobs or token-major byte segments.

        Draft entries are token-major. They are packed on GPU into one run per page
        when each decode page is a run of local heads; otherwise one run per token.
        """
        from sglang.srt.disaggregation.common.head_slice_layout import (
            page_row_head_segments,
            token_major_head_segments,
        )
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )
        from sglang.srt.disaggregation.mooncake.draft_head_packer import DraftEntryJob

        src_ptrs = self.kv_args.kv_data_ptrs
        src_item_lens = self.kv_args.kv_item_lens
        num_target_entries = len(src_ptrs) - self.kv_args.num_draft_entries
        page_size = self.kv_args.page_size
        draft_total_heads = self.kv_args.draft_kv_head_num * self.attn_tp_size
        tp_args = dict(
            src_attn_tp_size=self.attn_tp_size,
            dst_attn_tp_size=layout.attn_tp_size,
            src_tp_rank=self.kv_args.engine_rank,
            dst_tp_rank=layout.tp_rank,
        )
        main_segments, src_row_bytes, dst_row_bytes = page_row_head_segments(
            total_kv_heads=self.kv_args.total_kv_head_num,
            head_dim=self.kv_args.main_kv_head_dim,
            page_size=page_size,
            **tp_args,
        )
        pack_draft = (
            self.draft_kv_tensors is not None
            and layout.attn_tp_size >= self.attn_tp_size
        )
        segment_jobs, draft_segment_jobs, draft_jobs = [], [], []
        for i, j in build_transfer_entry_pairs(
            self.kv_args.kv_layer_ids, layout.kv_layer_ids, len(src_ptrs), len(dst_keys)
        ):
            if i < num_target_entries:
                if (
                    src_item_lens[i] != src_row_bytes
                    or layout.kv_item_lens[j] != dst_row_bytes
                ):
                    raise ValueError(
                        f"page row width mismatch at entry {i}: local "
                        f"{src_item_lens[i]} vs {src_row_bytes}, peer "
                        f"{layout.kv_item_lens[j]} vs {dst_row_bytes}"
                    )
                jobs = segment_jobs
                segments = main_segments
            elif pack_draft:
                head_start, num_heads, _, _ = compute_head_slice_params(
                    self.attn_tp_size,
                    layout.attn_tp_size,
                    self.kv_args.engine_rank,
                    layout.tp_rank,
                    draft_total_heads,
                )
                head_bytes = (
                    src_item_lens[i] // page_size // self.kv_args.draft_kv_head_num
                )
                if layout.kv_item_lens[j] != page_size * num_heads * head_bytes:
                    raise ValueError(
                        f"draft entry {i}: peer page {layout.kv_item_lens[j]} is not "
                        f"{num_heads} heads of {head_bytes} bytes"
                    )
                draft_jobs.append(
                    DraftEntryJob(
                        entry=i - num_target_entries,
                        dst_key=dst_keys[j],
                        head_start=head_start,
                        num_heads=num_heads,
                    )
                )
                continue
            else:
                jobs = draft_segment_jobs
                segments = token_major_head_segments(
                    total_kv_heads=draft_total_heads,
                    src_item_len=src_item_lens[i],
                    dst_item_len=layout.kv_item_lens[j],
                    page_size=page_size,
                    **tp_args,
                )
            jobs.append(
                dict(
                    src_key=self._local_keys.kv[i],
                    dst_key=dst_keys[j],
                    src_page_bytes=src_item_lens[i],
                    dst_page_bytes=layout.kv_item_lens[j],
                    segments=segments,
                )
            )
        return segment_jobs, draft_segment_jobs, draft_jobs

    def send_aux(
        self,
        req: TransferInfo,
        peer: MooncakePeer,
        prefill_aux_index: int,
    ):
        # TODO(shangming): Fix me when nvlink_transport of Mooncake is bug-free
        if (
            self.enable_custom_mem_pool and self.custom_mem_pool_type == "NVLINK"
        ) or envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get():
            return self.send_aux_tcp(req, prefill_aux_index, len(peer.keys.aux))

        prefill_aux_item_lens = self.kv_args.aux_item_lens
        dst_aux_item_lens = peer.layout.aux_item_lens
        if dst_aux_item_lens is None:
            dst_aux_item_lens = prefill_aux_item_lens

        peer_aux_keys = peer.keys.aux
        copies = []
        # Stop at the shorter list; see check_peer_aux_buffer_count.
        for i in range(min(len(self.kv_args.aux_data_ptrs), len(peer_aux_keys))):
            length = prefill_aux_item_lens[i]
            copies.append(
                Copy(
                    src=self._local_keys.aux[i],
                    dst=peer_aux_keys[i],
                    ranges=copy_ranges(
                        [
                            (
                                length * prefill_aux_index,
                                dst_aux_item_lens[i] * req.dst_aux_index,
                                length,
                            )
                        ]
                    ),
                )
            )
        return self._transfer_copies(peer, copies)

    def send_aux_tcp(
        self,
        req: TransferInfo,
        prefill_aux_index: int,
        num_dst_aux: int,
    ):
        prefill_aux_ptrs = self.kv_args.aux_data_ptrs
        prefill_aux_item_lens = self.kv_args.aux_item_lens

        for i in range(min(len(prefill_aux_ptrs), num_dst_aux)):
            length = prefill_aux_item_lens[i]
            src_addr = prefill_aux_ptrs[i] + length * prefill_aux_index
            data = AuxDataCodec.serialize_data_from_buffer(src_addr, length)

            self.send_aux_data_to_endpoint(
                remote=req.endpoint,
                dst_port=req.dst_port,
                room=req.room,
                buffer_index=i,
                aux_index=req.dst_aux_index,
                data=data,
            )

        return 0

    def send_aux_data_to_endpoint(
        self,
        remote: str,
        dst_port: int,
        room: int,
        buffer_index: int,
        aux_index: int,
        data: bytes,
    ):
        na = NetworkAddress(remote, dst_port)
        aux = AuxData(
            room=room, buffer_index=buffer_index, aux_index=aux_index, data=data
        )
        version = self.peer_wire_version(remote, dst_port)
        if version.header_ver == 0:
            frames = mooncake_legacy.encode_aux_data(aux)
        else:
            body, blobs = mooncake_v1.encode_aux_data(aux)
            frames = self.wire_codec.encode(body, version=version, blobs=blobs)
        self._send_multipart_locked(na.to_tcp(), frames, is_ipv6=na.is_ipv6)

    def _on_aux_data(self, aux: AuxData) -> None:
        self._store_aux_row(
            room=aux.room,
            buffer_index=aux.buffer_index,
            aux_index=aux.aux_index,
            data=aux.data,
        )

    def _get_dsa_cache_transfer_skip_flags(
        self, layout: Optional[PeerLayout]
    ) -> Tuple[bool, bool]:
        skip_kv = False
        skip_state = False

        # Must be checked before the non-hybrid early return below, or every CP
        # rank re-sends the same state and we transfer it cp_size times over.
        # Prefill CP all-gathers before writing the pool, so every CP rank holds
        # the full state regardless of whether the pool is hybrid. We assume no
        # structure about the state rows, so we don't split them across CP ranks
        # -- just let rank 0 send the whole thing. Layer-split and page-sharded
        # DSA pools are exceptions: every owner must send its distinct state.
        if self._should_skip_cp_replicated_state_transfer():
            skip_state = True

        if not self.is_hybrid_mla_backend:
            return skip_kv, skip_state

        if layout is not None and self._skips_replicated_target_kv(layout):
            # A head-sliced draft differs per rank, so only its target is skipped.
            skip_kv = not self._slices_draft_heads(layout)
            # Hybrid-MLA KV is replicated across these source ranks, but
            # TP-sharded state needs every rank for the aggregation path.

        return skip_kv, skip_state

    def _is_generic_kvcache_state_type(self, st: StateType) -> bool:
        """State types sent via the page-indexed ``_send_kvcache_generic`` path
        (not the mamba-state path); subclasses extend for hardware components."""
        return st in (
            StateType.SWA,
            StateType.DSA,
            StateType.QSA_PENDING,
            StateType.QSA_COMPRESSED,
            StateType.SWA_RING,
            StateType.DRAFT_RING,
            StateType.CORRECTOR_RING,
            StateType.DSV4_REQUEST_STATE,
            StateType.REQUEST_ROW,
            StateType.BLOCK_SCALE,
            StateType.BLOCK_SCALE_SWA,
            StateType.DSV4_C128,
        )

    def _requires_exact_state_index_match(self, st: StateType) -> bool:
        """State types whose page lists are positional and must not be truncated."""
        return st in (
            StateType.QSA_PENDING,
            StateType.QSA_COMPRESSED,
            StateType.SWA_RING,
            StateType.DRAFT_RING,
            StateType.CORRECTOR_RING,
            StateType.DSV4_REQUEST_STATE,
            StateType.REQUEST_ROW,
            StateType.DSV4_C128,
        )

    def maybe_send_extra(
        self,
        req: TransferInfo,
        prefill_state_indices: List,
        executor: concurrent.futures.ThreadPoolExecutor,
        peer: MooncakePeer,
    ):
        layout = peer.layout
        rc = 0
        state_types = getattr(self.kv_args, "state_types", [])
        prefill_state_indices = align_window_tails(
            self.kv_args, prefill_state_indices, req.dst_state_indices
        )
        for i, st in enumerate(state_types):
            indices = (
                prefill_state_indices[i] if i < len(prefill_state_indices) else None
            )
            if indices is None:
                continue
            if (
                st == StateType.DSA
                and peer.requires_dcp_relayout
                and self._dsa_index_k_relayout
            ):
                continue
            src_keys = self._local_keys.state[i]
            src_item_lens = self.kv_args.state_item_lens[i]
            src_dim_per_tensor = (
                self.kv_args.state_dim_per_tensor[i]
                if i < len(self.kv_args.state_dim_per_tensor)
                else []
            )
            src_conv_shard_groups = getattr(self.kv_args, "state_conv_shard_groups", [])
            src_conv_shard_groups = (
                src_conv_shard_groups[i] if i < len(src_conv_shard_groups) else []
            )
            src_slice_outer_counts = getattr(
                self.kv_args, "state_slice_outer_counts", []
            )
            src_slice_outer_counts = (
                src_slice_outer_counts[i] if i < len(src_slice_outer_counts) else []
            )
            src_state_layer_ids = self.kv_args.state_layer_ids
            src_state_layer_ids = (
                src_state_layer_ids[i] if i < len(src_state_layer_ids) else []
            )
            peer_state_keys = peer.keys.state
            dst_keys = peer_state_keys[i] if i < len(peer_state_keys) else ()
            dst_item_lens = (
                layout.state_item_lens[i] if i < len(layout.state_item_lens) else []
            )
            dst_dim_per_tensor = (
                layout.state_dim_per_tensor[i]
                if i < len(layout.state_dim_per_tensor)
                else []
            )
            dst_state_layer_ids = (
                layout.state_layer_ids[i] if i < len(layout.state_layer_ids) else []
            )
            dst_indices = (
                req.dst_state_indices[i] if i < len(req.dst_state_indices) else []
            )

            if st == StateType.MAMBA:
                if (not src_dim_per_tensor or not dst_dim_per_tensor) and list(
                    src_item_lens
                ) != list(dst_item_lens):
                    raise RuntimeError(
                        "Mamba state layouts differ between prefill and decode "
                        f"(src item_lens={src_item_lens}, dst item_lens="
                        f"{dst_item_lens}) and no per-tensor dim metadata is "
                        "available to reslice. With --enable-unified-memory, "
                        "prefill and decode must both enable it and use equal "
                        "attention TP sizes."
                    )
                if self.state_tp_size != layout.attn_tp_size:
                    rc = (
                        self._send_mamba_state_slice(
                            peer,
                            indices,
                            src_item_lens,
                            src_dim_per_tensor,
                            dst_indices,
                            dst_item_lens,
                            dst_dim_per_tensor,
                            layout.tp_rank,
                            layout.attn_tp_size,
                            src_conv_shard_groups,
                            src_slice_outer_counts,
                            src_state_layer_ids,
                            dst_state_layer_ids,
                            src_keys=src_keys,
                            dst_keys=dst_keys,
                        )
                        or rc
                    )
                else:
                    rc = (
                        self._send_mamba_state(
                            peer,
                            indices,
                            src_item_lens,
                            dst_indices,
                            src_state_layer_ids,
                            dst_state_layer_ids,
                            dst_item_lens,
                            src_keys=src_keys,
                            dst_keys=dst_keys,
                        )
                        or rc
                    )
            elif st == StateType.DSA_TAIL:
                if (
                    self.attn_tp_size != layout.attn_tp_size
                    and not should_send_replicated_state(
                        src_attn_tp_size=self.attn_tp_size,
                        dst_attn_tp_size=layout.attn_tp_size,
                        local_tp_rank_in_group=(
                            self.kv_args.engine_rank % self.attn_tp_size
                        ),
                    )
                ):
                    continue
                rc = (
                    self._send_slot_state(
                        peer,
                        src_item_lens,
                        dst_item_lens,
                        list(indices),
                        list(dst_indices),
                        st.value,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
                    or rc
                )
            elif self._is_generic_kvcache_state_type(st):
                if st in (
                    StateType.DRAFT_RING,
                    StateType.CORRECTOR_RING,
                    StateType.REQUEST_ROW,
                ) and not (src_keys and dst_keys):
                    # A side without the draft (a PP stage, or a peer whose
                    # draft KV ring resolved off) registered empty slots.
                    continue
                is_qwen4_qsa_state = st in (
                    StateType.QSA_PENDING,
                    StateType.QSA_COMPRESSED,
                )
                # Identical on every prefill rank that writes one decode rank: one
                # region per entry, no head slicing, one elected sender.
                # Page-sharded DSA KV still owns disjoint pages per rank, so never skip it.
                is_replicated_state = st in _REPLICATED_STATE_TYPES and not (
                    st == StateType.DSA and get_parallel().enable_kv_cache_sharding
                )
                has_heterogeneous_attn_tp = self.attn_tp_size != layout.attn_tp_size
                if has_heterogeneous_attn_tp and self._gathers_head_slices_of(
                    i, st, layout
                ):
                    # A local gather error fails this request and its remaining
                    # state, not the worker or the session; a failed write
                    # returns its rc, and a sticky CUDA fault reaches the worker.
                    try:
                        gather_rc = self._send_state_head_slices(
                            remote=peer.remote,
                            st=st,
                            src_indices=list(indices),
                            dst_indices=list(dst_indices),
                            src_data_ptrs=list(self.kv_args.state_data_ptrs[i]),
                            src_item_lens=src_item_lens,
                            # The gather writes from an unkeyed scratch, so it
                            # addresses decode memory by absolute pointer.
                            dst_data_ptrs=[peer.remote.bases[key] for key in dst_keys],
                            dst_item_lens=dst_item_lens,
                            dst_tp_rank=layout.tp_rank,
                            dst_attn_tp_size=layout.attn_tp_size,
                        )
                    except Exception as exc:
                        if is_cuda_fatal(exc):
                            raise
                        logger.exception(
                            "TP-up %s state gather failed for room %s", st, req.room
                        )
                        # An earlier transport failure keeps its own rc.
                        return rc or StateSendFailure.REQUEST_LOCAL
                    rc = gather_rc or rc
                    continue
                if st == StateType.DRAFT_RING and getattr(
                    self.kv_args, "draft_kv_ring_paged", False
                ):
                    # A sharded ring has one matching peer per rank. For a full
                    # replica, elect one writer using the registered TP mapping,
                    # which also accounts for CP-TP group sharing.
                    if self._draft_ring_rows_replicated(
                        i, layout
                    ) and not self._is_aux_writer(
                        dst_tp_rank=layout.tp_rank,
                        dst_attn_tp_size=layout.attn_tp_size,
                    ):
                        continue
                    has_heterogeneous_attn_tp = False
                slice_kv_heads = (
                    has_heterogeneous_attn_tp
                    and not self.is_mla_backend
                    and not self.is_hybrid_mla_backend
                    and not is_replicated_state
                )
                if slice_kv_heads and st != StateType.SWA:
                    raise RuntimeError(
                        f"PD Disaggregation does NOT support PD different TP sizes for non-MLA {st.upper()} hybrid models yet."
                    )
                if is_qwen4_qsa_state:
                    # Reject QSA state layout mismatches up front.
                    if len(dst_item_lens) != len(dst_keys):
                        raise RuntimeError(
                            f"Replicated {st.upper()} destination pointer/item-length "
                            "metadata is inconsistent: "
                            f"dst ptrs={len(dst_keys)} lens={len(dst_item_lens)}"
                        )
                    qsa_entry_pairs = build_transfer_entry_pairs(
                        src_state_layer_ids,
                        dst_state_layer_ids,
                        len(src_keys),
                        len(dst_keys),
                        allow_positional_fallback=self.pp_size == 1,
                    )
                    layout_mismatches = [
                        (i, j, src_item_lens[i], dst_item_lens[j])
                        for i, j in qsa_entry_pairs
                        if src_item_lens[i] != dst_item_lens[j]
                    ]
                    if layout_mismatches:
                        raise RuntimeError(
                            f"Replicated {st.upper()} layout differs between mapped "
                            "prefill and decode entries: "
                            f"{layout_mismatches}"
                        )
                if has_heterogeneous_attn_tp and is_replicated_state:
                    local_tp_rank_in_group = (
                        self.kv_args.engine_rank % self.attn_tp_size
                    )
                    if not should_send_replicated_state(
                        src_attn_tp_size=self.attn_tp_size,
                        dst_attn_tp_size=layout.attn_tp_size,
                        local_tp_rank_in_group=local_tp_rank_in_group,
                    ):
                        continue
                src_indices = list(indices)
                dst_indices_local = list(dst_indices)
                if st == StateType.DSA and get_parallel().enable_kv_cache_sharding:
                    src_indices, dst_indices_local = self._prepare_sharded_dsa_indices(
                        src_indices, dst_indices_local
                    )
                    if len(src_indices) == 0:
                        continue
                if (
                    st == StateType.DSV4_REQUEST_STATE
                    and len(src_indices) == 0
                    and len(dst_indices_local) == 0
                ):
                    continue
                if len(src_indices) != len(dst_indices_local):
                    # These components are position- or request-indexed:
                    # truncating silently misaligns rows and corrupts KV.
                    # Paged SWA/DSA tolerate a 1-page drift -> keep the
                    # lenient truncation below.
                    if self._requires_exact_state_index_match(st):
                        raise RuntimeError(
                            f"{st.upper()} state index length mismatch: "
                            f"prefill={len(src_indices)}, dst={len(dst_indices_local)}"
                        )
                    logger.warning(
                        f"len(prefill_state_indices) = {len(src_indices)}, len(dst_state_indices) = {len(dst_indices_local)}"
                    )
                    if len(src_indices) > len(dst_indices_local):
                        src_indices = src_indices[: len(dst_indices_local)]
                    else:
                        dst_indices_local = dst_indices_local[: len(src_indices)]
                if st == StateType.DRAFT_RING:
                    src_indices, dst_indices_local = draft_kv_ring_row_pairs(
                        src_indices, dst_indices_local
                    )
                    if not src_indices:
                        continue
                if slice_kv_heads:
                    rc = (
                        self._send_swa_state_slice(
                            peer=peer,
                            prefill_swa_page_indices=src_indices,
                            src_state_item_lens=src_item_lens,
                            dst_swa_page_indices=dst_indices_local,
                            dst_state_item_lens=dst_item_lens,
                            dst_tp_rank=layout.tp_rank,
                            dst_attn_tp_size=layout.attn_tp_size,
                            executor=executor,
                            src_keys=src_keys,
                            dst_keys=dst_keys,
                        )
                        or rc
                    )
                    continue
                rc = (
                    self._send_kvcache_generic(
                        peer=peer,
                        item_lens=src_item_lens,
                        prefill_data_indices=np.array(src_indices, dtype=np.int32),
                        dst_data_indices=np.array(dst_indices_local, dtype=np.int32),
                        executor=executor,
                        state_type=st,
                        # Two independent reasons to keep the flat layout.
                        # QSA's per-layer list must not be half-split into K/V;
                        # neither must a unified sub-pool's single region, which
                        # holds every layer's K and V per slot envelope -- the
                        # MHA branch would compute zero layers and ship nothing
                        # (same reason as in `send_kvcache`).
                        force_flat=(
                            is_replicated_state or get_memory().enable_unified_memory
                        ),
                        src_layer_ids=src_state_layer_ids,
                        dst_layer_ids=dst_state_layer_ids,
                        dst_item_lens=dst_item_lens,
                        bootstrap_room=req.room,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
                    or rc
                )
                if self.request_status.get(req.room, KVPoll.Failed) == KVPoll.Failed:
                    return rc
            elif st in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
                # Compacted per-stage layer lists pair by global layer id; under
                # PP, build_transfer_entry_pairs rejects a peer without ids.
                if layout.attn_tp_size != self.attn_tp_size:
                    if st == StateType.MINIMAX_DENSE_KV:
                        raise RuntimeError(
                            "PD disagg: heterogeneous TP not supported for MiniMax "
                            "dense KV state."
                        )
                    # The index state is replicated per rank: with fewer decode
                    # ranks, one of the prefill ranks feeding a decode rank sends it.
                    if (
                        self.attn_tp_size > layout.attn_tp_size
                        and self.kv_args.engine_rank
                        % (self.attn_tp_size // layout.attn_tp_size)
                    ):
                        continue
                src_indices = list(indices)
                dst_indices_local = list(dst_indices)
                if st == StateType.MINIMAX_DENSE_KV:
                    if len(src_indices) != len(dst_indices_local):
                        raise RuntimeError(
                            f"{st.value} state index length mismatch: "
                            f"prefill={len(src_indices)}, dst={len(dst_indices_local)}"
                        )
                elif len(src_indices) > len(dst_indices_local):
                    src_indices = src_indices[: len(dst_indices_local)]
                elif len(src_indices) < len(dst_indices_local):
                    dst_indices_local = dst_indices_local[: len(src_indices)]
                rc = (
                    self._send_kvcache_generic(
                        peer=peer,
                        item_lens=src_item_lens,
                        prefill_data_indices=np.array(src_indices, dtype=np.int32),
                        dst_data_indices=np.array(dst_indices_local, dtype=np.int32),
                        executor=executor,
                        state_type=st,
                        force_flat=True,
                        src_layer_ids=src_state_layer_ids,
                        dst_layer_ids=dst_state_layer_ids,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
                    or rc
                )
        return rc

    def _send_slot_state(
        self,
        peer: MooncakePeer,
        src_item_lens: list[int],
        dst_item_lens: list[int],
        src_indices: list[int],
        dst_indices: list[int],
        label: str,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> int:
        try:
            dst_entries = slice_dsa_tail_dst_ptrs_for_pp(
                list(range(len(src_keys))),
                list(range(len(dst_keys))),
                self.kv_args.prefill_start_layer,
                self.kv_args.prefill_end_layer,
            )
            dst_item_lens = slice_dsa_tail_dst_ptrs_for_pp(
                list(range(len(src_keys))),
                dst_item_lens,
                self.kv_args.prefill_start_layer,
                self.kv_args.prefill_end_layer,
            )
            if not (
                len(src_keys)
                == len(dst_entries)
                == len(src_item_lens)
                == len(dst_item_lens)
            ):
                raise ValueError(
                    "DSA tail pointer metadata mismatch: "
                    f"src_ptrs={len(src_keys)}, dst_ptrs={len(dst_entries)}, "
                    f"src_item_lens={len(src_item_lens)}, "
                    f"dst_item_lens={len(dst_item_lens)}"
                )
            copies = []
            for src_entry, (src_len, dst_entry, dst_len) in enumerate(
                zip(src_item_lens, dst_entries, dst_item_lens)
            ):
                # Zero pointers make the helper's addresses offsets into each entry.
                blocks = build_dsa_tail_transfer_blocks(
                    [0], [src_len], [0], src_indices, dst_indices, [dst_len]
                )
                # A zero-row indexShare entry yields no blocks and is not registered.
                if blocks:
                    copies.append(
                        Copy(
                            src=src_keys[src_entry],
                            dst=dst_keys[dst_entry],
                            ranges=copy_ranges(blocks),
                        )
                    )
        except ValueError as exc:
            logger.error("%s: %s", label, exc)
            return -1
        return self._transfer_copies(peer, copies)

    def _send_mamba_state(
        self,
        peer: MooncakePeer,
        prefill_mamba_index: list,
        src_state_item_lens: list[int],
        dst_mamba_index: list,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        dst_state_item_lens: Optional[list[int]] = None,
        *,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ):
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        copies = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_keys),
            len(dst_keys),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            length = src_state_item_lens[i]
            if dst_state_item_lens and length != dst_state_item_lens[j]:
                raise RuntimeError(
                    "Prefill/Decode Mamba slot size mismatch "
                    f"(src={length}, dst={dst_state_item_lens[j]}). "
                    "Configure matching persistent state layouts on both peers."
                )
            copies.append(
                Copy(
                    src=src_keys[i],
                    dst=dst_keys[j],
                    ranges=copy_ranges(
                        [
                            (
                                length * int(prefill_mamba_index[0]),
                                length * int(dst_mamba_index[0]),
                                length,
                            )
                        ]
                    ),
                )
            )

        return self._transfer_copies(peer, copies)

    def _send_mamba_state_slice(
        self,
        peer: MooncakePeer,
        prefill_mamba_index: list,
        src_state_item_lens: list[int],
        src_state_dim_per_tensor: list[int],
        dst_mamba_index: list,
        dst_state_item_lens: list[int],
        dst_state_dim_per_tensor: list[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        src_state_conv_shard_groups: list = None,
        src_state_slice_outer_counts: list[int] = None,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        *,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ):
        """Transfer Mamba states with TP slice support.

        Mamba state layout:
        - conv_state: [num_layers, size+1, conv_dim/tp, conv_kernel-1]
        - temporal_state: [num_layers, size+1, num_heads/tp, head_dim, state_size]

        The 3rd dimension is sliced by TP. When prefill and decode have different
        attn_tp_size, we slice the state accordingly. GDN conv_state is the
        concatenation [query | key | value] with each sub-block head-sharded
        independently, so on the scatter path it is sliced per sub-block via
        ``src_state_conv_shard_groups`` (see
        compute_mamba_state_slice_byte_blocks).
        """
        logger.warning_once(
            "Using Mamba state slice transfer for different runtime attention TP "
            f"sizes: prefill={self.state_tp_size}, decode={dst_attn_tp_size}. "
            "Performance may be affected."
        )
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        # If no dimension info available, fall back to regular transfer
        if not src_state_dim_per_tensor or not dst_state_dim_per_tensor:
            return self._send_mamba_state(
                peer,
                prefill_mamba_index,
                src_state_item_lens,
                dst_mamba_index,
                src_layer_ids,
                dst_layer_ids,
                dst_state_item_lens,
                src_keys=src_keys,
                dst_keys=dst_keys,
            )

        local_tp_rank_in_group = self.kv_args.engine_rank % self.state_tp_size
        dst_tp_rank_in_group = dst_tp_rank % dst_attn_tp_size

        copies = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_keys),
            len(dst_keys),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            src_item_len = src_state_item_lens[i]
            dst_item_len = dst_state_item_lens[j]
            src_dim = src_state_dim_per_tensor[i]
            dst_dim = dst_state_dim_per_tensor[j]

            conv_shard_groups = (
                src_state_conv_shard_groups[i]
                if src_state_conv_shard_groups and i < len(src_state_conv_shard_groups)
                else None
            )
            outer_count = (
                src_state_slice_outer_counts[i]
                if src_state_slice_outer_counts
                and i < len(src_state_slice_outer_counts)
                else 1
            )
            src_slot = src_item_len * int(prefill_mamba_index[0])
            dst_slot = dst_item_len * int(dst_mamba_index[0])
            blocks = compute_mamba_state_slice_byte_blocks(
                src_item_len=src_item_len,
                dst_item_len=dst_item_len,
                src_dim=src_dim,
                dst_dim=dst_dim,
                outer_count=outer_count,
                src_attn_tp_size=self.state_tp_size,
                dst_attn_tp_size=dst_attn_tp_size,
                dst_tp_rank_in_group=dst_tp_rank_in_group,
                local_tp_rank_in_group=local_tp_rank_in_group,
                conv_shard_groups=conv_shard_groups,
            )
            copies.append(
                Copy(
                    src=src_keys[i],
                    dst=dst_keys[j],
                    ranges=copy_ranges(
                        (src_slot + src_offset, dst_slot + dst_offset, length)
                        for src_offset, dst_offset, length in blocks
                    ),
                )
            )

        return self._transfer_copies(peer, copies)

    def _send_state_head_slices(
        self,
        *,
        remote: MooncakeRemoteBuffers,
        st: StateType,
        src_indices: List[int],
        dst_indices: List[int],
        src_data_ptrs: List[int],
        src_item_lens: List[int],
        dst_data_ptrs: List[int],
        dst_item_lens: List[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
    ) -> int:
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            resolve_total_kv_heads,
        )

        if len(src_indices) != len(dst_indices):
            if st == StateType.DRAFT_RING:
                raise RuntimeError(
                    f"draft ring row count mismatch: {len(src_indices)} vs "
                    f"{len(dst_indices)}"
                )
            n = min(len(src_indices), len(dst_indices))
            src_indices, dst_indices = src_indices[:n], dst_indices[:n]
        if st == StateType.DRAFT_RING:
            src_indices, dst_indices = draft_kv_ring_row_pairs(src_indices, dst_indices)
            tokens_per_item = 1
        else:
            if self.kv_args.swa_kv_cache_layout != "nhd":
                raise RuntimeError(
                    f"TP-up SWA gather needs NHD pages, got "
                    f"{self.kv_args.swa_kv_cache_layout}"
                )
            tokens_per_item = self.kv_args.page_size
        if not src_indices:
            return 0
        src_k, src_v, dst_k, dst_v, num_layers = self.get_mha_kv_ptrs_with_pp(
            src_data_ptrs, dst_data_ptrs
        )
        _, _, dst_kl, dst_vl, _ = self.get_mha_kv_ptrs_with_pp(
            src_item_lens, dst_item_lens
        )
        src_ptrs, dst_ptrs, dst_lens = src_k + src_v, dst_k + dst_v, dst_kl + dst_vl
        if (
            len(src_ptrs) != len(src_data_ptrs)
            or 2 * num_layers != len(src_data_ptrs)
            or len(dst_data_ptrs) != len(src_data_ptrs)
        ):
            raise RuntimeError(
                f"TP-up gather: unpaired {st} entries "
                f"{len(src_data_ptrs)} -> {len(dst_data_ptrs)}"
            )
        src_item, dst_item = src_item_lens[0], dst_lens[0]
        if any(x != src_item for x in src_item_lens) or any(
            x != dst_item for x in dst_lens
        ):
            raise RuntimeError(f"TP-up gather: non-uniform {st} item lens")
        total_heads = tp_up_gather.state_total_heads(
            st=st,
            src_item=src_item,
            dst_item=dst_item,
            tokens_per_item=tokens_per_item,
            src_tp=self.attn_tp_size,
            dst_tp=dst_attn_tp_size,
            target_total_heads=resolve_total_kv_heads(self.kv_args, self.attn_tp_size),
            ring_heads_per_rank=(
                self.kv_args.draft_kv_ring_head_num if st == StateType.DRAFT_RING else 0
            ),
        )
        src_heads = max(1, total_heads // self.attn_tp_size)
        src_head_start, num_heads, dst_head_start, _ = compute_head_slice_params(
            src_attn_tp_size=self.attn_tp_size,
            dst_attn_tp_size=dst_attn_tp_size,
            src_tp_rank=self.kv_args.engine_rank,
            dst_tp_rank=dst_tp_rank,
            total_kv_heads=total_heads,
        )
        if num_heads != max(1, total_heads // dst_attn_tp_size) or dst_head_start:
            raise RuntimeError(
                f"TP-up gather: decode rank {dst_tp_rank} gets heads from "
                f"{dst_head_start}, {num_heads} of {total_heads}"
            )
        logger.info_once(
            f"Head-sliced TP-up {st} send: attention TP {self.attn_tp_size} -> "
            f"{dst_attn_tp_size}, {total_heads} KV heads"
        )
        return tp_up_gather.send_head_slices(
            self._tp_up_scratch,
            self._send_raw_blocks,
            remote.session_id,
            src_ptrs=src_ptrs,
            dst_ptrs=dst_ptrs,
            src_items=np.asarray(src_indices, dtype=np.int64),
            dst_items=np.asarray(dst_indices, dtype=np.int64),
            tokens_per_item=tokens_per_item,
            src_heads=src_heads,
            head_bytes=src_item // (tokens_per_item * src_heads),
            src_head_start=src_head_start,
            num_heads=num_heads,
            dst_item=dst_item,
        )

    def _send_swa_state_slice(
        self,
        peer: MooncakePeer,
        prefill_swa_page_indices: List[int],
        src_state_item_lens: List[int],
        dst_swa_page_indices: List[int],
        dst_state_item_lens: List[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> int:
        # Zero pointers make the helper's addresses offsets into each entry.
        blocks = self._get_mha_head_slice_blocks(
            src_ptrs=[0] * len(src_keys),
            src_item_lens=src_state_item_lens,
            dst_ptrs=[0] * len(dst_keys),
            dst_item_lens=dst_state_item_lens,
            src_page_indices=np.asarray(prefill_swa_page_indices),
            dst_page_indices=np.asarray(dst_swa_page_indices),
            dst_attn_tp_size=dst_attn_tp_size,
            dst_tp_rank=dst_tp_rank,
        )
        logger.warning_once(
            "Using SWA state head-slice transfer for different attention TP sizes: "
            f"prefill={self.attn_tp_size}, decode={dst_attn_tp_size}."
        )
        # Head-slice blocks follow the K-then-V entry order.
        src_k, src_v, dst_k, dst_v, _ = self.get_mha_kv_ptrs_with_pp(
            list(range(len(src_keys))),
            list(range(len(dst_keys))),
        )
        futures = []
        for src_entry, dst_entry, (src_offsets, dst_offsets, length) in zip(
            src_k + src_v, dst_k + dst_v, blocks, strict=True
        ):
            ranges = np.empty((src_offsets.size, 3), dtype=np.uint64)
            ranges[:, 0] = src_offsets
            ranges[:, 1] = dst_offsets
            ranges[:, 2] = length
            futures.append(
                executor.submit(
                    self._transfer_copies,
                    peer,
                    [
                        Copy(
                            src=src_keys[src_entry],
                            dst=dst_keys[dst_entry],
                            ranges=ranges,
                        )
                    ],
                )
            )
        return self._await_transfer_futures(futures)

    def _poison_unsettled_send(self, room: int) -> None:
        """Keep the drain ack from firing after a submitted transfer failed.

        batch_transfer_sync returns -1 on its wall-clock timeout with the batch
        still running (freeBatchID refuses a busy batch and the handle is
        dropped), so a failed send may still be writing decode's pages; decode
        falls back to its release timeout instead."""
        if self.enable_deferred_decode_kv_release:
            self.poison_deferred_ack_room(room)

    def transfer_worker(
        self,
        queue: FastQueue,
        executor: concurrent.futures.ThreadPoolExecutor,
        staging_buffer=None,
        worker_index=0,
    ):
        staging_strategy = None
        if self.enable_trace:
            trace_set_thread_info(
                f"mooncake transfer worker {worker_index}",
                tp_rank=self.attn_tp_rank,
                dp_rank=self.attn_dp_rank,
            )

        while True:
            kv_chunk: Optional[TransferKVChunk] = None
            staging_deferred = False
            source_unsettled = False
            try:
                kv_chunk = queue.get()
                # teardown() pushes a None sentinel to unblock get() and stop
                # the worker: FastQueue.get() blocks indefinitely, so checking
                # _stopped alone can never wake a parked worker during a role switch.
                if kv_chunk is None:
                    break
                if self.enable_trace:
                    kv_chunk.trace_ctx.rebuild_thread_context()
                    kv_chunk.trace_ctx.trace_slice_start(
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                    )

                # Counted at dequeue, before the status check, so
                # `outstanding == 0` means nothing is dequeued or in flight --
                # the predicate the abort ack relies on. The flag survives
                # re-enqueue on defer.
                if not kv_chunk.staging_counted:
                    self._add_staging_outstanding(kv_chunk.room, 1)
                    kv_chunk.staging_counted = True

                # Under overlap scheduling or PP a send can precede completion
                # of the prefill forward that writes its source KV (an early
                # cached-prefix send under overlap, or an intermediate chunk
                # under PP). Wait on the worker, not the scheduler, before
                # reading source KV.
                # A room that already failed skips the wait; the status check
                # below then drops the chunk, including on an abort during it.
                if kv_chunk.wait_event is not None:
                    if (
                        kv_chunk.room in self.request_status
                        and self.check_status(kv_chunk.room) != KVPoll.Failed
                    ):
                        kv_chunk.wait_event.synchronize()
                    kv_chunk.wait_event = None
                if kv_chunk.indices_event is not None:
                    kv_chunk.indices_event.synchronize()
                    kv_chunk.indices_event = None
                if isinstance(kv_chunk.prefill_kv_indices, torch.Tensor):
                    kv_chunk.prefill_kv_indices = kv_chunk.prefill_kv_indices.numpy()

                if (
                    kv_chunk.room not in self.request_status
                    or self.check_status(kv_chunk.room) == KVPoll.Failed
                ):
                    logger.debug(
                        f"Skipping chunk for room {kv_chunk.room} because it has already failed or been aborted"
                    )
                    if self.enable_trace:
                        kv_chunk.trace_ctx.trace_slice_end(
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                            thread_finish_flag=True,
                        )
                    self._pop_staging_outstanding(kv_chunk.room)
                    if self.enable_deferred_decode_kv_release:
                        # Skipped => nothing written for this aborted room; ack.
                        self._maybe_ack_drained_abort(kv_chunk.room)
                    continue

                if (
                    self.enable_staging
                    and staging_strategy is None
                    and staging_buffer is not None
                ):
                    staging_strategy = self._try_create_staging_strategy(staging_buffer)
                reqs_to_be_processed = list(
                    self.transfer_infos.get(kv_chunk.room, {}).items()
                )
                polls = []
                dst_ranks_infos = []
                # When staging transfer is not yet ready (watermark/allocation pending),
                # the chunk is re-enqueued and we break out of the req loop to retry later.
                staging_deferred = False
                for peer, req in reqs_to_be_processed:
                    start_ts = time.perf_counter()
                    if not req.is_dummy:
                        # Early exit if the request has failed
                        with self.session_lock:
                            layout_rejection = (
                                peer.layout_rejection
                                or self.fan_in_rejections.get(peer)
                            )
                            if (
                                layout_rejection is not None
                                or peer in self.failed_peers
                            ):
                                probe = self.failed_peer_probes.get(peer)
                                if probe is not None:
                                    probe.last_requested = time.monotonic()
                                self.conclude_failure(
                                    bootstrap_room=kv_chunk.room,
                                    failure_reason=layout_rejection
                                    or (
                                        "Decode instance could be dead, remote "
                                        f"mooncake session {peer.session_id} "
                                        "is not alive"
                                    ),
                                )
                                break

                        layout = peer.layout
                        try:
                            self.validate_aux_buffers_by_count(
                                len(peer.keys.aux),
                                layout.aux_item_lens,
                            )
                        except ValueError as exc:
                            self.conclude_failure(
                                bootstrap_room=kv_chunk.room, failure_reason=str(exc)
                            )
                            break
                        is_dcp_transfer = peer.requires_dcp_relayout
                        chunked_dst_device_kv_indice = None
                        if is_dcp_transfer:
                            if req.dst_device_kv_indices is not None:
                                raise RuntimeError(
                                    "HiSparse destination device indices are not "
                                    "supported by PD DCP relayout"
                                )
                            chunked_dst_kv_indice = req.dst_kv_indices
                        else:
                            chunked_dst_kv_indice = req.dst_kv_indices[
                                kv_chunk.index_slice
                            ]
                            if req.dst_device_kv_indices is not None:
                                chunked_dst_device_kv_indice = (
                                    req.dst_device_kv_indices[kv_chunk.index_slice]
                                )

                            # NOTE: This is temporarily a workaround to deal with the case where the prefill_kv_indices
                            # is mismatched with the dst_kv_indices when page size > 1, this should never happen.
                            if len(chunked_dst_kv_indice) < len(
                                kv_chunk.prefill_kv_indices
                            ):
                                logger.warning(
                                    f"len(chunked_dst_kv_indice) = {len(chunked_dst_kv_indice)}, len(kv_chunk.prefill_kv_indices) = {len(kv_chunk.prefill_kv_indices)}"
                                )
                                kv_chunk.prefill_kv_indices = (
                                    kv_chunk.prefill_kv_indices[
                                        : len(chunked_dst_kv_indice)
                                    ]
                                )
                            if chunked_dst_device_kv_indice is not None:
                                chunked_dst_device_kv_indice = (
                                    chunked_dst_device_kv_indice[
                                        : len(kv_chunk.prefill_kv_indices)
                                    ]
                                )

                        skip_kv, skip_state = self._get_dsa_cache_transfer_skip_flags(
                            layout
                        )
                        if (
                            self.kvserve_enabled
                            and kv_chunk.is_last_chunk
                            and StateType.MAMBA in self.kv_args.state_types
                        ):
                            state_pos = self.kv_args.state_types.index(StateType.MAMBA)
                            if skip_state or not _valid_mamba_slots(
                                kv_chunk.state_indices, req.dst_state_indices, state_pos
                            ):
                                self.conclude_failure(
                                    bootstrap_room=kv_chunk.room,
                                    failure_reason="KVServe requires one valid Mamba state slot on each peer",
                                )
                                break
                        if (
                            len(kv_chunk.prefill_kv_indices) == 0
                            or not self.kv_args.kv_data_ptrs
                            or skip_kv
                        ):
                            ret = 0
                        elif self.kvserve_enabled:
                            try:
                                if self._kvserve_quiescing:
                                    raise RuntimeError("KVServe manager is quiescing")
                                if self.kvserve is None:
                                    raise RuntimeError(
                                        "KVServe KV buffers were not bound"
                                    )
                                ret = self.kvserve.send(
                                    kv_chunk.room,
                                    req,
                                    peer,
                                    kv_chunk.prefill_kv_indices,
                                    chunked_dst_kv_indice,
                                    kv_chunk.num_kv_tokens,
                                )
                            except Exception as exc:
                                logger.exception("KVServe transfer failed")
                                self.record_failure(kv_chunk.room, str(exc))
                                ret = -1
                        elif is_dcp_transfer:
                            pack_buffer = (
                                self._dcp_pack_buffers[worker_index]
                                if self._dcp_pack_buffers
                                else None
                            )
                            if kv_chunk.num_kv_tokens is None:
                                raise ValueError(
                                    "PD DCP transfer requires num_kv_tokens"
                                )
                            decode_prefix_len = req.decode_prefix_len or 0
                            windows = dcp_pack_windows(
                                kv_chunk.index_slice.start or 0,
                                kv_chunk.num_kv_tokens,
                                page_size=self.kv_args.page_size,
                                max_tokens=self._dcp_pack_max_tokens,
                            )
                            # Synchronous: the pack buffer is free for the next window.
                            for pages, src_page_offset, num_kv_tokens in windows:
                                ret = self.send_kvcache_dcp(
                                    peer,
                                    kv_chunk.prefill_kv_indices[pages],
                                    chunked_dst_kv_indice,
                                    src_page_offset=src_page_offset,
                                    decode_prefix_len=decode_prefix_len,
                                    num_kv_tokens=num_kv_tokens,
                                    executor=executor,
                                    pack_buffer=pack_buffer,
                                    dsa_index_k=self.dsa_index_k_dcp_entries(peer),
                                )
                                if ret != 0:
                                    break
                        elif (
                            self.is_mla_backend
                            or self.is_hybrid_mla_backend
                            or self.attn_tp_size == layout.attn_tp_size
                        ):
                            ret = self.send_kvcache(
                                peer,
                                kv_chunk.prefill_kv_indices,
                                chunked_dst_kv_indice,
                                executor,
                                dst_device_kv_indices=chunked_dst_device_kv_indice,
                            )
                        elif self.kv_args.main_kv_page_row:
                            ret = self.send_kvcache_page_row_slice(
                                peer=peer,
                                prefill_kv_indices=kv_chunk.prefill_kv_indices,
                                dst_kv_indices=chunked_dst_kv_indice,
                                executor=executor,
                                draft_start=draft_window_chunk_start(
                                    window_pages=(
                                        0
                                        if layout.needs_full_draft_kv
                                        else self.kv_args.draft_window_pages
                                    ),
                                    chunk_page_start=kv_chunk.index_slice.start,
                                    total_pages=len(req.dst_kv_indices),
                                ),
                            )
                        elif (
                            self.enable_staging
                            and staging_strategy is not None
                            and layout.staging_total_size > 0
                        ):
                            ret, deferred = self._do_staging_transfer(
                                staging_strategy,
                                kv_chunk,
                                req,
                                peer,
                                chunked_dst_kv_indice,
                                executor,
                                queue,
                            )
                            if deferred:
                                staging_deferred = True
                                # Chunk re-enqueued; stop processing remaining reqs for this chunk
                                break
                        else:
                            ret = self.send_kvcache_slice(
                                peer,
                                kv_chunk.prefill_kv_indices,
                                chunked_dst_kv_indice,
                                executor,
                            )
                        if ret != 0:
                            with self.session_lock:
                                # Failures should never happen if the session is not dead, if the session fails once, mark it as failed
                                self._blacklist_peer(peer)
                            logger.error(f"Session {peer.session_id} failed.")
                            self._poison_unsettled_send(kv_chunk.room)
                            self.conclude_failure(
                                bootstrap_room=kv_chunk.room,
                                failure_reason=(
                                    f"Failed to send kv chunk of {kv_chunk.room} to "
                                    f"{NetworkAddress(req.endpoint, req.dst_port).to_host_port_str()}"
                                ),
                            )
                            break

                        if kv_chunk.is_last_chunk:
                            state_peer_only = (
                                self.kv_shard_state_peer_only
                                or get_parallel().enable_dsa_cache_layer_split
                            )
                            is_request_peer = (
                                not state_peer_only
                                or self._is_request_peer(layout.tp_rank)
                            )
                            if (
                                kv_chunk.state_indices
                                and not skip_state
                                and is_request_peer
                            ):
                                state_rc = self.maybe_send_extra(
                                    req, kv_chunk.state_indices, executor, peer
                                )
                                # Before the Failed check: an ABORT during the
                                # send also marks the room Failed.
                                if state_rc != 0:
                                    self._poison_unsettled_send(kv_chunk.room)
                                    # A timed-out native state write may still read
                                    # the Prefill request's Mamba state slot.
                                    if self.kvserve_enabled:
                                        source_unsettled = True
                                if (
                                    self.request_status.get(
                                        kv_chunk.room, KVPoll.Failed
                                    )
                                    == KVPoll.Failed
                                ):
                                    break
                                if state_rc != 0:
                                    # A request-local failure never reached the peer.
                                    if state_rc is not StateSendFailure.REQUEST_LOCAL:
                                        with self.session_lock:
                                            self._blacklist_peer(peer)
                                    self.conclude_failure(
                                        bootstrap_room=kv_chunk.room,
                                        failure_reason=(
                                            "Failed to send state components of "
                                            f"{kv_chunk.room} to "
                                            f"{NetworkAddress(req.endpoint, req.dst_port).to_host_port_str()}"
                                        ),
                                    )
                                    break

                            # Only the last chunk sends aux, from one rank per
                            # decode slot. An earlier PP stage can leave it to
                            # the last stage by omitting the aux index.
                            ret = (
                                self.send_aux(
                                    req,
                                    peer,
                                    kv_chunk.prefill_aux_index,
                                )
                                if kv_chunk.prefill_aux_index is not None
                                and self._is_aux_writer(
                                    dst_tp_rank=layout.tp_rank,
                                    dst_attn_tp_size=layout.attn_tp_size,
                                )
                                else 0
                            )
                            if ret != 0:
                                with self.session_lock:
                                    self._blacklist_peer(peer)
                                logger.error(f"Session {peer.session_id} failed.")
                                # The aux write targets decode's metadata
                                # slot, which the deferred release also frees.
                                self._poison_unsettled_send(req.room)
                                # It can still read Prefill's metadata buffer.
                                if self.kvserve_enabled:
                                    source_unsettled = True
                            polls.append(True if ret == 0 else False)
                            dst_ranks_infos.append((req.endpoint, req.dst_port))

                            # Only sync status when all the dst ranks have received the kvcache
                            if len(polls) == req.required_dst_info_num:
                                status = KVPoll.Success if all(polls) else KVPoll.Failed
                                self.conclude_transfer(
                                    bootstrap_room=req.room,
                                    status=status,
                                    targets=dst_ranks_infos,
                                    failure_reason=(
                                        None
                                        if status == KVPoll.Success
                                        else f"Failed to send aux data of {req.room}"
                                    ),
                                )
                    else:
                        # Dummy request means the decode instance is not used, so its status can be marked as success directly
                        # Dummy request does not need to sync status to decode endpoint
                        if kv_chunk.is_last_chunk and req.room in self.request_status:
                            self.update_status(req.room, KVPoll.Success)

                    if self.enable_trace:
                        mooncake_trace_slice(
                            kv_chunk.trace_ctx,
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND_SESSION,
                            start_ts,
                        )

                if self.enable_trace:
                    kv_chunk.trace_ctx.trace_slice_end(
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                        thread_finish_flag=True,
                    )

                if staging_deferred:
                    continue

                # A room started anew since this chunk was counted no longer
                # counts it: the decrement and the report find nothing.
                self._add_staging_outstanding(kv_chunk.room, -1, if_counted=True)
                self.note_send_finished(kv_chunk.room, kv_chunk.send_record)
                if self.enable_deferred_decode_kv_release:
                    # In-flight write finished; if aborted and nothing outstanding,
                    # the pages are idle -> release the held ack.
                    self._maybe_ack_drained_abort(kv_chunk.room)
                # Tear down only when no chunk is still outstanding and the room
                # has concluded: already cleared, Success, or a Failed *last*
                # chunk. A non-last Failed chunk keeps the room (more chunks may
                # follow), not on the last chunk alone since an earlier deferred
                # chunk may still need to transfer.
                # Read the status once: the scheduler can clear a Failed room
                # between two reads.
                status = self.request_status.get(kv_chunk.room)
                if self._staging_outstanding.get(kv_chunk.room, 0) <= 0 and (
                    status is None
                    or status == KVPoll.Success
                    or (kv_chunk.is_last_chunk and status == KVPoll.Failed)
                ):
                    self.transfer_infos.pop(kv_chunk.room, None)
                    self.req_to_decode_prefix_len.pop(kv_chunk.room, None)
                    if self.enable_staging:
                        # Purge prefetch bookkeeping for the finished room.
                        # Snapshot first: the scheduler thread adds concurrently.
                        for key in list(self._staging_ctx.prefetch_requested):
                            if key[0] == kv_chunk.room:
                                self._staging_ctx.prefetch_requested.discard(key)
                        self._staging_ctx.prefetched_rooms.discard(kv_chunk.room)
                    # Publish worker cleanup last: deferred allocation must not
                    # acknowledge Success while this worker can still erase
                    # bookkeeping for a subsequent transfer using the same room.
                    self._pop_staging_outstanding(kv_chunk.room)

            except Exception as e:
                # NOTE(shangming): Remove this when we make sure the transfer thread is bug-free
                if kv_chunk is not None:
                    self.poison_deferred_ack_room(kv_chunk.room)
                    # A worker crash may follow an unknown GPU/transport state.
                    # Keep this source owner until process exit rather than
                    # treating a crashed worker as a completed reader.
                    source_unsettled = True
                    # The worker stops: fail its room so that no page move
                    # waits for a send it will never finish.
                    self.record_failure(kv_chunk.room, f"Transfer worker failed: {e}")
                    self.update_status(kv_chunk.room, KVPoll.Failed)
                raise RuntimeError(
                    f"Transfer thread failed because of {e}. Prefill instance with bootstrap_port={self.bootstrap_port} is dead."
                )
            finally:
                # A queued chunk owns its source pages even before dequeue.
                # Preserve that ownership if staging re-enqueued the chunk.
                gate = kv_chunk.source_gate if kv_chunk is not None else None
                if gate is not None and not staging_deferred and not source_unsettled:
                    gate.release()

    def _handle_abort_notification(self, msg: List[bytes]) -> bool:
        if not msg or msg[0] != ABORT_TAG:
            return False
        notification = legacy.parse_abort(msg)
        if notification is not None:
            self._on_abort_notification(notification)
        return True

    def _on_abort_notification(self, notification: AbortNotification) -> None:
        room = notification.room
        status = self.request_status.get(room)
        room_active = status is not None and status != KVPoll.Success

        if self.enable_deferred_decode_kv_release:
            self._handle_deferred_abort_notification(notification, room_active)
        else:
            self._handle_legacy_abort_notification(notification, room_active)

    def _handle_deferred_abort_notification(
        self, notification: AbortNotification, room_active: bool
    ) -> None:
        room = notification.room
        if room_active:
            self._mark_aborted_by_decode(room)

        ack_target = notification.deferred_ack_target()
        if ack_target is None:
            return
        self.register_deferred_ack_target(room, ack_target)
        self._maybe_ack_drained_abort(room)
        if room_active:
            logger.debug(
                "Received abort notification for room %s, marked as Failed; "
                "ACK deferred until transfer drains",
                room,
            )

    def _handle_legacy_abort_notification(
        self, notification: AbortNotification, room_active: bool
    ) -> None:
        room = notification.room
        if room_active:
            self._mark_aborted_by_decode(room)
            logger.debug(
                "Received abort notification for room %s, marked as Failed", room
            )
        else:
            logger.debug(
                "Received abort notification for room %s, ignoring "
                "(already completed or unknown)",
                room,
            )

        if notification.decode_ip is None or notification.decode_port is None:
            return
        try:
            na = NetworkAddress(notification.decode_ip, notification.decode_port)
            version = self.peer_wire_version(
                notification.decode_ip, notification.decode_port
            )
            if version.header_ver == 0:
                # Deferred ACKs carry a rank; the feature-off legacy format does not.
                frames = [ABORT_ACK_TAG, str(room).encode("ascii")]
            else:
                frames = self.wire_codec.encode(
                    AbortAck(room=room, prefill_rank=self._prefill_unique_rank()),
                    version=version,
                )
            self._send_multipart_locked(na.to_tcp(), frames, is_ipv6=na.is_ipv6)
            logger.debug(
                "Sent ABORT_ACK for room %s to %s:%s",
                room,
                notification.decode_ip,
                notification.decode_port,
            )
        except Exception as exc:
            logger.debug("Failed to send ABORT_ACK for room %s: %s", room, exc)

    def _parse_prefill_inbound(self, msg: List[bytes]) -> Optional[PrefillInbound]:
        """A message to this prefill rank, as the handlers take it; None or
        ValueError when it is to be dropped. Notes the
        version the sending decode rank speaks, which replies to it use."""
        if self.kvserve is not None and self.kvserve.handle_ack(msg):
            return None
        if not has_wire_header(msg[0]):
            body = mooncake_legacy.parse_to_prefill(msg)
            self._note_sender_wire_version(body, LEGACY_WIRE)
            return body
        inbound = self.wire_codec.decode(msg)
        self._note_sender_wire_version(inbound.body, inbound.version)
        return self._from_versioned_to_prefill(inbound)

    def _note_sender_wire_version(self, body, version: WireVersion) -> None:
        if isinstance(body, (WireRegister, WireTransfer)):
            self.note_peer_wire_version(body.host, body.port, version)
        elif isinstance(body, (KVArgsRegisterInfo, TransferInfo)):
            self.note_peer_wire_version(body.endpoint, body.dst_port, version)
        elif isinstance(body, AbortNotification):
            # An ABORT can precede the decode rank's REGISTER.
            if body.decode_ip is not None and body.decode_port is not None:
                self.note_peer_wire_version(body.decode_ip, body.decode_port, version)

    def _from_versioned_to_prefill(self, inbound: Inbound) -> Optional[PrefillInbound]:
        """An hv1 message to this prefill rank as its legacy parse would give
        it; a decode rank's address stands in for its legacy session key."""
        body = inbound.body
        if isinstance(body, WireRegister):
            if inbound.version.transport_ver == mooncake_v2.TRANSPORT_VER:
                return mooncake_v2.parse_register(inbound)
            return mooncake_v1.parse_register(inbound)
        if isinstance(body, (WireTransfer, WireWatermark, WireStagingRsp)):
            session_id = self._peer_sessions.get((body.host, body.port))
            if session_id is None:
                self.drop_from_unregistered(body)
                return None
            if isinstance(body, WireTransfer):
                return mooncake_v1.parse_transfer(inbound, session_id=session_id)
            return common_v1.staging_to_prefill(body, peer_key=session_id)
        return body

    def _parse_decode_inbound(self, msg: List[bytes]) -> Optional[DecodeInbound]:
        """A message to this decode rank, as the handlers take it; None or
        ValueError when it is to be dropped."""
        if self.kvserve is not None and self.kvserve.handle_ready(msg):
            return None
        if has_wire_header(msg[0]):
            return self._from_versioned_to_decode(self.wire_codec.decode(msg))
        return mooncake_legacy.parse_to_decode(
            msg,
            accept_abort_ack=self.enable_deferred_decode_kv_release,
            parse_kv_status=self.parse_legacy_kv_status,
        )

    def _on_transfer(self, info: TransferInfo) -> None:
        room = info.room
        peer = self._peers.get(info.mooncake_session_id)
        if peer is None:
            self.fail_unregistered_transfer(room, info.endpoint, info.dst_port)
            return
        peers = self.transfer_infos.get(room, ())
        # A retry after re-registration is still the same rank in this room.
        if any(p.session_id == peer.session_id for p in peers):
            return
        if self.kv_shard_state_peer_only:
            self._reject_decode_without_fan_in(peer, info.required_dst_info_num)
        self._record_transfer_info(room, peer, info, info.required_dst_info_num)

    def _staging_infos(self, room: int) -> dict:
        """Staging messages identify the room's original peers by session id."""
        return {
            room: {
                p.session_id: info
                for p, info in list(self.transfer_infos.get(room, {}).items())
            }
        }

    def _on_prefill_inbound(self, body: PrefillInbound) -> None:
        if isinstance(body, Watermark):
            # Staging: decode reports consumption watermark back to prefill
            handle_watermark_msg(self._staging_ctx, body)
        elif isinstance(body, StagingRsp):
            # Staging: decode replies with allocated staging offset
            handle_staging_rsp(body, self._staging_infos(body.room))
        elif isinstance(body, AbortNotification):
            self._on_abort_notification(body)
        elif isinstance(body, KVArgsRegisterInfo):
            self._on_register(body)
        elif isinstance(body, TransferInfo):
            self._on_transfer(body)
        else:
            logger.error(
                "Dropping unexpected %s on a prefill rank", type(body).__name__
            )

    def _from_versioned_to_decode(self, inbound: Inbound) -> Optional[DecodeInbound]:
        """An hv1 message to this decode rank as its legacy parse would give it."""
        if isinstance(inbound.body, WireAuxData):
            return mooncake_v1.parse_aux_data(inbound)
        return common_v1.staging_to_decode(inbound.body)

    def _on_decode_inbound(self, body: DecodeInbound) -> None:
        if isinstance(body, AuxData):
            self._on_aux_data(body)
        elif isinstance(body, ChunkReady):
            # Staging: prefill notifies a chunk written to staging buffer
            self.on_chunk_ready(body)
        elif isinstance(body, StagingReq):
            # Staging: prefill pre-requests staging allocation before forward
            self._handle_staging_req(body)
        elif isinstance(body, AbortAck):
            self.on_abort_ack(body)
        elif isinstance(body, KvStatus):
            if self.kvserve is not None:
                body = msgspec.structs.replace(
                    body, status=self.kvserve.check_success(body.room, body.status)
                )
            self.apply_kv_status(body)
        else:
            logger.error("Dropping unexpected %s on a decode rank", type(body).__name__)

    def start_prefill_thread(self):
        """This thread recvs pre-alloc notification from the decode engine"""
        # KVPoll.Bootstrapping -> KVPoll.WaitingForInput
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

    def start_decode_thread(self):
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
        t = self._start_heartbeat_checker_thread()
        self._worker_threads.append(t)

    # Set only after every PP stage votes for local results.
    pp_local_result_last_stage_layers: Optional[range] = None

    def _on_transfer_info_ready_locked(self, bootstrap_room: int) -> int:
        if self.pp_local_result_last_stage_layers is not None:
            # Replicate before WaitingForInput so admission sees the same choice.
            self.request_status[pp_local_result_key(bootstrap_room)] = int(
                self.pp_rank == self.pp_size - 1
                or self.decode_pulls_last_pp_stage(
                    bootstrap_room, self.pp_local_result_last_stage_layers
                )
            )
        return super()._on_transfer_info_ready_locked(bootstrap_room)

    def kv_layout_shows_pulled_layers(self, stage_layers: range) -> bool:
        """Whether this stage registers a layout decode_pulls_last_pp_stage can
        read on a peer: entries paired by layer id, or by position with exactly
        each layer's. Appended draft entries, compressed MLA's buffer groups and a
        page envelope are not."""
        if self.kv_args.kv_layer_ids:
            return True
        return len(self.kv_args.kv_data_ptrs) == _positional_kv_entries(
            self.is_mla_backend, len(stage_layers)
        )

    def decode_pulls_last_pp_stage(
        self, bootstrap_room: int, last_stage_layers: range
    ) -> bool:
        """Whether every decode peer of this room also pulls the last prefill PP
        stage, which writes the aux when this stage leaves it out. A decode rank
        that runs PP may hold only earlier stages' layers and needs aux from here."""
        infos = self.transfer_infos.get(bootstrap_room)
        if not infos:
            return False
        for peer, info in list(infos.items()):
            if info.is_dummy:
                continue
            if peer.layout.kv_layer_ids:
                pulls_last = any(
                    layer_id in last_stage_layers
                    for layer_id in peer.layout.kv_layer_ids
                )
            else:
                # Positional pairing: decode PP is 1 or matches prefill's, so a
                # peer with exactly every layer's pointers runs no PP and pulls
                # every stage. Any other count (extra per-layer or draft pointers)
                # keeps the aux here.
                pulls_last = len(peer.keys.kv) == _positional_kv_entries(
                    self.is_mla_backend, last_stage_layers.stop
                )
            if not pulls_last:
                return False
        return True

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
        trace_ctx: Optional[Union[TraceReqContext, TraceNullContext]] = None,
        speculative_zero_prefix: bool = False,
        source_gate=None,
    ):
        assert self.disaggregation_mode == DisaggregationMode.PREFILL
        # Only a non-last PP stage can leave the last chunk's aux to another stage.
        assert (
            not is_last_chunk
            or aux_index is not None
            or self.pp_rank < self.pp_size - 1
        )

        if self._kvserve_quiescing:
            self.conclude_failure(bootstrap_room, "KVServe manager is quiescing")
            return

        if (
            bootstrap_room not in self.request_status
            or self.check_status(bootstrap_room) == KVPoll.Failed
        ):
            logger.debug(
                "Request with bootstrap_room=%s already failed", bootstrap_room
            )
            return

        if trace_ctx is None:
            trace_ctx = TraceNullContext()

        kv_chunk = TransferKVChunk(
            room=bootstrap_room,
            prefill_kv_indices=kv_indices,
            index_slice=index_slice,
            is_last_chunk=is_last_chunk,
            prefill_aux_index=aux_index,
            state_indices=state_indices,
            num_kv_tokens=num_kv_tokens,
            trace_ctx=trace_ctx,
            wait_event=wait_event,
            indices_event=indices_event,
            speculative_zero_prefix=speculative_zero_prefix,
        )
        if self.kvserve_enabled:
            if source_gate is None:
                raise RuntimeError(
                    "KVServe transfer is missing its source ownership gate"
                )
            kv_chunk.source_gate = source_gate
        if self._hold_until_transfer_info(kv_chunk):
            return

        if bootstrap_room not in self.transfer_infos:
            # This means that the current rank is a dummy rank for this request,
            # and it has already been marked as success, so there is no need to
            # add further chunks into the transfer queue.
            return

        kv_chunk.send_record = self.send_record(bootstrap_room)
        self._queue_transfer_chunk(kv_chunk)
        self.note_send_enqueued(bootstrap_room)

    def _queue_transfer_chunk(self, kv_chunk: TransferKVChunk) -> None:
        gate = kv_chunk.source_gate
        if gate is not None:
            # A held chunk dropped during bootstrap never acquires the source.
            if not gate.acquire():
                self.note_send_finished(kv_chunk.room, kv_chunk.send_record)
                return
            shard_idx = _mix_room_id(kv_chunk.room) % len(self.transfer_queues)
        elif self.enable_room_queue_sharding:
            # DP attention routes a room to rank bootstrap_room % dp_size,
            # so rooms on one rank share a residue; mix all bits first.
            shard_idx = _mix_room_id(kv_chunk.room) % len(self.transfer_queues)
        else:
            # NOTE(shangming): sharding according to the dst_infos to make sure
            # requests with the same dst_sessions will be added into the same
            # queue, which enables early abort with failed sessions.
            dst_infos = self.transfer_infos.get(kv_chunk.room, {})
            session_port_sum = sum(
                int(peer.session_id.rsplit(":", 1)[1]) for peer in dst_infos
            )
            shard_idx = session_port_sum % len(self.transfer_queues)
        try:
            self.transfer_queues[shard_idx].put(kv_chunk)
        except BaseException:
            if gate is not None:
                gate.release()
            raise

    def get_session_id(self):
        return self.transport.session_id

    def _blacklist_peer(self, peer: MooncakePeer) -> None:
        """Caller holds session_lock. A Peer that a re-registration replaced is
        blacklisted too, so the rooms still bound to it fail fast; the probe
        loop does not probe it."""
        self.peer_failures[peer] = self.peer_failures.get(peer, 0) + 1
        self.failed_peers.add(peer)

    def _is_current_peer(self, peer: MooncakePeer) -> bool:
        """Caller holds session_lock."""
        return self._peers.get(peer.session_id) is peer

    def _unblacklist_peer(self, peer: MooncakePeer) -> None:
        """Caller holds session_lock."""
        self.failed_peers.discard(peer)
        self.peer_failures.pop(peer, None)
        self.failed_peer_probes.pop(peer, None)

    def _send_probe(self, peer: MooncakePeer) -> int:
        try:
            return self.transport.send_probe(peer.remote)
        except Exception as e:
            logger.warning("send_probe(%s) raised: %s", peer.session_id, e)
            return -1

    def _run_one_probe_pass(self) -> None:
        """Probe due peers with per-peer exponential backoff, and drop peers
        no request has targeted within the idle timeout: a restarted decode
        comes back under a new session id, so its old one never re-registers."""
        now = time.monotonic()
        due = []
        with self.session_lock:
            for peer in list(self.failed_peer_probes):
                if peer not in self.failed_peers or not self._is_current_peer(peer):
                    del self.failed_peer_probes[peer]
            for peer in list(self.failed_peers):
                # A probe of a replaced Peer would report on the decode's
                # current registration.
                if not self._is_current_peer(peer):
                    continue
                probe = self.failed_peer_probes.setdefault(
                    peer,
                    FailedSessionProbe(
                        last_requested=now,
                        next_probe_at=now,
                        interval=self.failed_session_probe_interval,
                    ),
                )
                if now - probe.last_requested >= self.failed_session_idle_timeout:
                    self._unblacklist_peer(peer)
                    logger.info(
                        "Dropped blacklisted session %s: no request for %.0fs",
                        peer.session_id,
                        now - probe.last_requested,
                    )
                elif now >= probe.next_probe_at:
                    due.append(peer)
        for peer in due:
            rc = self._send_probe(peer)
            with self.session_lock:
                if rc == 0:
                    was_blacklisted = peer in self.failed_peers
                    self._unblacklist_peer(peer)
                else:
                    was_blacklisted = False
                    probe = self.failed_peer_probes.get(peer)
                    if probe is not None:
                        probe.interval = min(
                            2 * probe.interval, self.failed_session_probe_max_interval
                        )
                        probe.next_probe_at = time.monotonic() + probe.interval
            if was_blacklisted:
                logger.info(
                    "Session %s recovered via probe; un-blacklisted", peer.session_id
                )
                FAILED_SESSION_RECOVERIES.inc()
            elif rc != 0:
                logger.debug("Probe still failing for %s (rc=%d)", peer.session_id, rc)

    def _failed_session_probe_loop(self) -> None:
        logger.info(
            "Starting failed-session probe loop (interval=%.1fs)",
            self.failed_session_probe_interval,
        )
        while not self._failed_session_probe_shutdown.wait(
            self.failed_session_probe_interval
        ):
            self._run_one_probe_pass()

    def _registration(self) -> KVArgsRegisterInfo:
        """This decode rank as a prefill rank will see it."""
        if self.enable_staging and self._staging_ctx.allocator is not None:
            staging_base_ptr = self._staging_ctx.allocator.get_base_ptr()
            staging_total_size = self._staging_ctx.allocator.get_total_size()
        else:
            staging_base_ptr = staging_total_size = 0
        staging_slots = getattr(self, "kv_buffer_tensors", None) or {}
        keys = self._local_keys.flat()
        if staging_total_size > 0:
            keys.append(self._staging_keys[staging_base_ptr])
        return KVArgsRegisterInfo(
            endpoint=self.local_ip,
            dst_port=self.rank_port,
            kvserve=self.kvserve.registration() if self.kvserve is not None else None,
            keys=self._local_keys,
            desc=self.transport.export_buffers(keys),
            layout=PeerLayout(
                aux_item_lens=(
                    list(self.kv_args.aux_item_lens)
                    if self.exchange_aux_item_lens
                    else None
                ),
                # Note(shangming): No need to add pp rank here since decode pp size should be equal to prefill pp size or 1
                tp_rank=self.kv_args.engine_rank,
                attn_tp_size=self.attn_tp_size,
                # Some pools have no full-token contiguous KV (kv_item_lens empty)
                # and ship per-pool instead, so report 0.
                kv_item_len=first_kv_item_len(self.kv_args.kv_item_lens),
                kv_item_lens=list(self.kv_args.kv_item_lens),
                state_item_lens=[list(lens) for lens in self.kv_args.state_item_lens],
                state_dim_per_tensor=[
                    list(dims)
                    for dims in getattr(self.kv_args, "state_dim_per_tensor", []) or []
                ],
                kv_layer_ids=list(self.kv_args.kv_layer_ids),
                state_layer_ids=[list(ids) for ids in self.kv_args.state_layer_ids],
                dcp_size=self.dcp_size,
                dcp_rank=self.dcp_rank,
                draft_rows_dcp_collapsed=self.kv_args.draft_rows_dcp_collapsed,
                num_draft_entries=self.kv_args.num_draft_entries,
                needs_full_draft_kv=self.decode_enable_radix_cache,
                staging_total_size=staging_total_size,
                staging_slot_layer_ids=list(staging_slots.get("slot_layer_ids") or []),
            ),
        )

    def build_receiver_registration_message(self) -> List[bytes]:
        if self.kvserve_enabled:
            raise ValueError("KVServe requires versioned Mooncake registration (tv2)")
        return mooncake_legacy.encode_register(self._registration())

    def build_registration_frames(self, *, version: WireVersion) -> List[bytes]:
        if version.header_ver == 0:
            return self.build_receiver_registration_message()
        codec = mooncake_v2 if self.kvserve_enabled else mooncake_v1
        body, blobs = codec.encode_register(self._registration())
        return self.wire_codec.encode(body, version=version, blobs=blobs)

    def build_transfer_frames(
        self, *, version: WireVersion, bootstrap_room: int, **fields
    ) -> List[bytes]:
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
        if self._kvserve_quiescing:
            raise RuntimeError("KVServe manager is quiescing")
        if self.kvserve is not None:
            self.kvserve.expect_room(bootstrap_room, kv_indices, is_dummy)
        return mooncake_legacy.encode_transfer(
            room=bootstrap_room,
            host=self.local_ip,
            port=self.rank_port,
            session_id=self.get_session_id(),
            kv_indices=kv_indices,
            aux_index=aux_index,
            state_indices=state_indices,
            required_dst_info_num=required_dst_info_num,
            decode_prefix_len=decode_prefix_len,
            is_dummy=is_dummy,
            device_kv_indices=device_kv_indices,
        )


class MooncakeKVSender(CommonKVSender):
    supports_host_tensor_indices = True

    def __init__(self, mgr, *args, **kwargs):
        self._kvserve_source_gate = None
        if getattr(mgr, "kvserve_enabled", False):
            from sglang.srt.disaggregation.mooncake.kvserve_pipeline import (
                SourceRoomGate,
            )

            self._kvserve_source_gate = SourceRoomGate()
        super().__init__(mgr, *args, **kwargs)

    def is_source_release_safe(self):
        if not getattr(self.kv_mgr, "kvserve_enabled", False):
            return True
        if not self._kvserve_source_gate.close_and_is_idle():
            return False
        adapter = getattr(self.kv_mgr, "kvserve", None)
        safe = getattr(adapter, "source_encode_release_safe", None)
        return safe is None or safe(self.bootstrap_room)

    def _poll_with_status(self, check_status):
        # A failed session can still have a codec reading its source KV. Keep
        # ownership on the scheduler until the native transfer worker drains;
        # this is only a CPU query, never a CUDA wait on the scheduler thread.
        status = super()._poll_with_status(check_status)
        if (
            status in (KVPoll.Success, KVPoll.Failed)
            and not self.is_source_release_safe()
        ):
            return KVPoll.Transferring
        return status

    @mooncake_trace_func(MooncakeRequestStage.MOONCAKE_SEND)
    def send(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        indices_event: Optional[object] = None,
        send_aux: bool = True,
    ):
        super().send(
            kv_indices=kv_indices,
            state_indices=state_indices,
            num_kv_tokens=num_kv_tokens,
            indices_event=indices_event,
            send_aux=send_aux,
        )


class MooncakeKVReceiver(CommonKVReceiver):
    def _send_bootstrap_message(self, *, bootstrap_info, message, operation):
        adapter = getattr(self.kv_mgr, "kvserve", None)
        if adapter is not None:
            try:
                adapter.claim_prefill_peer(bootstrap_info)
            except ValueError as error:
                self.kv_mgr.record_failure(self.bootstrap_room, str(error))
                self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
                self.conclude_state = KVPoll.Failed
                return False
        return super()._send_bootstrap_message(
            bootstrap_info=bootstrap_info, message=message, operation=operation
        )

    def is_local_restore_release_safe(self):
        adapter = getattr(self.kv_mgr, "kvserve", None)
        return adapter is None or adapter.local_restore_release_safe(
            self.bootstrap_room
        )

    def quarantine_unsettled_restore_transport(self):
        adapter = getattr(self.kv_mgr, "kvserve", None)
        if adapter is not None:
            adapter.quarantine_remote_restore(self.bootstrap_room)

    def clear(self) -> None:
        adapter = getattr(self.kv_mgr, "kvserve", None)
        if adapter is not None:
            adapter.cancel_room(self.bootstrap_room)
        super().clear()
        if adapter is not None:
            adapter.drop_room(self.bootstrap_room)


class MooncakeKVBootstrapServer(CommonKVBootstrapServer):
    pass
