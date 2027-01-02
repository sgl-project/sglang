from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import logging
import threading
import time
from collections import OrderedDict, defaultdict
from contextlib import nullcontext
from typing import (
    Callable,
    Dict,
    Hashable,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Union,
)

import msgspec
import numpy as np
import numpy.typing as npt
import requests
import torch.distributed as dist
import zmq
from aiohttp import web

from sglang.srt.disaggregation.base.conn import (
    KV_CANARY_STATE_TYPES,
    BaseKVBootstrapServer,
    BaseKVManager,
    BaseKVReceiver,
    BaseKVSender,
    KVArgs,
    KVPoll,
    KVTransferDestination,
    KVTransferMetric,
    StateType,
)
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.bootstrap import (
    BootstrapNotification,
    DecodeHandshake,
    DeferredBootstrap,
)
from sglang.srt.disaggregation.common.header import (
    MsgType,
    TransportId,
    WireCodec,
    has_wire_header,
    peek_msg_type,
)
from sglang.srt.disaggregation.common.legacy import ABORT_TAG, BOOTSTRAP_TAG
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AckTarget,
    Bootstrap,
    ChunkReady,
    Inbound,
    KvStatus,
    StagingReq,
    StagingRsp,
    Watermark,
    WireChunkReady,
    WireError,
    WireStagingReq,
    WireStagingRsp,
    WireTransfer,
    WireWatermark,
)
from sglang.srt.disaggregation.common.negotiation import (
    LEGACY_VERSIONS,
    LEGACY_WIRE,
    SupportedVersions,
    WireVersion,
    cap_versions,
    decode_route_versions,
    encode_route_versions,
    negotiate_versions,
)
from sglang.srt.disaggregation.common.utils import AuxDataCodec, TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.utils import (
    ABORT_REASON_DECODE,
    ABORT_REASON_REQUEST,
    MetadataBuffers,
    PeerIncompatibilityError,
    all_reduce_attn_tp_cp,
    canary_label_entries,
    check_stage_state_wires,
    check_state_wire,
    defers_decode_allocation,
    filter_kv_indices_for_cp_rank,
    filter_kv_indices_for_shard_rank,
    get_dsv41_spec_layout,
    get_spec_kv_layout,
    is_abort_failure_reason,
    pp_local_result_key,
    should_send_replicated_state,
    state_wire,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.page_interleave import get_kv_shard_group
from sglang.srt.observability.trace import TraceNullContext, TraceReqContext
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_memory,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
    linear_attn_tp_size,
    max_prefill_buffer_tokens,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.network import (
    NetworkAddress,
    get_local_ip_auto,
    get_zmq_socket_on_host,
)

logger = logging.getLogger(__name__)

# Connect budget for the retract rebootstrap POST: an unreachable prefill must
# fail in seconds, not waiting_timeout (urllib3 also applies it to body writes).
REBOOTSTRAP_CONNECT_TIMEOUT_S = 5.0


# Reuse a keep-alive session per bootstrap_addr for decode-side bootstrap queries
# so we don't open a fresh TCP connection per query (that churns short-lived
# sockets and can exhaust ephemeral ports under high concurrency). Thread-local
# because requests.Session is not safe for concurrent cross-thread use.
_bootstrap_sessions = threading.local()


def _get_bootstrap_session(bootstrap_addr: str) -> requests.Session:
    sessions = getattr(_bootstrap_sessions, "by_addr", None)
    if sessions is None:
        sessions = {}
        _bootstrap_sessions.by_addr = sessions
    session = sessions.get(bootstrap_addr)
    if session is None:
        # Not evicted: the number of bootstrap_addr is bounded (one per prefill
        # server). Bootstrap is http-only, so only http:// is mounted.
        session = requests.Session()
        session.mount(
            "http://", requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1)
        )
        sessions[bootstrap_addr] = session
    return session


def _pp_abort_key(bootstrap_room: int) -> str:
    # PPConsensusStore keys are int | str; a str key cannot collide with a room.
    return f"abort:{bootstrap_room}"


def _pp_held_key(bootstrap_room: int) -> str:
    return f"held:{bootstrap_room}"


class KVTransferError(Exception):
    def __init__(
        self,
        bootstrap_room: int,
        failure_reason: str,
        is_from_another_rank: bool = False,
    ):
        super().__init__(failure_reason)
        self.bootstrap_room = bootstrap_room
        self.failure_reason = failure_reason
        self.is_from_another_rank = is_from_another_rank

    def __str__(self):
        return f"KVTransferError(bootstrap_room={self.bootstrap_room}): {self.failure_reason}"


@dataclasses.dataclass
class PrefillServerInfo:
    # Topology fields (fetched from bootstrap server)
    attn_tp_size: int
    attn_cp_size: int
    dp_size: int
    pp_size: int
    page_size: Optional[int]
    kv_cache_dtype: Optional[str]
    follow_bootstrap_room: bool
    enable_dsa_cache_layer_split: bool = False
    enable_cp_tp_group_sharing: bool = False
    dsv41_spec_layout: Optional[dict] = None
    spec_kv_layout: Optional[dict] = None
    kv_layout: Optional[str] = None
    watermark_policy: Optional[str] = None
    # The (state type, sub-pool, window tail) entries every prefill rank registers;
    # None when pipeline stages register different ones or ranks do not report them.
    state_wire: Optional[List[List[Optional[str]]]] = None
    # Each pipeline stage's entries, by stage, when the stages differ.
    state_wires: Optional[List[Optional[List[List[Optional[str]]]]]] = None
    # All current prefill ranks register non-checksum row sizes. Older peers may omit them.
    aux_item_lens: Optional[List[int]] = None
    decode_allocation_policy: str = "early"
    # Each prefill shard-group rank owns a subset of logical KV pages.
    enable_kv_cache_sharding: bool = False
    stores_to_linker: bool = False
    # None when the prefill predates version negotiation.
    transfer_backend: Optional[str] = None
    # Parallel lists: Header Vers, and the [min, max] Transport Ver under each.
    header_vers: Optional[List[int]] = None
    transport_vers: Optional[List[List[int]]] = None

    # PD true-retraction rebootstrap: the prefill's HTTP API port. The decode
    # already knows the prefill host (the bootstrap_addr host), so it can POST
    # /generate to http://{bootstrap_host}:{prefill_http_port} to trigger a KV
    # recompute -- no router-injected pd_rebootstrap_prefill_url needed.
    prefill_http_port: Optional[int] = None

    # Pre-computed rank mapping (set by try_ensure_parallel_info on decode side)
    target_tp_rank: Optional[int] = None
    target_tp_ranks: Optional[List[int]] = None
    target_cp_ranks: Optional[List[int]] = None
    target_pp_ranks: Optional[List[int]] = None
    required_dst_info_num: Optional[int] = None
    required_prefill_response_num: Optional[int] = None
    header_ver: Optional[int] = None
    transport_ver: Optional[int] = None
    # the server's PREFILL_GENERATION_HEADER when this was fetched (None: states none)
    generation: Optional[int] = None

    def __post_init__(self):
        self.attn_tp_size = int(self.attn_tp_size)
        self.attn_cp_size = int(self.attn_cp_size)
        self.dp_size = int(self.dp_size)
        self.pp_size = int(self.pp_size)
        self.page_size = int(self.page_size) if self.page_size is not None else None
        self.kv_cache_dtype = (
            str(self.kv_cache_dtype) if self.kv_cache_dtype is not None else None
        )
        self.follow_bootstrap_room = bool(self.follow_bootstrap_room)
        self.enable_dsa_cache_layer_split = bool(self.enable_dsa_cache_layer_split)
        self.enable_cp_tp_group_sharing = bool(self.enable_cp_tp_group_sharing)
        self.stores_to_linker = bool(self.stores_to_linker)
        self.prefill_http_port = (
            int(self.prefill_http_port) if self.prefill_http_port is not None else None
        )
        self.aux_item_lens = (
            [int(x) for x in self.aux_item_lens]
            if self.aux_item_lens is not None
            else None
        )


@dataclasses.dataclass
class PrefillRankInfo:
    rank_ip: str
    rank_port: int

    def __post_init__(self):
        self.rank_ip = str(self.rank_ip)
        self.rank_port = int(self.rank_port)


class DeferredAbortAckState(msgspec.Struct):
    generation: int
    prefill_ranks: Set[int]


class SendRecord:
    """A room's sends queued for the transfer worker and finished by it, so a
    page move can tell when the engine is done with one send's rows; and the
    sends held until decode's transfer info is complete."""

    __slots__ = (
        "queued",
        "finished",
        "held",
        "label_copies",
        "dropped_for_decode_prefix",
        "held_prefix_num_kv_indices",
        "held_prefix_start_time",
    )

    def __init__(self) -> None:
        self.queued = 0
        self.finished = 0
        self.held: Optional[list] = None
        self.label_copies: Optional[int] = None
        self.dropped_for_decode_prefix = False
        self.held_prefix_num_kv_indices = 0
        self.held_prefix_start_time: Optional[float] = None


_DEFERRED_ALLOCATION_STATE_TYPES = frozenset(
    {
        StateType.DSA,
        *KV_CANARY_STATE_TYPES,
        StateType.DSA_TAIL,
        StateType.MINIMAX_INDEX_K,
        StateType.MINIMAX_DENSE_KV,
        StateType.SWA,
        StateType.SWA_RING,
        StateType.DSV4_REQUEST_STATE,
        StateType.REQUEST_ROW,
        StateType.MAMBA,
        StateType.DRAFT_RING,
        StateType.CORRECTOR_RING,
        StateType.QSA_PENDING,
        StateType.QSA_COMPRESSED,
        StateType.BLOCK_SCALE,
        StateType.BLOCK_SCALE_SWA,
    }
)


def check_deferred_allocation_state_types(
    state_types, prefill_pp_size: int = 1
) -> None:
    """Reject state pools unsupported by deferred decode allocation.

    ``prefill_pp_size`` is the pipeline-stage count of a prefill worker, and 1
    for a decode worker.
    """
    unsupported = [
        state.value if isinstance(state, StateType) else str(state)
        for state in state_types
        if state not in _DEFERRED_ALLOCATION_STATE_TYPES
    ]
    if unsupported:
        raise ValueError(
            "Deferred decode allocation does not support state pool(s): "
            f"{', '.join(sorted(set(unsupported)))}"
        )
    if (
        prefill_pp_size > 1
        and StateType.MINIMAX_DENSE_KV in state_types
        and StateType.MINIMAX_INDEX_K not in state_types
    ):
        raise ValueError(
            "Deferred decode allocation cannot serve a prefill pipeline stage "
            "that holds only dense MiniMax layers: its state pools do not "
            "match the single-stage decode worker this policy requires. "
            "Change the layer partition so every pipeline stage has a sparse "
            "layer, or use one pipeline stage."
        )


# Header of a bootstrap server's replies: the generation of its prefill ranks, which
# changes when they leave (a role switch). A rank's ``DELETE /route`` names its own.
PREFILL_GENERATION_HEADER = "X-SGLang-Prefill-Generation"


def _prefill_generation_of(headers) -> Optional[int]:
    """The generation in PREFILL_GENERATION_HEADER; None without it (the Rust server)."""
    try:
        return int(headers[PREFILL_GENERATION_HEADER])
    except (KeyError, TypeError, ValueError):
        return None


def _new_success_times(
    *, reports_transfer_latency: bool, disaggregation_mode: DisaggregationMode
) -> Optional[Dict[int, float]]:
    """Only a prefill sender that reports its own latency times its transfers."""
    if reports_transfer_latency and disaggregation_mode == DisaggregationMode.PREFILL:
        return {}
    return None


def _paired_stage_wire(info: PrefillServerInfo, *, pp_rank: int):
    """The state wire of the prefill stage a decode rank at ``pp_rank`` pairs
    with, for equal PP sizes; None when that stage registers none."""
    if info.state_wire is not None or not info.state_wires:
        return info.state_wire
    if pp_rank < len(info.state_wires):
        return info.state_wires[pp_rank]
    return None


class CommonKVManager(BaseKVManager):
    # Header Ver -> inclusive (min, max) Transport Ver this transport speaks
    # under it; a transport adds Header Ver 1 (hv1) once it gains an hv1 codec.
    supported_versions: SupportedVersions = LEGACY_VERSIONS
    # (Msg Type, Transport Ver) -> body struct of each hv1 message it speaks.
    wire_bodies: Dict[Tuple[MsgType, int], type] = {}
    # Prefill only: the version each decode rank (host, port) last spoke, which
    # replies to it use. Created on first use.
    _peer_wire_versions: Optional[Dict[Tuple[str, int], WireVersion]] = None
    # Set by a backend's teardown to end its control-message loops; a backend
    # without teardown never flips it.
    _stopped: bool = False
    defer_decode_allocation: bool = False
    is_hybrid_mla_backend: bool = False
    deferred_bootstrap: Optional[DeferredBootstrap] = None
    _staging_ctx = None
    _status_lock = threading.Lock()
    MAX_CLOSED_ROOMS = 16384
    _closed_rooms: Optional[OrderedDict[int, None]] = None
    _dropped_aux_rooms: Optional[set[int]] = None

    # Wire layout of the prefill->decode terminal status message. The legacy
    # layout (mooncake, and ascend which inherits it) is three untagged frames
    # ``[room, status, prefill_rank]``; backends whose control socket also
    # carries tagged messages prefix a tag frame and may append a reason:
    # ``[tag, room, status, prefill_rank, reason]``.
    kv_status_msg_tag: Optional[bytes] = None
    # Each room's `SendRecord`, from its first queued or held send until the
    # sender is cleared or the room starts a new lifecycle. Created on first use.
    _send_records: Optional[Dict[int, SendRecord]] = None
    _has_canary_labels = False
    kv_status_msg_carries_reason: bool = False
    sender_trace_module: Optional[str] = None
    # Sender reports transfer_latency_s (first enqueue -> Success). Otherwise
    # the metric keeps its last-chunk fallback, so dashboards do not move.
    reports_transfer_latency: bool = False
    # Room -> perf_counter() when its transfer finished (Success with no staging
    # chunk outstanding); None when this manager does not time its transfers.
    _success_times: Optional[Dict[int, float]] = None

    transfer_backend: Optional[str] = None
    kv_layout: Optional[str] = None
    dsv41_spec_layout: Optional[dict] = None
    spec_kv_layout: Optional[dict] = None

    # Logical-page KV sharding (PD prefill only): this rank's slot in the
    # shard group. Each rank owns a subset of logical KV pages.
    kv_shard_rank: int = 0
    kv_shard_size: int = 1
    enable_all_cp_ranks_for_transfer: bool = False
    is_dummy_cp_rank: bool = False
    # QSA prefill KV sharding under CP-TP group sharing: decode pulls KV pages from
    # every CP rank, but GDN/QSA/PLE state and aux only from its rank-matched
    # one (see _is_request_peer).
    kv_shard_state_peer_only: bool = False
    # Several prefill ranks can send one decode rank a request, but only rank 0
    # observes auxiliary output, so the aux row has one writer (_is_aux_writer).
    # This rank's registered attention TP (size, rank), or None if it never is.
    aux_writer_tp: Optional[Tuple[int, int]] = (1, 0)

    # Used by decode when the prefill reported Failed without a reason frame.
    DEFAULT_PREFILL_FAILURE_REASON = (
        "Failed to get kvcache from prefill instance, it might be dead"
    )

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        self.kv_args = args
        self.customized_info_enabled = (
            envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.get() > 0
        )
        self.exchange_aux_item_lens = (
            self.customized_info_enabled
            or envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.get()
            or get_disagg().disaggregation_max_top_logprobs_num
            != MetadataBuffers.DEFAULT_TOP_LOGPROBS_NUM
        )
        # Decode reports this at registration: with a radix cache it reuses
        # draft KV beyond the sliding window, so prefill must send all of it.
        self.decode_enable_radix_cache = (
            get_disagg().disaggregation_decode_enable_radix_cache
        )
        self.kv_cache_dtype_str = args.kv_cache_dtype_str
        self.transfer_backend = get_disagg().disaggregation_transfer_backend
        self.supported_versions = cap_versions(
            self.supported_versions,
            envs.SGLANG_DISAGGREGATION_MAX_HEADER_VER.get(),
        )
        self.wire_codec = WireCodec(
            transport=TransportId[self.transfer_backend.upper()],
            versions=self.supported_versions,
            bodies=self.wire_bodies,
        )
        self.kv_layout = args.kv_layout
        self.dsv41_spec_layout = get_dsv41_spec_layout(args)
        self.spec_kv_layout = get_spec_kv_layout(args)
        self.kv_item_lens_sum = sum(args.kv_item_lens)
        self.is_mla_backend = is_mla_backend
        # Per-sender fan-out of a KV copy onto N decode destinations
        # (MLA under Prefill-CP + Decode-TP, or decode_tp > prefill_tp).
        # MLA is resolved lazily at bootstrap (see resolve_kv_replica_factor);
        # MHA never replicates, so it stays pinned at 1.
        self._kv_replica_factor: Optional[int] = None if is_mla_backend else 1
        self.is_hybrid_mla_backend = getattr(args, "is_hybrid_mla_backend", False)
        self.disaggregation_mode = disaggregation_mode
        self.server_args = server_args
        self.enable_deferred_decode_kv_release = (
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get()
            and self.supports_deferred_decode_kv_release
        )
        self._dcp_pack_buffers = None
        self._dcp_pack_max_tokens: Optional[int] = None
        # for p/d multi node infer
        self.bootstrap_host = get_serving().host
        self.bootstrap_port = get_disagg().disaggregation_bootstrap_port
        self.dist_init_addr = get_parallel().dist_init_addr
        parallel = get_parallel()
        self.attn_tp_size = parallel.attn_tp_size
        self.attn_tp_rank = parallel.attn_tp_rank
        self.attn_cp_size = parallel.attn_cp_size
        self.attn_cp_rank = parallel.attn_cp_rank
        # The TP width the transferred state is laid out over, which decode
        # pairs with: attention TP, or the TP group under CP-TP group sharing,
        # where the GDN heads are partitioned over it and QSA/PLE state is whole
        # on every rank. KV heads keep following attention TP.
        self.state_tp_size = linear_attn_tp_size()
        self.dcp_size = parallel.attn_dcp_size
        self.dcp_rank = parallel.attn_dcp_rank
        self.attn_dp_size = parallel.attn_dp_size
        self.attn_dp_rank = parallel.attn_dp_rank
        self.system_dp_size = get_parallel().dp_size
        self.system_dp_rank = (
            self.kv_args.system_dp_rank if self.kv_args.system_dp_rank else 0
        )
        self.pp_size = get_parallel().pp_size
        self.pp_rank = self.kv_args.pp_rank
        self.local_ip = get_local_ip_auto()
        if get_parallel().enable_kv_cache_sharding:
            kv_shard_group = get_kv_shard_group(is_mla_backend)
            self.kv_shard_rank = kv_shard_group.rank_in_group
            self.kv_shard_size = kv_shard_group.world_size
        cp_sharded_prefill = self.attn_cp_size > 1 and (
            self.is_hybrid_mla_backend or get_parallel().enable_dsa_cache_layer_split
        )

        hybrid_decode_pulls_all_ranks = (
            self.is_hybrid_mla_backend
            and disaggregation_mode == DisaggregationMode.DECODE
        )
        # CP-TP group sharing: CP rank r holds every KV head, the CP-replicated
        # state and linear-attention head shard r. It transfers as TP rank r of
        # a CP-1 prefill (see register_to_bootstrap), not as a CP replica.
        cp_tp_group_sharing = parallel.enable_cp_tp_group_sharing
        self.enable_all_cp_ranks_for_transfer = not cp_tp_group_sharing and (
            envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.get()
            or cp_sharded_prefill
            or hybrid_decode_pulls_all_ranks
            # No sharded rank holds a full page, so every CP rank sends.
            or self.kv_shard_size > 1
        )
        # QSA state is whole or head-sharded on each rank. DSA indexer pages
        # instead need every owner, even when CP and TP share a group.
        self.kv_shard_state_peer_only = (
            self.kv_shard_size > 1
            and cp_tp_group_sharing
            and StateType.QSA_COMPRESSED in args.state_types
        )
        self.aux_writer_tp = self._resolve_aux_writer_tp()

        # bind zmq socket
        self._zmq_ctx = zmq.Context()
        # Raise libzmq's per-context socket cap because this manager caches two
        # sockets per decode endpoint, so large fleets can exceed the default.
        self._zmq_ctx.set(
            zmq.MAX_SOCKETS, envs.SGLANG_DISAGGREGATION_ZMQ_MAX_SOCKETS.get()
        )
        self.rank_port, self.server_socket = get_zmq_socket_on_host(
            self._zmq_ctx, zmq.PULL, host=self.local_ip
        )
        logger.debug(f"kv manager bind to {self.local_ip}:{self.rank_port}")

        self.request_status: Union[Dict[int, KVPoll], PPConsensusStore] = {}
        self._status_lock = threading.Lock()
        self._closed_rooms: OrderedDict[int, None] = OrderedDict()
        self._socket_cache: Dict[str, zmq.Socket] = {}
        self._monitor_cache: Dict[str, zmq.Socket] = {}
        self._socket_send_locks: Dict[str, threading.Lock] = {}
        self._socket_lock = threading.Lock()
        self.failure_records: Dict[int, str] = {}
        self.failure_lock = threading.Lock()
        # Change only through _add_staging_outstanding / _pop_staging_outstanding:
        # under PP they also sync the room's held flag, under _staging_lock.
        self._staging_outstanding: Dict[int, int] = {}
        self._staging_lock = threading.Lock()
        self._success_times = _new_success_times(
            reports_transfer_latency=self.reports_transfer_latency,
            disaggregation_mode=disaggregation_mode,
        )
        self._deferred_ack_targets: Dict[int, Dict[Tuple[str, int], AckTarget]] = {}
        # A poisoned room has a permanently outstanding transfer whose backend
        # can no longer prove quiescent. A new room lifecycle clears this state.
        self._deferred_ack_poisoned_rooms: Set[int] = set()
        self.defer_decode_allocation = defers_decode_allocation()
        self.deferred_bootstrap = None
        if self.defer_decode_allocation:
            check_deferred_allocation_state_types(
                args.state_types,
                prefill_pp_size=(
                    self.pp_size
                    if disaggregation_mode == DisaggregationMode.PREFILL
                    else 1
                ),
            )
            if disaggregation_mode == DisaggregationMode.PREFILL:
                self.deferred_bootstrap = DeferredBootstrap(
                    envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
                    + envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get()
                )

        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # When SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER is True, all CP ranks
            # participate in KV transfer; Otherwise only CP rank 0 sends.
            self.is_dummy_cp_rank = (
                not self.enable_all_cp_ranks_for_transfer
                and not cp_tp_group_sharing
                and self.attn_cp_size > 1
                and self.attn_cp_rank != 0
            )
            # Sync the leader's bootstrap port to every rank before
            # registering: in multi-node prefill, registration targets
            # `dist_init_addr` (rank 0) but each rank's local port may
            # differ when the launcher auto-reserves a free port per host.
            self.bootstrap_port = self._sync_bootstrap_port_across_nodes(
                self.bootstrap_port
            )
            # the generation this rank registered under (None: none, or none stated)
            self._registered_generation: Optional[int] = None
            self.register_to_bootstrap()
            self.transfer_infos = {}
            self._has_canary_labels = not KV_CANARY_STATE_TYPES.isdisjoint(
                getattr(args, "state_types", None) or ()
            )
            if self._has_canary_labels:
                # Bootstrap and the scheduler can both create the first room.
                self._send_records = {}
            self.req_to_decode_prefix_len: Dict[int, int] = {}
            self.decode_kv_args_table = {}
            self.pp_group = get_parallel().pp_group
            if self.pp_size > 1:
                self.request_status = PPConsensusStore(
                    self.pp_size, self.pp_rank, self.pp_group
                )
            # If a timeout happens on the prefill side, it means prefill instances
            # fail to receive the KV indices from the decode instance of this request.
            # These timeout requests should be aborted to release the tree cache.
            self.bootstrap_timeout = envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self.enable_staging: bool = False
            self._staging_handler = None
            self.connection_pool: Dict[str, Dict[str, Union[str, int]]] = {}
            self.connection_lock = threading.Lock()
            self.required_prefill_response_num_table: Dict[int, int] = {}
            self.prefill_info_table: Dict[str, PrefillServerInfo] = {}
            self.heartbeat_failures: Dict[str, int] = {}
            self.session_pool: Dict = defaultdict(requests.Session)
            self.session_pool_lock = threading.Lock()
            self.addr_to_rooms_tracker: Dict[str, Set[int]] = defaultdict(set)
            self.prefill_response_tracker: Dict[int, Set[int]] = {}
            # Deferred KV release: room -> current generation and ranks that
            # ACKed. The generation rejects an old request's late ACK after room
            # reuse.
            self._deferred_abort_ack_tracker: Dict[int, DeferredAbortAckState] = {}
            self._deferred_abort_generation = 0
            # Heartbeat interval should be at least 2 seconds
            self.heartbeat_interval = max(
                envs.SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL.get(), 2.0
            )
            # Heartbeat failure should be at least 1
            self.max_failures = max(
                envs.SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE.get(), 1
            )
            # Event used to signal the heartbeat checker thread to exit
            # during teardown (e.g. runtime P<->D role switch).
            self._heartbeat_shutdown = threading.Event()
            # If a timeout happens on the decode side, it means decode instances
            # fail to receive the KV Cache transfer done signal after bootstrapping.
            # These timeout requests should be aborted to release the tree cache.
            self.waiting_timeout = envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
            # PD true-retraction rebootstrap: a shared executor + per-thread HTTP
            # sessions used to drive the original prefill worker's ``/generate``
            # endpoint so it recomputes a retracted request's prefix KV under the
            # current weights. Created lazily on first use so deployments that
            # never retract pay nothing.
            self._prefill_recompute_executor: Optional[
                concurrent.futures.ThreadPoolExecutor
            ] = None
            self._prefill_recompute_executor_lock = threading.Lock()
            self._prefill_recompute_sessions = threading.local()
        else:
            raise ValueError(
                f"Unsupported DisaggregationMode: {self.disaggregation_mode}"
            )

    @property
    def prefill_dp_rank(self) -> int:
        # Match the rank topology stored by the bootstrap server.
        return self.attn_dp_rank if self.system_dp_size == 1 else self.system_dp_rank

    def prepare_send_state_indices(
        self, state_indices: Optional[List]
    ) -> Optional[List]:
        return state_indices

    def _should_skip_cp_replicated_state_transfer(self) -> bool:
        """Whether this prefill rank should omit CP-replicated state.

        Prefill CP materializes global token order before writing state pools, so
        every CP rank holds the same state. When all CP ranks transfer their KV
        shards, only rank 0 needs to send that state. Cache layer split is the
        exception because each CP rank owns different state layers. Page-sharded
        DSA indexer state likewise needs every owner to send its own pages.
        """
        return (
            self.attn_cp_size > 1
            and self.attn_cp_rank != 0
            and not get_parallel().enable_dsa_cache_layer_split
            and not get_parallel().enable_cp_tp_group_sharing
            and getattr(self, "kv_shard_size", 1) <= 1
        )

    def _registered_attn_tp_cp(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """The attention TP and CP ``(size, rank)`` this prefill rank registers
        with the bootstrap server, which decode maps its own ranks onto."""
        attn_tp = (self.attn_tp_size, self.attn_tp_rank)
        attn_cp = (self.attn_cp_size, self.attn_cp_rank)
        parallel = get_parallel()
        if parallel.enable_cp_tp_group_sharing:
            if parallel.enable_dsa_cache_layer_split:
                # Cache layer split: keep the TP disguise but report the real CP
                # dims, so decode pulls from every CP rank, not one paired rank.
                attn_tp = (self.attn_cp_size, self.attn_cp_rank)
            else:
                attn_tp, attn_cp = attn_cp, (1, 0)
        return attn_tp, attn_cp

    def _resolve_aux_writer_tp(self) -> Optional[Tuple[int, int]]:
        parallel = get_parallel()
        if (
            parallel.enable_cp_tp_group_sharing
            and parallel.enable_dsa_cache_layer_split
        ):
            # Layer split + CP-TP sharing: every CP rank is the sole aux writer
            # for its paired decode TP rank, so real CP dims must not disqualify it.
            return self._registered_attn_tp_cp()[0]
        attn_tp, (_, attn_cp_rank) = self._registered_attn_tp_cp()
        # Decode always pulls from CP rank 0, alone or with the other CP ranks.
        return attn_tp if attn_cp_rank == 0 else None

    def _is_aux_writer(self, *, dst_tp_rank: int, dst_attn_tp_size: int) -> bool:
        """Whether this prefill rank writes a request's aux row into the slot of
        decode TP rank ``dst_tp_rank``; the other ranks it pulls from send none."""
        if self.kv_shard_state_peer_only:
            # The aux travels with the per-request state, which has one sender.
            return self._is_request_peer(dst_tp_rank)
        if self.aux_writer_tp is None:
            return False
        tp_size, tp_rank = self.aux_writer_tp
        # The first prefill TP rank the decode rank pulls from (see
        # _resolve_rank_mapping), so decode rank 0 reads prefill rank 0's row.
        dst_rank_in_group = dst_tp_rank % dst_attn_tp_size
        return dst_rank_in_group * tp_size // dst_attn_tp_size == tp_rank

    def _prepare_sharded_dsa_indices(self, src_indices, dst_indices):
        """Pair target/draft indexer pages before narrowing to this owner."""
        if len(src_indices) != len(dst_indices):
            raise RuntimeError(
                "Sharded DSA state page count mismatch: "
                f"prefill={len(src_indices)}, dst={len(dst_indices)}"
            )
        local_indices, positions = filter_kv_indices_for_shard_rank(
            kv_indices=np.asarray(src_indices, dtype=np.int32),
            index_slice=slice(0, len(src_indices)),
            shard_rank=self.kv_shard_rank,
            shard_size=self.kv_shard_size,
        )
        return local_indices, np.asarray(dst_indices, dtype=np.int32)[positions]

    # The three helpers below hold under ``kv_shard_state_peer_only`` only;
    # callers check that flag first, so unsharded transfers read nothing new.

    def _is_request_peer(self, dst_tp_rank: int) -> bool:
        """Whether this prefill rank sends the per-request state and aux to
        decode global TP rank ``dst_tp_rank``.

        Under KV sharding with CP-TP group sharing every prefill rank sends its
        KV pages to every decode rank, but only one sends the rest. The GDN
        heads are split over the TP group here and over attention TP on decode,
        so head shard r lives on prefill TP rank r (``engine_rank``) and on
        decode attention-TP rank r. QSA and PLE state and the aux are identical
        on every rank and travel with it, so each decode slot has one writer.
        ``_kv_shard_peer_mismatch`` rejects decode peers of another width, so
        the ranks pair one to one within each decode attention-DP group.
        Decode registers its global TP rank, so reduce it by the validated
        attention-TP width before matching the GDN head shard.
        """
        return dst_tp_rank % self.state_tp_size == self.kv_args.engine_rank

    def _kv_shard_peer_mismatch(self, dst_attn_tp_size: int) -> Optional[str]:
        """Why a decode peer cannot pair with this prefill, if it cannot. Every
        prefill rank checks it, not only the state peer, so it holds even
        without the decode-side assert in ``_resolve_rank_mapping``."""
        if dst_attn_tp_size == self.state_tp_size:
            return None
        return (
            "KV cache sharding sends the request state from prefill rank r to "
            "decode attention-TP rank r, so the sizes must match: "
            f"prefill={self.state_tp_size} decode={dst_attn_tp_size}"
        )

    def _kv_shard_fan_in_mismatch(self, required_dst_info_num: int) -> Optional[str]:
        """Why a decode cannot read this prefill's KV pages, if it cannot:
        each prefill rank owns only a subset of them, so every decode
        attention-TP rank must pull from every prefill rank."""
        if required_dst_info_num == self.kv_shard_size:
            return None
        return (
            "KV cache sharding needs every decode attention-TP rank to pull "
            f"from every prefill rank, but {required_dst_info_num} of "
            f"{self.kv_shard_size} decode ranks registered for a request; the "
            "decode may predate KV-shard fan-in for CP-TP group sharing"
        )

    def requires_dcp_relayout(self, dst_dcp_size: int, dst_dcp_rank: int) -> bool:
        if self.dcp_size == dst_dcp_size:
            if self.dcp_rank != dst_dcp_rank:
                raise RuntimeError(
                    "PD peers must connect matching DCP ranks, got "
                    f"prefill={self.dcp_rank}, decode={dst_dcp_rank}"
                )
            return False

        if (
            self.dcp_size == 1
            and dst_dcp_size > 1
            and (self.is_mla_backend or self.is_hybrid_mla_backend)
        ):
            return True

        raise RuntimeError(
            f"Unsupported PD DCP topology: {self.dcp_size} -> {dst_dcp_size}"
        )

    def prepare_dcp_token_item_lens(
        self,
        dst_page_item_lens: List[Optional[int]],
        dst_dcp_size: int,
        draft_rows_collapsed: bool = False,
    ) -> List[int]:
        page_size = self.kv_args.page_size
        num_draft = self.kv_args.num_draft_entries
        num_entries = len(self.kv_args.kv_item_lens)
        if len(dst_page_item_lens) != num_entries:
            raise RuntimeError(
                "PD DCP requires the decode to register one KV entry per "
                f"prefill entry: src={num_entries} (draft={num_draft}), "
                f"dst={len(dst_page_item_lens)}"
            )
        src_token_lens = [
            item_len // page_size for item_len in self.kv_args.kv_item_lens
        ]
        for i, dst_item_len in enumerate(dst_page_item_lens):
            if dst_item_len is None:
                continue
            is_draft_entry = i >= num_entries - num_draft
            if not is_draft_entry and (
                self.kv_args.kv_item_lens[i] == 0 or dst_item_len == 0
            ):
                # Elided shared-KV consumer layer on either peer: move 0 bytes.
                src_token_lens[i] = 0
                continue
            dst_page_scale = page_size * (
                dst_dcp_size if is_draft_entry and not draft_rows_collapsed else 1
            )
            if dst_item_len // dst_page_scale != src_token_lens[i]:
                raise RuntimeError(
                    "PD DCP source/destination KV geometry differs at entry "
                    f"{i}: src token bytes={src_token_lens[i]}, "
                    f"dst token bytes={dst_item_len // dst_page_scale} "
                    f"(dst item_len={dst_item_len}, page scale={dst_page_scale})"
                )
        return src_token_lens

    def _register_staging_memory(self, ptr: int, size: int) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not support staging memory registration"
        )

    def _init_dcp_pack_buffers_once(
        self, dcp_size: int, *, include_draft: bool = False
    ) -> None:
        if self._dcp_pack_buffers is not None:
            return
        if not self.kv_args.kv_item_lens:
            return
        from sglang.srt.disaggregation.common.dcp.pack import init_dcp_pack_buffers

        max_tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
        max_tokens = ceil_align(max_tokens, self.kv_args.page_size)
        self._dcp_pack_buffers = init_dcp_pack_buffers(
            self._register_staging_memory,
            self.kv_args,
            len(self.transfer_queues),
            dcp_size,
            max_tokens,
            device_type=get_device().device,
            include_draft=include_draft,
        )
        self._dcp_pack_max_tokens = max_tokens

    def _mark_room_closed_locked(self, room: int) -> None:
        closed_rooms = self._closed_rooms
        if closed_rooms is None:
            closed_rooms = self._closed_rooms = OrderedDict()
        closed_rooms.pop(room, None)
        closed_rooms[room] = None
        while len(closed_rooms) > self.MAX_CLOSED_ROOMS:
            closed_rooms.popitem(last=False)

    def _record_transfer_info(
        self,
        room: int,
        peer_key: Hashable,
        info,
        required_dst_info_num: int,
    ) -> Optional[int]:
        failures: list = []
        with self._status_lock:
            result = self._record_transfer_info_locked(
                room, peer_key, info, required_dst_info_num, failures
            )
        self._flush_held_send_failures(failures)
        return result

    def _record_transfer_info_locked(
        self,
        room: int,
        peer_key: Hashable,
        info,
        required_dst_info_num: int,
        failures: Optional[list] = None,
    ) -> Optional[int]:
        closed_rooms = self._closed_rooms
        if closed_rooms is not None and room in closed_rooms:
            logger.debug(
                "Dropping late transfer info for cleared room %s from peer %s",
                room,
                peer_key,
            )
            return None
        infos = self.transfer_infos.setdefault(room, {})
        infos[peer_key] = info
        if len(infos) != required_dst_info_num:
            return None
        return self._on_transfer_info_ready_locked(room, failures)

    def _on_transfer_info_ready(self, bootstrap_room: int) -> int:
        failures: list = []
        with self._status_lock:
            result = self._on_transfer_info_ready_locked(bootstrap_room, failures)
        self._flush_held_send_failures(failures)
        return result

    def _on_transfer_info_ready_locked(
        self, bootstrap_room: int, failures: Optional[list] = None
    ) -> int:
        """Every decode peer of the room sent its transfer info (bootstrap
        thread): record the replica factor and the prefix decode already holds
        (the first one a non-dummy peer sets), mark the room WaitingForInput,
        and queue its held sends. Returns the prefix length. The caller holds
        _status_lock."""
        infos = self.transfer_infos[bootstrap_room]
        self.resolve_kv_replica_factor(infos)
        decode_prefix_len = next(
            (
                info.decode_prefix_len
                for info in infos.values()
                if info.decode_prefix_len is not None
            ),
            0,
        )
        self.req_to_decode_prefix_len[bootstrap_room] = decode_prefix_len
        self._update_status_locked(bootstrap_room, KVPoll.WaitingForInput)
        if self._has_canary_labels:
            # Opening a room clears stale sends. Save the count afterwards,
            # before workers can retire the transfer info.
            self.send_record(bootstrap_room).label_copies = self._label_copies(infos)
        self._queue_held_sends_locked(bootstrap_room, failures)
        return decode_prefix_len

    def _queue_transfer_chunk(self, kv_chunk: TransferKVChunk) -> None:
        """Put a built send on a transfer queue; a backend that holds sends
        implements it."""
        raise NotImplementedError

    def _hold_until_transfer_info(self, kv_chunk: TransferKVChunk) -> bool:
        """Hold a send that arrives while its room is Bootstrapping, or while
        the room still holds earlier ones; a cached-prefix send staged before
        bootstrap finalization always enters here so it is sliced against
        decode's cached prefix under _status_lock. A held send counts as queued."""
        room = kv_chunk.room
        is_held_prefix = kv_chunk.held_prefix_total_tokens is not None
        record = (self._send_records or {}).get(room)
        holding = record is not None and record.held is not None
        if (
            not is_held_prefix
            and not holding
            and not kv_chunk.speculative_zero_prefix
            and self.request_status.get(room) != KVPoll.Bootstrapping
        ):
            return False
        failures: list = []
        with self._status_lock:
            status = self.request_status.get(room, KVPoll.Failed)
            if status == KVPoll.Failed:
                return True
            if (
                not is_held_prefix
                and kv_chunk.speculative_zero_prefix
                and status != KVPoll.Bootstrapping
            ):
                if self.req_to_decode_prefix_len.get(room, 0) > 0:
                    self.send_record(room).dropped_for_decode_prefix = True
                    return True
                return False
            if (
                not is_held_prefix
                and not kv_chunk.speculative_zero_prefix
                and status != KVPoll.Bootstrapping
                and (record is None or not record.held)
            ):
                return False
            record = self.send_record(room)
            if record.held is None:
                record.held = []
            kv_chunk.send_record = record
            record.held.append(kv_chunk)
            # Counted before the bootstrap thread can queue it.
            record.queued += 1
            if status != KVPoll.Bootstrapping:
                self._queue_held_sends_locked(room, failures)
        self._flush_held_send_failures(failures)
        return True

    def _queue_held_sends(self, room: int) -> None:
        """Queue the room's held sends once it leaves Bootstrapping; a failed or
        cleared room drops them."""
        failures: list = []
        with self._status_lock:
            self._queue_held_sends_locked(room, failures)
        self._flush_held_send_failures(failures)

    def _queue_held_sends_locked(
        self, room: int, failures: Optional[list] = None
    ) -> None:
        record = (self._send_records or {}).get(room)
        if record is None or not record.held:
            return
        status = self.request_status.get(room, KVPoll.Failed)
        if status == KVPoll.Bootstrapping:
            return
        if status == KVPoll.Failed:
            record.queued -= len(record.held)
            record.held = None
            return
        self._drop_held_sends_for_decode_prefix(room, record)
        if not record.held:
            return
        held, record.held = record.held, None
        # A dummy rank concludes without transfer info.
        if room not in self.transfer_infos:
            record.queued -= len(held)
            return
        for idx, kv_chunk in enumerate(held):
            if kv_chunk.held_prefix_total_tokens is not None:
                ready, failed = self._prepare_held_prefix_chunk_locked(
                    room, record, kv_chunk, failures
                )
                if failed:
                    record.queued -= len(held) - idx
                    return
                if not ready:
                    continue
            self._queue_transfer_chunk(kv_chunk)

    def _prepare_held_prefix_chunk_locked(
        self,
        room: int,
        record: SendRecord,
        kv_chunk: TransferKVChunk,
        failures: Optional[list] = None,
    ) -> Tuple[bool, bool]:
        """Validate decode_prefix_len and slice/filter a held cached-prefix chunk.

        Caller holds ``_status_lock``. Returns ``(should_queue, failed_room)``.
        """
        total_tokens = kv_chunk.held_prefix_total_tokens
        assert total_tokens is not None
        cached_end = kv_chunk.num_kv_tokens
        assert cached_end is not None
        page_size = self.kv_args.page_size
        decode_prefix_len = self.req_to_decode_prefix_len.get(room, 0)
        infos = self.transfer_infos.get(room, {})

        reason: Optional[str] = None
        if decode_prefix_len < 0 or decode_prefix_len > total_tokens:
            reason = (
                f"decode prefix length {decode_prefix_len} is out of range "
                f"[0, {total_tokens}]"
            )
        elif decode_prefix_len % page_size != 0:
            reason = (
                f"decode prefix length {decode_prefix_len} is not aligned to "
                f"page size {page_size}"
            )
        elif any(
            (not info.is_dummy or info.decode_prefix_len is not None)
            and (info.decode_prefix_len or 0) != decode_prefix_len
            for info in infos.values()
        ):
            reason = (
                f"decode peers reported inconsistent prefix lengths for room {room}"
            )

        if reason is not None:
            self._record_failure_locked(room, reason)
            notification = self._update_status_locked(room, KVPoll.Failed)
            targets = self._room_notify_targets(room)
            if failures is not None:
                failures.append((room, notification, targets, reason))
            return False, True

        if decode_prefix_len >= cached_end:
            record.queued -= 1
            return False, False

        skip = decode_prefix_len // page_size
        pages = kv_chunk.prefill_kv_indices[skip:]
        index_slice = slice(0, len(pages))
        if self.kv_shard_size > 1:
            if kv_chunk.indices_event is not None:
                kv_chunk.indices_event.synchronize()
                kv_chunk.indices_event = None
            pages, index_slice = filter_kv_indices_for_shard_rank(
                kv_indices=pages,
                index_slice=index_slice,
                shard_rank=self.kv_shard_rank,
                shard_size=self.kv_shard_size,
            )
        elif (
            self.enable_all_cp_ranks_for_transfer
            and not get_parallel().enable_dsa_cache_layer_split
        ):
            total_pages = (
                total_tokens - decode_prefix_len + page_size - 1
            ) // page_size
            pages, index_slice = filter_kv_indices_for_cp_rank(
                self,
                pages,
                index_slice,
                total_pages=total_pages,
            )

        if len(pages) == 0:
            record.queued -= 1
            return False, False

        kv_chunk.prefill_kv_indices = pages
        kv_chunk.index_slice = index_slice
        kv_chunk.num_kv_tokens = cached_end - decode_prefix_len
        kv_chunk.held_prefix_total_tokens = None
        record.held_prefix_num_kv_indices += len(pages)
        if record.held_prefix_start_time is None:
            record.held_prefix_start_time = time.perf_counter()
        return True, False

    def _flush_held_send_failures(self, failures: list) -> None:
        if not failures:
            return
        for room, notification, targets, reason in failures:
            all_targets = list(targets)
            if notification is not None:
                endpoints, failed = notification
                if not failed:
                    self._notify_bootstrap(room, notification)
                else:
                    for ep in endpoints:
                        if ep not in all_targets:
                            all_targets.append(ep)
            if all_targets:
                self.send_kv_status_message(
                    targets=all_targets,
                    bootstrap_room=room,
                    status=KVPoll.Failed,
                    failure_reason=reason,
                )

    def _withdraw_held_sends(self, room: int) -> Tuple[bool, Optional[list]]:
        if self.is_dummy_cp_rank:
            return True, None
        with self._status_lock:
            status = self.request_status.get(room, KVPoll.Failed)
            if status != KVPoll.Bootstrapping:
                return False, None
            record = (self._send_records or {}).get(room)
            if record is None or not record.held:
                return True, None
            withdrawn, record.held = record.held, None
            record.queued -= len(withdrawn)
            return True, withdrawn

    def _restore_held_sends(self, room: int, withdrawn: Optional[list]) -> None:
        if not withdrawn:
            return
        failures: list = []
        with self._status_lock:
            status = self.request_status.get(room, KVPoll.Failed)
            if status != KVPoll.Failed:
                record = self.send_record(room)
                record.held = list(withdrawn) + (record.held or [])
                record.queued += len(withdrawn)
                if status != KVPoll.Bootstrapping:
                    self._queue_held_sends_locked(room, failures)
        self._flush_held_send_failures(failures)

    def try_withdraw_held_sends(
        self, room: int, attn_cp_cpu_group, attn_tp_cpu_group
    ) -> bool:
        """Withdraw unqueued held chunks across attention TP/CP ranks before an
        optimistic yield. If any rank already left Bootstrapping, peers restore
        (and immediately queue if their own transfer info arrived) so no rank
        diverges."""
        can_withdraw, withdrawn = self._withdraw_held_sends(room)
        if (
            attn_cp_cpu_group is not None
            or attn_tp_cpu_group is not None
            or dist.is_initialized()
        ):
            agreed = all_reduce_attn_tp_cp(
                [int(can_withdraw)],
                attn_cp_cpu_group,
                attn_tp_cpu_group,
            )[0]
        else:
            agreed = int(can_withdraw)
        if agreed:
            return True
        self._restore_held_sends(room, withdrawn)
        return False

    def _drop_held_sends_for_decode_prefix(self, room: int, record: SendRecord) -> bool:
        """Discard speculative zero-prefix held sends under _status_lock when
        decode reports a non-zero cached prefix, while keeping any staged
        cached-prefix chunks so they can still be sliced and sent."""
        held = record.held
        if (
            not held
            or self.req_to_decode_prefix_len.get(room, 0) <= 0
            or not any(chunk.speculative_zero_prefix for chunk in held)
        ):
            return False
        kept = [chunk for chunk in held if chunk.held_prefix_total_tokens is not None]
        dropped = len(held) - len(kept)
        record.held = kept or None
        record.queued -= dropped
        record.dropped_for_decode_prefix = True
        return True

    def check_status(self, bootstrap_room: int) -> KVPoll:
        # A room already concluded and cleaned up (or shared by a racing n>1
        # fan-out) polls as Failed instead of raising KeyError.
        return self.request_status.get(bootstrap_room, KVPoll.Failed)

    def check_status_pp_consensus(self, bootstrap_room: int) -> KVPoll:
        statuses = self.request_status.collect(bootstrap_room)
        if any(status is None for status in statuses):
            return KVPoll.Bootstrapping
        return min(statuses)

    def check_status_pp_release(self, bootstrap_room: int) -> KVPoll:
        """PP0 only. Like check_status_pp_consensus, but a room concludes only
        once every stage has concluded and no stage holds Success for staging,
        so no stage frees pages its own transfer still uses. A failure after stage
        0 committed the room waits too, since decode may recompute into it."""
        statuses = self.request_status.collect(bootstrap_room)
        if any(status is None for status in statuses):
            return KVPoll.Bootstrapping
        pending = [s for s in statuses if s not in (KVPoll.Success, KVPoll.Failed)]
        if pending:
            return min(pending)
        # prefill_complete sends each stage one last chunk, so a stage's held key
        # clears when its worker ends the room's cleanup, or was never set.
        if (
            min(statuses) == KVPoll.Success or self._room_awaits_release(bootstrap_room)
        ) and any(self.request_status.collect(_pp_held_key(bootstrap_room))):
            return KVPoll.Transferring
        return min(statuses)

    def _room_awaits_release(self, bootstrap_room: int) -> bool:
        # Decode recomputes into a room only after every stage's Success, and
        # this stage commits its own before telling decode.
        return self.deferred_bootstrap is not None and (
            self.deferred_bootstrap.awaits_release(bootstrap_room)
        )

    def staging_holds_success(self, bootstrap_room: int) -> bool:
        # With deferred allocation, also wait for worker cleanup (the zero
        # entry is only removed after cleanup) before the room can be reused.
        return self._staging_outstanding.get(bootstrap_room, 0) > 0 or (
            self.defer_decode_allocation and bootstrap_room in self._staging_outstanding
        )

    def awaits_dequeued_chunk(self, bootstrap_room: int) -> bool:
        """Whether a transfer worker dequeued a chunk of the room and will report
        its end. A failed or cleared room's later chunks are dropped; a send the
        backend could not settle may stay counted for good, so it does not count."""
        return (
            self._staging_outstanding.get(bootstrap_room, 0) > 0
            and bootstrap_room not in self._deferred_ack_poisoned_rooms
        )

    def _failed_by_requested_abort_pp(self, bootstrap_room: int) -> bool:
        """PP0 only: whether every PP stage that failed the room recorded an abort."""
        # The flag precedes the Failed status on the same ordered channel,
        # so a Failed stage without a flag failed for another reason.
        statuses = self.request_status.collect(bootstrap_room)
        aborts = self.request_status.collect(_pp_abort_key(bootstrap_room))
        return all(
            status != KVPoll.Failed or aborted == 1
            for status, aborted in zip(statuses, aborts)
        )

    def _mark_aborted_by_decode(self, bootstrap_room: int) -> None:
        """Fail the room as a requested abort rather than a transfer error."""
        self.record_failure(bootstrap_room, ABORT_REASON_DECODE)
        self.update_status(bootstrap_room, KVPoll.Failed)

    def _add_staging_outstanding(
        self, room: int, delta: int, *, if_counted: bool = False
    ) -> int:
        """Add delta to the room's count of staging chunks dequeued and not yet
        finished, and return the new count. A room not counted yet starts at 0,
        or, with if_counted, stays uncounted (returns 0)."""
        pp = isinstance(self.request_status, PPConsensusStore)
        with self._staging_lock if pp else nullcontext():
            count = self._staging_outstanding.get(room)
            if count is None and if_counted:
                return 0
            count = (count or 0) + delta
            self._staging_outstanding[room] = count
            if pp:
                self._sync_staging_held(room)
        return count

    def _pop_staging_outstanding(self, room: int) -> None:
        pp = isinstance(self.request_status, PPConsensusStore)
        with self._staging_lock if pp else nullcontext():
            self._staging_outstanding.pop(room, None)
            if pp:
                self._sync_staging_held(room)

    def _sync_staging_held(self, room: int) -> None:
        """PP only: PP0 decides the release for every stage, so each stage
        replicates whether it holds the room's Success for staging."""
        store = self.request_status
        # Staging chunks are counted only after the room's status exists, and a
        # cleared room drops its held key with its status.
        if room not in store:
            return
        held = int(self.staging_holds_success(room))
        if store.get(_pp_held_key(room)) != held:
            store[_pp_held_key(room)] = held

    def check_peer_aux_buffer_count(self, peer: str, num_remote: int) -> None:
        """Aux (metadata) buffers pair up positionally, so a peer that
        registered a different number of them gets only the leading ones, and
        those line up only if the missing buffer is the last. Say so once per
        registration; the senders stop at the shorter list."""
        num_local = len(self.kv_args.aux_data_ptrs)
        if num_remote != num_local:
            logger.error(
                "Decode %s registered %d metadata buffers but this prefill has %d; "
                "only the first %d are transferred, and misaligned if the extra "
                "buffer is not the last. An optional metadata buffer is enabled on "
                "one engine only: --disaggregation-enable-kv-checksum, "
                "SGLANG_ENABLE_DISAGG_SAMPLING_MASK, or the DSA top-k buffer.",
                peer,
                num_remote,
                num_local,
                min(num_remote, num_local),
            )

    def note_peer_wire_version(
        self, host: str, port: int, version: WireVersion
    ) -> None:
        # Only the control thread writes, so creating the map here is safe.
        if self._peer_wire_versions is None:
            self._peer_wire_versions = {}
        self._peer_wire_versions[(host, port)] = version

    def peer_wire_version(self, host: str, port: int) -> WireVersion:
        """A decode rank not heard from yet is answered in legacy frames."""
        versions = self._peer_wire_versions
        return (
            LEGACY_WIRE if versions is None else versions.get((host, port), LEGACY_WIRE)
        )

    def encode_shared(self, body, *, version: WireVersion) -> List[bytes]:
        """A shared message whose legacy frames are the same on every backend."""
        if version.header_ver == 0:
            return legacy.encode(body)
        return self.wire_codec.encode(self._wire_body(body), version=version)

    def _wire_body(self, body):
        """Staging messages drop the legacy transport key for the decode rank;
        those from a decode rank carry its REGISTER address instead."""
        if isinstance(body, StagingReq):
            return WireStagingReq(
                room=body.room,
                chunk_idx=body.chunk_idx,
                num_pages=body.num_pages,
                pp_rank=body.pp_rank,
            )
        if isinstance(body, ChunkReady):
            return WireChunkReady(
                room=body.room,
                chunk_idx=body.chunk_idx,
                page_start=body.page_start,
                num_pages=body.num_pages,
                prefill_rank=body.prefill_rank,
            )
        if isinstance(body, StagingRsp):
            return WireStagingRsp(
                room=body.room,
                chunk_idx=body.chunk_idx,
                offset=body.offset,
                round=body.round,
                end=body.end,
                host=self.local_ip,
                port=self.rank_port,
            )
        if isinstance(body, Watermark):
            return WireWatermark(
                round=body.round,
                tail=body.tail,
                host=self.local_ip,
                port=self.rank_port,
            )
        return body

    def encode_to_decode(self, body, *, host: str, port: int) -> List[bytes]:
        return self.encode_shared(body, version=self.peer_wire_version(host, port))

    def decode_versioned(self, frames: List[bytes]) -> Optional[Inbound]:
        """An hv1 message, or None after logging why it is dropped."""
        try:
            return self.wire_codec.decode(frames)
        except ValueError as e:
            logger.error("Dropping a PD control message: %s", e)
            return None

    def _serve_control_messages(self, recv, parse, handle) -> None:
        """Parse and handle each control message until teardown."""
        while not self._stopped:
            msg = recv()
            if msg is None:
                continue
            try:
                parsed = parse(msg)
            except ValueError as e:
                # WireError, msgspec.DecodeError, and the UnicodeDecodeError
                # msgspec before 0.23 raises for a str field that is not
                # UTF-8. Only the parse is guarded, so a handler's own
                # ValueError still surfaces.
                logger.error("Dropping a PD control message: %s", e)
                continue
            if parsed is None:
                continue
            try:
                handle(parsed)
            except WireError as e:
                logger.error("Dropping a PD control message: %s", e)

    def drop_from_unregistered(self, body) -> None:
        """Drops an hv1 message from a decode rank this prefill has no REGISTER
        from; a TRANSFER also fails its room, which no transfer can serve."""
        if not isinstance(body, WireTransfer):
            logger.warning(
                "Dropping %s from unregistered decode rank %s:%s",
                type(body).__name__,
                body.host,
                body.port,
            )
            return
        self.fail_unregistered_transfer(body.room, body.host, body.port)

    def fail_unregistered_transfer(self, room: int, host: str, port: int) -> None:
        """Fail the room and notify both the sender and any known decode ranks."""
        reason = f"Prefill has no registration from decode rank {host}:{port}"
        logger.error("Failing room %s: %s", room, reason)
        target = (host, port)
        targets = self._room_notify_targets(room)
        if target not in targets:
            targets.append(target)
        if (
            self.conclude_failure(
                bootstrap_room=room,
                failure_reason=reason,
                targets=targets,
            )
            is None
        ):
            self.transfer_infos.pop(room, None)
            self.send_kv_status_message(
                targets=targets,
                bootstrap_room=room,
                status=KVPoll.Failed,
                failure_reason=reason,
            )

    def build_registration_frames(self, *, version: WireVersion) -> List[bytes]:
        """This rank's REGISTER in ``version``; legacy-only backends ignore it."""
        return self.build_receiver_registration_message()

    def build_transfer_frames(self, *, version: WireVersion, **fields) -> List[bytes]:
        """A TRANSFER in ``version``; legacy-only backends ignore it."""
        return self.build_receiver_metadata_message(**fields)

    def build_receiver_registration_message(self) -> List[bytes]:
        raise NotImplementedError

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
        raise NotImplementedError

    def validate_aux_buffers(
        self, dst_aux_ptrs: List[int], dst_aux_item_lens: Optional[List[int]]
    ) -> None:
        self.validate_aux_buffers_by_count(len(dst_aux_ptrs), dst_aux_item_lens)

    def validate_aux_buffers_by_count(
        self, num_dst_aux: int, dst_aux_item_lens: Optional[List[int]]
    ) -> None:
        if not self.exchange_aux_item_lens and dst_aux_item_lens is None:
            return

        src_ptrs = self.kv_args.aux_data_ptrs
        src_item_lens = self.kv_args.aux_item_lens
        required_buffers = len(src_ptrs) - int(
            get_disagg().disaggregation_enable_kv_checksum
        )
        if not (
            dst_aux_item_lens is not None
            and len(src_ptrs) == len(src_item_lens)
            and num_dst_aux == len(dst_aux_item_lens)
            and num_dst_aux in (required_buffers, required_buffers + 1)
            and (num_dst_aux == required_buffers or dst_aux_item_lens[-1] == 64)
            and self._aux_rows_match(src_item_lens, dst_aux_item_lens)
        ):
            raise ValueError(
                "Disaggregation metadata buffer layout mismatch: "
                f"prefill has {len(src_ptrs)} buffers with item sizes {src_item_lens}, "
                f"decode has {num_dst_aux} buffers with item sizes {dst_aux_item_lens}. "
                "Both servers must run a build that reports metadata buffer sizes, "
                "with the same SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES, "
                "--disaggregation-max-top-logprobs-num and --sampling-mask-max-tokens, "
                "and compatible metadata buffers."
            )

    def _aux_rows_match(
        self, src_item_lens: List[int], dst_item_lens: List[int]
    ) -> bool:
        """A prefill row shorter than decode's leaves the rest of decode's row
        unwritten, which is safe only if decode never reads that part. That is
        a property of each buffer, so row sizes must be equal except where
        listed here: hidden states, whose row on a prefill without speculative
        decoding is a placeholder for a decode that runs a draft model."""
        hidden_states_index = MetadataBuffers.hidden_states_buffer_index(
            self.customized_info_enabled, envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.get()
        )
        return all(
            src <= dst if i == hidden_states_index else src == dst
            for i, (src, dst) in enumerate(zip(src_item_lens, dst_item_lens))
        )

    def _required_aux_item_lens(self) -> List[int]:
        lens = list(self.kv_args.aux_item_lens)
        if get_disagg().disaggregation_enable_kv_checksum and lens:
            return lens[:-1]
        return lens

    def validate_prefill_aux_buffers(
        self, src_aux_item_lens: Optional[List[int]]
    ) -> None:
        if not self.exchange_aux_item_lens and src_aux_item_lens is None:
            return

        dst_item_lens = self._required_aux_item_lens()
        if not (
            src_aux_item_lens is not None
            and len(src_aux_item_lens) == len(dst_item_lens)
            and self._aux_rows_match(src_aux_item_lens, dst_item_lens)
        ):
            raise ValueError(
                "Disaggregation metadata buffer layout mismatch: "
                f"prefill has item sizes {src_aux_item_lens}, "
                f"decode has item sizes {dst_item_lens}. "
                "Both servers must run a build that reports metadata buffer sizes, "
                "with the same SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES, "
                "--disaggregation-max-top-logprobs-num and --sampling-mask-max-tokens, "
                "and compatible metadata buffers."
            )

    def update_status(self, bootstrap_room: int, status: KVPoll):
        # Bootstrap thread and scheduler thread can both open the same room.
        with self._status_lock:
            notification = self._update_status_locked(bootstrap_room, status)
        self._notify_bootstrap(bootstrap_room, notification)

    def _update_status_locked(
        self, bootstrap_room: int, status: KVPoll
    ) -> BootstrapNotification:
        current = self.request_status.get(bootstrap_room)
        if current is None:
            # Only an opening status may create a room; anything else would
            # resurrect a cleared one. A new room drops stale deferred-ACK state.
            if status in (KVPoll.Bootstrapping, KVPoll.WaitingForInput):
                if status == KVPoll.Bootstrapping and self._closed_rooms is not None:
                    self._closed_rooms.pop(bootstrap_room, None)
                self._deferred_ack_targets.pop(bootstrap_room, None)
                self._deferred_ack_poisoned_rooms.discard(bootstrap_room)
                self._pop_staging_outstanding(bootstrap_room)
                self._forget_sends(bootstrap_room)
                self.pop_success_time(bootstrap_room)
                if isinstance(self.request_status, PPConsensusStore):
                    self.request_status.pop(_pp_abort_key(bootstrap_room), None)
                    self.request_status.pop(_pp_held_key(bootstrap_room), None)
                self.request_status[bootstrap_room] = status
            return None
        if status != KVPoll.Failed:
            if current != KVPoll.Failed:
                if (
                    status == KVPoll.WaitingForInput
                    and current == KVPoll.Bootstrapping
                    and self.deferred_bootstrap is not None
                ):
                    self.deferred_bootstrap.mark_destination(bootstrap_room)
                # Failed is terminal and sorts lowest, so max() must not see it.
                new_status = max(current, status)
                # Stamp before publishing Success. A chunk still staging
                # stamps when it drains instead.
                if (
                    self._success_times is not None
                    and new_status == KVPoll.Success
                    and self._staging_outstanding.get(bootstrap_room, 0) <= 0
                ):
                    self.record_success_time(bootstrap_room)
                self.request_status[bootstrap_room] = new_status
            return None
        self.request_status[bootstrap_room] = KVPoll.Failed
        if self.deferred_bootstrap is None:
            return None
        return self.deferred_bootstrap.fail(bootstrap_room)

    def record_success_time(self, bootstrap_room: int) -> None:
        """Stamp the room's transfer end; the first stamp wins."""
        if self._success_times is not None:
            self._success_times.setdefault(bootstrap_room, time.perf_counter())

    def pop_success_time(self, bootstrap_room: int) -> Optional[float]:
        if self._success_times is None:
            return None
        return self._success_times.pop(bootstrap_room, None)

    def send_record(self, bootstrap_room: int) -> SendRecord:
        """A room's send record, shared by bootstrap and the transfer worker."""
        if self._send_records is None:
            self._send_records = {}
        record = self._send_records.get(bootstrap_room)
        if record is None:
            record = self._send_records.setdefault(bootstrap_room, SendRecord())
        return record

    def note_send_enqueued(self, bootstrap_room: int) -> None:
        """A send of the room was queued for the transfer worker (scheduler
        thread)."""
        self.send_record(bootstrap_room).queued += 1

    def note_send_finished(
        self, bootstrap_room: int, record: Optional[SendRecord] = None
    ) -> None:
        """The transfer worker is done with a queued send (worker thread); a
        report whose ``record`` is no longer the room's is dropped."""
        current = (self._send_records or {}).get(bootstrap_room)
        if current is not None and (record is None or record is current):
            current.finished += 1

    def send_counts(self, bootstrap_room: int) -> Tuple[int, int]:
        """The room's sends queued and finished so far, in queue order."""
        record = (self._send_records or {}).get(bootstrap_room)
        return (0, 0) if record is None else (record.queued, record.finished)

    def _forget_sends(self, bootstrap_room: int) -> None:
        if self._send_records is not None:
            self._send_records.pop(bootstrap_room, None)

    def _notify_bootstrap(self, room: int, notification: BootstrapNotification) -> None:
        if notification is None:
            return
        endpoints, failed = notification
        # Use the normal status channel; readiness does not authorize writes.
        # No room-table lock is held while sending to a potentially dead peer.
        self.send_kv_status_message(
            targets=endpoints,
            bootstrap_room=room,
            status=KVPoll.Failed if failed else KVPoll.WaitingForInput,
            failure_reason="Prefill bootstrap failed" if failed else None,
        )

    def _handle_bootstrap_message(self, msg: List[bytes]) -> bool:
        if self.deferred_bootstrap is None or not msg:
            return False
        if has_wire_header(msg[0]):
            return self._handle_versioned_bootstrap_message(msg)
        if msg[0] not in (BOOTSTRAP_TAG, ABORT_TAG):
            return False
        try:
            room = int(msg[1])
            endpoint = (msg[2].decode("ascii"), int(msg[3]))
            fan_in = int(msg[4]) if msg[0] == BOOTSTRAP_TAG and len(msg) > 4 else 1
        except (IndexError, ValueError, UnicodeDecodeError):
            logger.warning("Dropping malformed bootstrap control message")
            return True
        if msg[0] == BOOTSTRAP_TAG:
            self.note_peer_wire_version(endpoint[0], endpoint[1], LEGACY_WIRE)
            self._notify_bootstrap(
                room, self.deferred_bootstrap.register(room, endpoint, fan_in=fan_in)
            )
            return True
        self._fail_bootstrap_room(room)
        return False

    def _handle_versioned_bootstrap_message(self, msg: List[bytes]) -> bool:
        if peek_msg_type(msg[0]) not in (MsgType.BOOTSTRAP, MsgType.ABORT):
            return False
        inbound = self.decode_versioned(msg)
        if inbound is None:
            return True
        body = inbound.body
        if isinstance(body, Bootstrap):
            self.note_peer_wire_version(body.host, body.port, inbound.version)
            self._notify_bootstrap(
                body.room,
                self.deferred_bootstrap.register(
                    body.room,
                    (body.host, body.port),
                    fan_in=body.required_dst_info_num,
                ),
            )
            return True
        if isinstance(body, AbortNotification):
            self._fail_bootstrap_room(body.room)
        return False

    def _fail_bootstrap_room(self, room: int) -> None:
        # Retain cancellation even if it beats source creation. Let the backend
        # process ABORT normally as well, including ACK/draining after allocation.
        self.deferred_bootstrap.cancel(room)
        if room in self.request_status and self.request_status[room] != KVPoll.Success:
            self.update_status(room, KVPoll.Failed)

    def _record_failure_value(self, bootstrap_room: int, failure_reason: str) -> None:
        with self.failure_lock:
            # An abort that lands after a real error (decode reacts to prefill's
            # own failure with an ABORT) must not replace the root cause.
            if is_abort_failure_reason(failure_reason):
                self.failure_records.setdefault(bootstrap_room, failure_reason)
            else:
                self.failure_records[bootstrap_room] = failure_reason

    def _record_failure_locked(self, bootstrap_room: int, failure_reason: str) -> None:
        """Record a room failure while the caller already holds _status_lock."""
        self._record_failure_value(bootstrap_room, failure_reason)
        if (
            isinstance(self.request_status, PPConsensusStore)
            and bootstrap_room in self.request_status
        ):
            self.request_status[_pp_abort_key(bootstrap_room)] = int(
                is_abort_failure_reason(failure_reason)
            )

    def record_failure(self, bootstrap_room: int, failure_reason: str):
        self._record_failure_value(bootstrap_room, failure_reason)
        # Only live rooms, so a concluded room cannot leak a key; the status
        # lock keeps clear() from popping the room between check and set.
        if isinstance(self.request_status, PPConsensusStore):
            with self._status_lock:
                if bootstrap_room in self.request_status:
                    self.request_status[_pp_abort_key(bootstrap_room)] = int(
                        is_abort_failure_reason(failure_reason)
                    )

    def _room_notify_targets(self, bootstrap_room: int) -> List[Tuple[str, int]]:
        infos = self.transfer_infos.get(bootstrap_room)
        if not infos:
            return []
        # Every non-dummy endpoint, not just the one a caller failed on: the
        # others never receive the room's remaining chunks either.
        targets: List[Tuple[str, int]] = []
        # Snapshot: the control thread can register a late peer for this room
        # while we walk it, and iterating the live view would then raise.
        for info in list(infos.values()):
            if info.is_dummy:
                continue
            target = (info.endpoint, info.dst_port)
            if target not in targets:
                targets.append(target)
        return targets

    def _encode_kv_status_message(
        self,
        *,
        bootstrap_room: int,
        status: KVPoll,
        failure_reason: Optional[str],
        version: WireVersion = LEGACY_WIRE,
    ) -> List[bytes]:
        if version.header_ver > 0:
            return self.wire_codec.encode(
                KvStatus(
                    room=bootstrap_room,
                    status=int(status),
                    prefill_rank=self._prefill_unique_rank(),
                    failure_reason=failure_reason,
                ),
                version=version,
            )
        parts = [
            str(bootstrap_room).encode("ascii"),
            str(int(status)).encode("ascii"),
            str(self._prefill_unique_rank()).encode("ascii"),
        ]
        if self.kv_status_msg_carries_reason:
            parts.append((failure_reason or "").encode("utf-8"))
        if self.kv_status_msg_tag is not None:
            parts.insert(0, self.kv_status_msg_tag)
        return parts

    def parse_legacy_kv_status(self, msg: List[bytes]) -> Optional[KvStatus]:
        """Decode a prefill status message, or None when it is not one."""
        if self.kv_status_msg_tag is not None:
            if not msg or msg[0] != self.kv_status_msg_tag:
                return None
            msg = msg[1:]
        if len(msg) < 3:
            logger.warning(
                "Dropping malformed prefill status message with %d frames", len(msg)
            )
            return None
        try:
            bootstrap_room = int(msg[0].decode("ascii"))
            status = int(msg[1].decode("ascii"))
            prefill_rank = int(msg[2].decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            logger.warning("Dropping unparsable prefill status message")
            return None
        failure_reason = (
            msg[3].decode("utf-8", errors="replace")
            if len(msg) > 3 and msg[3]
            else None
        )
        return KvStatus(bootstrap_room, status, prefill_rank, failure_reason)

    def apply_kv_status(self, status: KvStatus) -> None:
        self.apply_prefill_status(
            bootstrap_room=status.room,
            status=status.status,
            prefill_rank=status.prefill_rank,
            failure_reason=status.failure_reason,
        )

    def send_kv_status_message(
        self,
        *,
        targets: List[Tuple[str, int]],
        bootstrap_room: int,
        status: KVPoll,
        failure_reason: Optional[str] = None,
    ) -> None:
        """Push bootstrap readiness or transfer status to decode endpoints."""
        parts_by_version: Dict[WireVersion, List[bytes]] = {}
        for endpoint, dst_port in targets:
            version = self.peer_wire_version(endpoint, dst_port)
            parts = parts_by_version.get(version)
            if parts is None:
                parts = parts_by_version[version] = self._encode_kv_status_message(
                    bootstrap_room=bootstrap_room,
                    status=status,
                    failure_reason=failure_reason,
                    version=version,
                )
            na = NetworkAddress(endpoint, dst_port)
            try:
                self._send_multipart_locked(na.to_tcp(), parts, is_ipv6=na.is_ipv6)
            except Exception as e:
                logger.warning(
                    f"Failed to sync status {status} of room {bootstrap_room} to "
                    f"{na.to_host_port_str()}: {e}"
                )

    def send_chunk_ready(
        self,
        *,
        room: int,
        chunk_idx: int,
        page_start: int,
        num_pages: int,
        writer_id: str,
        targets: List[Tuple[str, int]],
    ) -> None:
        """Notify decode that a staging chunk RDMA is complete (every chunk;
        scatter is arrival-driven)."""
        chunk = ChunkReady(
            room=room,
            chunk_idx=chunk_idx,
            page_start=page_start,
            num_pages=num_pages,
            writer_id=writer_id,
            prefill_rank=self._prefill_unique_rank(),
        )
        for endpoint, port in targets:
            na = NetworkAddress(endpoint, port)
            self._send_multipart_locked(
                na.to_tcp(),
                self.encode_to_decode(chunk, host=endpoint, port=port),
                is_ipv6=na.is_ipv6,
            )

    def on_chunk_ready(self, chunk: ChunkReady) -> None:
        if chunk.room not in self.request_status:
            return
        handler = self._staging_handler
        if handler is None:
            logger.warning(
                "CHUNK_READY for room %s without a staging handler", chunk.room
            )
            return
        handler.handle_chunk_arrived(
            chunk.room,
            chunk.chunk_idx,
            chunk.page_start,
            chunk.num_pages,
            chunk.writer_id,
        )

    def conclude_transfer(
        self,
        *,
        bootstrap_room: int,
        status: KVPoll,
        targets: Optional[List[Tuple[str, int]]] = None,
        failure_reason: Optional[str] = None,
    ) -> Optional[KVPoll]:
        """Returns the status emitted, or None for a cleared room.

        Runs more than once for a room when a staging chunk is deferred past the
        last one. ``targets`` defaults to the room's non-dummy decode endpoints.
        """
        if bootstrap_room not in self.request_status:
            # The sender already cleared this room. Concluding now would
            # re-create it in request_status and leave a failure record that a
            # request reusing this bootstrap_room would adopt as its own.
            return None
        if status == KVPoll.Success:
            with self.failure_lock:
                recorded = self.failure_records.get(bootstrap_room)
            if recorded is not None:
                status = KVPoll.Failed
                failure_reason = recorded
            elif self.request_status.get(bootstrap_room) == KVPoll.Failed:
                status = KVPoll.Failed
                failure_reason = (
                    failure_reason or "Room marked Failed before the transfer ended"
                )
        if status == KVPoll.Failed:
            with self.failure_lock:
                # Keep the first root cause; later callers see the symptom.
                failure_reason = self.failure_records.setdefault(
                    bootstrap_room, failure_reason or "KV transfer failed"
                )

        if targets is None:
            targets = self._room_notify_targets(bootstrap_room)
        self.update_status(bootstrap_room, status)
        # Commit before decode hears it, so a retraction recompute of this room
        # waits for the sender's release (see PrefillBootstrapQueue.add); a
        # failure that won the race owns decode's notification instead.
        if (
            status == KVPoll.Success
            and self.deferred_bootstrap is not None
            and not self.deferred_bootstrap.conclude(bootstrap_room)
        ):
            # cancel() marks only the room table; fail the request too, before
            # this worker's cleanup lets the scheduler latch Success.
            self.update_status(bootstrap_room, KVPoll.Failed)
            return KVPoll.Failed
        self.send_kv_status_message(
            targets=targets,
            bootstrap_room=bootstrap_room,
            status=status,
            failure_reason=failure_reason,
        )
        return status

    def conclude_failure(
        self,
        *,
        bootstrap_room: int,
        failure_reason: str,
        targets: Optional[List[Tuple[str, int]]] = None,
    ) -> Optional[KVPoll]:
        """Record the reason, mark the room Failed and tell decode."""
        return self.conclude_transfer(
            bootstrap_room=bootstrap_room,
            status=KVPoll.Failed,
            targets=targets,
            failure_reason=failure_reason,
        )

    def apply_prefill_status(
        self,
        *,
        bootstrap_room: int,
        status: int,
        prefill_rank: int,
        failure_reason: Optional[str] = None,
    ) -> None:
        """Decode-side handling of one prefill rank's bootstrap/transfer status."""
        if bootstrap_room not in self.request_status:
            # The room concluded and was cleared. Recording a failure now would
            # leave an entry that a later request reusing this bootstrap_room
            # would pick up as its own root cause.
            logger.debug("Dropping late status for cleared room %s", bootstrap_room)
            return
        if status == KVPoll.WaitingForInput and self.defer_decode_allocation:
            # Any prefill rank's readiness admits the room: each PP stage sends
            # its readiness before its own Success on the same socket.
            # Do not mix this notification into the transfer-success counter.
            self.update_status(bootstrap_room, KVPoll.WaitingForInput)
            return
        if status == KVPoll.Success:
            completed_ranks = self.prefill_response_tracker.get(bootstrap_room)
            if completed_ranks is None:
                return
            expected_response_num = self.required_prefill_response_num_table.get(
                bootstrap_room
            )
            completed_ranks.add(prefill_rank)
            if expected_response_num is None:
                logger.warning(
                    "No expected prefill response count for room %s, prefill rank %s",
                    bootstrap_room,
                    prefill_rank,
                )
                return
            if len(completed_ranks) < expected_response_num:
                return
            # Tell the staging handler no more chunks are coming, before any
            # poller can see Success.
            if self.enable_staging and self._staging_handler is not None:
                handler = self._staging_handler
                if handler.is_staging_room(bootstrap_room):
                    handler.submit_last_scatter_async(bootstrap_room)
            self.update_status(bootstrap_room, KVPoll.Success)
            return
        if status == KVPoll.Failed:
            self.record_failure(
                bootstrap_room, failure_reason or self.DEFAULT_PREFILL_FAILURE_REASON
            )
            self.update_status(bootstrap_room, KVPoll.Failed)
            return
        logger.warning(
            "Ignoring non-terminal status %s for room %s from prefill rank %s",
            status,
            bootstrap_room,
            prefill_rank,
        )

    def register_deferred_abort_room(self, bootstrap_room: int) -> int:
        """Arm a new generation for a held room and return its wire id."""
        self._deferred_abort_generation += 1
        generation = self._deferred_abort_generation
        self._deferred_abort_ack_tracker[bootstrap_room] = DeferredAbortAckState(
            generation=generation,
            prefill_ranks=set(),
        )
        return generation

    def note_abort_ack(
        self, bootstrap_room: int, prefill_rank: int, generation: int
    ) -> None:
        """Record an ACK only for the generation currently holding the room."""
        state = self._deferred_abort_ack_tracker.get(bootstrap_room)
        if state is not None and state.generation == generation:
            state.prefill_ranks.add(prefill_rank)

    def on_abort_ack(self, ack: AbortAck) -> None:
        """Record an ABORT_ACK for an armed decode room."""
        if not self.enable_deferred_decode_kv_release:
            return
        if ack.generation is None:
            logger.warning_once(
                "Generation-less ABORT_ACK received; ignoring it. "
                "Mixed SGLang versions may wait for the KV release timeout."
            )
            return
        self.note_abort_ack(ack.room, ack.prefill_rank, ack.generation)

    def is_abort_release_safe(self, bootstrap_room: int, required_acks: int) -> bool:
        """True once every prefill rank that could still write these pages has acked."""
        state = self._deferred_abort_ack_tracker.get(bootstrap_room)
        acks = state.prefill_ranks if state is not None else ()
        return len(acks) >= required_acks

    def clear_deferred_abort_state(self, bootstrap_room: int) -> None:
        self._deferred_abort_ack_tracker.pop(bootstrap_room, None)

    def _prefill_unique_rank(self) -> int:
        """Stable per-sender id, matching what the transfer worker syncs on Success."""
        return (
            self.attn_tp_rank * (self.pp_size * self.attn_cp_size)
            + self.pp_rank * self.attn_cp_size
            + self.attn_cp_rank
        )

    def _send_abort_ack(self, room: int, target: AckTarget) -> None:
        """Best-effort ack that this rank's transfer for an aborted room drained."""
        try:
            na = NetworkAddress(target.ip, target.port)
            ack = AbortAck(
                room=room,
                prefill_rank=self._prefill_unique_rank(),
                generation=target.generation,
            )
            self._send_multipart_locked(
                na.to_tcp(),
                self.encode_to_decode(ack, host=target.ip, port=target.port),
                is_ipv6=na.is_ipv6,
            )
        except Exception as e:
            logger.debug(f"Failed to send drained ABORT_ACK for room {room}: {e}")

    def _maybe_ack_drained_abort(self, room: int) -> None:
        """Send the deferred ack once an aborted room's chunks have drained
        (outstanding == 0). pop() makes it fire at most once."""
        if self._staging_outstanding.get(room, 0) > 0:
            return
        if room in self._deferred_ack_poisoned_rooms:
            # A target registered concurrently with the poison must not fire.
            self._deferred_ack_targets.pop(room, None)
            return
        self._send_abort_acks(room, self._deferred_ack_targets.pop(room, None))

    def _send_abort_acks(
        self, room: int, targets: Optional[Dict[Tuple[str, int], AckTarget]]
    ) -> None:
        # With prefill TP < decode TP several decode ranks share one room and
        # each sends its own ABORT; fan the ACK out to every one of them.
        for target in (targets or {}).values():
            self._send_abort_ack(room, target)

    def register_deferred_ack_target(self, room: int, target: AckTarget) -> None:
        """Hold this generation's ACK until the room's transfer drains.

        Targets are kept per decode endpoint, so each decode rank that aborted
        the room gets an ACK for its own latest generation. Active-room callers
        must mark the room Failed before registering so no new chunk can be
        accepted after the ACK is sent.
        """
        if room in self._deferred_ack_poisoned_rooms:
            return
        # Replace instead of mutating in place: a concurrent drain pops the dict
        # and iterates it. If the pop wins, the caller's immediate
        # _maybe_ack_drained_abort retry re-sends the merged set, and a
        # duplicate ACK is harmless because decode records ACKs in a set.
        targets = dict(self._deferred_ack_targets.get(room, ()))
        targets[(target.ip, target.port)] = target
        self._deferred_ack_targets[room] = targets

    def poison_deferred_ack_room(self, room: int) -> None:
        """Drop an ACK target when the backend cannot prove the room drained."""
        self._deferred_ack_targets.pop(room, None)
        self._deferred_ack_poisoned_rooms.add(room)

    def _label_copies(self, infos: Dict) -> Optional[int]:
        """Count this rank's actual destinations independently of KV head slicing."""
        copies = 0
        for peer, info in infos.items():
            if info.is_dummy:
                continue
            registration = self.decode_kv_args_table.get(peer)
            # Mooncake exposes dst_attn_tp_size, NIXL and MORI decode_tp_size.
            dst = getattr(registration, "dst_attn_tp_size", None) or getattr(
                registration, "decode_tp_size", None
            )
            # A missing or malformed registration must never fail bootstrap
            # on a metrics path. Admission owns the compatibility error.
            if (
                not dst
                or dst < 0
                or max(dst, self.attn_tp_size) % min(dst, self.attn_tp_size)
            ):
                return None
            copies += should_send_replicated_state(
                src_attn_tp_size=self.attn_tp_size,
                dst_attn_tp_size=dst,
                local_tp_rank_in_group=self.kv_args.engine_rank % self.attn_tp_size,
            )
        return copies

    def get_kv_replica_factor(self) -> int:
        if self._kv_replica_factor is None:
            logger.warning_once(
                "get_kv_replica_factor called before resolve_kv_replica_factor; "
                "assuming 1, but the metrics may be inaccurate."
            )
            return 1
        return self._kv_replica_factor

    def resolve_kv_replica_factor(self, transfer_infos: Dict) -> None:
        if not self.is_mla_backend:
            # Only MLA replicates its KV across decode ranks; non-MLA head slices are
            # disjoint and stay pinned at the factor of 1 set in __init__.
            return

        info = next(iter(transfer_infos.values()), None)
        if info is None or info.required_dst_info_num is None:
            logger.warning_once(
                "resolve_kv_replica_factor: no decode destinations available; "
                "KV transfer metrics may be inaccurate."
            )
            return
        self._kv_replica_factor = info.required_dst_info_num

    def _make_worker_recv(self, socket, timeout_ms: int = 500):
        """Build the blocking multipart recv used by a worker thread.

        Plain blocking recv unless role switching is enabled: teardown flips a
        stop flag that a blocked recv can never observe, so in that mode poll
        with a timeout and return None when it expires. Deployments without
        --enable-pd-role-switch keep the original blocking recv and pay nothing.
        Deferred allocation consumes endpoint registration here, before backend
        metadata handling; ABORT still reaches the backend's drain/ACK handler.
        """
        if self.deferred_bootstrap is not None:

            def recv_bootstrap():
                msg = socket.recv_multipart()
                return None if self._handle_bootstrap_message(msg) else msg

            return recv_bootstrap
        if not self.server_args.enable_pd_role_switch:
            return socket.recv_multipart

        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)

        def recv():
            return socket.recv_multipart() if poller.poll(timeout_ms) else None

        return recv

    def _ensure_prefill_recompute_executor(
        self,
    ) -> concurrent.futures.ThreadPoolExecutor:
        """Lazily create the shared executor that drives PD-retract rebootstrap
        ``/generate`` calls. One executor per (decode) kv manager, shared across
        all receivers."""
        executor = self._prefill_recompute_executor
        if executor is not None:
            return executor
        with self._prefill_recompute_executor_lock:
            if self._prefill_recompute_executor is None:
                workers = envs.SGLANG_DISAGGREGATION_THREAD_POOL_SIZE.get()
                if workers is None:
                    workers = 16
                self._prefill_recompute_executor = (
                    concurrent.futures.ThreadPoolExecutor(
                        max_workers=max(1, workers),
                        thread_name_prefix="pd-rebootstrap-prefill",
                    )
                )
            return self._prefill_recompute_executor

    def _get_prefill_recompute_session(self) -> requests.Session:
        """Per-thread ``requests.Session`` for the rebootstrap executor threads
        (``requests.Session`` is not safe for concurrent cross-thread use)."""
        session = getattr(self._prefill_recompute_sessions, "session", None)
        if session is None:
            session = requests.Session()
            self._prefill_recompute_sessions.session = session
        return session

    def _resolve_rebootstrap_prefill_url(
        self, kv_receiver: CommonKVReceiver
    ) -> Optional[str]:
        """Derive the prefill ``/generate`` base URL for a PD true-retraction
        rebootstrap from bootstrap info.

        The decode already knows the prefill host (the ``bootstrap_addr`` host,
        which the router/client set to the prefill's HTTP host), and the prefill
        self-registers its HTTP API port in ``PrefillServerInfo`` at bootstrap
        registration. Combining them yields ``http://{host}:{prefill_http_port}``
        with no router-injected ``pd_rebootstrap_prefill_url``.
        """
        prefill_info = self.prefill_info_table.get(kv_receiver.bootstrap_addr)
        if prefill_info is None or prefill_info.prefill_http_port is None:
            return None
        host = NetworkAddress.parse(kv_receiver.bootstrap_addr).host
        return NetworkAddress(host, prefill_info.prefill_http_port).to_url()

    def submit_prefill_recompute(
        self, kv_receiver: CommonKVReceiver, payload: dict
    ) -> None:
        """Dispatch a PD true-retraction rebootstrap ``/generate`` to the
        original prefill worker so it recomputes the retracted request's prefix
        KV under the current weights and transfers it back over the
        already-bootstrapped channel.

        The target prefill ``/generate`` URL is derived from bootstrap info (the
        prefill self-registered its HTTP port), not from a router-injected field.

        Non-blocking from the scheduler's perspective: the HTTP POST runs on the
        shared executor. Any failure (unresolved URL, HTTP error, exception) is
        surfaced through the standard ``KVPoll.Failed`` path via
        ``kv_receiver.abort()`` so the scheduler's existing transfer-failure
        handling streams the aborted request back to the client. ``payload`` is
        prebuilt by the decode scheduler (``Req.build_rebootstrap_payload``) so
        HTTP/sampling concerns stay on the kv manager.

        The decode scheduler broadcasts each retracted request to every rank in
        its attention TP/CP group and every PP stage, so all of them reach this
        call and would each POST an identical ``/generate`` -- making the prefill
        worker recompute the same request once per decode rank. The ``/generate``
        is a server-level call: the prefill frontend fans it out to its own
        workers and transfers the recomputed KV back to *all* decode ranks, so
        exactly one decode rank must issue it. Elect the same leader the request
        receiver uses (attn-tp/attn-cp group leader, first PP stage); the other
        ranks still bootstrap and receive their KV shard as usual, and on failure
        the leader-only abort matches the leader-only output streaming (other
        ranks fall back to the per-request waiting-timeout safety net).
        """
        if self.attn_tp_rank != 0 or self.attn_cp_rank != 0 or self.pp_rank != 0:
            return
        prefill_url = self._resolve_rebootstrap_prefill_url(kv_receiver)
        if not prefill_url:
            logger.error(
                "PD retract rebootstrap could not resolve the prefill /generate "
                "URL from bootstrap info (rid=%s bootstrap_room=%s bootstrap_addr=%s).",
                payload.get("rid"),
                payload.get("bootstrap_room"),
                kv_receiver.bootstrap_addr,
            )
            self._fail_prefill_recompute(
                kv_receiver,
                "PD retract rebootstrap could not resolve the prefill /generate "
                "URL from bootstrap info.",
            )
            return
        self._ensure_prefill_recompute_executor().submit(
            self._run_prefill_recompute, kv_receiver, prefill_url, payload
        )

    def _fail_prefill_recompute(
        self, kv_receiver: CommonKVReceiver, reason: str
    ) -> None:
        """Fail a rebootstrap request via the standard ``KVPoll.Failed`` path.

        ``abort()`` transitions the receiver to Failed and notifies the prefill
        worker to release its orphaned bootstrap entry, but records a generic
        reason; we overwrite it with a descriptive one so the eventual
        ``failure_exception`` (and the client-facing abort message) explains that
        the rebootstrap ``/generate`` failed rather than reporting a spurious
        ``AbortReq``.
        """
        with kv_receiver._lifecycle_lock:
            if (
                kv_receiver.conclude_state == KVPoll.Success
                or self.request_status.get(kv_receiver.bootstrap_room) == KVPoll.Success
                or not kv_receiver._owns_bootstrap_room
            ):
                # The HTTP response can arrive after KV transfer has succeeded.
                # Serialize errors with polling/retirement so an old callback
                # cannot leave a failure record for a reused room.
                return
            kv_receiver.abort()
            self.record_failure(kv_receiver.bootstrap_room, reason)

    def _run_prefill_recompute(
        self, kv_receiver: CommonKVReceiver, prefill_url: str, payload: dict
    ) -> None:
        rid = payload.get("rid")
        connect_timeout = min(REBOOTSTRAP_CONNECT_TIMEOUT_S, self.waiting_timeout)
        try:
            response = self._get_prefill_recompute_session().post(
                prefill_url.rstrip("/") + "/generate",
                json=payload,
                timeout=(connect_timeout, self.waiting_timeout),
            )
            if response.status_code >= 400:
                logger.error(
                    "PD rebootstrap prefill failed for rid=%s status=%s body=%s",
                    rid,
                    response.status_code,
                    response.text[:512],
                )
                self._fail_prefill_recompute(
                    kv_receiver,
                    f"PD retract rebootstrap /generate failed for rid={rid} "
                    f"(status={response.status_code}).",
                )
        except Exception:
            logger.exception("PD rebootstrap prefill request failed for rid=%s", rid)
            self._fail_prefill_recompute(
                kv_receiver,
                f"PD retract rebootstrap /generate request errored for rid={rid}.",
            )

    def _check_prefill_state_entries(self, info: PrefillServerInfo) -> None:
        """Refuse a prefill whose state entries cannot pair with this server's:
        its own stage when the stage counts match, else every prefill stage."""
        decode_wire = state_wire(self.kv_args)
        if info.state_wire is not None or not info.state_wires:
            check_state_wire(info.state_wire, decode_wire)
            return
        if info.pp_size == self.pp_size:
            check_state_wire(
                _paired_stage_wire(info, pp_rank=self.pp_rank), decode_wire
            )
            return
        wires = info.state_wires
        check_stage_state_wires(
            [
                wires[stage] if stage < len(wires) else None
                for stage in range(info.pp_size)
            ],
            decode_wire,
        )

    def _check_prefill_canary_labels(self, info: PrefillServerInfo) -> None:
        """Check stage and rank coverage after wire compatibility.

        Each stage labels its own layers. Across attention TP sizes a decode
        rank can receive labels from a different rank than the KV writer.
        """
        from sglang.srt.kv_canary.pd_labels import labels_alike_on_every_rank

        decode_labels = canary_label_entries(state_wire(self.kv_args))
        if not decode_labels:
            return
        if info.pp_size != self.pp_size:
            raise PeerIncompatibilityError(
                "PD with --kv-canary needs the same PP size on both servers: "
                f"prefill pp_size={info.pp_size}, decode pp_size={self.pp_size}."
            )
        # Rank groups and the elected label writer require an integral ratio.
        small, large = sorted((info.attn_tp_size, self.attn_tp_size))
        if small <= 0 or large % small:
            raise PeerIncompatibilityError(
                "PD with --kv-canary requires one attention TP size to divide "
                f"the other (prefill={info.attn_tp_size}, decode={self.attn_tp_size})."
            )
        if info.attn_tp_size != self.attn_tp_size and not all(
            labels_alike_on_every_rank(
                key, replicated_rows=self.kv_args.canary_rows_replicated
            )
            for _, key in decode_labels
        ):
            raise PeerIncompatibilityError(
                "PD with --kv-canary across attention TP sizes (prefill "
                f"attn_tp_size={info.attn_tp_size}, decode attn_tp_size="
                f"{self.attn_tp_size}) needs labels every rank writes alike, and "
                "an MHA rank fingerprints only its own heads: run both servers "
                "with --kv-canary-real-data none."
            )
        # check_state_wire compares advertised entries but accepts a missing
        # wire from older peers. A decode expecting labels needs that wire.
        if _paired_stage_wire(info, pp_rank=self.pp_rank) is None:
            raise PeerIncompatibilityError(
                "PD with --kv-canary: the prefill server registers no canary "
                f"labels for pipeline stage {self.pp_rank}; run both servers with "
                "--kv-canary and the same --kv-canary-real-data."
            )

    def try_ensure_parallel_info(self, bootstrap_addr: str) -> bool:
        """Single non-blocking attempt to fetch and cache prefill parallel info.
        Returns True if info is available (cached or freshly fetched)."""
        if bootstrap_addr in self.prefill_info_table:
            return True

        info: PrefillServerInfo = None
        try:
            url = (
                f"http://{bootstrap_addr}/route?"
                f"prefill_dp_rank={-1}&prefill_cp_rank={-1}&"
                f"target_tp_rank={-1}&target_pp_rank={-1}"
            )
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                # Drop fields from newer prefills.
                known = {f.name for f in dataclasses.fields(PrefillServerInfo)}
                info = PrefillServerInfo(
                    **{key: value for key, value in data.items() if key in known}
                )
            else:
                logger.error(
                    f"Failed to get prefill server info: {response.status_code}, {response.text}"
                )
                return False
        except Exception as e:
            logger.error(f"Error fetching prefill server info from bootstrap: {e}")
            return False

        # Sanity checks
        if info.watermark_policy != self.kv_args.watermark_policy:
            logger.error("Watermark policy mismatch with prefill %s", bootstrap_addr)
            return False
        # A mismatched prefill fails only the requests routed to it: in a
        # router pool, raising here would take down this whole decode.
        if (
            info.transfer_backend is not None
            and info.transfer_backend != self.transfer_backend
        ):
            logger.error(
                f"Transfer backend mismatch: prefill server {bootstrap_addr} uses "
                f"{info.transfer_backend}, but decode server uses "
                f"{self.transfer_backend}. Both servers must use the same "
                f"--disaggregation-transfer-backend value."
            )
            return False
        remote_versions = decode_route_versions(
            header_vers=info.header_vers, transport_vers=info.transport_vers
        )
        versions = negotiate_versions(
            local=self.supported_versions, remote=remote_versions
        )
        if versions is None:
            logger.error(
                f"No common PD wire version: prefill server {bootstrap_addr} speaks "
                f"{remote_versions}, decode speaks {self.supported_versions} "
                f"(Header Ver -> Transport Ver range). Upgrade the older server."
            )
            return False
        info.header_ver, info.transport_ver = versions

        if info.page_size is not None and info.page_size != self.kv_args.page_size:
            raise RuntimeError(
                f"Page size mismatch: prefill server has page_size={info.page_size}, "
                f"but decode server has page_size={self.kv_args.page_size}. "
                f"Both servers must use the same --page-size value."
            )

        if (
            info.kv_cache_dtype is not None
            and info.kv_cache_dtype != self.kv_cache_dtype_str
        ):
            raise RuntimeError(
                f"KV cache dtype mismatch: prefill server has kv_cache_dtype={info.kv_cache_dtype}, "
                f"but decode server has kv_cache_dtype={self.kv_cache_dtype_str}. "
                f"Both servers must use the same --kv-cache-dtype value."
            )

        minimax_state_types = set(getattr(self.kv_args, "state_types", ())) & {
            StateType.MINIMAX_INDEX_K,
            StateType.MINIMAX_DENSE_KV,
        }
        if (
            minimax_state_types
            and info.attn_tp_size != self.attn_tp_size
            and (
                not self.kv_args.main_kv_page_row
                or StateType.MINIMAX_DENSE_KV in minimax_state_types
            )
        ):
            # Only the NVFP4 page-row main KV has a head-sliced sender; dense KV
            # state is a compacted layer list with no per-head split.
            raise RuntimeError(
                "MiniMax sparse PD with different attention TP sizes needs the "
                "NVFP4 page-row KV pool and no dense layers: "
                f"prefill={info.attn_tp_size}, decode={self.attn_tp_size}."
            )

        if (
            info.kv_layout is not None
            and self.kv_layout is not None
            and info.kv_layout != self.kv_layout
        ):
            raise RuntimeError(
                f"KV layout mismatch: prefill server has kv_layout={info.kv_layout}, "
                f"but decode server has kv_layout={self.kv_layout}. Both servers "
                f"must use the same --dsv4-attn-backend and SGLANG_DSV4_KV_LAYOUT."
            )

        self._check_prefill_state_entries(info)

        local_layout = self.dsv41_spec_layout
        if local_layout is not None or info.dsv41_spec_layout is not None:
            if local_layout != info.dsv41_spec_layout:
                mismatched_fields = sorted(
                    key
                    for key in (local_layout or {}).keys()
                    | (info.dsv41_spec_layout or {}).keys()
                    if (local_layout or {}).get(key)
                    != (info.dsv41_spec_layout or {}).get(key)
                )
                raise RuntimeError(
                    "DeepSeek-V4.1 DSpark PD layout mismatch "
                    f"({', '.join(mismatched_fields)}): both servers must "
                    "enable DSpark with the same block size and target/draft KV "
                    "layout. Upgrade both servers together."
                )

            decode_tp_size_aligns_prefill_world_size = (
                info.attn_cp_size > 1
                and (self.is_mla_backend or self.is_hybrid_mla_backend)
                and self.attn_cp_size == 1
                and info.attn_tp_size * info.attn_cp_size == self.attn_tp_size
            )
            if (
                info.attn_tp_size != self.attn_tp_size
                and not decode_tp_size_aligns_prefill_world_size
            ):
                raise RuntimeError(
                    "DeepSeek-V4.1 DSpark PD requires the same TP size on both "
                    "servers (including prefill CP ranks for MLA)"
                )

        # None (draftless PP stage, state-only draft) skips the check.
        if (
            info.spec_kv_layout is not None
            and self.spec_kv_layout is not None
            and info.spec_kv_layout != self.spec_kv_layout
        ):
            raise RuntimeError(
                f"Speculative KV layout mismatch: prefill server has "
                f"spec_kv_layout={info.spec_kv_layout}, but decode server has "
                f"spec_kv_layout={self.spec_kv_layout}. DSpark and DFLASH decode "
                "read the draft KV their prefill writes, so both servers must use "
                "the same speculative algorithm and draft KV layout."
            )

        # Every send path rejects head-sharded KV block scales (MXFP8, FP4)
        # across attention TP sizes, so each request would fail at its first
        # transfer.
        if (
            info.attn_tp_size != self.attn_tp_size
            and not self.is_mla_backend
            and not self.is_hybrid_mla_backend
        ):
            block_scale_states = [
                st
                for st in getattr(self.kv_args, "state_types", None) or []
                if st in (StateType.BLOCK_SCALE, StateType.BLOCK_SCALE_SWA)
            ]
            if block_scale_states:
                raise RuntimeError(
                    "PD Disaggregation does NOT support different attention TP "
                    "sizes with a block-scaled (MXFP8/FP4) KV cache: prefill attn_tp_size="
                    f"{info.attn_tp_size}, decode attn_tp_size={self.attn_tp_size}, "
                    f"state types {[st.value for st in block_scale_states]}."
                )

        self._check_prefill_canary_labels(info)

        if self.dcp_size > 1:
            if not (self.is_mla_backend or self.is_hybrid_mla_backend):
                raise RuntimeError(
                    "PD decode DCP requires an MLA or hybrid-MLA KV pool."
                )
            if info.attn_cp_size != 1:
                raise RuntimeError(
                    "PD decode DCP currently requires prefill attention CP=1, "
                    f"got {info.attn_cp_size}."
                )
            if info.enable_kv_cache_sharding:
                raise RuntimeError(
                    "PD decode DCP does not support a prefill with "
                    "--enable-kv-cache-sharding."
                )

        self._resolve_rank_mapping(info)
        info.generation = _prefill_generation_of(response.headers)
        self.prefill_info_table[bootstrap_addr] = info
        logger.debug(f"Prefill parallel info for [{bootstrap_addr}]: {info}")
        return True

    def _resolve_rank_mapping(self, info: PrefillServerInfo) -> None:
        """Compute TP/CP/PP rank mapping and store on the PrefillServerInfo object.
        Deterministic for a given (bootstrap_addr, decode engine) pair."""
        # TP rank mapping
        if info.attn_cp_size == 1 and info.enable_kv_cache_sharding:
            # KV pages striped over the registered TP ranks (MLA attn-TP, or CP-TP
            # group sharing's CP ranks): pull from all (None marks every real sender).
            assert self.attn_tp_size == info.attn_tp_size, (
                "KV cache sharding requires equal prefill/decode attn TP "
                f"sizes, got prefill={info.attn_tp_size} decode={self.attn_tp_size}"
            )
            target_tp_rank = None
            target_tp_ranks = list(range(info.attn_tp_size))
            required_dst_info_num = self.attn_tp_size
            required_prefill_response_num = info.attn_tp_size
        elif self.attn_tp_size == info.attn_tp_size:
            target_tp_rank = self.kv_args.engine_rank % self.attn_tp_size
            required_dst_info_num = 1
            required_prefill_response_num = 1
            target_tp_ranks = [target_tp_rank]
            if info.enable_dsa_cache_layer_split and info.enable_cp_tp_group_sharing:
                # Prefill CP ranks register as TP ranks, and every decode rank
                # pulls from all of them.
                required_dst_info_num = self.attn_tp_size
        elif self.attn_tp_size > info.attn_tp_size:
            if not self.is_mla_backend and not self.is_hybrid_mla_backend:
                logger.warning_once(
                    "Performance is NOT guaranteed when using different TP sizes for non-MLA models. "
                )
            target_tp_rank = (self.kv_args.engine_rank % self.attn_tp_size) // (
                self.attn_tp_size // info.attn_tp_size
            )
            required_dst_info_num = self.attn_tp_size // info.attn_tp_size
            required_prefill_response_num = 1
            target_tp_ranks = [target_tp_rank]
        else:
            if not self.is_mla_backend and not self.is_hybrid_mla_backend:
                logger.warning_once(
                    "Performance is NOT guaranteed when using different TP sizes for non-MLA models. "
                )
            # For non-MLA models, one decode rank needs to retrieve KVCache from multiple prefill ranks
            target_tp_ranks = list(
                range(
                    (self.kv_args.engine_rank % self.attn_tp_size)
                    * (info.attn_tp_size // self.attn_tp_size),
                    (self.kv_args.engine_rank % self.attn_tp_size + 1)
                    * (info.attn_tp_size // self.attn_tp_size),
                )
            )
            # For MLA models, we can retrieve KVCache from only one prefill rank, but we still need to maintain
            # multiple connections in the connection pool and have to send dummy requests to other prefill ranks,
            # or the KVPoll will never be set correctly
            target_tp_rank = target_tp_ranks[0]
            required_dst_info_num = 1
            if self.is_mla_backend:
                required_prefill_response_num = 1
            else:
                required_prefill_response_num = info.attn_tp_size // self.attn_tp_size

        # CP rank mapping — decode cp size should be equal to 1
        assert self.attn_cp_size == 1, (
            f"Decode cp size ({self.attn_cp_size}) should be equal to 1",
        )
        if self.attn_cp_size == info.attn_cp_size:
            assert info.attn_cp_size == 1, (
                f"When prefill cp size is 1, attn cp size should be 1, but got {self.attn_cp_size}",
            )
            target_cp_ranks = [self.attn_cp_rank]
        else:
            target_cp_ranks = list(range(info.attn_cp_size))
            pull_from_all_cp_ranks = (
                self.enable_all_cp_ranks_for_transfer
                or info.enable_dsa_cache_layer_split
                or info.enable_kv_cache_sharding
            )
            if not pull_from_all_cp_ranks:
                # Only retrieve from prefill CP rank 0 when not using all ranks
                target_cp_ranks = target_cp_ranks[:1]
                required_prefill_response_num *= 1
            else:
                required_prefill_response_num *= info.attn_cp_size // self.attn_cp_size

        # PP rank mapping — decode pp size should be equal to prefill pp size or 1
        assert self.pp_size == info.pp_size or self.pp_size == 1, (
            f"Decode pp size ({self.pp_size}) should be equal to prefill pp size ({info.pp_size}) or 1",
        )
        if info.pp_size == self.pp_size:
            target_pp_ranks = [self.pp_rank]
        else:
            target_pp_ranks = list(range(info.pp_size))
            required_prefill_response_num *= info.pp_size // self.pp_size

        info.target_tp_rank = target_tp_rank
        info.target_tp_ranks = target_tp_ranks
        info.target_cp_ranks = target_cp_ranks
        info.target_pp_ranks = target_pp_ranks
        info.required_dst_info_num = required_dst_info_num
        info.required_prefill_response_num = required_prefill_response_num

    def _sync_bootstrap_port_across_nodes(self, local_port: int) -> int:
        """Broadcast world-rank-0's bootstrap port to all prefill ranks.

        Required for multi-node prefill when the launcher auto-reserves a
        free port per host (e.g. Dynamo's
        `_reserve_disaggregation_bootstrap_port`): without sync, non-leader
        ranks register to `<leader_ip>:<their_local_port>`, hit
        `Connection refused`, and the leader's `prefill_port_table` ends
        up missing rows.
        """
        if not self.dist_init_addr or get_parallel().nnodes == 1:
            return local_port

        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError(
                "torch.distributed must be initialised before "
                "CommonKVManager registers to the bootstrap server in "
                "multi-node prefill mode."
            )

        world_group = get_parallel().world_group
        synced_port = world_group.broadcast_object(local_port, src=0)
        if synced_port != local_port:
            logger.info(
                f"Synced disaggregation bootstrap port from leader: "
                f"local={local_port} -> leader={synced_port} "
                f"(world_rank={world_group.rank_in_group})"
            )
        return synced_port

    def register_to_bootstrap(self):
        """Register prefill server info to bootstrap server via HTTP PUT."""
        if self.dist_init_addr:
            # Multi-node case: bootstrap server's host is dist_init_addr
            host = NetworkAddress.parse(self.dist_init_addr).resolved().host
        else:
            # Single-node case: bootstrap server's host is the same as http server's host
            host = self.bootstrap_host
            # A wildcard bind address (0.0.0.0 / ::) is not a valid HTTP Host
            # and can't be connected to; rewrite it to the same-family loopback,
            # which the wildcard listener also binds.  (self.local_ip is wrong
            # here — it can resolve to a different family than the listener,
            # e.g. IPv6 while the server is bound to 0.0.0.0.)
            host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)

        bootstrap_na = NetworkAddress(host, self.bootstrap_port)
        url = f"{bootstrap_na.to_url()}/route"
        attn_tp, attn_cp = self._registered_attn_tp_cp()
        payload = {
            "attn_tp_size": attn_tp[0],
            "attn_tp_rank": attn_tp[1],
            "attn_cp_size": attn_cp[0],
            "attn_cp_rank": attn_cp[1],
            "attn_dp_size": self.attn_dp_size,
            "attn_dp_rank": self.attn_dp_rank,
            "pp_size": self.pp_size,
            "pp_rank": self.pp_rank,
            "system_dp_size": self.system_dp_size,
            "system_dp_rank": self.system_dp_rank,
            "rank_ip": self.local_ip,
            "rank_port": self.rank_port,
            "page_size": self.kv_args.page_size,
            "kv_cache_dtype": self.kv_cache_dtype_str,
            "transfer_backend": self.transfer_backend,
            "kv_layout": self.kv_layout,
            "dsv41_spec_layout": self.dsv41_spec_layout,
            "spec_kv_layout": self.spec_kv_layout or None,
            "load_balance_method": get_parallel().load_balance_method,
            "enable_dsa_cache_layer_split": get_parallel().enable_dsa_cache_layer_split,
            "enable_cp_tp_group_sharing": get_parallel().enable_cp_tp_group_sharing,
            "enable_kv_cache_sharding": get_parallel().enable_kv_cache_sharding,
            "stores_to_linker": get_memory().enable_unified_cache_external_linker,
            # Self-register the HTTP API port so the decode can derive the PD
            # retract rebootstrap /generate URL from bootstrap info instead of a
            # router-injected pd_rebootstrap_prefill_url.
            "prefill_http_port": get_serving().port,
        }

        payload["header_vers"], payload["transport_vers"] = encode_route_versions(
            self.supported_versions
        )
        payload["decode_allocation_policy"] = (
            get_disagg().disaggregation_decode_allocation_policy
        )
        if self.kv_args.watermark_policy is not None:
            payload["watermark_policy"] = self.kv_args.watermark_policy
        # Only a peer with state entries states them, so a payload without any
        # is the one a peer that predates them sends.
        wire = state_wire(self.kv_args)
        if wire:
            payload["state_wire"] = wire
        payload["aux_item_lens"] = self._required_aux_item_lens()

        if envs.SGLANG_RUST_SERVER.get() and self.attn_dp_size > 1:
            topology_rows = get_parallel().world_group.all_gather_object(payload)
            # Every scheduler contributes a topology row. Only the scheduler
            # ranks that own a Rust listener populate their local registry.
            if self.kv_args.rust_http_port is None:
                return
            registry_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(
                self.bootstrap_host, self.bootstrap_host
            )
            registry = NetworkAddress(registry_host, self.kv_args.rust_http_port)
            url = f"{registry.to_url()}/route"
            for topology_row in topology_rows:
                registry_row = {
                    **topology_row,
                    "prefill_http_port": self.kv_args.rust_http_port,
                }
                self._register_topology_row(url, registry_row)
            return

        self._register_topology_row(url, payload)

    def _note_prefill_generation(self, bootstrap_addr: str, headers) -> None:
        """A reply of another generation than the server's endpoints were cached under:
        its prefill ranks left since. Drop them; their rooms bind again at the next poll."""
        generation = _prefill_generation_of(headers)
        info = self.prefill_info_table.get(bootstrap_addr)
        # Not an ordered comparison: a server that restarts counts from 0 again. The
        # price: a late GET /route reply of the old generation, read after the heartbeat
        # that saw the new one, sets it back, and rows of ranks that left are cached
        # again until the next heartbeat drops them; their rooms are bound again at the
        # poll after it.
        if generation is None or info is None or generation == info.generation:
            return
        with self.connection_lock:
            stale_endpoints = self._pop_cached_endpoints(bootstrap_addr)
            info.generation = generation
        for endpoint in stale_endpoints:
            CommonKVReceiver.disconnect_endpoint(endpoint)
        logger.info(
            f"Prefill ranks of {bootstrap_addr} left (generation {generation}): "
            f"dropped {len(stale_endpoints)} cached endpoints"
        )

    def deregister_from_bootstrap(self) -> None:
        """Tell this engine's bootstrap server that the prefill ranks of this rank's
        generation are leaving (a role switch). Raises unless the server confirms it."""
        if self._registered_generation is None:
            return
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(
            self.bootstrap_host, self.bootstrap_host
        )
        if self.dist_init_addr:
            host = NetworkAddress.parse(self.dist_init_addr).resolved().host
        url = f"{NetworkAddress(host, self.bootstrap_port).to_url()}/route"
        headers = {PREFILL_GENERATION_HEADER: str(self._registered_generation)}
        # A late or duplicate DELETE clears nothing (generation-scoped): resending is safe.
        self._bootstrap_request_with_retry(
            lambda: requests.delete(url, headers=headers, timeout=5),
            what="deregister from its bootstrap server",
            max_retries=3,
        )

    def _bootstrap_request_with_retry(
        self, send: Callable[[], requests.Response], what: str, max_retries: int
    ) -> requests.Response:
        """Send until 200, with jittered exponential backoff between attempts.
        Raises RuntimeError naming the last failure when every attempt fails."""
        initial_delay, max_delay = 1.0, 30.0
        failure = ""
        for attempt in range(max_retries):
            try:
                response = send()
                if response.status_code == 200:
                    return response
                failure = f"status {response.status_code}: {response.text}"
            except Exception as e:
                # Walk to root cause to skip misleading urllib3 wrapper messages
                cause = e
                while cause.__cause__ is not None:
                    cause = cause.__cause__
                failure = str(cause)
            logger.warning(
                f"Prefill {what} attempt {attempt + 1}/{max_retries} failed: {failure}"
            )
            if attempt < max_retries - 1:
                time.sleep(
                    min(initial_delay * (2**attempt), max_delay)
                    * (0.75 + 0.25 * (time.monotonic() % 1))
                )
        raise RuntimeError(
            f"Prefill could not {what} after {max_retries} attempts: {failure}"
        )

    def _register_topology_row(self, url: str, payload: Dict) -> None:
        try:
            response = self._bootstrap_request_with_retry(
                lambda: requests.put(url, json=payload, timeout=5),
                what="register to its bootstrap server",
                max_retries=5,
            )
        except RuntimeError as e:
            # Non-fatal: an unregistered rank is merely unroutable, while one that
            # fails to deregister stays routable with endpoints that are gone.
            logger.error(str(e))
            return
        self._registered_generation = _prefill_generation_of(response.headers)
        logger.debug("Prefill successfully registered to bootstrap server.")

    def _connect(self, endpoint: str, is_ipv6: bool = False):
        with self._socket_lock:
            sock = self._socket_cache.get(endpoint)
            if sock is not None:
                monitor = self._monitor_cache.get(endpoint)
                disconnected = False
                if monitor is not None:
                    try:
                        monitor.recv_multipart(zmq.NOBLOCK)
                        disconnected = True
                    except zmq.Again:
                        pass
                    except zmq.ZMQError:
                        disconnected = True
                if not disconnected:
                    return sock
                sock.close(linger=0)
                if monitor is not None:
                    monitor.close()
                self._socket_cache.pop(endpoint, None)
                self._monitor_cache.pop(endpoint, None)

            sock = self._zmq_ctx.socket(zmq.PUSH)
            if is_ipv6:
                sock.setsockopt(zmq.IPV6, 1)
            sock.setsockopt(zmq.RECONNECT_IVL, -1)
            sock.setsockopt(
                zmq.SNDTIMEO,
                envs.SGLANG_DISAGGREGATION_ZMQ_SEND_TIMEOUT.get() * 1000
                if self.defer_decode_allocation
                else 30000,
            )
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.TCP_KEEPALIVE, 1)
            sock.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 30)
            sock.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 5)
            sock.setsockopt(zmq.TCP_KEEPALIVE_CNT, 3)
            sock.connect(endpoint)
            self._socket_cache[endpoint] = sock
            self._monitor_cache[endpoint] = sock.get_monitor_socket(
                zmq.EVENT_DISCONNECTED
            )
            self._socket_send_locks.setdefault(endpoint, threading.Lock())
            return sock

    def _send_multipart_locked(
        self, endpoint: str, parts: List[bytes], is_ipv6: bool = False
    ):
        # Cached sockets are shared across sender threads and zmq sockets are
        # not thread-safe; serialize sends per endpoint.
        sock = self._connect(endpoint, is_ipv6=is_ipv6)
        with self._socket_send_locks[endpoint]:
            sock.send_multipart(parts)

    def get_mha_kv_ptrs_with_pp(
        self,
        src_kv_ptrs: List[int],
        dst_kv_ptrs: List[int],
        state_type: Optional[StateType] = None,
    ) -> Tuple[List[int], List[int], List[int], List[int], int]:
        # Sliding-window state lists the window layers only, counted on their own.
        swa_list = state_type in (StateType.SWA, StateType.BLOCK_SCALE_SWA)
        start_layer = (
            self.kv_args.prefill_swa_start_layer
            if swa_list
            else self.kv_args.prefill_start_layer
        )
        num_kv_layers = len(src_kv_ptrs) // 2
        end_layer = start_layer + num_kv_layers
        dst_num_total_layers = len(dst_kv_ptrs) // 2
        src_k_ptrs = src_kv_ptrs[:num_kv_layers]
        src_v_ptrs = src_kv_ptrs[num_kv_layers:]
        if num_kv_layers == dst_num_total_layers:
            dst_k_ptrs = dst_kv_ptrs[:dst_num_total_layers]
            dst_v_ptrs = dst_kv_ptrs[dst_num_total_layers:]
        else:
            # Decode pp size should be equal to prefill pp size or 1. At 1 its layout is
            # [K_main..., V_main..., draft_K..., draft_V...]: V_main starts after the
            # model's layers, which a PP stage cannot count from its own entries.
            if self.pp_size == 1:
                num_main_layers = num_kv_layers
            else:
                # Each list of an SWA hybrid holds one kind of layer, fewer than
                # the model has: V_main starts after the model's layers of it.
                num_main_layers = (
                    self.kv_args.hidden_swa_kv_layers
                    if swa_list
                    else self.kv_args.hidden_full_kv_layers
                )
                if num_main_layers is None:
                    num_main_layers = self.kv_args.hidden_kv_layers
            v_ptr_offset = min(num_main_layers, dst_num_total_layers)
            dst_k_ptrs = dst_kv_ptrs[start_layer:end_layer]
            dst_v_ptrs = dst_kv_ptrs[
                v_ptr_offset + start_layer : v_ptr_offset + end_layer
            ]
        layers_current_pp_stage = len(src_k_ptrs)
        return src_k_ptrs, src_v_ptrs, dst_k_ptrs, dst_v_ptrs, layers_current_pp_stage

    def _get_mha_head_slice_blocks(
        self,
        src_ptrs: List[int],
        src_item_lens: List[int],
        dst_ptrs: List[int],
        dst_item_lens: List[int],
        src_page_indices: npt.NDArray[np.int32],
        dst_page_indices: npt.NDArray[np.int32],
        dst_attn_tp_size: int,
        dst_tp_rank: int,
    ) -> List[Tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], int]]:
        # The pairing below places both lists by the KV list's stage offset, which
        # misplaces sliding-window state, and no PP prefill has run this path.
        if self.pp_size > 1:
            raise RuntimeError(
                "PD Disaggregation does NOT support PD different TP sizes for "
                "non-MLA SWA hybrid models with pipeline parallelism yet."
            )
        # The addresses below assume NHD pages [page_size, heads, head_dim]; HND
        # and vectorized_5d pages have the same size in another element order.
        if self.kv_args.swa_kv_cache_layout != "nhd":
            raise RuntimeError(
                "Head-sliced PD transfer needs the NHD KV cache layout, got "
                f"{self.kv_args.swa_kv_cache_layout}"
            )
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            resolve_total_kv_heads,
        )

        src_k_ptrs, src_v_ptrs, dst_k_ptrs, dst_v_ptrs, num_layers = (
            self.get_mha_kv_ptrs_with_pp(src_ptrs, dst_ptrs)
        )
        _, _, dst_k_lens, dst_v_lens, _ = self.get_mha_kv_ptrs_with_pp(
            src_item_lens, dst_item_lens
        )
        entries = list(
            zip(
                src_k_ptrs + src_v_ptrs,
                dst_k_ptrs + dst_v_ptrs,
                src_item_lens,
                dst_k_lens + dst_v_lens,
            )
        )
        # A single page-envelope region (unified memory) has no per-layer K/V
        # split to slice heads from.
        if len(entries) != len(src_ptrs) or 2 * num_layers != len(src_ptrs):
            raise RuntimeError(
                "Head-sliced PD transfer needs matching per-layer K/V buffers: "
                f"prefill has {len(src_ptrs)} entries, decode has {len(dst_ptrs)}"
            )
        if len(src_page_indices) != len(dst_page_indices):
            raise RuntimeError(
                "Head-sliced PD transfer page count mismatch: "
                f"prefill={len(src_page_indices)}, decode={len(dst_page_indices)}"
            )

        total_kv_heads = resolve_total_kv_heads(self.kv_args, self.attn_tp_size)
        src_head_start, num_heads, dst_head_start, _ = compute_head_slice_params(
            src_attn_tp_size=self.attn_tp_size,
            dst_attn_tp_size=dst_attn_tp_size,
            src_tp_rank=self.kv_args.engine_rank,
            dst_tp_rank=dst_tp_rank,
            total_kv_heads=total_kv_heads,
        )
        src_heads = max(1, total_kv_heads // self.attn_tp_size)
        dst_heads = max(1, total_kv_heads // dst_attn_tp_size)
        page_size = self.kv_args.page_size
        tokens = np.arange(page_size, dtype=np.uint64)
        src_pages = np.asarray(src_page_indices, dtype=np.uint64)[:, None]
        dst_pages = np.asarray(dst_page_indices, dtype=np.uint64)[:, None]

        blocks = []
        for src_ptr, dst_ptr, src_item_len, dst_item_len in entries:
            head_len = src_item_len // (page_size * src_heads)
            # Both peers must hold whole heads of one size, or this state is
            # sharded differently from total_kv_head_num.
            if (
                head_len * page_size * src_heads != src_item_len
                or head_len * page_size * dst_heads != dst_item_len
            ):
                raise RuntimeError(
                    f"KV item lengths (prefill={src_item_len}, decode={dst_item_len}) "
                    f"do not split into {src_heads} and {dst_heads} heads of "
                    f"{total_kv_heads} total with page_size={page_size}"
                )
            # Each page item is [page_size, heads, head_dim]: one block per token.
            src_addrs = (
                np.uint64(src_ptr)
                + src_pages * np.uint64(src_item_len)
                + tokens * np.uint64(src_heads * head_len)
                + np.uint64(src_head_start * head_len)
            )
            dst_addrs = (
                np.uint64(dst_ptr)
                + dst_pages * np.uint64(dst_item_len)
                + tokens * np.uint64(dst_heads * head_len)
                + np.uint64(dst_head_start * head_len)
            )
            blocks.append((src_addrs.ravel(), dst_addrs.ravel(), num_heads * head_len))
        return blocks

    def get_mla_kv_ptrs_with_pp(
        self,
        src_kv_ptrs: List[int],
        dst_kv_ptrs: List[int],
        state_type: Optional[StateType] = None,
    ) -> Tuple[List[int], List[int], int]:
        # Fast path: both sides use exactly the same PP layout
        if len(src_kv_ptrs) == len(dst_kv_ptrs):
            return src_kv_ptrs, dst_kv_ptrs, len(src_kv_ptrs)

        mla_ratios = getattr(self.kv_args, "mla_compression_ratios", None)
        if mla_ratios:
            # Compressed-MLA pointers are grouped by buffer type;
            # each group needs its own PP-stage slice.
            sliced_src_kv_ptrs, sliced_dst_kv_ptrs = self._mla_slice_ptrs_for_pp(
                src_kv_ptrs, dst_kv_ptrs, mla_ratios, state_type
            )
            return (
                sliced_src_kv_ptrs,
                sliced_dst_kv_ptrs,
                len(sliced_src_kv_ptrs),
            )

        # Regular MLA PP slicing
        # Decode pp size should be equal to prefill pp size or 1
        num_draft = (
            getattr(self.kv_args, "num_draft_entries", 0) if state_type is None else 0
        )
        start_layer, end_layer = self._mla_kv_entry_span_with_pp(
            len(src_kv_ptrs) - num_draft
        )
        sliced_dst_kv_ptrs = dst_kv_ptrs[start_layer:end_layer]
        if num_draft:
            # Draft entries follow the target's global layer range on both peers.
            sliced_dst_kv_ptrs += dst_kv_ptrs[-num_draft:]
        return src_kv_ptrs, sliced_dst_kv_ptrs, len(src_kv_ptrs)

    def _mla_kv_entry_span_with_pp(self, n_src: int) -> Tuple[int, int]:
        # A plain MLA pool registers one region per layer ascending, addressed as
        # layer_id - start_layer, so this stage occupies [start, start + n_src) of a
        # peer that registered the whole model. Pointer view: get_mla_kv_ptrs_with_pp.
        start_layer = self.kv_args.prefill_start_layer
        return start_layer, start_layer + n_src

    def _mla_slice_ptrs_for_pp(
        self,
        src_kv_ptrs: List[int],
        dst_kv_ptrs: List[int],
        mla_ratios: List[int],
        state_type: Optional[StateType] = None,
    ) -> Tuple[List[int], List[int]]:
        # Match the pool's flat buffer order, with layers grouped by ratio:
        # KV: [C4 KV, C4 indexer KV, C128 KV].
        # SWA state: [SWA KV, C4 compressor state, C4 indexer state].
        # DSV4_REQUEST_STATE: [C128 compressor state]; SWA_RING: [SWA rings].
        # Prefill src is stage-local; decode dst may cover the full model.
        start_layer = self.kv_args.prefill_start_layer
        end_layer = self.kv_args.prefill_end_layer
        assert end_layer is not None, (
            "KVArgs.prefill_end_layer must be set when using compressed-MLA PD with PP"
        )

        c4_full = sum(1 for r in mla_ratios if r == 4)
        c128_full = sum(1 for r in mla_ratios if r == 128)
        kv_layout_len = 2 * c4_full + c128_full

        # A DSV4 two-pool peer registers a rope group beside each KV group and
        # doubles the ring, and the switch that turns that on is read per
        # process. Mixed peers would fall into the cuts below, match whichever
        # side is shorter, and then index past the other one once per request.
        if state_type in (StateType.SWA, StateType.DSV4_REQUEST_STATE):
            single_pool_len = two_pool_len = None
        elif state_type == StateType.SWA_RING:
            single_pool_len, two_pool_len = len(mla_ratios), 2 * len(mla_ratios)
        else:
            single_pool_len, two_pool_len = kv_layout_len, 3 * c4_full + 2 * c128_full
        peer_lens = {len(src_kv_ptrs), len(dst_kv_ptrs)}
        if single_pool_len is not None and peer_lens == {single_pool_len, two_pool_len}:
            raise ValueError(
                "PD peers disagree on the compressed-MLA KV layout: prefill "
                f"registered {len(src_kv_ptrs)} regions, decode "
                f"{len(dst_kv_ptrs)} ({single_pool_len} is one pool per layer, "
                f"{two_pool_len} is the fp8 two-pool). "
                "SGLANG_DSV4_UNIFIED_KV_FP8 must be set the same on both sides."
            )

        c4_off_s = sum(1 for r in mla_ratios[:start_layer] if r == 4)
        c4_off_e = sum(1 for r in mla_ratios[:end_layer] if r == 4)
        c128_off_s = sum(1 for r in mla_ratios[:start_layer] if r == 128)
        c128_off_e = sum(1 for r in mla_ratios[:end_layer] if r == 128)

        if state_type == StateType.DSV4_REQUEST_STATE:
            return src_kv_ptrs, list(dst_kv_ptrs[c128_off_s:c128_off_e])

        if state_type == StateType.SWA_RING:
            swa_s = min(start_layer, len(dst_kv_ptrs))
            swa_e = min(end_layer, len(dst_kv_ptrs))
            return src_kv_ptrs, list(dst_kv_ptrs[swa_s:swa_e])

        if (
            state_type
            not in (StateType.SWA, StateType.SWA_RING, StateType.DSV4_REQUEST_STATE)
            and len(dst_kv_ptrs) == kv_layout_len
        ):
            sliced_dst = (
                list(dst_kv_ptrs[c4_off_s:c4_off_e])
                + list(dst_kv_ptrs[c4_full + c4_off_s : c4_full + c4_off_e])
                + list(dst_kv_ptrs[2 * c4_full + c128_off_s : 2 * c4_full + c128_off_e])
            )
            return src_kv_ptrs, sliced_dst

        # NPU DSV4 main pool registers three regions per C4 layer: [C4 KV, index K, index scale].
        if state_type is None and c4_full and len(dst_kv_ptrs) == 3 * c4_full:
            dst = []
            for offset in (0, c4_full, 2 * c4_full):
                dst.extend(dst_kv_ptrs[offset + c4_off_s : offset + c4_off_e])
            return src_kv_ptrs, dst

        # SWA may omit nextn entries present in mla_ratios; use its buffer count.
        # C128 state ships separately as DSV4_REQUEST_STATE.
        swa_L = len(dst_kv_ptrs) - 2 * c4_full
        if swa_L < 0 or swa_L > len(mla_ratios):
            raise ValueError(
                f"Unexpected compressed-MLA dst_kv_ptrs length "
                f"{len(dst_kv_ptrs)}; expected either {kv_layout_len} "
                f"(kv_data) or swa_L + {2 * c4_full} "
                f"(state_data) given compression_ratios "
                f"(c4={c4_full}, c128={c128_full}, "
                f"total={len(mla_ratios)})."
            )

        swa_s = min(start_layer, swa_L)
        swa_e = min(end_layer, swa_L)
        compress_section_start = swa_L
        indexer_section_start = swa_L + c4_full
        sliced_dst = (
            list(dst_kv_ptrs[swa_s:swa_e])
            + list(
                dst_kv_ptrs[
                    compress_section_start + c4_off_s : compress_section_start
                    + c4_off_e
                ]
            )
            + list(
                dst_kv_ptrs[
                    indexer_section_start + c4_off_s : indexer_section_start + c4_off_e
                ]
            )
        )

        return src_kv_ptrs, sliced_dst

    def _start_heartbeat_checker_thread(self) -> threading.Thread:
        """Start the heartbeat checker thread for Decode worker.

        Returns the thread object so callers can track/join it during teardown.
        """

        def heartbeat_checker():
            while not self._heartbeat_shutdown.is_set():
                # Use Event.wait() instead of time.sleep() so teardown can
                # wake this thread immediately by setting the event.
                if self._heartbeat_shutdown.wait(self.heartbeat_interval):
                    break
                with self.connection_lock:
                    addresses = list(self.prefill_info_table.keys())

                for bootstrap_addr in addresses:
                    session = None
                    try:
                        with self.session_pool_lock:
                            session = self.session_pool[bootstrap_addr]
                        response = session.get(
                            f"http://{bootstrap_addr}/health",
                            timeout=(2, 3),
                            # The Rust server's /health skips its generation probe for this.
                            headers={
                                "Connection": "keep-alive",
                                "X-SGLang-Bootstrap-Heartbeat": "1",
                            },
                        )
                        if response.status_code == 200:
                            self.heartbeat_failures[bootstrap_addr] = 0
                            self._on_heartbeat_success(bootstrap_addr)
                            self._note_prefill_generation(
                                bootstrap_addr, response.headers
                            )
                        else:
                            logger.info(
                                f"Attempting to reconnect to {bootstrap_addr}..."
                            )
                            self.heartbeat_failures[bootstrap_addr] = (
                                self.heartbeat_failures.get(bootstrap_addr, 0) + 1
                            )
                    except Exception:
                        logger.info(f"Attempting to reconnect to {bootstrap_addr}...")
                        self.heartbeat_failures[bootstrap_addr] = (
                            self.heartbeat_failures.get(bootstrap_addr, 0) + 1
                        )

                    if (
                        self.heartbeat_failures.get(bootstrap_addr, 0)
                        >= self.max_failures
                    ):
                        self._handle_node_failure(bootstrap_addr)
                        with self.session_pool_lock:
                            if bootstrap_addr in self.session_pool:
                                del self.session_pool[bootstrap_addr]

        t = threading.Thread(
            target=heartbeat_checker,
            name="HeartbeatChecker",
            daemon=True,
        )
        t.start()
        return t

    def _store_aux_row(
        self, *, room: int, buffer_index: int, aux_index: int, data: bytes
    ) -> None:
        with self._status_lock:
            # clear() removes the room under this lock before its slot can be
            # reused. After a dropped row, ignore later rows for the room.
            dropped = self._dropped_aux_rooms
            if room not in self.request_status or (dropped and room in dropped):
                return
            try:
                AuxDataCodec.deserialize_data_to_buffer(
                    self.kv_args, buffer_index, aux_index, data
                )
            except ValueError as exc:
                logger.error(f"Dropped AUX_DATA for bootstrap_room {room}: {exc}")
                self.record_failure(room, f"AUX_DATA rejected: {exc}")
                if self._dropped_aux_rooms is None:
                    self._dropped_aux_rooms = set()
                self._dropped_aux_rooms.add(room)
                self.request_status[room] = KVPoll.Failed

    def _on_heartbeat_success(self, bootstrap_addr: str):
        """Hook called on successful heartbeat. Override for backend-specific cleanup."""
        pass

    def _pop_cached_endpoints(self, bootstrap_addr: str) -> Set[str]:
        """Under connection_lock: drop a server's cached infos, return their endpoints."""
        keys_to_remove = [
            k for k in self.connection_pool if k.startswith(f"{bootstrap_addr}_")
        ]
        stale_endpoints = set()
        for k in keys_to_remove:
            for info in self.connection_pool.pop(k):
                ip = info.get("rank_ip")
                port = info.get("rank_port")
                if ip and port:
                    na = NetworkAddress(ip, int(port))
                    stale_endpoints.add(na.to_tcp())
        return stale_endpoints

    def _handle_node_failure(self, failed_bootstrap_addr: str):
        """Handle failure of a prefill node."""
        with self.connection_lock:
            stale_endpoints = self._pop_cached_endpoints(failed_bootstrap_addr)
            self.prefill_info_table.pop(failed_bootstrap_addr, None)
            # A prefill that a later request reaches again starts with no
            # misses; a kept count would drop it at its first missed heartbeat.
            self.heartbeat_failures.pop(failed_bootstrap_addr, None)

            possible_affected_rooms = list(
                self.addr_to_rooms_tracker.get(failed_bootstrap_addr, [])
            )
            self.addr_to_rooms_tracker.pop(failed_bootstrap_addr, None)

        for endpoint in stale_endpoints:
            CommonKVReceiver.disconnect_endpoint(endpoint)

        affected_rooms = []
        for room in possible_affected_rooms:
            if (
                room in self.request_status
                and self.check_status(room) != KVPoll.Success
            ):
                self.record_failure(
                    room,
                    f"Lost connection with prefill instance (bootstrap_addr: {failed_bootstrap_addr})",
                )
                self.update_status(room, KVPoll.Failed)
                affected_rooms.append(room)

        logger.error(
            f"Lost connection with prefill instance (bootstrap_addr: {failed_bootstrap_addr}), "
            f"{len(affected_rooms)} requests affected"
        )


class CommonKVSender(BaseKVSender):
    _speculative_zero_prefix: bool = False

    def __init__(
        self,
        mgr: CommonKVManager,
        bootstrap_addr: str,
        bootstrap_room: int,
        req_has_disagg_prefill_dp_rank: bool = False,
    ):
        self.kv_mgr = mgr
        self.bootstrap_room = bootstrap_room
        self.aux_index = None
        self.bootstrap_server_url = bootstrap_addr
        self.conclude_state: Optional[KVPoll] = None
        self._transfer_metric = KVTransferMetric()
        self._transfer_num_kv_indices = 0
        self._transfer_state_bytes = 0
        self._transfer_label_bytes = 0
        self._transfer_start_time: Optional[float] = None
        self._adopted_held_prefix_metrics = False
        self._next_send_wait_event: Optional[object] = None
        self.trace_ctx = TraceNullContext()
        if self.kv_mgr.sender_trace_module and get_observability().enable_trace:
            self.trace_ctx = TraceReqContext(
                rid=str(hex(self.bootstrap_room)),
                bootstrap_room=self.bootstrap_room,
                role="Sender",
                module_name=self.kv_mgr.sender_trace_module,
            )
            if not self.trace_ctx.tracing_enable:
                self.trace_ctx = TraceNullContext()
        self.trace_ctx.trace_req_start()
        # inner state
        self.curr_idx = 0
        self.init_time: Optional[float] = None
        self._readiness_time: Optional[float] = None
        self._speculative_zero_prefix = False
        self._owns_bootstrap_room = True
        if mgr.deferred_bootstrap is not None:
            room_state = mgr.deferred_bootstrap.open(bootstrap_room, self)
            self._owns_bootstrap_room = room_state is not None
            mgr.update_status(bootstrap_room, KVPoll.Bootstrapping)
            if room_state is None or room_state.failed:
                mgr.record_failure(
                    bootstrap_room, "Duplicate or cancelled bootstrap room"
                )
                mgr.update_status(bootstrap_room, KVPoll.Failed)
                self.conclude_state = KVPoll.Failed
                return
        if self.kv_mgr.is_dummy_cp_rank:
            # Non-authoritative CP ranks are dummy participants.
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.WaitingForInput)
            return

        self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Bootstrapping)
        if get_parallel().num_dp_ranks > 1 and not req_has_disagg_prefill_dp_rank:
            dp_rank = self.kv_mgr.prefill_dp_rank
            if (
                get_parallel().load_balance_method != "follow_bootstrap_room"
                or envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.get()
            ):
                self._register_prefill_dp_rank()
            elif dp_rank != self.bootstrap_room % get_parallel().num_dp_ranks:
                # follow_bootstrap_room was overridden by external routed_dp_rank
                self.kv_mgr.record_failure(
                    self.bootstrap_room,
                    f"follow_bootstrap_room conflict: dispatched to dp_rank "
                    f"{dp_rank} but bootstrap_room "
                    f"{self.bootstrap_room} implies dp_rank "
                    f"{self.bootstrap_room % get_parallel().num_dp_ranks}. "
                    f"Set SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1 "
                    f"to allow mixed routing.",
                )
                self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
                return
        # Bootstrap timeout clock starts after the registration above.
        self.init_time = time.time()

    def _register_prefill_dp_rank(self):
        """Register this request's prefill dp_rank to the bootstrap server."""
        url = f"http://{self.bootstrap_server_url}/register_dp_rank"
        payload = {
            "bootstrap_room": self.bootstrap_room,
            "dp_rank": self.kv_mgr.prefill_dp_rank,
        }
        try:
            response = requests.post(url, json=payload, timeout=5)
            if response.status_code != 200:
                logger.error(
                    f"Failed to register prefill dp_rank: {response.status_code}, {response.text}"
                )
        except Exception as e:
            logger.error(f"Failed to register prefill dp_rank: {e}")

    def init(self, num_kv_indices: int, aux_index: Optional[int] = None):
        self.num_kv_indices = num_kv_indices
        self.aux_index = aux_index
        logger.debug(
            f"CommonKVSender init with num_kv_indices: {num_kv_indices} and aux_index: {aux_index}"
        )

    def signal_decode_readiness(self) -> bool:
        if self.kv_mgr.deferred_bootstrap is None:
            return False
        # Give decode admission a fresh budget, excluding prefill queue wait.
        if self._readiness_time is None:
            self._readiness_time = time.time()
            self.kv_mgr._notify_bootstrap(
                self.bootstrap_room,
                self.kv_mgr.deferred_bootstrap.complete(self.bootstrap_room, self),
            )
            return True
        return False

    def decode_handshake(self) -> Optional[DecodeHandshake]:
        if self.kv_mgr.deferred_bootstrap is None:
            return None
        return self.kv_mgr.deferred_bootstrap.handshake(self.bootstrap_room, self)

    def pop_decode_prefix_len(self) -> int:
        decode_prefix_len = self.kv_mgr.req_to_decode_prefix_len.pop(
            self.bootstrap_room, 0
        )
        # send() finds the last send by counting pages from the decode prefix,
        # which reaches the total only from a page-aligned start; fail the room
        # instead of leaving it waiting for a last send that never comes.
        page_size = self.kv_mgr.kv_args.page_size
        if decode_prefix_len % page_size != 0:
            self.kv_mgr.record_failure(
                self.bootstrap_room,
                f"decode prefix length {decode_prefix_len} is not aligned to "
                f"page size {page_size}",
            )
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
        return decode_prefix_len

    def set_speculative_zero_prefix(self, enabled: bool) -> None:
        self._speculative_zero_prefix = enabled

    def consume_dropped_for_decode_prefix(self) -> bool:
        with self.kv_mgr._status_lock:
            records = self.kv_mgr._send_records
            if records is None:
                return False
            record = records.get(self.bootstrap_room)
            if record is None:
                return False
            self.kv_mgr._drop_held_sends_for_decode_prefix(self.bootstrap_room, record)
            if not record.dropped_for_decode_prefix:
                return False
            record.dropped_for_decode_prefix = False
            return True

    def reset_for_resend(self) -> None:
        self.curr_idx = 0
        self._transfer_num_kv_indices = 0
        self._transfer_state_bytes = 0
        self._transfer_start_time = None
        self._adopted_held_prefix_metrics = False

    def send_cached_prefix_on_transfer_info(
        self,
        kv_indices: npt.NDArray[np.int32],
        *,
        num_kv_tokens: int,
        total_tokens: int,
        wait_event: Optional[object] = None,
        indices_event: Optional[object] = None,
    ) -> None:
        if self.conclude_state in (KVPoll.Success, KVPoll.Failed):
            return
        if self.kv_mgr.is_dummy_cp_rank:
            return
        self.kv_mgr.add_transfer_request(
            self.bootstrap_room,
            kv_indices,
            slice(0, len(kv_indices)),
            False,
            aux_index=None,
            state_indices=None,
            num_kv_tokens=num_kv_tokens,
            wait_event=wait_event,
            indices_event=indices_event,
            trace_ctx=self.trace_ctx.copy_for_thread(),
            held_prefix_total_tokens=total_tokens,
        )

    def adopt_held_prefix_send(self, num_kv_indices: int) -> None:
        self.curr_idx = num_kv_indices
        self.adopt_held_prefix_metrics()

    def adopt_held_prefix_metrics(self) -> None:
        if self._adopted_held_prefix_metrics or self.kv_mgr.is_dummy_cp_rank:
            return
        with self.kv_mgr._status_lock:
            record = (self.kv_mgr._send_records or {}).get(self.bootstrap_room)
            if record is None or record.held_prefix_num_kv_indices == 0:
                return
            self._transfer_num_kv_indices += record.held_prefix_num_kv_indices
            if (
                self._transfer_start_time is None
                and record.held_prefix_start_time is not None
            ):
                self._transfer_start_time = record.held_prefix_start_time
            self._adopted_held_prefix_metrics = True

    def try_withdraw_held_sends(self, attn_cp_cpu_group, attn_tp_cpu_group) -> bool:
        return self.kv_mgr.try_withdraw_held_sends(
            self.bootstrap_room, attn_cp_cpu_group, attn_tp_cpu_group
        )

    def get_transfer_metric(self) -> KVTransferMetric:
        total_bytes = self._transfer_num_kv_indices * self.kv_mgr.kv_item_lens_sum
        total_bytes += self._transfer_state_bytes
        # Pinned to 1 for MHA (disjoint slices); only MLA replication makes it > 1.
        total_bytes *= self.kv_mgr.get_kv_replica_factor()
        if self._transfer_label_bytes:
            record = (self.kv_mgr._send_records or {}).get(self.bootstrap_room)
            if record is None or record.label_copies is None:
                return self._transfer_metric
            total_bytes += self._transfer_label_bytes * record.label_copies
        self._transfer_metric.transfer_total_bytes = total_bytes
        return self._transfer_metric

    def _record_transfer_indices(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List],
    ):
        self._transfer_num_kv_indices += len(kv_indices)
        if state_indices:
            args = self.kv_mgr.kv_args
            for i, indices in enumerate(state_indices):
                if indices is None or len(indices) == 0:
                    continue
                state_type = args.state_types[i]
                item_bytes = sum(args.state_item_lens[i])
                if state_type == StateType.DSA_TAIL:
                    # The descriptor names two live segments of one ring row.
                    _, _, first, _, second, ring_size = indices
                    num_indices = first + second
                    item_bytes //= ring_size
                elif self.kv_mgr.kv_shard_size > 1 and state_type == StateType.DSA:
                    # Workers receive logical pages but only send their own shard.
                    num_indices = np.count_nonzero(
                        np.asarray(indices) % self.kv_mgr.kv_shard_size
                        == self.kv_mgr.kv_shard_rank
                    )
                else:
                    num_indices = len(indices)
                if state_type in KV_CANARY_STATE_TYPES:
                    self._transfer_label_bytes += int(num_indices) * item_bytes
                else:
                    self._transfer_state_bytes += int(num_indices) * item_bytes

    def _prepare_send_indices(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List] = None,
    ) -> Tuple[npt.NDArray[np.int32], slice, bool, bool]:
        """Common pre-processing for send(): index tracking and CP-rank handling.

        Returns:
            (kv_indices, index_slice, is_last_chunk, should_skip)
            If should_skip is True, the caller should return immediately.
        """
        index_slice = slice(self.curr_idx, self.curr_idx + len(kv_indices))
        self.curr_idx += len(kv_indices)
        is_last_chunk = self.curr_idx == self.num_kv_indices

        if self.kv_mgr.kv_shard_size > 1:
            kv_indices, index_slice = filter_kv_indices_for_shard_rank(
                kv_indices=kv_indices,
                index_slice=index_slice,
                shard_rank=self.kv_mgr.kv_shard_rank,
                shard_size=self.kv_mgr.kv_shard_size,
            )
            # Like the scheduler, skip a chunk that is not the last and has nothing to send.
            if len(kv_indices) == 0 and not is_last_chunk:
                return kv_indices, index_slice, is_last_chunk, True
        elif (
            self.kv_mgr.enable_all_cp_ranks_for_transfer
            and not get_parallel().enable_dsa_cache_layer_split
        ):
            kv_indices, index_slice = filter_kv_indices_for_cp_rank(
                self.kv_mgr,
                kv_indices,
                index_slice,
                total_pages=self.num_kv_indices,
            )
        elif self.kv_mgr.is_dummy_cp_rank:
            if not is_last_chunk:
                return kv_indices, index_slice, is_last_chunk, True
            else:
                self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Success)
                return kv_indices, index_slice, is_last_chunk, True

        return kv_indices, index_slice, is_last_chunk, False

    def send(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        indices_event: Optional[object] = None,
        send_aux: bool = True,
    ):
        if self.conclude_state in (KVPoll.Success, KVPoll.Failed):
            return

        kv_indices, index_slice, is_last_chunk, should_skip = (
            self._prepare_send_indices(kv_indices, state_indices)
        )
        if should_skip:
            return

        state_indices = self.kv_mgr.prepare_send_state_indices(state_indices)
        if self._transfer_start_time is None and (
            len(kv_indices) > 0 or state_indices is not None
        ):
            self._transfer_start_time = time.perf_counter()

        # The wait event belongs to exactly one chunk, the next one sent; the
        # Mooncake, Mori and NIXL workers synchronize on it before reading
        # source KV.
        wait_event = self._next_send_wait_event
        self._next_send_wait_event = None
        extra_kwargs = (
            {"speculative_zero_prefix": True} if self._speculative_zero_prefix else {}
        )
        self.kv_mgr.add_transfer_request(
            self.bootstrap_room,
            kv_indices,
            index_slice,
            is_last_chunk,
            # send_aux=False: another PP stage writes this room's aux. Only the
            # Mooncake manager accepts a last chunk without one; the early-send
            # gate requires that backend.
            aux_index=self.aux_index if is_last_chunk and send_aux else None,
            state_indices=state_indices if is_last_chunk else None,
            num_kv_tokens=num_kv_tokens,
            wait_event=wait_event,
            indices_event=indices_event,
            trace_ctx=self.trace_ctx.copy_for_thread(),
            **extra_kwargs,
        )
        self._record_transfer_indices(kv_indices, state_indices)

    def poll(self) -> KVPoll:
        return self._poll_with_status(self.kv_mgr.check_status)

    def poll_pp_consensus(self) -> KVPoll:
        return self._poll_with_status(self.kv_mgr.check_status_pp_consensus)

    def poll_pp_release(self) -> KVPoll:
        if (
            self.conclude_state == KVPoll.Failed
            and self._owns_bootstrap_room
            and self.kv_mgr._room_awaits_release(self.bootstrap_room)
            and self.kv_mgr.check_status_pp_release(self.bootstrap_room)
            not in (KVPoll.Success, KVPoll.Failed)
        ):
            # Stage 0's own abort after its commit cached Failed; the release
            # still waits for every stage as an uncached one does. Each stage
            # replicates its held key ahead of its Success, so a stale view
            # reads as pending or held.
            return KVPoll.Transferring
        return self._poll_with_status(self.kv_mgr.check_status_pp_release)

    def _poll_with_status(self, check_status) -> KVPoll:
        if self.conclude_state is not None:
            if self._concluded_room_in_worker_cleanup():
                return KVPoll.Transferring
            return self.conclude_state

        if self.bootstrap_room in self.kv_mgr.request_status:
            status = check_status(self.bootstrap_room)
        else:
            status = KVPoll.Failed
        # Hold Success until all staging chunks transferred.
        if status == KVPoll.Success and self.kv_mgr.staging_holds_success(
            self.bootstrap_room
        ):
            return KVPoll.Transferring
        if status == KVPoll.Bootstrapping:
            timeout_status = self._check_bootstrap_timeout()
            if timeout_status is not None:
                status = timeout_status
        if status in (KVPoll.Success, KVPoll.Failed):
            self.conclude_state = status
            if (
                status == KVPoll.Success
                and self.kv_mgr.reports_transfer_latency
                and self._transfer_start_time is not None
            ):
                # Under PP this is the stage's own transfer, not the release wait.
                success_time = self.kv_mgr.pop_success_time(self.bootstrap_room)
                end_time = (
                    success_time if success_time is not None else time.perf_counter()
                )
                self._transfer_metric.transfer_latency_s = (
                    end_time - self._transfer_start_time
                )
            self.trace_ctx.trace_req_finish()
        return status

    def _concluded_room_in_worker_cleanup(self) -> bool:
        """An abort after the worker's Success caches Failed, yet releasing the
        room must still wait for the worker's room-keyed cleanup, as the Success
        path does; a recompute reusing the room would otherwise lose its state."""
        deferred = self.kv_mgr.deferred_bootstrap
        return (
            deferred is not None
            and self._owns_bootstrap_room
            and self.bootstrap_room in self.kv_mgr._staging_outstanding
            and deferred.awaits_release(self.bootstrap_room)
        )

    def _check_bootstrap_timeout(self) -> Optional[KVPoll]:
        start = (
            self._readiness_time
            if self.kv_mgr.defer_decode_allocation
            else self.init_time
        )
        if start is None:
            return None
        elapsed = time.time() - start
        if elapsed < self.kv_mgr.bootstrap_timeout:
            return None
        logger.warning_once(
            "Some requests timed out when bootstrapping, "
            "which means prefill instances fail to receive the KV indices from the decode instance of this request. "
            "If a greater mean TTFT is acceptable, you can 'export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600' (10 minutes) to relax the timeout condition. "
        )
        self.kv_mgr.record_failure(
            self.bootstrap_room,
            f"Request {self.bootstrap_room} timed out after {elapsed:.1f}s "
            f"in KVPoll.Bootstrapping",
        )
        self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
        return KVPoll.Failed

    def clear(self) -> None:
        notification = None
        if self.kv_mgr.deferred_bootstrap is not None:
            if not self._owns_bootstrap_room:
                return
            notification = self.kv_mgr.deferred_bootstrap.close(
                self.bootstrap_room,
                self,
                success=self.kv_mgr.request_status.get(self.bootstrap_room)
                == KVPoll.Success,
            )
            self._owns_bootstrap_room = False
        if self.conclude_state is None:
            status = self.kv_mgr.request_status.get(self.bootstrap_room)
            if status in (KVPoll.Success, KVPoll.Failed):
                self.conclude_state = status
        # Serialized with update_status and, under PP, the staging counter's _sync
        # (same lock order), so neither writes the room back after the pop.
        with self.kv_mgr._status_lock:
            self.kv_mgr._mark_room_closed_locked(self.bootstrap_room)
            if isinstance(self.kv_mgr.request_status, PPConsensusStore):
                with self.kv_mgr._staging_lock:
                    self.kv_mgr.request_status.pop(self.bootstrap_room, None)
                    self.kv_mgr.request_status.pop(
                        _pp_abort_key(self.bootstrap_room), None
                    )
                    self.kv_mgr.request_status.pop(
                        _pp_held_key(self.bootstrap_room), None
                    )
                    self.kv_mgr.request_status.pop(
                        pp_local_result_key(self.bootstrap_room), None
                    )
            else:
                self.kv_mgr.request_status.pop(self.bootstrap_room, None)
            self.kv_mgr.req_to_decode_prefix_len.pop(self.bootstrap_room, None)
            self.kv_mgr.transfer_infos.pop(self.bootstrap_room, None)
            self.kv_mgr.pop_success_time(self.bootstrap_room)
            self._retire_sends()
        with self.kv_mgr.failure_lock:
            self.kv_mgr.failure_records.pop(self.bootstrap_room, None)
        # A sender can be cleared while a counted transfer is still writing:
        # keep the target for the worker, or ACK now if nothing is in flight.
        self.kv_mgr._maybe_ack_drained_abort(self.bootstrap_room)
        staging_ctx = self.kv_mgr._staging_ctx
        if staging_ctx is not None:
            staging_ctx.prefetched_rooms.discard(self.bootstrap_room)
            for key in list(staging_ctx.prefetch_requested):
                if key[0] == self.bootstrap_room:
                    staging_ctx.prefetch_requested.discard(key)
        # Only a failure: the transfer worker already sent Success.
        self.kv_mgr._notify_bootstrap(self.bootstrap_room, notification)

    def failure_exception(self):
        self.conclude_state = KVPoll.Failed
        with self.kv_mgr.failure_lock:
            failure_reason = self.kv_mgr.failure_records.pop(self.bootstrap_room, None)
        self.clear()
        self.trace_ctx.trace_req_finish()
        raise KVTransferError(
            self.bootstrap_room,
            failure_reason or "Failed due to an unknown reason from another rank",
            is_from_another_rank=failure_reason is None,
        )

    def _retire_sends(self) -> None:
        """Drop the room's send record once it concluded or failed; a later
        worker report finds no record and is dropped."""
        self.kv_mgr._forget_sends(self.bootstrap_room)

    def failed_by_requested_abort(self) -> bool:
        if isinstance(self.kv_mgr.request_status, PPConsensusStore):
            return self.kv_mgr._failed_by_requested_abort_pp(self.bootstrap_room)
        with self.kv_mgr.failure_lock:
            reason = self.kv_mgr.failure_records.get(self.bootstrap_room)
        return is_abort_failure_reason(reason)

    def abort(self):
        if self.kv_mgr.deferred_bootstrap is not None and not self._owns_bootstrap_room:
            return
        # A landed transfer stays Success. A nonzero count means a chunk can still
        # fail; with deferred allocation the entry itself means the worker is still
        # cleaning up and poll() reports Transferring, so the request fails here
        # while decode keeps the Success the worker sent.
        outstanding = self.kv_mgr._staging_outstanding
        if (
            self.kv_mgr.request_status.get(self.bootstrap_room) == KVPoll.Success
            and outstanding.get(self.bootstrap_room, 0) == 0
            and not (
                self.kv_mgr.defer_decode_allocation
                and self.bootstrap_room in outstanding
            )
        ):
            return
        self.kv_mgr.record_failure(self.bootstrap_room, ABORT_REASON_REQUEST)
        self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
        if self.kv_mgr.deferred_bootstrap is None:
            # clear() drops the decode targets without telling decode, which would
            # then hold its preallocated KV until the client gives up.
            self.kv_mgr.send_kv_status_message(
                targets=self.kv_mgr._room_notify_targets(self.bootstrap_room),
                bootstrap_room=self.bootstrap_room,
                status=KVPoll.Failed,
                failure_reason="Aborted by AbortReq.",
            )
        self.conclude_state = KVPoll.Failed
        # Some abort paths release the request without ever clearing the
        # sender: retire its sends here, or the record outlives the room.
        with self.kv_mgr._status_lock:
            self._retire_sends()
        self.trace_ctx.abort(abort_info={"reason": "Aborted"})
        self.trace_ctx.trace_req_finish()


class CommonKVReceiver(BaseKVReceiver):
    # Set by init() from the /route answer.
    prefill_info: Optional[PrefillServerInfo] = None
    _prefill_wait_start: Optional[float] = None
    _owns_bootstrap_room: bool = True
    # generation of the bound rows (written only by _setup_bootstrap_infos);
    # send_metadata's arguments, for _rebind
    _prefill_generation: Optional[int] = None
    _sent_metadata: Optional[Dict] = None

    _ctx = zmq.Context()
    _ctx.set(zmq.MAX_SOCKETS, envs.SGLANG_DISAGGREGATION_ZMQ_MAX_SOCKETS.get())
    _socket_cache = {}
    _socket_locks = {}
    _global_lock = threading.Lock()
    _send_cancelled: bool = False
    bootstrap_infos: Optional[List[dict]] = None

    def __init__(
        self,
        mgr: CommonKVManager,
        bootstrap_addr: str,
        bootstrap_room: Optional[int] = None,
    ):
        self.bootstrap_room = bootstrap_room
        self.bootstrap_addr = bootstrap_addr
        self.kv_mgr = mgr
        # Serializes the rebootstrap error callback with poll() and clear().
        self._lifecycle_lock = threading.RLock()
        self.conclude_state: Optional[KVPoll] = None
        self.require_staging: bool = False
        # Filled by send_metadata; staging cleanup can run before it under overlap.
        self.chunk_staging_infos: List[Tuple[int, int, int, int, int]] = []
        self.init_time: Optional[float] = None
        self._prefill_wait_start: Optional[float] = None
        self.abort_notified: bool = False
        self._send_cancelled: bool = False
        self._abort_generation: Optional[int] = None
        self._connection_pool_entries: Dict[str, List[Dict]] = {}
        self._owns_bootstrap_room = not (
            mgr.defer_decode_allocation and bootstrap_room in mgr.request_status
        )
        if not self._owns_bootstrap_room:
            mgr.record_failure(bootstrap_room, "Duplicate decode bootstrap room")
            mgr.update_status(bootstrap_room, KVPoll.Failed)
            self.conclude_state = KVPoll.Failed
            return
        self.kv_mgr.addr_to_rooms_tracker[self.bootstrap_addr].add(self.bootstrap_room)
        self.kv_mgr.prefill_response_tracker.setdefault(self.bootstrap_room, set())
        self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Bootstrapping)

    def init(self, prefill_dp_rank: int):
        if self.conclude_state == KVPoll.Failed:
            return
        if self.bootstrap_addr not in self.kv_mgr.prefill_info_table:
            self.kv_mgr.record_failure(
                self.bootstrap_room,
                f"Prefill server with bootstrap_addr: {self.bootstrap_addr} is healthy before, but now it is down. Request (bootstrap_room: {self.bootstrap_room}) has been marked as failed.",
            )
            self.conclude_state = KVPoll.Failed
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
            return

        # Read pre-computed rank mapping from prefill_info (computed in try_ensure_parallel_info)
        self.prefill_info = self.kv_mgr.prefill_info_table[self.bootstrap_addr]
        info = self.prefill_info
        policy = get_disagg().disaggregation_decode_allocation_policy
        reason = None
        if info.decode_allocation_policy != policy:
            reason = (
                "Disaggregation decode allocation policy mismatch: "
                f"prefill={info.decode_allocation_policy}, decode={policy}. "
                "Set --disaggregation-decode-allocation-policy identically on both roles."
            )
        elif self.kv_mgr.defer_decode_allocation and info.attn_cp_size != 1:
            reason = f"{policy} requires peer attention CP1"
        elif policy == "just_in_time" and info.attn_tp_size != 1:
            # Each prefill attention TP rank would pace readiness on its own.
            reason = "just_in_time requires peer attention TP1"
        elif (
            self.kv_mgr.defer_decode_allocation
            and info.required_prefill_response_num
            != (len(info.target_tp_ranks) * len(info.target_pp_ranks))
        ):
            # A recompute reuses the room only after every registered rank concludes.
            reason = (
                f"{policy} requires decode attention TP of at least the "
                "prefill attention TP for MLA models"
            )
        if reason is None:
            try:
                self.kv_mgr.validate_prefill_aux_buffers(info.aux_item_lens)
            except ValueError as exc:
                reason = str(exc)
        if reason is not None:
            self.kv_mgr.record_failure(self.bootstrap_room, reason)
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
            self.conclude_state = KVPoll.Failed
            return
        self.target_tp_rank = self.prefill_info.target_tp_rank
        self.target_tp_ranks = self.prefill_info.target_tp_ranks
        self.target_cp_ranks = self.prefill_info.target_cp_ranks
        self.target_pp_ranks = self.prefill_info.target_pp_ranks
        self.required_dst_info_num = self.prefill_info.required_dst_info_num
        self.required_prefill_response_num = (
            self.prefill_info.required_prefill_response_num
        )

        self.kv_mgr.required_prefill_response_num_table[self.bootstrap_room] = (
            self.required_prefill_response_num
        )

        if self.kv_mgr.enable_staging:
            self.require_staging = (
                self.prefill_info.attn_tp_size != 0
                and self.prefill_info.attn_tp_size != self.kv_mgr.attn_tp_size
            )

        self.prefill_dp_rank = prefill_dp_rank
        self._setup_bootstrap_infos()
        if self.conclude_state == KVPoll.Failed:
            return
        if policy == "early":
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.WaitingForInput)
            return
        self._prefill_wait_start = time.time()
        try:
            for info in self.bootstrap_infos:
                sock, lock = self._connect_to_bootstrap_server(info)
                with lock:
                    sock.send_multipart(
                        self.encode_to_prefill(
                            Bootstrap(
                                room=self.bootstrap_room,
                                host=self.kv_mgr.local_ip,
                                port=self.kv_mgr.rank_port,
                                required_dst_info_num=self.required_dst_info_num,
                            )
                        )
                    )
        except zmq.ZMQError:
            self.abort()

    def _dropped_aux_row(self) -> bool:
        rooms = self.kv_mgr._dropped_aux_rooms
        return rooms is not None and self.bootstrap_room in rooms

    def poll(self) -> KVPoll:
        with self._lifecycle_lock:
            return self._poll()

    def _poll(self) -> KVPoll:
        if self.conclude_state is not None:
            if self.conclude_state == KVPoll.Success and self._dropped_aux_row():
                self.conclude_state = KVPoll.Failed
            return self.conclude_state
        status = self.kv_mgr.check_status(self.bootstrap_room)
        if (
            # Bootstrapping: under prefill_complete the room waits there for its prefill
            status in (KVPoll.WaitingForInput, KVPoll.Bootstrapping)
            and self._prefill_generation is not None
            and self._prefill_generation != self.prefill_info.generation
        ):
            self._rebind()
            status = self.kv_mgr.check_status(self.bootstrap_room)
        if status == KVPoll.Success and self._dropped_aux_row():
            status = KVPoll.Failed
        if status in (KVPoll.Success, KVPoll.Failed):
            self.conclude_state = status
        elif status == KVPoll.Bootstrapping and self._prefill_wait_start is not None:
            if time.time() - self._prefill_wait_start >= self.kv_mgr.waiting_timeout:
                self.abort()
                self.kv_mgr.record_failure(
                    self.bootstrap_room, "Timed out waiting for prefill completion"
                )
                return KVPoll.Failed
        elif status == KVPoll.WaitingForInput:
            # Observe readiness before evaluating the old compute deadline.
            # Publishing metadata restarts the timeout for the transfer itself.
            if self._prefill_wait_start is not None:
                self._prefill_wait_start = None
                self.init_time = time.time()
            timeout = self._check_waiting_timeout()
            if timeout is not None:
                return timeout
        return status

    def _rebind(self) -> None:
        """Bind the room to the prefill ranks registered now and send them its metadata
        again (an engine leaves the prefill role only when idle: the new ranks wait)."""
        self.init(self.prefill_dp_rank)
        if self._sent_metadata is not None and self.conclude_state != KVPoll.Failed:
            self.send_metadata(**self._sent_metadata)

    def _setup_bootstrap_infos(self):
        all_bootstrap_infos = []
        # NOTE: key distinguished by bootstrap_addr, prefill_dp_rank, prefill_cp_rank, and target_tp_rank
        # CP-TP sharing + layer split: prefill CP rank c registers as
        # (cp=c, tp=c), so pair the TP rank with the CP rank here.
        _pinfo = getattr(self, "prefill_info", None)
        cp_paired_tp = bool(
            _pinfo is not None
            and _pinfo.enable_cp_tp_group_sharing
            and _pinfo.enable_dsa_cache_layer_split
        )
        for target_cp_rank in self.target_cp_ranks:
            key_tp_rank = target_cp_rank if cp_paired_tp else self.target_tp_rank
            bootstrap_key = f"{self.bootstrap_addr}_{self.prefill_dp_rank}_{target_cp_rank}_{key_tp_rank}"

            with self.kv_mgr.connection_lock:
                cached_bootstrap_infos = self.kv_mgr.connection_pool.get(bootstrap_key)

            if cached_bootstrap_infos is None:
                bootstrap_infos = []
                cp_tp_ranks = [target_cp_rank] if cp_paired_tp else self.target_tp_ranks
                for target_tp_rank in cp_tp_ranks:
                    # Enable higher PP ranks to be bootstrapped earlier to make PP PD requests bootstrap more robust
                    for target_pp_rank in reversed(self.target_pp_ranks):
                        bootstrap_info = self._get_bootstrap_info_from_server(
                            self.prefill_dp_rank,
                            target_cp_rank,
                            target_tp_rank,
                            target_pp_rank,
                        )
                        if bootstrap_info is not None:
                            if cp_paired_tp:
                                # Layer split: every CP rank owns a real layer
                                # shard, so every CP-paired connection must
                                # transfer KV; none is dummy.
                                bootstrap_info["is_dummy"] = False
                            elif self.kv_mgr.is_mla_backend:
                                # For MLA: target_tp_rank is the selected real rank, others are dummy ranks
                                bootstrap_info["is_dummy"] = not bool(
                                    target_tp_rank == self.target_tp_rank
                                    or self.target_tp_rank is None
                                )
                            else:
                                # For non-MLA: all target_tp_ranks are selected real ranks
                                bootstrap_info["is_dummy"] = False
                            logger.debug(
                                f"Fetched bootstrap info: {bootstrap_info} for DP {self.prefill_dp_rank} CP {target_cp_rank} TP {target_tp_rank} PP {target_pp_rank}"
                            )
                            bootstrap_infos.append(bootstrap_info)
                        else:
                            self.kv_mgr.record_failure(
                                self.bootstrap_room,
                                f"Could not fetch bootstrap info for: prefill_dp_rank: {self.prefill_dp_rank} prefill_cp_rank: {target_cp_rank} target_tp_rank: {target_tp_rank} and target_pp_rank {target_pp_rank}",
                            )
                            self.conclude_state = KVPoll.Failed
                            self.kv_mgr.update_status(
                                self.bootstrap_room, KVPoll.Failed
                            )
                            self.bootstrap_infos = None
                            self.invalidate_cached_bootstrap_infos()
                            return

                self.bootstrap_infos = bootstrap_infos
                self._connection_pool_entries[bootstrap_key] = self.bootstrap_infos

                # Register kv_args only once to prefill KVManager according to the info fetched
                # from the bootstrap server. Do this before caching in connection_pool so a failed
                # registration does not leave a stale entry that later requests would reuse.
                if not self._register_kv_args():
                    self.invalidate_cached_bootstrap_infos()
                    return

                with self.kv_mgr.connection_lock:
                    cached_bootstrap_infos = self.kv_mgr.connection_pool.setdefault(
                        bootstrap_key, self.bootstrap_infos
                    )

                if cached_bootstrap_infos is not self.bootstrap_infos:
                    self.bootstrap_infos = cached_bootstrap_infos
            else:
                self.bootstrap_infos = cached_bootstrap_infos

            self._connection_pool_entries[bootstrap_key] = self.bootstrap_infos

            assert len(self.bootstrap_infos) > 0
            all_bootstrap_infos.extend(self.bootstrap_infos)

        self.bootstrap_infos = all_bootstrap_infos
        # bound under the generation the rows were fetched at (the first is the oldest)
        self._prefill_generation = all_bootstrap_infos[0]["generation"]
        if self._prefill_generation != self.prefill_info.generation:
            # the ranks left during the setup: cache none of it, the next poll binds again
            self.invalidate_cached_bootstrap_infos()

    def invalidate_cached_bootstrap_infos(self) -> None:
        with self.kv_mgr.connection_lock:
            for bootstrap_key, bootstrap_infos in self._connection_pool_entries.items():
                if self.kv_mgr.connection_pool.get(bootstrap_key) is bootstrap_infos:
                    del self.kv_mgr.connection_pool[bootstrap_key]
            self._connection_pool_entries.clear()

    def _get_bootstrap_info_from_server(
        self, prefill_dp_rank, prefill_cp_rank, target_tp_rank, target_pp_rank
    ):
        """Fetch the bootstrap info from the bootstrap server."""
        try:
            url = f"http://{self.bootstrap_addr}/route?prefill_dp_rank={prefill_dp_rank}&prefill_cp_rank={prefill_cp_rank}&target_tp_rank={target_tp_rank}&target_pp_rank={target_pp_rank}"
            response = _get_bootstrap_session(self.bootstrap_addr).get(url, timeout=5)
            if response.status_code == 200:
                self.kv_mgr._note_prefill_generation(
                    self.bootstrap_addr, response.headers
                )
                bootstrap_info = response.json()
                if (
                    bootstrap_info.get("watermark_policy")
                    != self.kv_mgr.kv_args.watermark_policy
                ):
                    logger.error(
                        "Watermark policy mismatch with prefill %s",
                        self.bootstrap_addr,
                    )
                    return None
                bootstrap_info["pp_rank"] = int(target_pp_rank)
                bootstrap_info["generation"] = _prefill_generation_of(response.headers)
                return bootstrap_info
            else:
                logger.error(
                    f"Failed to get prefill server info: {response.status_code}, {response.text}"
                )
                return None
        except Exception as e:
            logger.error(f"Error fetching prefill info from bootstrap: {e}")
            return None

    @staticmethod
    def query_prefill_dp_ranks(
        bootstrap_addr: str, bootstrap_rooms: List[int]
    ) -> Dict[str, int]:
        """Batch query prefill dp_ranks for given bootstrap_rooms."""
        try:
            url = f"http://{bootstrap_addr}/query_dp_ranks"
            response = _get_bootstrap_session(bootstrap_addr).post(
                url,
                json={"bootstrap_rooms": bootstrap_rooms},
                timeout=5,
            )
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(
                    f"Failed to query dp_ranks: {response.status_code}, {response.text}"
                )
                return {}
        except Exception as e:
            logger.error(f"Error querying dp_ranks from bootstrap: {e}")
            return {}

    @classmethod
    def _connect(cls, endpoint: str, is_ipv6: bool = False):
        with cls._global_lock:
            if endpoint not in cls._socket_cache:
                sock = cls._ctx.socket(zmq.PUSH)
                if is_ipv6:
                    sock.setsockopt(zmq.IPV6, 1)
                sock.setsockopt(zmq.LINGER, 0)
                # Bound send so a dead peer cannot block the scheduler forever.
                sock.setsockopt(
                    zmq.SNDTIMEO,
                    envs.SGLANG_DISAGGREGATION_ZMQ_SEND_TIMEOUT.get() * 1000,
                )
                sock.connect(endpoint)
                cls._socket_cache[endpoint] = sock
                cls._socket_locks[endpoint] = threading.Lock()
            return cls._socket_cache[endpoint], cls._socket_locks[endpoint]

    @classmethod
    def disconnect_endpoint(cls, endpoint: str):
        with cls._global_lock:
            sock = cls._socket_cache.pop(endpoint, None)
            lock = cls._socket_locks.pop(endpoint, None)
        if sock:
            if lock:
                with lock:
                    sock.close()
            else:
                sock.close()
            logger.debug(f"Disconnected stale ZMQ PUSH socket (receiver): {endpoint}")

    @classmethod
    def close_all_sockets(cls):
        """Close all cached PUSH sockets on role switch, keeping ``_ctx`` reusable."""
        with cls._global_lock:
            entries = list(cls._socket_cache.items())
            locks = cls._socket_locks.copy()
            cls._socket_cache.clear()
            cls._socket_locks.clear()

        # Close outside _global_lock: _connect drops it before the per-endpoint lock.
        for endpoint, sock in entries:
            lock = locks.get(endpoint)
            try:
                if lock:
                    with lock:
                        sock.close(linger=0)
                else:
                    sock.close(linger=0)
            except Exception:
                logger.exception(
                    f"Failed to close ZMQ PUSH socket (receiver): {endpoint}"
                )
        if entries:
            logger.debug(f"Closed {len(entries)} receiver ZMQ PUSH socket(s)")

    @property
    def wire_version(self) -> WireVersion:
        """The version negotiated with this receiver's prefill on /route."""
        info = self.prefill_info
        if info is None or info.header_ver is None:
            return LEGACY_WIRE
        return WireVersion(header_ver=info.header_ver, transport_ver=info.transport_ver)

    def encode_to_prefill(self, body) -> List[bytes]:
        return self.kv_mgr.encode_shared(body, version=self.wire_version)

    @classmethod
    def _connect_to_bootstrap_server(cls, bootstrap_info: dict):
        ip_address = bootstrap_info["rank_ip"]
        port = bootstrap_info["rank_port"]
        na = NetworkAddress(ip_address, port)
        sock, lock = cls._connect(na.to_tcp(), is_ipv6=na.is_ipv6)
        return sock, lock

    def _register_kv_args(self) -> bool:
        if self.bootstrap_infos is None:
            return False
        if not self.bootstrap_infos:
            return True

        message = self.kv_mgr.build_registration_frames(version=self.wire_version)
        for bootstrap_info in self.bootstrap_infos:
            if not self._send_bootstrap_message(
                bootstrap_info=bootstrap_info,
                message=message,
                operation="_register_kv_args",
            ):
                return False
        return True

    def _is_send_cancelled(self) -> bool:
        return (
            self._send_cancelled
            or self.conclude_state == KVPoll.Failed
            or not self._owns_bootstrap_room
        )

    def _record_async_failure(self, reason: str) -> None:
        with self._lifecycle_lock:
            if self._owns_bootstrap_room and not self._send_cancelled:
                self.kv_mgr.record_failure(self.bootstrap_room, reason)
                self.conclude_state = KVPoll.Failed
                self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)

    def _send_bootstrap_message(
        self,
        *,
        bootstrap_info: dict,
        message: List[bytes],
        operation: Literal["_register_kv_args", "send_metadata"],
    ) -> bool:
        try:
            sock, lock = self._connect_to_bootstrap_server(bootstrap_info)
            with lock:
                if operation == "send_metadata" and self._is_send_cancelled():
                    return False
                sock.send_multipart(message)
        except zmq.ZMQError:
            if operation == "send_metadata":
                self.invalidate_cached_bootstrap_infos()
            self._record_async_failure(
                f"{operation} to prefill {bootstrap_info.get('rank_ip')}:{bootstrap_info.get('rank_port')} failed"
            )
            return False
        return True

    def send_metadata(
        self,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        decode_prefix_len: Optional[int] = None,
        destination: KVTransferDestination = KVTransferDestination.DEVICE,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        *,
        timeout_started: bool = False,
    ):
        if self._is_send_cancelled():
            return
        if self.bootstrap_infos is None:
            self.kv_mgr.record_failure(
                self.bootstrap_room,
                f"Could not fetch prefill parallel info from bootstrap_addr: {self.bootstrap_addr}",
            )
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
            return
        if destination != KVTransferDestination.DEVICE:
            raise NotImplementedError("Host KV destinations are not supported")

        self._sent_metadata = dict(
            kv_indices=kv_indices,
            aux_index=aux_index,
            state_indices=state_indices,
            decode_prefix_len=decode_prefix_len,
            destination=destination,
            device_kv_indices=device_kv_indices,
        )
        self.chunk_staging_infos = []
        if (
            self.kv_mgr.enable_staging
            and self.kv_mgr._staging_ctx.allocator is not None
        ):
            self.kv_mgr.register_staging_room_bootstrap(
                self.bootstrap_room, self.bootstrap_infos, self
            )

        for bootstrap_info in self.bootstrap_infos:
            if self._is_send_cancelled():
                return
            message = self.kv_mgr.build_transfer_frames(
                version=self.wire_version,
                bootstrap_room=self.bootstrap_room,
                required_dst_info_num=self.required_dst_info_num,
                kv_indices=kv_indices,
                aux_index=aux_index,
                state_indices=state_indices,
                decode_prefix_len=decode_prefix_len,
                is_dummy=bootstrap_info["is_dummy"],
                device_kv_indices=device_kv_indices,
            )
            if not self._send_bootstrap_message(
                bootstrap_info=bootstrap_info,
                message=message,
                operation="send_metadata",
            ):
                return

        if not timeout_started:
            self.init_time = time.time()

    def _check_waiting_timeout(self) -> Optional[KVPoll]:
        if self.init_time is None:
            return None
        elapsed = time.time() - self.init_time
        if elapsed < self.kv_mgr.waiting_timeout:
            return None
        logger.warning_once(
            "Some requests fail to receive KV Cache transfer done signal after bootstrapping. "
            "If a greater mean TTFT is acceptable, you can 'export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600' (10 minutes) to relax the timeout condition. "
        )
        self.kv_mgr.record_failure(
            self.bootstrap_room,
            f"Request {self.bootstrap_room} timed out after {elapsed:.1f}s "
            f"in KVPoll.WaitingForInput",
        )
        self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
        self.conclude_state = KVPoll.Failed
        self.invalidate_cached_bootstrap_infos()
        if not self.abort_notified and self.bootstrap_infos is not None:
            self._send_abort_notification()
            self.abort_notified = True
        return KVPoll.Failed

    def clear(self) -> None:
        with self._lifecycle_lock:
            self._clear()

    def _clear(self) -> None:
        if not self._owns_bootstrap_room:
            return
        self._send_cancelled = True
        if (
            self.kv_mgr.defer_decode_allocation
            and self.kv_mgr.request_status.get(self.bootstrap_room) != KVPoll.Success
            and not self.abort_notified
            and self.bootstrap_infos is not None
        ):
            # Preserve the recorded root cause; this is cleanup, not a new abort.
            self._send_abort_notification()
            self.abort_notified = True
        if self.conclude_state is None:
            status = self.kv_mgr.request_status.get(self.bootstrap_room)
            self.conclude_state = (
                status if status in (KVPoll.Success, KVPoll.Failed) else KVPoll.Failed
            )
        with self.kv_mgr._status_lock:
            self.kv_mgr.request_status.pop(self.bootstrap_room, None)
            self.kv_mgr.pop_success_time(self.bootstrap_room)
            if self.kv_mgr._dropped_aux_rooms is not None:
                self.kv_mgr._dropped_aux_rooms.discard(self.bootstrap_room)
        self.kv_mgr.required_prefill_response_num_table.pop(self.bootstrap_room, None)
        self.kv_mgr.prefill_response_tracker.pop(self.bootstrap_room, None)
        self.kv_mgr.addr_to_rooms_tracker[self.bootstrap_addr].discard(
            self.bootstrap_room
        )
        self._sent_metadata = None  # the KV indices: the room is not bound again
        if self.kv_mgr.defer_decode_allocation:
            self._owns_bootstrap_room = False

    def failure_exception(self):
        self.conclude_state = KVPoll.Failed
        self.clear()
        with self.kv_mgr.failure_lock:
            failure_reason = self.kv_mgr.failure_records.pop(self.bootstrap_room, None)
        raise KVTransferError(
            self.bootstrap_room,
            failure_reason or "Failed due to an unknown reason from another rank",
            is_from_another_rank=failure_reason is None,
        )

    def abort(self):
        if not self._owns_bootstrap_room:
            self.conclude_state = KVPoll.Failed
            return
        if self.conclude_state != KVPoll.Failed:
            self.kv_mgr.record_failure(self.bootstrap_room, "Aborted by AbortReq.")
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
            self.conclude_state = KVPoll.Failed
        self.ensure_abort_notified()

    def ensure_abort_notified(self, *, force_arm: bool = False) -> None:
        """Notify the prefill ranks (and arm drain-ack accounting) exactly once.
        Unlike abort(), does not overwrite the recorded root cause -- callable
        for an already-Failed room whose failure decode did not initiate."""
        if not self.abort_notified and self.bootstrap_infos is not None:
            self._send_abort_notification(force_arm=force_arm)
            self.abort_notified = True

    def _send_abort_notification(self, *, force_arm: bool = False):
        self._send_cancelled = True
        # Both abort() and the waiting timeout reach here. Once metadata is
        # published (init_time set) prefill may be writing, so arm the ACK
        # tracker before the ABORT goes out and an immediate ACK can land.
        # Prealloc-queue receivers (init_time None) never enter the
        # deferred-release flow that would clean the tracker up, so they stay
        # unarmed -- except on a partial publish, where init_time is still None
        # but earlier ranks already hold destinations; those callers defer and
        # pass force_arm.
        if self.kv_mgr.enable_deferred_decode_kv_release and (
            force_arm or self.init_time is not None
        ):
            self._abort_generation = self.kv_mgr.register_deferred_abort_room(
                self.bootstrap_room
            )
        for bootstrap_info in self.bootstrap_infos:
            # Best-effort notification to prefill side that this request was aborted.
            try:
                sock, lock = self._connect_to_bootstrap_server(bootstrap_info)
                with lock:
                    sock.send_multipart(
                        self.encode_to_prefill(
                            AbortNotification(
                                room=self.bootstrap_room,
                                decode_ip=self.kv_mgr.local_ip,
                                decode_port=self.kv_mgr.rank_port,
                                generation=self._abort_generation,
                            )
                        )
                    )
                logger.debug(
                    f"Sent abort notification for room {self.bootstrap_room} "
                    f"to {bootstrap_info.get('rank_ip', 'unknown')}:{bootstrap_info.get('rank_port', 'unknown')}"
                )
            except Exception as e:
                logger.debug(
                    f"Failed to send abort notification for room {self.bootstrap_room}: {e}"
                )


class CommonKVBootstrapServer(BaseKVBootstrapServer):
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.app = web.Application()
        self.store = dict()
        self.lock = asyncio.Lock()
        # The event loop only keeps weak references to tasks, so a long-lived
        # task needs a strong reference to survive garbage collection.
        self._background_tasks: Set[asyncio.Task] = set()
        self._setup_routes()
        self.pp_size = None
        self.attn_tp_size = None
        self.attn_cp_size = None
        self.dp_size = None
        self.page_size = None
        self.kv_cache_dtype: Optional[str] = None
        self.transfer_backend: Optional[str] = None
        self.header_vers: Optional[list] = None
        self.transport_vers: Optional[list] = None
        self.kv_layout: Optional[str] = None
        self.dsv41_spec_layout: Optional[dict] = None
        self.spec_kv_layout: Optional[dict] = None
        self.watermark_policy: Optional[str] = None
        self.state_wire_by_stage: Dict[int, Optional[list]] = {}
        self.aux_item_lens: Optional[List[int]] = None
        self.follow_bootstrap_room: Optional[bool] = None
        self.enable_dsa_cache_layer_split: Optional[bool] = None
        self.enable_cp_tp_group_sharing: Optional[bool] = None
        self.enable_kv_cache_sharding: Optional[bool] = None
        self.stores_to_linker: Optional[bool] = None
        self.prefill_http_port: Optional[int] = None
        self.decode_allocation_policy = "early"
        self.prefill_port_table: Dict[
            int, Dict[int, Dict[int, Dict[int, PrefillRankInfo]]]
        ] = {}
        self.room_to_dp_rank: Dict[int, Dict[str, Union[int, float]]] = {}
        self._registered_count = 0
        # how often the prefill ranks registered here left; every 200 reply carries it
        self._generation = 0
        self.entry_cleanup_interval = (
            envs.SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL.get()
        )

        # Start bootstrap server
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._runner: Optional[web.AppRunner] = None
        self.thread = threading.Thread(target=self._run_server, daemon=True)
        self.run()

    def run(self):
        self.thread.start()

    def _is_ready(self) -> bool:
        if (
            self.attn_tp_size is None
            or self.attn_cp_size is None
            or self.pp_size is None
            or self.dp_size is None
        ):
            return False
        if self.enable_cp_tp_group_sharing:
            # CP ranks register with their CP rank as the TP rank, so one
            # registration per TP rank covers every CP rank (not tp*cp).
            tp_span = max(self.attn_tp_size, self.attn_cp_size)
        else:
            tp_span = self.attn_cp_size * self.attn_tp_size
        expected = self.dp_size * tp_span * self.pp_size
        logger.debug(
            f"Expected {expected} prefill servers to be registered, {self._registered_count} registered so far"
        )
        return self._registered_count >= expected

    def _setup_routes(self):
        self.app.router.add_route("*", "/route", self._handle_route)
        self.app.router.add_post("/register_dp_rank", self._handle_register_dp_rank)
        self.app.router.add_post("/query_dp_ranks", self._handle_query_dp_ranks)
        self.app.router.add_get("/health", self._handle_health_check)

    def _generation_header(self) -> Dict[str, str]:
        return {PREFILL_GENERATION_HEADER: str(self._generation)}

    async def _handle_health_check(self, request):
        return web.Response(text="OK", status=200, headers=self._generation_header())

    async def _handle_route_delete(self, request: web.Request):
        """The engine stops being a prefill engine (a role switch; this server stays up). Its ranks' KV managers
        are torn down: their rows are endpoints that are gone, and when it is a prefill engine again the new KV
        managers have other endpoints and none of the decode engines' registrations. Without this a decode engine
        that had fetched the rows keeps sending to the old endpoints and its requests hang (seen with two engines
        a role: a prefill engine that became a decode engine and came back)."""
        generation = _prefill_generation_of(request.headers)
        if generation is None:
            return web.Response(
                text=f"Missing or invalid {PREFILL_GENERATION_HEADER}", status=400
            )
        async with self.lock:
            # the caller's generation only: a late DELETE must not clear the next one
            if generation == self._generation and self._registered_count:
                self.prefill_port_table.clear()
                self._registered_count = 0  # a fetch waits again until every rank of the next prefill stint is here
                self._generation += 1
        return web.Response(text="OK", status=200, headers=self._generation_header())

    async def _handle_route(self, request: web.Request):
        method = request.method
        if method == "PUT":
            return await self._handle_route_put(request)
        elif method == "GET":
            return await self._handle_route_get(request)
        elif method == "DELETE":
            return await self._handle_route_delete(request)
        else:
            return web.Response(
                text="Method not allowed", status=405, content_type="application/json"
            )

    def _state_wire(self) -> Optional[list]:
        """The state entries every pipeline stage registers alike, if so."""
        wires = list(self.state_wire_by_stage.values())
        if wires and all(w == wires[0] for w in wires):
            return wires[0]
        return None

    def _state_wires(self) -> Optional[list]:
        """Each stage's state entries, by stage, when the stages differ; None
        when no stage registers any."""
        if not any(self.state_wire_by_stage.values()) or self._state_wire() is not None:
            return None
        return [
            self.state_wire_by_stage.get(stage)
            for stage in range(max(self.state_wire_by_stage) + 1)
        ]

    async def _handle_route_put(self, request: web.Request):
        data = await request.json()
        attn_tp_size = data["attn_tp_size"]
        attn_tp_rank = data["attn_tp_rank"]
        attn_cp_size = data["attn_cp_size"]
        attn_cp_rank = data["attn_cp_rank"]
        attn_dp_size = data["attn_dp_size"]
        attn_dp_rank = data["attn_dp_rank"]
        pp_size = data["pp_size"]
        pp_rank = data["pp_rank"]
        system_dp_size = data["system_dp_size"]
        system_dp_rank = data["system_dp_rank"]
        rank_ip = data["rank_ip"]
        rank_port = int(data["rank_port"])
        page_size = int(data["page_size"])
        kv_cache_dtype = data["kv_cache_dtype"]
        kv_layout = data.get("kv_layout")
        prefill_http_port = data.get("prefill_http_port")
        dsv41_spec_layout = data.get("dsv41_spec_layout")
        spec_kv_layout = data.get("spec_kv_layout")
        aux_item_lens = data.get("aux_item_lens")
        if aux_item_lens is not None:
            aux_item_lens = [int(x) for x in aux_item_lens]
        transfer_backend = data.get("transfer_backend")
        header_vers = data.get("header_vers")
        transport_vers = data.get("transport_vers")

        if self._registered_count and (
            self.transfer_backend,
            self.header_vers,
            self.transport_vers,
        ) != (transfer_backend, header_vers, transport_vers):
            return web.Response(
                text="Transfer backend or PD versions differ across prefill ranks",
                status=400,
            )
        if self._registered_count and self.dsv41_spec_layout != dsv41_spec_layout:
            return web.Response(
                text="DeepSeek-V4.1 DSpark PD layout differs across prefill ranks",
                status=400,
            )
        if (
            self.spec_kv_layout is not None
            and spec_kv_layout is not None
            and self.spec_kv_layout != spec_kv_layout
        ):
            return web.Response(
                text="Speculative KV layout differs across prefill ranks", status=400
            )
        policy = data.get("decode_allocation_policy", "early")
        if self._registered_count and self.decode_allocation_policy != policy:
            return web.Response(
                text="Inconsistent prefill allocation policies", status=400
            )
        watermark_policy = data.get("watermark_policy")
        if self._registered_count and self.watermark_policy != watermark_policy:
            return web.Response(
                text="Watermark policies differ across prefill ranks", status=400
            )
        if self._registered_count and self.aux_item_lens != aux_item_lens:
            return web.Response(
                text="Disaggregation metadata buffer layout differs across prefill ranks",
                status=400,
            )
        rank_state_wire = data.get("state_wire")
        if (
            pp_rank in self.state_wire_by_stage
            and self.state_wire_by_stage[pp_rank] != rank_state_wire
        ):
            return web.Response(
                text="PD state entries differ across the ranks of one pipeline stage",
                status=400,
            )
        self.transfer_backend = transfer_backend
        self.header_vers = header_vers
        self.transport_vers = transport_vers
        self.dsv41_spec_layout = dsv41_spec_layout
        if self.spec_kv_layout is None:
            self.spec_kv_layout = spec_kv_layout
        self.decode_allocation_policy = policy
        self.watermark_policy = watermark_policy
        self.aux_item_lens = aux_item_lens
        self.state_wire_by_stage[pp_rank] = rank_state_wire

        if self.attn_tp_size is None:
            self.attn_tp_size = attn_tp_size

        if self.attn_cp_size is None:
            self.attn_cp_size = attn_cp_size

        if self.dp_size is None:
            self.dp_size = attn_dp_size if system_dp_size == 1 else system_dp_size

        if self.pp_size is None:
            self.pp_size = pp_size

        if self.page_size is None and page_size is not None:
            self.page_size = page_size

        if self.kv_cache_dtype is None and kv_cache_dtype is not None:
            self.kv_cache_dtype = kv_cache_dtype

        if self.kv_layout is None and kv_layout is not None:
            self.kv_layout = kv_layout

        if self.prefill_http_port is None and prefill_http_port is not None:
            self.prefill_http_port = int(prefill_http_port)

        if self.follow_bootstrap_room is None:
            load_balance_method = data.get(
                "load_balance_method", "follow_bootstrap_room"
            )
            self.follow_bootstrap_room = load_balance_method == "follow_bootstrap_room"

        if self.enable_dsa_cache_layer_split is None:
            self.enable_dsa_cache_layer_split = bool(
                data.get("enable_dsa_cache_layer_split", False)
            )

        if self.enable_cp_tp_group_sharing is None:
            self.enable_cp_tp_group_sharing = bool(
                data.get("enable_cp_tp_group_sharing", False)
            )

        if self.enable_kv_cache_sharding is None:
            self.enable_kv_cache_sharding = bool(
                data.get("enable_kv_cache_sharding", False)
            )

        if self.stores_to_linker is None:
            self.stores_to_linker = bool(data.get("stores_to_linker", False))

        if system_dp_size == 1:
            dp_group = attn_dp_rank
        else:
            dp_group = system_dp_rank

        # Add lock to make sure thread-safe
        async with self.lock:
            dp_group_table = self.prefill_port_table.setdefault(dp_group, {})
            cp_group_table = dp_group_table.setdefault(attn_cp_rank, {})
            tp_group_table = cp_group_table.setdefault(attn_tp_rank, {})

            if pp_rank not in tp_group_table:
                self._registered_count += 1
            tp_group_table[pp_rank] = PrefillRankInfo(
                rank_ip=rank_ip,
                rank_port=rank_port,
            )

        if self.enable_cp_tp_group_sharing:
            # CP ranks register with their CP rank as the TP rank, so one
            # registration per TP rank covers every CP rank (not tp*cp).
            tp_span = max(self.attn_tp_size, self.attn_cp_size)
        else:
            tp_span = self.attn_cp_size * self.attn_tp_size
        expected = self.dp_size * tp_span * self.pp_size
        logger.debug(
            f"Register prefill bootstrap: DP{dp_group} CP{attn_cp_rank} TP{attn_tp_rank} PP{pp_rank} with rank_ip: {rank_ip} and rank_port: {rank_port}"
            f" ({self._registered_count}/{expected} registered)"
        )

        return web.Response(text="OK", status=200, headers=self._generation_header())

    async def _handle_route_get(self, request: web.Request):
        prefill_dp_rank = request.query.get("prefill_dp_rank")
        prefill_cp_rank = request.query.get("prefill_cp_rank")
        target_tp_rank = request.query.get("target_tp_rank")
        target_pp_rank = request.query.get("target_pp_rank")
        if (
            not prefill_dp_rank
            or not prefill_cp_rank
            or not target_tp_rank
            or not target_pp_rank
        ):
            return web.Response(text="Missing inputs for bootstrap server.", status=400)

        if (
            int(prefill_dp_rank) == -1
            and int(prefill_cp_rank) == -1
            and int(target_tp_rank) == -1
            and int(target_pp_rank) == -1
        ):
            if not self._is_ready():
                return web.Response(
                    text=f"Prefill server not fully registered yet"
                    f" ({self._registered_count} workers registered).",
                    status=503,
                )
            info = PrefillServerInfo(
                attn_tp_size=self.attn_tp_size,
                attn_cp_size=self.attn_cp_size,
                dp_size=self.dp_size,
                pp_size=self.pp_size,
                page_size=self.page_size,
                kv_cache_dtype=self.kv_cache_dtype,
                transfer_backend=self.transfer_backend,
                header_vers=self.header_vers,
                transport_vers=self.transport_vers,
                kv_layout=self.kv_layout,
                dsv41_spec_layout=self.dsv41_spec_layout,
                spec_kv_layout=self.spec_kv_layout,
                watermark_policy=self.watermark_policy,
                state_wire=self._state_wire(),
                state_wires=self._state_wires(),
                aux_item_lens=self.aux_item_lens,
                follow_bootstrap_room=(
                    self.follow_bootstrap_room
                    if self.follow_bootstrap_room is not None
                    else True
                ),
                enable_dsa_cache_layer_split=bool(self.enable_dsa_cache_layer_split),
                enable_cp_tp_group_sharing=bool(self.enable_cp_tp_group_sharing),
                enable_kv_cache_sharding=bool(self.enable_kv_cache_sharding),
                stores_to_linker=bool(self.stores_to_linker),
                prefill_http_port=self.prefill_http_port,
                decode_allocation_policy=self.decode_allocation_policy,
            )
            payload = dataclasses.asdict(info)
            if info.dsv41_spec_layout is None:
                payload.pop("dsv41_spec_layout")
            if info.spec_kv_layout is None:
                payload.pop("spec_kv_layout")
            if info.kv_layout is None:
                payload.pop("kv_layout")
            if info.transfer_backend is None:
                payload.pop("transfer_backend")
            if info.header_vers is None:
                payload.pop("header_vers")
            if info.transport_vers is None:
                payload.pop("transport_vers")
            # Decode fills in the negotiated pair, the generation; prefill sends neither.
            payload.pop("header_ver")
            payload.pop("transport_ver")
            payload.pop("generation")
            if info.watermark_policy is None:
                payload.pop("watermark_policy")
            # No state entries are stated as none, as a server that predates
            # them answers, so an older decode reads a dense prefill's answer.
            if not info.state_wire:
                payload.pop("state_wire")
            if not info.state_wires:
                payload.pop("state_wires")
            if info.aux_item_lens is None:
                payload.pop("aux_item_lens")
            return web.json_response(
                payload, status=200, headers=self._generation_header()
            )

        if not self._is_ready():
            return web.Response(
                text=f"Prefill server not fully registered yet"
                f" ({self._registered_count} workers registered).",
                status=503,
            )

        # Find corresponding prefill info
        try:
            async with self.lock:
                bootstrap_info = self.prefill_port_table[int(prefill_dp_rank)][
                    int(prefill_cp_rank)
                ][int(target_tp_rank)][int(target_pp_rank)]
                headers = self._generation_header()
        except KeyError:
            return web.Response(
                text=f"Bootstrap info not found for dp_rank={prefill_dp_rank} cp_rank={prefill_cp_rank} "
                f"tp_rank={target_tp_rank} pp_rank={target_pp_rank}",
                status=404,
            )

        payload = dataclasses.asdict(bootstrap_info)
        if self.watermark_policy is not None:
            payload["watermark_policy"] = self.watermark_policy
        return web.json_response(payload, status=200, headers=headers)

    async def _handle_register_dp_rank(self, request: web.Request):
        data = await request.json()
        bootstrap_room = int(data["bootstrap_room"])
        dp_rank = int(data["dp_rank"])
        async with self.lock:
            self.room_to_dp_rank[bootstrap_room] = {
                "dp_rank": dp_rank,
                "timestamp": time.time(),
            }
        logger.debug(f"Registered dp_rank={dp_rank} for {bootstrap_room=}")
        return web.Response(text="OK", status=200)

    async def _handle_query_dp_ranks(self, request: web.Request):
        data = await request.json()
        bootstrap_rooms = data["bootstrap_rooms"]
        result = {}
        async with self.lock:
            for room in bootstrap_rooms:
                room_int = int(room)
                if room_int in self.room_to_dp_rank:
                    result[str(room_int)] = self.room_to_dp_rank[room_int]["dp_rank"]
        return web.json_response(result, status=200)

    async def _cleanup_expired_entries(self):
        """Remove entries older than cleanup interval from room_to_dp_rank."""
        while True:
            await asyncio.sleep(self.entry_cleanup_interval)
            current_time = time.time()
            async with self.lock:
                expired_keys = [
                    key
                    for key, value in self.room_to_dp_rank.items()
                    if current_time - value["timestamp"] > self.entry_cleanup_interval
                ]
                for key in expired_keys:
                    del self.room_to_dp_rank[key]
            if expired_keys:
                logger.debug(
                    f"Cleaned up {len(expired_keys)} expired entries from room_to_dp_rank"
                )

    def _run_server(self):
        try:
            # Event Loop
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

            cleanup_task = self._loop.create_task(self._cleanup_expired_entries())
            self._background_tasks.add(cleanup_task)
            cleanup_task.add_done_callback(self._background_tasks.discard)

            access_log = None
            if logging.getLogger(__name__).getEffectiveLevel() <= logging.DEBUG:
                access_log = self.app.logger

            self._runner = web.AppRunner(self.app, access_log=access_log)
            self._loop.run_until_complete(self._runner.setup())

            site = web.TCPSite(
                self._runner,
                host=self.host,
                port=self.port,
                backlog=envs.SGLANG_DISAGGREGATION_BOOTSTRAP_LISTEN_BACKLOG.get(),
            )
            self._loop.run_until_complete(site.start())
            logger.info(
                f"CommonKVBootstrapServer started successfully on {self.host}:{self.port}"
            )
            self._loop.run_forever()
        except Exception as e:
            logger.error(f"Server error: {str(e)}", exc_info=True)
        finally:
            # Cleanup
            if self._loop is not None:
                if self._runner is not None:
                    self._loop.run_until_complete(self._runner.cleanup())
                self._loop.close()

    def close(self):
        """Shutdown"""
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            logger.info("Stopping server loop...")

        if self.thread.is_alive():
            self.thread.join(timeout=2)
            logger.info("Server thread stopped")

    def poll(self) -> KVPoll: ...
