from __future__ import annotations

import dataclasses
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec
import numpy as np
import numpy.typing as npt
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.header import has_wire_header
from sglang.srt.disaggregation.common.legacy import ABORT_TAG
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AckTarget,
    ChunkReady,
    Inbound,
    KvStatus,
    StagingReq,
    StagingRsp,
    Watermark,
    WireRegister,
    WireStagingRsp,
    WireTransfer,
    WireWatermark,
)
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.common.staging_handler import (
    STAGING_COPY_BUFFERS_ALIGNED_16_KEY,
    STAGING_WATERMARK_WAIT_S,
    StagingManagerMixin,
    handle_staging_rsp,
    handle_watermark_msg,
)
from sglang.srt.disaggregation.common.utils import (
    FastQueue,
    TransferKVChunk,
    build_dcp_token_transfer_plan,
    dcp_pack_windows,
    group_concurrent_contiguous,
    run_on_device,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    BufferKind,
    NixlBufferKey,
    copy_ranges,
    group_units,
)
from sglang.srt.disaggregation.nixl.intra_node_shm import (
    ShmExport,
    ShmMapping,
    ShmPeer,
    ShmTransfer,
    same_host,
)
from sglang.srt.disaggregation.nixl.peer_info import (
    KVArgsRegisterInfo,
    KVXferPreparedSegment,
    TransferInfo,
    normalize_kv_mem_kinds,
)
from sglang.srt.disaggregation.nixl.transport import (
    NixlHandle,
    NixlRemoteBuffers,
    NixlTransport,
    Registration,
    StridedRun,
)
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.disaggregation.nixl.wire import v1 as nixl_v1
from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Copy,
    Handle,
    Status,
)
from sglang.srt.disaggregation.utils import (
    align_window_tails,
    build_dsa_tail_transfer_blocks,
    build_transfer_entry_pairs,
    compute_mamba_state_slice_byte_blocks,
    draft_kv_ring_row_pairs,
    is_elided_entry,
    resolve_dcp_dst_entry_indices,
    slice_dsa_tail_dst_ptrs_for_pp,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_device,
    get_memory,
    get_parallel,
    get_platform,
    get_schedule,
)
from sglang.srt.server_args import ServerArgs

try:
    from nixl._bindings import (
        nixlBackendError,
        nixlCancelledError,
        nixlRemoteDisconnectError,
    )

    _NIXL_TRANSPORT_ERRORS = (
        nixlRemoteDisconnectError,
        nixlBackendError,
        nixlCancelledError,
    )
except ImportError:
    _NIXL_TRANSPORT_ERRORS = (RuntimeError,)

logger = logging.getLogger(__name__)

# Arbitrary; bounds how often an unreachable peer's dlists are rebuilt.
_PEER_RELOAD_MIN_INTERVAL_S = 1.0

# Whole, fixed-stride slots on the generic path; DSA_TAIL encodes ring segments.
_PREPARED_STATE_TYPES = frozenset(
    (
        StateType.MAMBA,
        StateType.SWA,
        StateType.DSA,
        StateType.QSA_PENDING,
        StateType.QSA_COMPRESSED,
        StateType.SWA_RING,
        StateType.DSV4_REQUEST_STATE,
        StateType.BLOCK_SCALE,
        StateType.BLOCK_SCALE_SWA,
        StateType.MINIMAX_INDEX_K,
        StateType.MINIMAX_DENSE_KV,
    )
)
# Flat per-entry layout on the generic path even on an MHA backend.
_FLAT_STATE_TYPES = frozenset(
    (
        StateType.MAMBA,
        StateType.DSA,
        StateType.QSA_PENDING,
        StateType.QSA_COMPRESSED,
        StateType.MINIMAX_INDEX_K,
        StateType.MINIMAX_DENSE_KV,
    )
)


def _nth(lists, index: int, default=()):
    return lists[index] if index < len(lists) else default


def _dcp_entry_copies(
    *,
    sources: Sequence[Tuple[BufferKey, int]],
    dst_keys: Sequence[BufferKey],
    token_bytes: Sequence[int],
    src_token_indices: npt.NDArray[np.int64],
    dst_token_indices: npt.NDArray[np.int64],
) -> List[Copy]:
    """Each (key, offset) source copied token by token over shared token groups."""
    units = group_units(
        *group_concurrent_contiguous(src_token_indices, dst_token_indices)
    )
    return [
        Copy(
            src=src,
            dst=dst,
            ranges=units * np.uint64(width)
            + np.array([src_offset, 0, 0], dtype=np.uint64),
        )
        for (src, src_offset), dst, width in zip(sources, dst_keys, token_bytes)
        if width
    ]


def _buffer_devices(
    *, keys: BufferKeys, kv_mem_kinds: Sequence[str], gpu_id: int
) -> Dict[BufferKey, int]:
    return dict(
        keys.pair(
            [-1 if kind == "DRAM" else gpu_id for kind in kv_mem_kinds],
            [-1] * len(keys.aux),
            [[gpu_id] * len(state) for state in keys.state],
        )
    )


def _state_slot_capacities(
    *, ptrs: List[int], data_lens: List[int], item_lens: List[int]
) -> Optional[List[int]]:
    # 0 for an elided or unregistered entry; None keeps the component generic.
    if not (len(ptrs) == len(data_lens) == len(item_lens)):
        return None
    capacities = []
    for ptr, data_len, item_len in zip(ptrs, data_lens, item_lens):
        if ptr == 0 or item_len == 0:
            capacities.append(0)
        elif data_len < item_len:
            return None
        else:
            capacities.append(data_len // item_len)
    return capacities


def _prepared_state_runs(*, entries, base: int):
    runs, offsets = [], []
    for key, stride, capacity in entries:
        offsets.append(base)
        runs.append(
            StridedRun(key=key, offset=0, length=stride, stride=stride, count=capacity)
        )
        base += capacity
    column = np.asarray(offsets, dtype=np.int32).reshape(-1, 1)
    column.flags.writeable = False
    return runs, column, base


def _prepared_state_selectors(*, indices, offsets, capacity: int):
    values = np.asarray(indices)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError("NIXL prepared state indices must be a 1-D integer sequence")
    if values.min() < 0 or values.max() >= capacity:
        raise ValueError(
            f"NIXL prepared state index outside the registered capacity {capacity}"
        )
    if values.dtype.kind == "u":
        values = values.astype(np.int64)
    # int32 in one pass: NIXL borrows such selectors without copying.
    return np.add(offsets, values, dtype=np.int32).ravel()


class _PreparedStateComponent(msgspec.Struct, frozen=True):
    src_offsets: npt.NDArray[np.int32]
    dst_offsets: npt.NDArray[np.int32]
    src_capacity: int
    dst_capacity: int


class _PreparedStatePlan(msgspec.Struct, frozen=True):
    components: Dict[int, _PreparedStateComponent]


class _SliceSrcGeometry(msgspec.Struct, frozen=True):
    num_groups: int
    num_ptr_pairs: int
    num_slots: int


class _SliceDstGeometry(msgspec.Struct, frozen=True):
    num_slots: int
    head_group_idx: int


# Names of the dlists NixlTransport keeps. A state layout lists only the
# components prepared for its peer, so this side keeps one per peer.
_KV_LAYOUT = "kv"
_KV_SLICE_LAYOUT = "kv_slice"
_KV_PACK_LAYOUT = "kv_pack"
_STATE_LAYOUT = "state"


def _state_src_layout(peer_name: str) -> str:
    return f"{_STATE_LAYOUT}:{peer_name}"


def _kv_segment_layout(*, start: int, end: int, mem_kind: str) -> str:
    return f"{_KV_LAYOUT}:{start}:{end}:{mem_kind}"


class PeerBuffers(msgspec.Struct, frozen=True):
    """A decode peer as imported from its registration: the transport's handle
    and the keys of its buffers."""

    remote: NixlRemoteBuffers
    keys: BufferKeys


# A decode stride that differs from the prefill's has no correct transfer path.
class _StateLayoutMismatch(ValueError):
    pass


# A post NIXL rejected. NIXL may already have writes of the request on the wire
# and does not wait for them, so the room must never be acked.
class _NixlPostError(RuntimeError):
    pass


class _NixlWritesTracked(RuntimeError):
    """Every write that could still be in flight has a worker-owned handle."""


def _raise_if_not_created(
    handles: List[NixlHandle], *, error_type: type, error_msg: str
) -> None:
    """Raise for a transfer NIXL could not create: what NIXL raised, or
    ``error_type(error_msg)`` when it returned no transfer."""
    for handle in handles:
        if handle.xfer is None:
            if handle.error is not None:
                raise handle.error
            raise error_type(error_msg)


def _raise_if_rejected(handles: List[NixlHandle], *, error_msg: str) -> None:
    """Raise _NixlPostError for a transfer whose post NIXL rejected."""
    for handle in handles:
        if handle.xfer is not None and handle.result is not None:
            if handle.error is not None:
                raise _NixlPostError(f"{error_msg}: {handle.error}") from handle.error
            raise _NixlPostError(error_msg)


def _require_posted(
    handles: List[NixlHandle],
    *,
    create_msg: str,
    post_msg: str,
    create_error: type = Exception,
) -> List[NixlHandle]:
    _raise_if_not_created(handles, error_type=create_error, error_msg=create_msg)
    _raise_if_rejected(handles, error_msg=post_msg)
    return handles


# Once one transfer of a batch fails, its siblings settle only when NIXL
# notices their peer is gone, which for UCX means waiting out peer keepalive.
# This worker serves other rooms, so bound that wait.
NIXL_ERR_SETTLE_TIMEOUT_S = 5.0
NIXL_ERR_SETTLE_POLL_S = 0.001


def _resolve_ucx_device_list(ib_device: str, gpu_id: int) -> Optional[str]:
    from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
        get_ib_devices_for_gpu,
    )

    devices = get_ib_devices_for_gpu(ib_device, gpu_id)
    if devices is None:
        return None
    names = [name.strip() for name in devices.split(",")]
    if any(not name or ":" in name for name in names):
        raise ValueError(
            "NIXL UCX --disaggregation-ib-device requires HCA names without "
            "port suffixes (e.g. mlx5_0); NIXL appends port 1."
        )
    # NIXL's UCX device_list parser splits on the literal delimiter ", ".
    return ", ".join(names)


def _homogeneous_kv_mem_kind(kinds: List[str], context: str) -> str:
    unique = set(kinds)
    if len(unique) != 1:
        raise NotImplementedError(
            f"NIXL {context} mixed KV memory kinds are not implemented safely yet: "
            f"{sorted(unique)}"
        )
    return next(iter(unique))


@dataclasses.dataclass(frozen=True)
class _KVXferMemSegment:
    start: int
    end: int
    src_mem_kind: str
    dst_mem_kind: str


def _kv_xfer_mem_segments(
    src_kinds: List[str], dst_kinds: List[str]
) -> List[_KVXferMemSegment]:
    if len(src_kinds) != len(dst_kinds):
        raise ValueError(
            f"KV source/destination memory kind length mismatch: "
            f"src={len(src_kinds)}, dst={len(dst_kinds)}"
        )
    if not src_kinds:
        return []

    segments = []
    start = 0
    cur = (src_kinds[0], dst_kinds[0])
    for i, pair in enumerate(zip(src_kinds, dst_kinds)):
        if pair == cur:
            continue
        segments.append(_KVXferMemSegment(start, i, cur[0], cur[1]))
        start = i
        cur = pair
    segments.append(_KVXferMemSegment(start, len(src_kinds), cur[0], cur[1]))
    return segments


def expand_page_indices_for_slice(
    page_indices: npt.NDArray[np.int32],
    num_ptr_pairs: int,
    num_slots: int,
    page_size: int,
    num_groups: int = 1,
    head_group_idx: int = 0,
) -> npt.NDArray[np.int32]:
    """Map page slot indices to flat dlist indices for the slice prepped path.

    Dlist layout: num_ptr_pairs blocks of (num_slots * page_size * num_groups),
    with [slot, token, group] interleaving. head_group_idx selects one group (0 for dst).
    """
    token_offsets = np.arange(page_size, dtype=np.int32)
    pair_stride = num_slots * page_size * num_groups
    within_pair = (
        page_indices[:, None] * (page_size * num_groups)
        + token_offsets[None, :] * num_groups
        + head_group_idx
    ).ravel()
    pair_offsets = np.arange(num_ptr_pairs, dtype=np.int64) * pair_stride
    return (pair_offsets[:, None] + within_pair[None, :]).ravel().astype(np.int32)


def num_kv_slots(kv_data_lens: List[int], kv_item_lens: List[int]) -> int:
    """Slots every registered KV entry can address.

    Prepared dlists index entry i's slot p as i * num_slots + p, so every entry
    must expose the same count. Entries can have different lengths, so use
    the shortest.
    """
    return min(
        (
            data_len // item_len
            for data_len, item_len in zip(kv_data_lens, kv_item_lens)
        ),
        default=0,
    )


def repeat_indices_over_layers(
    indices: npt.NDArray[np.int32], num_layers: int, layer_length: int
) -> npt.NDArray[np.int32]:
    """Map per-slot token indices to flat indices in a pre-built descriptor list.

    Each of ``num_layers`` blocks has ``layer_length`` slots; block i is offset by
    ``i * layer_length``. Works uniformly for both MLA (one ptr/layer) and MHA
    (K+V ptrs, 2×N entries).
    """
    offsets = np.arange(num_layers, dtype=np.int32) * layer_length
    return (offsets[:, None] + indices[None, :]).ravel().astype(np.int32)


_SHM_REAP_INTERVAL_S = 5
_SHM_RETRY_BACKOFF_S = 2


class NixlKVManager(StagingManagerMixin, CommonKVManager):
    # The decode control socket multiplexes tagged messages, so the status
    # message is tagged too. It is new to NIXL, hence free to carry the reason.
    kv_status_msg_tag = nixl_legacy.KV_STATUS_TAG
    kv_status_msg_carries_reason = True
    reports_transfer_latency = True
    # ABORT handler defers the ack until the transfer worker drains.
    supports_deferred_decode_kv_release = True

    _shm_pending_drains: Optional[
        List[Tuple[TransferKVChunk, List[ShmTransfer], List[Handle]]]
    ] = None

    shm_enabled = False
    shm_descriptor = None
    enable_unified_memory: bool = False
    supported_versions = {0: (0, 0), 1: (1, 3)}
    wire_bodies = nixl_v1.BODIES

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.enable_unified_memory = get_memory().enable_unified_memory
        self.kv_args.kv_data_mem_kinds = normalize_kv_mem_kinds(
            getattr(self.kv_args, "kv_data_mem_kinds", None),
            len(self.kv_args.kv_data_ptrs),
        )
        self.src_mem_kind = (
            _homogeneous_kv_mem_kind(self.kv_args.kv_data_mem_kinds, "source")
            if disaggregation_mode == DisaggregationMode.PREFILL
            and self.kv_args.kv_data_mem_kinds
            else None
        )

        self.init_engine()
        # Staging rings and DCP pack buffers by base address: they reach
        # register_fn as bare (ptr, size), and their senders hold that base.
        self._staging_keys: Dict[int, NixlBufferKey] = {}
        self._local_keys = BufferKeys.for_buffers(
            self.kv_args.kv_data_ptrs or [],
            self.kv_args.aux_data_ptrs or [],
            self.kv_args.state_data_ptrs or [],
        )
        # Prefill only: decode peers by agent name.
        self._peers: Dict[str, PeerBuffers] = {}
        # Prefill only: the agent name each decode rank (host, port) registered
        # in hv1, whose messages name the rank by that address.
        self._peer_agents: Dict[Tuple[str, int], str] = {}

        self.shm_enabled = envs.SGLANG_DISAGGREGATION_NIXL_INTRA_NODE_SHM.get()
        self._shm_peers: Dict[str, ShmPeer] = {}
        self._shm_lock = threading.Lock()
        self._shm_shutdown = threading.Event()
        self._shm_reaper = None
        self._shm_pending_drains = []
        self._shm_failed_native_handles: List[Handle] = []
        if self.shm_enabled:
            if not envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get():
                raise ValueError("SHM requires deferred decode KV release")
            if (
                self.pp_size != 1
                or self.dcp_size != 1
                or envs.SGLANG_DISAGG_STAGING_BUFFER.get()
            ):
                raise ValueError("SHM requires PP1, DCP1 and no staging buffer")
            pool = args.shm_pool
            if disaggregation_mode == DisaggregationMode.DECODE:
                from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

                if not isinstance(pool, MLATokenToKVPoolHost) or any(
                    kind != "DRAM" for kind in args.kv_data_mem_kinds
                ):
                    raise ValueError(
                        "SHM requires a HiSparse MLA host pool without draft KV"
                    )
                export = ShmExport(pool)
                pool.register_host_resource_cleanup(export.close)
                self.shm_descriptor = export.descriptor

        self.register_buffer_to_engine()

        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        self._prepared_state_plans: Dict[str, _PreparedStatePlan] = {}
        self._state_layout_rejections: Dict[str, str] = {}
        self.enable_kv_packing = envs.SGLANG_ENABLE_NIXL_KV_PACKING.get()
        if self.enable_kv_packing and (
            not self.kv_args.kv_packable
            or self.pp_size != 1
            or self.dcp_size != 1
            or self.enable_staging
        ):
            logger.warning(
                "NIXL KV packing disabled: needs an SWA hybrid with NHD MHA KV pools, "
                "no draft KV, PP1, DCP1 and no staging buffer"
            )
            self.enable_kv_packing = False
        self._kv_packers = []
        self.kv_buffer_tensors = None
        self._slice_src: Optional[_SliceSrcGeometry] = None
        self._slice_dst: Dict[str, _SliceDstGeometry] = {}
        # CP-TP sharing keeps complete KV heads on each CP rank, while decode
        # owns a head shard. Pack that shard locally before direct-to-KV writes;
        # no decode staging protocol or advertised topology changes are needed.
        self._cp_slice_pack_buffers = []
        self._num_slots_src: int = 0
        self._peer_reload_lock = threading.Lock()
        self._peer_reload_times: Dict[str, float] = {}

        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            if self.kv_args.kv_item_lens:
                self._num_slots_src = num_kv_slots(
                    self.kv_args.kv_data_lens, self.kv_args.kv_item_lens
                )
            self._prepared_state_components = self._prepared_state_component_indices(
                envs.SGLANG_DISAGGREGATION_NIXL_BACKEND.get()
            )
            logger.info(
                "NIXL prepared state transfer: components=%s",
                sorted(self._prepared_state_components),
            )
            transfer_queue_size = envs.SGLANG_DISAGGREGATION_QUEUE_SIZE.get()
            self.transfer_queues: List[FastQueue] = [
                FastQueue() for _ in range(transfer_queue_size)
            ]
            if self.enable_kv_packing:
                from sglang.srt.disaggregation.nixl.packed import PackedKVSender

                self._kv_packers = [
                    PackedKVSender(
                        transport=self.transport,
                        layout=f"{_KV_PACK_LAYOUT}:{worker_index}",
                        gpu_id=self.kv_args.gpu_id,
                        size_bytes=envs.SGLANG_NIXL_KV_PACK_BUFFER_SIZE_MB.get()
                        * 1024**2,
                        register_memory=self._register_staging_memory,
                        await_handles=self._await_handles,
                    )
                    for worker_index in range(len(self.transfer_queues))
                ]
            # Mirror mooncake: one staging buffer per worker queue, all
            # built before workers spawn so each worker owns a private
            # buffer (no cross-worker contention on the staging ring).
            if self.enable_staging:
                self._init_staging_prefill_ctx()
                self._init_staging_buffers(len(self.transfer_queues))
            if (
                get_parallel().enable_cp_tp_group_sharing
                and get_device().device == "cuda"
                and self.src_mem_kind == "VRAM"
                and not self.is_mla_backend
                and not self.is_hybrid_mla_backend
                and self.pp_size == 1
                and self.dcp_size == 1
            ):
                from sglang.srt.disaggregation.common.staging_buffer import (
                    StagingBuffer,
                )

                # Bound scratch space independently of prompt length. A worker
                # splits long cached prefixes and drains each write before reuse.
                for _ in self.transfer_queues:
                    buf = StagingBuffer(64 << 20, "cuda", self.kv_args.gpu_id)
                    self._register_staging_memory(buf.get_ptr(), buf.get_size())
                    self._cp_slice_pack_buffers.append(buf)
                logger.info(
                    "NIXL CP head-slice packing enabled: %d x 64 MiB",
                    len(self._cp_slice_pack_buffers),
                )
            for i, queue in enumerate(self.transfer_queues):
                staging_buffer = (
                    self._staging_ctx.buffers[i]
                    if self.enable_staging and self._staging_ctx.buffers
                    else None
                )
                # Bind to this rank's device: transfer_worker makes device calls
                # (the DCP pack's stream switch) that would otherwise use device 0.
                threading.Thread(
                    target=run_on_device,
                    args=(
                        self.kv_args.gpu_id,
                        self.transfer_worker,
                        queue,
                        staging_buffer,
                        i,
                    ),
                    daemon=True,
                ).start()
            self._start_bootstrap_thread()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            if self.enable_staging:
                self._init_staging_decode_ctx()
            self._start_decode_listener_thread()
            self._start_heartbeat_checker_thread()
        else:
            raise ValueError(
                f"Unsupported DisaggregationMode: {self.disaggregation_mode}"
            )

        if self.shm_enabled and self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._shm_reaper = threading.Thread(target=self._reap_shm_loop, daemon=True)
            self._shm_reaper.start()

    def _prepared_state_component_indices(self, backend: str) -> frozenset[int]:
        if get_device().device != "cuda" or backend != "UCX":
            return frozenset()
        if self.pp_size != 1 or self.attn_cp_size != 1 or self.dcp_size != 1:
            return frozenset()
        return frozenset(
            index
            for index, state_type in enumerate(self.kv_args.state_types or [])
            if state_type in _PREPARED_STATE_TYPES
        )

    def _prepare_state_xfer(self, peer_info: KVArgsRegisterInfo) -> None:
        peer_name = peer_info.agent_name
        self._prepared_state_plans.pop(peer_name, None)
        self._state_layout_rejections.pop(peer_name, None)
        if not self._prepared_state_components:
            return
        if peer_info.dst_dcp_size != 1 or peer_info.requires_dcp_relayout:
            reason = "dcp-peer"
        elif not peer_info.dst_state_data_lens:
            reason = "no-decode-pool-lengths"
        else:
            reason = None
        if reason is not None:
            logger.info(
                "NIXL prepared state: peer=%s all generic reason=%s", peer_name, reason
            )
            return
        planned, skipped, rejected = {}, [], []
        for index in sorted(self._prepared_state_components):
            try:
                entries = self._plan_prepared_state_component(
                    index=index, peer_info=peer_info
                )
            except _StateLayoutMismatch as e:
                rejected.append(str(e))
                continue
            if isinstance(entries, str):
                skipped.append(f"{index}:{entries}")
            else:
                planned[index] = entries
        if rejected:
            # Every transfer to this peer fails instead of the bootstrap thread.
            self._state_layout_rejections[peer_name] = "; ".join(rejected)
            logger.error("NIXL state layout rejected: peer=%s %s", peer_name, rejected)
            return
        plan = self._build_prepared_state_plan(peer_info=peer_info, planned=planned)
        if plan is not None:
            self._prepared_state_plans[peer_name] = plan
        logger.info(
            "NIXL prepared state: peer=%s prepared=%s generic=%s",
            peer_name,
            sorted(plan.components) if plan is not None else [],
            skipped,
        )

    def _plan_prepared_state_component(
        self, *, index: int, peer_info: KVArgsRegisterInfo
    ):
        state_type = self.kv_args.state_types[index]
        if not self._state_component_is_whole_slot(
            state_type=state_type, decode_tp_size=peer_info.decode_tp_size
        ):
            return "tp-layout"
        src_ptrs = _nth(self.kv_args.state_data_ptrs, index)
        src_strides = _nth(self.kv_args.state_item_lens, index)
        src_caps = _state_slot_capacities(
            ptrs=src_ptrs,
            data_lens=_nth(self.kv_args.state_data_lens, index),
            item_lens=src_strides,
        )
        dst_ptrs = _nth(peer_info.dst_state_data_ptrs, index)
        dst_strides = _nth(peer_info.dst_state_item_lens, index)
        dst_caps = _state_slot_capacities(
            ptrs=dst_ptrs,
            data_lens=_nth(peer_info.dst_state_data_lens, index),
            item_lens=dst_strides,
        )
        if src_caps is None or dst_caps is None:
            return "pool-geometry"
        pairs = self._prepared_state_pairs(
            state_type=state_type,
            src_layer_ids=_nth(self.kv_args.state_layer_ids, index),
            dst_layer_ids=_nth(peer_info.dst_state_layer_ids, index),
            n_src=len(src_ptrs),
            n_dst=len(dst_ptrs),
        )
        if pairs is None:
            return "entry-pairing"
        pairs = [(s, d) for s, d in pairs if src_caps[s] and dst_caps[d]]
        if not pairs:
            return "no-entries"
        for s, d in pairs:
            if src_strides[s] != dst_strides[d]:
                raise _StateLayoutMismatch(
                    f"NIXL prepared state component {index} ({state_type}) "
                    f"stride mismatch for peer {peer_info.agent_name}: "
                    f"src[{s}]={src_strides[s]}, dst[{d}]={dst_strides[d]}"
                )
        src_keys = self._local_keys.state[index]
        dst_keys = self._peers[peer_info.agent_name].keys.state[index]
        return (
            [(src_keys[s], src_strides[s], src_caps[s]) for s, _ in pairs],
            [(dst_keys[d], dst_strides[d], dst_caps[d]) for _, d in pairs],
        )

    def _prepared_state_pairs(
        self, *, state_type, src_layer_ids, dst_layer_ids, n_src: int, n_dst: int
    ) -> Optional[List[Tuple[int, int]]]:
        if not (self.is_mla_backend or state_type in _FLAT_STATE_TYPES):
            # The generic MHA K/V split pairs positionally; unequal counts do not line up.
            return [(i, i) for i in range(n_src)] if n_src == n_dst else None
        if n_src != n_dst and self.kv_args.mla_compression_ratios:
            return None
        try:
            return build_transfer_entry_pairs(
                src_layer_ids,
                dst_layer_ids,
                n_src,
                n_dst,
                allow_positional_fallback=self.pp_size == 1,
            )
        except RuntimeError:
            return None

    def _state_component_is_whole_slot(self, *, state_type, decode_tp_size) -> bool:
        # Mirrors the dispatch in maybe_send_extra; the other layouts slice per rank.
        if state_type == StateType.MAMBA:
            return self.state_tp_size == decode_tp_size
        if state_type in (StateType.QSA_PENDING, StateType.QSA_COMPRESSED):
            return self.is_mla_backend or self.state_tp_size == decode_tp_size
        if state_type in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
            return self.attn_tp_size == decode_tp_size
        if state_type == StateType.DSA:
            return True
        return self.is_mla_backend or self.attn_tp_size == decode_tp_size

    def _build_prepared_state_plan(
        self, *, peer_info: KVArgsRegisterInfo, planned
    ) -> Optional[_PreparedStatePlan]:
        if not planned or not self.transport.supports_strided_runs:
            return None
        peer_name = peer_info.agent_name
        src_total = sum(c for src, _ in planned.values() for _, _, c in src)
        dst_total = sum(c for _, dst in planned.values() for _, _, c in dst)
        if max(src_total, dst_total) > 0x7FFFFFFF:
            # NIXL selects prepared descriptors with int32 indices.
            logger.warning(
                "NIXL prepared state: peer=%s all generic reason=index-space",
                peer_name,
            )
            return None
        src_runs, dst_runs, components = [], [], {}
        src_base = dst_base = 0
        for index, (src_entries, dst_entries) in planned.items():
            runs, src_offsets, src_base = _prepared_state_runs(
                entries=src_entries, base=src_base
            )
            src_runs.extend(runs)
            runs, dst_offsets, dst_base = _prepared_state_runs(
                entries=dst_entries, base=dst_base
            )
            dst_runs.extend(runs)
            components[index] = _PreparedStateComponent(
                src_offsets=src_offsets,
                dst_offsets=dst_offsets,
                src_capacity=min(c for _, _, c in src_entries),
                dst_capacity=min(c for _, _, c in dst_entries),
            )
        try:
            # Never expand to one descriptor per slot; a state pool holds millions.
            self.transport.prepare(
                remote=None,
                layout=_state_src_layout(peer_name),
                runs=src_runs,
                allow_expansion=False,
            )
            try:
                self.transport.prepare(
                    remote=self._peers[peer_name].remote,
                    layout=_STATE_LAYOUT,
                    runs=dst_runs,
                    allow_expansion=False,
                )
            except Exception:
                self.transport.discard_prepared(
                    remote=None, layout=_state_src_layout(peer_name)
                )
                raise
        except TypeError:
            logger.warning_once(
                "Installed NIXL does not support strided descriptors; "
                "state transfers stay generic."
            )
            return None
        except Exception as e:
            logger.warning(
                "NIXL prepared state: peer=%s all generic, dlist creation failed: %s",
                peer_name,
                e,
            )
            return None
        return _PreparedStatePlan(components=components)

    def _send_prepared_states(
        self,
        *,
        peer_name: str,
        plan: _PreparedStatePlan,
        prefill_state_indices,
        dst_state_indices,
    ):
        src_parts, dst_parts = [], []
        for index, component in plan.components.items():
            src_indices = _nth(prefill_state_indices, index, default=None)
            dst_indices = _nth(dst_state_indices, index)
            if src_indices is None or len(src_indices) == 0:
                continue
            if len(src_indices) != len(dst_indices):
                raise RuntimeError(
                    f"State index length mismatch at component {index}: "
                    f"prefill={len(src_indices)}, dst={len(dst_indices)}"
                )
            if (
                self.kv_args.state_types[index] == StateType.MAMBA
                and len(src_indices) != 1
            ):
                raise RuntimeError("Mamba should have single state index")
            src_parts.append(
                _prepared_state_selectors(
                    indices=src_indices,
                    offsets=component.src_offsets,
                    capacity=component.src_capacity,
                )
            )
            dst_parts.append(
                _prepared_state_selectors(
                    indices=dst_indices,
                    offsets=component.dst_offsets,
                    capacity=component.dst_capacity,
                )
            )
        if not src_parts:
            return
        src_selectors = (
            src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
        )
        dst_selectors = (
            dst_parts[0] if len(dst_parts) == 1 else np.concatenate(dst_parts)
        )
        handles = self.transport.write_prepared(
            src_layout=_state_src_layout(peer_name),
            src_indices=src_selectors,
            remote=self._peers[peer_name].remote,
            dst_layout=_STATE_LAYOUT,
            dst_indices=dst_selectors,
        )
        _raise_if_not_created(
            handles,
            error_type=RuntimeError,
            error_msg="Failed to create prepared state transfer",
        )
        # The chunk owns the handle before a failed post raises, so it settles too.
        yield from handles
        _raise_if_rejected(handles, error_msg="Failed to post prepared state transfer")

    def _init_staging_prefill_ctx(self):
        from sglang.srt.disaggregation.common.staging_handler import (
            PrefillStagingContext,
        )

        self._staging_ctx = PrefillStagingContext()

    def _init_staging_decode_ctx(self):
        from sglang.srt.disaggregation.common.staging_handler import (
            DecodeStagingContext,
        )

        self._staging_ctx = DecodeStagingContext()
        self._init_staging_allocator()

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

    def _init_staging_allocator(self):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_allocator,
        )

        self._staging_ctx.allocator = init_staging_allocator(
            self._register_staging_memory,
            self.kv_args,
            device_type=get_device().device,
        )

    def _register_staging_memory(self, ptr: int, size: int) -> NixlBufferKey:
        """Register a staging buffer with the NIXL agent."""
        key = NixlBufferKey(BufferKind.STAGING, len(self._staging_keys))
        self.transport.register(key, ptr, size, self.kv_args.gpu_id)
        self._staging_keys[ptr] = key
        return key

    def register_staging_room_bootstrap(self, room, bootstrap_infos, receiver):
        self._staging_ctx.room_bootstrap[room] = bootstrap_infos
        self._staging_ctx.room_receivers[room] = receiver

    def _start_decode_listener_thread(self):
        """Decode-side ZMQ listener for KV_STATUS, CHUNK_READY, STAGING_REQ and
        ABORT_ACK.

        Started unconditionally: KV_STATUS carries prefill-side transfer results,
        which are independent of staging and deferred KV release."""

        def decode_listener_thread():
            self._serve_control_messages(
                self.server_socket.recv_multipart,
                self._parse_decode_inbound,
                self._on_decode_inbound,
            )

        threading.Thread(target=decode_listener_thread, daemon=True).start()

    def _prefetch_staging_reqs(self, room: int, upto_tokens: Optional[int] = None):
        """Reserve staging for chunks up to the prefill bound, or the whole room."""
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return
        if room in self._staging_ctx.prefetched_rooms:
            return

        room_infos = self.transfer_infos.get(room, {})
        needs_staging = any(
            not tinfo.is_dummy
            and tinfo.agent_name in self.decode_kv_args_table
            and self.decode_kv_args_table[tinfo.agent_name].decode_tp_size
            != self.attn_tp_size
            for tinfo in room_infos.values()
        )
        if not needs_staging:
            # Mark anyway so we don't re-evaluate the predicate every chunk.
            self._staging_ctx.prefetched_rooms.add(room)
            return

        from sglang.srt.disaggregation.common.staging_handler import (
            prefetch_staging_reqs,
        )

        prefetch_staging_reqs(
            room,
            self.transfer_infos,
            self.kv_buffer_tensors,
            get_schedule().chunked_prefill_size,
            self._staging_ctx.prefetch_requested,
            self._staging_ctx.prefetch_sockets,
            upto_tokens=upto_tokens,
            encode_request=self.encode_to_decode,
        )
        if upto_tokens is None:
            self._staging_ctx.prefetched_rooms.add(room)

    def _get_shm_peer(self, peer_name: str) -> ShmPeer:
        # This lock only protects the table, never socket or CUDA operations.
        with self._shm_lock:
            peer = self._shm_peers.get(peer_name)
            if peer is None:
                peer = ShmPeer()
                self._shm_peers[peer_name] = peer
            return peer

    def _shm_peer_snapshot(self) -> List[Tuple[str, ShmPeer]]:
        with self._shm_lock:
            return list(self._shm_peers.items())

    def _reap_shm_loop(self) -> None:
        while not self._shm_shutdown.wait(_SHM_REAP_INTERVAL_S):
            self._reap_shm_mappings()

    def _reap_shm_mappings(self) -> None:
        self._reap_shm_drains()
        self._retry_shm_abort_acks()
        for peer_name, peer in self._shm_peer_snapshot():
            # Busy peers are revisited next time; one slow initialization must
            # not prevent the reaper from servicing other peers.
            if not peer.lock.acquire(blocking=False):
                continue
            try:
                mapping = peer.mapping
                if mapping is None:
                    continue
                try:
                    mapping.reap_abandoned()
                    if mapping.pending or not mapping.exporter_closed():
                        continue
                    # A partial close may leave the mapping usable only for cleanup.
                    peer.error = RuntimeError("SHM exporter has closed")
                    peer.retry_at = None
                    mapping.close()
                except Exception:
                    logger.exception("Retaining SHM mapping for peer %s", peer_name)
                    continue
                peer.mapping = None
                logger.info("Released SHM mapping for closed peer %s", peer_name)
            finally:
                peer.lock.release()

    def release_host_resources(self) -> None:
        self._shm_shutdown.set()
        if self._shm_reaper is not None:
            self._shm_reaper.join()
        self._reap_shm_drains()
        self._retry_shm_abort_acks()
        for peer_name, peer in self._shm_peer_snapshot():
            with peer.lock:
                if peer.mapping is None:
                    continue
                try:
                    peer.mapping.reap_abandoned()
                    peer.mapping.close()
                except Exception:
                    # Never unmap unresolved writes or still-pinned memory.
                    logger.exception("Retaining SHM mapping for peer %s", peer_name)
                else:
                    peer.mapping = None
                    peer.error = RuntimeError("SHM manager has shut down")
                    peer.retry_at = None

    def _validate_shm_peer(self, decode_kv_args: KVArgsRegisterInfo) -> bool:
        if not self.shm_enabled or decode_kv_args.shm_descriptor is None:
            return False
        if not same_host(decode_kv_args.shm_descriptor):
            return False
        if (
            not (self.is_mla_backend or self.is_hybrid_mla_backend)
            or self.attn_tp_size != decode_kv_args.decode_tp_size
            or decode_kv_args.dst_dcp_size != 1
            or decode_kv_args.staging_base_ptr
            or decode_kv_args.dst_kv_mem_kinds
            != ["DRAM"] * len(self.kv_args.kv_data_ptrs)
            or decode_kv_args.dst_kv_item_lens != self.kv_args.kv_item_lens
            or decode_kv_args.shm_descriptor["items"] != self.kv_args.kv_item_lens
            or decode_kv_args.dst_kv_layer_ids != self.kv_args.kv_layer_ids
        ):
            raise ValueError("SHM requires matching flat MLA KV layouts and TP sizes")
        return True

    def _ensure_shm_mapping(
        self, decode_kv_args: KVArgsRegisterInfo
    ) -> Optional[ShmMapping]:
        if not self.shm_enabled or decode_kv_args.shm_descriptor is None:
            return None
        agent_name = decode_kv_args.agent_name
        peer = self._get_shm_peer(agent_name)
        with peer.lock:
            if self._shm_shutdown.is_set():
                raise RuntimeError("SHM manager has shut down")
            error = peer.error
            if error is not None:
                retry_at = peer.retry_at
                if retry_at is None or time.monotonic() < retry_at:
                    raise RuntimeError(str(error)) from error
            if peer.mapping is not None:
                return peer.mapping
            try:
                if not self._validate_shm_peer(decode_kv_args):
                    return None
                mapping = ShmMapping(decode_kv_args.shm_descriptor, self.kv_args.gpu_id)
            except Exception as exc:
                peer.error = exc
                error = f"SHM peer initialization failed: {exc}"
                if isinstance(exc, OSError):
                    peer.retry_at = time.monotonic() + _SHM_RETRY_BACKOFF_S
                else:
                    peer.retry_at = None
                logger.error("%s", error)
                raise RuntimeError(error) from exc
            peer.mapping = mapping
            peer.error = None
            peer.retry_at = None
            logger.info("Intra-node shared-memory D2H enabled for peer %s", agent_name)
            return mapping

    def check_status(self, bootstrap_room: int):
        return self.request_status.get(bootstrap_room, KVPoll.WaitingForInput)

    def _transfer_copies(self, peer_name: str, copies: List[Copy]) -> List[Handle]:
        """Post `copies` to a decode peer through the transport; the caller settles
        the returned handles."""
        return self.transport.write_all(self._peers[peer_name].remote, copies)

    def _await_handles(
        self, handles: List[Handle], *, failure_seen: bool
    ) -> Tuple[bool, bool]:
        """Poll until every handle settled. Returns ``(settled, any_failed)``.

        The wait is unbounded while every handle is still healthy, and bounded
        to NIXL_ERR_SETTLE_TIMEOUT_S for a batch that raised before the barrier
        ran (``failure_seen``). A native FAILED handle counts as running, since
        it does not prove the write into decode's pages is over. SHM ERR follows
        a completed event, so it is settled but must not report request success.
        """
        deadline = time.time() + NIXL_ERR_SETTLE_TIMEOUT_S if failure_seen else None
        any_failed = failure_seen
        settled = False
        local_handles = (
            [handle for handle in handles if isinstance(handle, ShmTransfer)]
            if self.shm_enabled
            else []
        )
        native_handles = (
            [handle for handle in handles if not isinstance(handle, ShmTransfer)]
            if local_handles
            else handles
        )
        try:
            while True:
                all_settled = True
                for handle in local_handles:
                    try:
                        state = handle.poll()
                    except Exception as exc:
                        logger.warning("Failed to read SHM transfer state: %s", exc)
                        return False, True
                    if state == "ERR":
                        any_failed = True
                        if deadline is None:
                            deadline = time.time() + NIXL_ERR_SETTLE_TIMEOUT_S
                    elif state != "DONE":
                        all_settled = False
                for handle in native_handles:
                    result = self.transport.status(handle)
                    if result.status is Status.FAILED:
                        logger.warning(f"NIXL transfer failed: {result.reason}")
                        return False, True
                    if result.status is Status.PENDING:
                        all_settled = False
                if all_settled:
                    settled = True
                    return True, any_failed
                if deadline is None:
                    time.sleep(0)
                    continue
                # This room is already lost, so trade its notification for the
                # worker's other rooms: back off, and give up waiting for the
                # siblings once the deadline passes.
                if time.time() >= deadline:
                    return False, True
                time.sleep(NIXL_ERR_SETTLE_POLL_S)
        finally:
            if not settled and local_handles:
                for handle in local_handles:
                    handle.abandon()

    def register_deferred_ack_target(self, room: int, target: AckTarget) -> None:
        if not self.shm_enabled:
            return super().register_deferred_ack_target(room, target)
        with self._status_lock:
            super().register_deferred_ack_target(room, target)

    def poison_deferred_ack_room(self, room: int) -> None:
        if not self.shm_enabled:
            return super().poison_deferred_ack_room(room)
        with self._status_lock:
            super().poison_deferred_ack_room(room)

    def _send_abort_ack(self, room: int, target: AckTarget) -> bool:
        return super()._send_abort_ack(room, target, nonblocking=self.shm_enabled)

    def _maybe_ack_drained_abort(self, room: int) -> None:
        if not self.shm_enabled:
            return super()._maybe_ack_drained_abort(room)
        # Serialize with registration, poison and room reuse. Socket acquisition
        # and sending are nonblocking, so the reaper never waits for a peer.
        with self._status_lock:
            if room in self._deferred_ack_poisoned_rooms:
                self._deferred_ack_targets.pop(room, None)
                return
            if self._staging_outstanding.get(room, 0) > 0:
                return
            with self._shm_lock:
                if any(
                    chunk.room == room for chunk, _, _ in self._shm_pending_drains or ()
                ):
                    return
            targets = self._deferred_ack_targets.get(room)
            if not targets:
                return
            remaining = {
                endpoint: target
                for endpoint, target in targets.items()
                if not self._send_abort_ack(room, target)
            }
            if remaining:
                self._deferred_ack_targets[room] = remaining
            else:
                self._deferred_ack_targets.pop(room, None)

    def _retry_shm_abort_acks(self) -> None:
        if not self.shm_enabled:
            return
        with self._status_lock:
            rooms = list(self._deferred_ack_targets)
        for room in rooms:
            self._maybe_ack_drained_abort(room)

    def _defer_shm_drain(
        self,
        chunk: TransferKVChunk,
        handles: List[Handle],
        *,
        writes_tracked: bool = False,
    ) -> bool:
        if not self.shm_enabled or not handles:
            return False
        local_handles = []
        pending_native = []
        for handle in handles:
            if isinstance(handle, ShmTransfer):
                if handle.event is None:
                    return False
                local_handles.append(handle)
            else:
                status = self.transport.status(handle).status
                if writes_tracked and status is Status.PENDING:
                    pending_native.append(handle)
                elif status is not Status.DONE:
                    return False
        if not local_handles or chunk.room in self._deferred_ack_poisoned_rooms:
            return False
        for handle in local_handles:
            handle.abandon()
        with self._shm_lock:
            if self._shm_shutdown.is_set():
                return False
            self._shm_pending_drains.append((chunk, local_handles, pending_native))
        return True

    def _reap_shm_drains(self) -> None:
        if not self._shm_pending_drains:
            return
        with self._shm_lock:
            pending = list(self._shm_pending_drains)
        for entry in pending:
            chunk, local_handles, pending_native = entry
            try:
                with torch.cuda.device(self.kv_args.gpu_id):
                    if any(handle.poll() == "PROC" for handle in local_handles):
                        continue
                    statuses = [self.transport.status(h).status for h in pending_native]
                    if Status.PENDING in statuses:
                        continue
            except Exception:
                logger.exception(
                    "Retaining unresolved SHM writes for room %s", chunk.room
                )
                continue
            # Opening a reused room resets its counter and send record together.
            with self._status_lock, self._shm_lock:
                self._shm_pending_drains = [
                    pending_entry
                    for pending_entry in self._shm_pending_drains
                    if pending_entry is not entry
                ]
                current = (self._send_records or {}).get(chunk.room)
                reused = (
                    chunk.send_record is not None
                    and current is not None
                    and current is not chunk.send_record
                )
                if Status.FAILED in statuses:
                    # FAILED is final but does not prove drain. Keep the handles
                    # alive without polling them or acknowledging this room.
                    self._shm_failed_native_handles.extend(
                        h
                        for h, status in zip(pending_native, statuses, strict=True)
                        if status is Status.FAILED
                    )
                    if not reused:
                        super().poison_deferred_ack_room(chunk.room)
                    continue
                self.note_send_finished(chunk.room, chunk.send_record)
                if chunk.staging_counted:
                    chunk.staging_counted = False
                    if not reused:
                        self._add_staging_outstanding(chunk.room, -1, if_counted=True)

    def _remote(self, peer_name: str) -> Optional[NixlRemoteBuffers]:
        """The peer's imported buffers; "" names this side's own buffers."""
        return self._peers[peer_name].remote if peer_name else None

    def _prep_equal_tp_dlist(
        self,
        *,
        peer_name: str,
        layout: str,
        keys: Sequence[BufferKey],
        kv_item_lens: list[int],
        kv_data_lens: list[int],
        num_slots: Optional[int] = None,
        kv_xfer_lens: Optional[list[int]] = None,
    ) -> None:
        if kv_xfer_lens is None:
            kv_xfer_lens = kv_item_lens
        if not (
            len(keys) == len(kv_item_lens) == len(kv_data_lens) == len(kv_xfer_lens)
        ):
            raise ValueError(
                "NIXL prepared dlist geometry length mismatch: "
                f"keys={len(keys)}, item_lens={len(kv_item_lens)}, "
                f"data_lens={len(kv_data_lens)}, xfer_lens={len(kv_xfer_lens)}"
            )
        runs = []
        for key, item_len, data_len, xfer_len in zip(
            keys, kv_item_lens, kv_data_lens, kv_xfer_lens
        ):
            if xfer_len > item_len:
                raise ValueError(
                    "NIXL prepared dlist transfer length exceeds item stride: "
                    f"xfer_len={xfer_len}, item_len={item_len}, key={key}"
                )
            n = num_slots if num_slots is not None else (data_len // item_len)
            # One run per region: n slots of xfer_len bytes, item_len apart.
            runs.append(
                StridedRun(key=key, offset=0, length=xfer_len, stride=item_len, count=n)
            )
        self.transport.prepare(remote=self._remote(peer_name), layout=layout, runs=runs)

    def _init_equal_tp_prep_handle(
        self,
        peer_name: str,
        keys: Sequence[BufferKey],
        num_slots: Optional[int] = None,
        kv_item_lens: Optional[list[int]] = None,
        kv_data_lens: Optional[list[int]] = None,
        kv_xfer_lens: Optional[list[int]] = None,
    ):
        """Pre-build NIXL dlist: all KV slots × all layers.

        peer_name="" = src side; agent name = dst side. num_slots overrides the local
        slot count — pass decode's count for the dst dlist (may differ from prefill).
        Source dlists use prefill geometry; destination dlists must use decode
        stride geometry but source transfer lengths, because HiSparse can transfer
        directly into a host pool whose slot stride differs from prefill.
        """
        if kv_item_lens is None:
            kv_item_lens = self.kv_args.kv_item_lens
        if kv_data_lens is None:
            kv_data_lens = self.kv_args.kv_data_lens
        self._prep_equal_tp_dlist(
            peer_name=peer_name,
            layout=_KV_LAYOUT,
            keys=keys,
            kv_item_lens=kv_item_lens,
            kv_data_lens=kv_data_lens,
            num_slots=num_slots,
            kv_xfer_lens=kv_xfer_lens,
        )

    def _init_hetero_tp_prep_handle(
        self,
        peer_name: str,
        decode_kv_args: KVArgsRegisterInfo,
    ):
        """Pre-build NIXL dlists for TP-heterogeneous slice transfers.

        Src dlist shared across decode peers (same TP size). prefill_tp < decode_tp:
        interleave num_groups per token, peers select via head_group_idx.
        prefill_tp > decode_tp: num_groups=1. Dst dlist is per-peer.
        """
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )

        decode_tp_size = decode_kv_args.decode_tp_size
        dst_kv_item_len = decode_kv_args.dst_kv_item_len
        prefill_tp_size = self.attn_tp_size

        page_size = self.kv_args.page_size

        total_kv_heads = getattr(self.kv_args, "total_kv_head_num", 0)
        if total_kv_heads <= 0:
            total_kv_heads = self.kv_args.kv_head_num * prefill_tp_size

        dst_heads_per_rank = max(1, total_kv_heads // decode_tp_size)
        bytes_per_head_slice = dst_kv_item_len // page_size // dst_heads_per_rank

        if prefill_tp_size > decode_tp_size:
            # Multiple prefill ranks feed one decode rank: each prefill rank sends
            # all its src heads to a specific head-range in the decode rank.
            _, num_heads_to_send, dst_head_start, _ = compute_head_slice_params(
                prefill_tp_size,
                decode_tp_size,
                self.kv_args.engine_rank,
                decode_kv_args.decode_tp_rank,
                total_kv_heads,
            )
            num_groups = 1
            head_group_idx = 0
            dst_head_offset = dst_head_start * bytes_per_head_slice
        else:
            # One prefill rank feeds multiple decode ranks: interleave num_groups
            # head-groups in the src dlist so each decode rank picks its slice.
            src_head_start, num_heads_to_send, _, _ = compute_head_slice_params(
                prefill_tp_size,
                decode_tp_size,
                self.kv_args.engine_rank,
                decode_kv_args.decode_tp_rank,
                total_kv_heads,
            )
            # One group per UNIQUE head-slice, not per decode rank: replicating
            # ranks share one, and over-counting addresses past the registered
            # KV region, where prep_xfer_dlist raises NIXL_ERR_NOT_FOUND.
            dst_replication = max(1, decode_tp_size // total_kv_heads)
            num_groups = decode_tp_size // prefill_tp_size // dst_replication
            head_group_idx = src_head_start // dst_heads_per_rank
            dst_head_offset = 0

        src_kv_item_len = self.kv_args.kv_item_lens[0]
        bytes_per_token_to_send = num_heads_to_send * bytes_per_head_slice
        bytes_per_token_dst = dst_kv_item_len // page_size
        # One run per region below relies on tokens (and src head groups) tiling
        # a slot exactly; otherwise the runs would address the wrong bytes.
        assert page_size * num_groups * bytes_per_token_to_send == src_kv_item_len
        assert page_size * bytes_per_token_dst == dst_kv_item_len

        # The PP helper only selects by position, so it slices keys as it would
        # pointer lists.
        src_k, src_v, dst_k, dst_v, layers_pp = self.get_mha_kv_ptrs_with_pp(
            list(self._local_keys.kv), list(self._peers[peer_name].keys.kv)
        )
        src_keys = list(src_k[:layers_pp]) + list(src_v[:layers_pp])
        dst_keys = list(dst_k[:layers_pp]) + list(dst_v[:layers_pp])
        num_ptr_pairs = len(src_keys)

        num_slots = self.kv_args.kv_data_lens[0] // src_kv_item_len

        # Src dlist built once and shared. One run per region: [slot, token, group]
        # is one dense progression of head slices, the flat index
        # expand_page_indices_for_slice computes.
        if self._slice_src is None:
            src_runs = [
                StridedRun(
                    key=key,
                    offset=0,
                    length=bytes_per_token_to_send,
                    stride=bytes_per_token_to_send,
                    count=num_slots * page_size * num_groups,
                )
                for key in src_keys
            ]
            self.transport.prepare(remote=None, layout=_KV_SLICE_LAYOUT, runs=src_runs)
            self._slice_src = _SliceSrcGeometry(
                num_groups=num_groups, num_ptr_pairs=num_ptr_pairs, num_slots=num_slots
            )

        # Dst dlist per-peer; use decode's slot count (may exceed prefill's).
        num_slots_dst = (
            decode_kv_args.dst_num_slots
            if decode_kv_args.dst_num_slots is not None
            else num_slots
        )
        # One run per region over (slot, token): this peer's head slice sits at
        # dst_head_offset in every token, bytes_per_token_dst apart.
        dst_runs = [
            StridedRun(
                key=key,
                offset=dst_head_offset,
                length=bytes_per_token_to_send,
                stride=bytes_per_token_dst,
                count=num_slots_dst * page_size,
            )
            for key in dst_keys
        ]
        self.transport.prepare(
            remote=self._remote(peer_name), layout=_KV_SLICE_LAYOUT, runs=dst_runs
        )
        self._slice_dst[peer_name] = _SliceDstGeometry(
            num_slots=num_slots_dst, head_group_idx=head_group_idx
        )

    def _init_mixed_equal_tp_prep_handles(
        self,
        peer_info: KVArgsRegisterInfo,
        mem_segments: List[_KVXferMemSegment],
    ):
        prepared_segments = []
        for seg in mem_segments:
            src_layout = _kv_segment_layout(
                start=seg.start, end=seg.end, mem_kind=seg.src_mem_kind
            )
            if not self.transport.is_prepared(remote=None, layout=src_layout):
                self._prep_equal_tp_dlist(
                    peer_name="",
                    layout=src_layout,
                    keys=self._local_keys.kv[seg.start : seg.end],
                    kv_item_lens=self.kv_args.kv_item_lens[seg.start : seg.end],
                    kv_data_lens=self.kv_args.kv_data_lens[seg.start : seg.end],
                    num_slots=self._num_slots_src,
                )

            dst_num_slots = (
                peer_info.dst_num_slots
                if peer_info.dst_num_slots is not None
                else self._num_slots_src
            )
            dst_kv_item_lens = peer_info.dst_kv_item_lens[seg.start : seg.end]
            dst_kv_data_lens = [
                item_len * dst_num_slots for item_len in dst_kv_item_lens
            ]
            dst_layout = _kv_segment_layout(
                start=seg.start, end=seg.end, mem_kind=seg.dst_mem_kind
            )
            self._prep_equal_tp_dlist(
                peer_name=peer_info.agent_name,
                layout=dst_layout,
                keys=self._peers[peer_info.agent_name].keys.kv[seg.start : seg.end],
                kv_item_lens=dst_kv_item_lens,
                kv_data_lens=dst_kv_data_lens,
                num_slots=peer_info.dst_num_slots,
                kv_xfer_lens=self.kv_args.kv_item_lens[seg.start : seg.end],
            )
            prepared_segments.append(
                KVXferPreparedSegment(
                    start=seg.start,
                    end=seg.end,
                    src_layout=src_layout,
                    dst_layout=dst_layout,
                    dst_num_slots=dst_num_slots,
                )
            )
        peer_info.kv_xfer_segments = prepared_segments

    def _build_transfer_dst_indices(
        self, *, peer_info: KVArgsRegisterInfo, n_src: int, n_dst: int
    ) -> List[int]:
        """Map source entries to destination entries for this transfer.

        PP or DSA cache layer split over a plain MLA pool uses its layer span.
        All other layouts use explicit layer IDs, or positional pairing for non-PP.
        """
        use_mla_offsets = (
            n_src != n_dst
            and not self.kv_args.kv_layer_ids
            and not peer_info.dst_kv_layer_ids
            and self.is_mla_backend
            and not self.is_hybrid_mla_backend
            and not self.kv_args.mla_compression_ratios
        )
        if not use_mla_offsets:
            pairs = build_transfer_entry_pairs(
                self.kv_args.kv_layer_ids,
                peer_info.dst_kv_layer_ids,
                n_src,
                n_dst,
                allow_positional_fallback=self.pp_size == 1,
            )
            return [j for _, j in pairs]

        start, end = self._mla_kv_entry_span_with_pp(n_src)
        # Bootstrap admits a peer running our pp or 1, so a peer that does not cover the
        # span is a matched-pp stage above 0, whose entries start at its own index 0.
        if end > n_dst:
            pairs = build_transfer_entry_pairs(
                self.kv_args.kv_layer_ids,
                peer_info.dst_kv_layer_ids,
                n_src,
                n_dst,
                allow_positional_fallback=False,
            )
            return [j for _, j in pairs]

        # Map local target layers and append draft KV from the decode pool's tail.
        _, indices, _ = self.get_mla_kv_ptrs_with_pp(
            list(range(n_src)), list(range(n_dst))
        )
        src_item_lens = list(self.kv_args.kv_item_lens)
        dst_item_lens = [peer_info.dst_kv_item_lens[j] for j in indices]
        if src_item_lens != dst_item_lens:
            # Disagreeing cell sizes mean the peers did not build the same KV geometry;
            # writing anyway would silently corrupt the peer's pool.
            raise RuntimeError(
                "MLA layer-offset transfer (PP or DSA cache layer split): decode KV "
                f"cell geometry differs from prefill over layers [{start}, {end}): "
                f"prefill item_lens="
                f"{src_item_lens}, decode item_lens={dst_item_lens}"
            )
        return indices

    def _unified_wire_layout(self) -> Optional[dict]:
        if not self.enable_unified_memory:
            return None
        return {
            "version": 1,
            "page_size": self.kv_args.page_size,
            "state_types": list(self.kv_args.state_types or []),
            "state_wire_keys": list(self.kv_args.state_wire_keys or []),
        }

    def _validate_unified_peer(self, peer_info: KVArgsRegisterInfo) -> None:
        """Validate a peer's whole-entry geometry at registration.

        Arena capacity may differ, but page/slot layouts and TP must match.
        The explicit wire marker also rejects a legacy or non-unified peer
        whose single-layer buffer happens to have the same entry size.
        """
        layout = self._unified_wire_layout()
        remote_layout = peer_info.dst_unified_layout
        if layout is None and remote_layout is None:
            return
        if layout != remote_layout:
            raise ValueError(
                "NIXL unified-memory PD layout mismatch: both peers must enable "
                "unified memory with the same page size and state components "
                f"(prefill={layout}, decode={remote_layout})"
            )
        if self.attn_tp_size != peer_info.decode_tp_size:
            raise ValueError(
                "NIXL unified-memory PD requires equal prefill/decode attention "
                "TP sizes; whole-entry state cannot be TP-resliced"
            )
        if (
            len(self.kv_args.kv_data_ptrs) != 1
            or len(peer_info.dst_kv_ptrs) != 1
            or self.kv_args.kv_item_lens != peer_info.dst_kv_item_lens
            or self.kv_args.kv_data_mem_kinds != peer_info.dst_kv_mem_kinds
            or self.kv_args.state_item_lens != peer_info.dst_state_item_lens
            or [len(ptrs) for ptrs in self.kv_args.state_data_ptrs]
            != [len(ptrs) for ptrs in peer_info.dst_state_data_ptrs]
        ):
            raise ValueError(
                "NIXL unified-memory PD entry geometry mismatch: KV pages and "
                "all state slots must have matching byte strides and regions"
            )

    def _prepare_payload_xfer(self, peer_info: KVArgsRegisterInfo):
        if peer_info.layout_error:
            raise ValueError(peer_info.layout_error)
        # If prefill does not run speculative decoding (the usual case),
        # decode with speculative decoding will have more kv items.
        # Prefill having more kv items is impossible.
        n_src = len(self.kv_args.kv_item_lens)
        n_dst = len(peer_info.dst_kv_item_lens)
        if n_dst < n_src:
            raise ValueError(
                "NIXL PD transfer: decode registered fewer KV regions "
                f"({n_dst}) than prefill ({n_src}); unexpected geometry"
            )
        if n_src == 0:
            return
        decode_only_spec_dec = n_dst > n_src

        if peer_info.requires_dcp_relayout:
            dst_indices = resolve_dcp_dst_entry_indices(
                self.kv_args.kv_layer_ids,
                peer_info.dst_kv_layer_ids,
                n_src,
                n_dst,
            )
            peer_info.dcp_dst_region_indices = dst_indices
            dst_kv_mem_kinds = [peer_info.dst_kv_mem_kinds[j] for j in dst_indices]
            dst_kv_item_lens = [peer_info.dst_kv_item_lens[j] for j in dst_indices]
            dst_mem_kind = _homogeneous_kv_mem_kind(
                dst_kv_mem_kinds,
                "PD DCP destination",
            )
            peer_info.dst_homogeneous_mem_kind = dst_mem_kind
            peer_info.dcp_token_item_lens = self.prepare_dcp_token_item_lens(
                dst_kv_item_lens,
                peer_info.dst_dcp_size,
                draft_rows_collapsed=peer_info.dst_draft_rows_dcp_collapsed,
            )
            return

        if (
            self.is_mla_backend
            or self.is_hybrid_mla_backend
            or peer_info.decode_tp_size == self.attn_tp_size
        ):
            dst_mem_kind = None
            try:
                dst_mem_kind = _homogeneous_kv_mem_kind(
                    peer_info.dst_kv_mem_kinds, "destination"
                )
            except NotImplementedError:
                if decode_only_spec_dec:
                    raise NotImplementedError(
                        "NIXL PD transfer does not support HiSparse combined with "
                        "decode-only speculative decoding."
                    )
                mem_segments = _kv_xfer_mem_segments(
                    self.kv_args.kv_data_mem_kinds, peer_info.dst_kv_mem_kinds
                )
                if not mem_segments:
                    raise ValueError("NIXL KV transfer has no KV memory segments")
                self._init_mixed_equal_tp_prep_handles(peer_info, mem_segments)
                return

            if decode_only_spec_dec and dst_mem_kind != "VRAM":
                raise NotImplementedError(
                    "NIXL PD transfer does not support HiSparse combined with "
                    "decode-only speculative decoding."
                )

            peer_info.dst_homogeneous_mem_kind = dst_mem_kind
            # Build the shared src dlist on the first equal-TP/MLA peer; later
            # peers reuse it. Skipped entirely on heterogeneous-TP-only setups.
            if not self.transport.is_prepared(remote=None, layout=_KV_LAYOUT):
                self._init_equal_tp_prep_handle(
                    "",
                    self._local_keys.kv,
                    num_slots=self._num_slots_src,
                )
            dst_num_slots = (
                peer_info.dst_num_slots
                if peer_info.dst_num_slots is not None
                else self._num_slots_src
            )

            dst_indices = self._build_transfer_dst_indices(
                peer_info=peer_info, n_src=n_src, n_dst=n_dst
            )
            dst_kv_item_lens = [peer_info.dst_kv_item_lens[j] for j in dst_indices]
            dst_kv_data_lens = [
                item_len * dst_num_slots for item_len in dst_kv_item_lens
            ]
            peer_kv_keys = self._peers[peer_info.agent_name].keys.kv
            self._init_equal_tp_prep_handle(
                peer_info.agent_name,
                [peer_kv_keys[j] for j in dst_indices],
                num_slots=peer_info.dst_num_slots,
                kv_item_lens=dst_kv_item_lens,
                kv_data_lens=dst_kv_data_lens,
                kv_xfer_lens=self.kv_args.kv_item_lens,
            )
        else:
            dst_mem_kind = _homogeneous_kv_mem_kind(
                peer_info.dst_kv_mem_kinds, "destination"
            )
            peer_info.dst_homogeneous_mem_kind = dst_mem_kind
            if dst_mem_kind != "VRAM":
                raise NotImplementedError(
                    "NIXL heterogeneous-TP direct-to-host KV transfer is not "
                    "implemented safely yet"
                )
            self._init_hetero_tp_prep_handle(peer_info.agent_name, peer_info)

    def transfer_worker(self, queue: FastQueue, staging_buffer=None, worker_index=0):
        # Per-worker staging strategy: lazy-created on first chunk so we
        # see kv_buffer_tensors (set by ModelRunner after engine init).
        # Never cache on self -- multiple workers would race the ring.
        staging_strategy = None
        # The wait_event wait is this thread's first device call; with no device
        # bound it opens a context on device 0 on every rank not on GPU 0.
        device_bound = False

        while True:
            kv_chunk: TransferKVChunk = queue.get()
            room = kv_chunk.room
            handles: List[Any] = []
            settle_timed_out = False
            room_transfer_infos = None
            try:
                if room not in self.request_status:
                    logger.debug(
                        "Skipping chunk for room %s because it has been cleared",
                        room,
                    )
                    self.note_send_finished(room, kv_chunk.send_record)
                    self._pop_staging_outstanding(room)
                    if self.enable_deferred_decode_kv_release:
                        # clear() keeps the target while a chunk is counted.
                        self._maybe_ack_drained_abort(room)
                    continue

                # Counted at dequeue, before the status check, so
                # `outstanding == 0` means nothing is dequeued or in flight --
                # the predicate the abort ack relies on. The flag survives
                # re-enqueue on defer.
                if not kv_chunk.staging_counted:
                    self._add_staging_outstanding(room, 1)
                    kv_chunk.staging_counted = True

                # Same wait as mooncake's worker: before reading source KV, skipped
                # for a failed room, cleared so a deferred re-enqueue does not wait.
                if kv_chunk.wait_event is not None:
                    if self.check_status(room) != KVPoll.Failed:
                        if not device_bound:
                            torch.get_device_module(get_device().device).set_device(
                                self.kv_args.gpu_id
                            )
                            device_bound = True
                        kv_chunk.wait_event.synchronize()
                    kv_chunk.wait_event = None

                if (
                    kv_chunk.indices_event is not None
                    and self.check_status(room) != KVPoll.Failed
                ):
                    if not device_bound:
                        torch.get_device_module(get_device().device).set_device(
                            self.kv_args.gpu_id
                        )
                        device_bound = True
                    kv_chunk.indices_event.synchronize()
                    kv_chunk.indices_event = None
                if self.check_status(room) == KVPoll.Failed:
                    self.note_send_finished(room, kv_chunk.send_record)
                    self._pop_staging_outstanding(room)
                    if self.enable_deferred_decode_kv_release:
                        # Skipped => nothing written for this aborted room; ack.
                        self._maybe_ack_drained_abort(room)
                    continue

                if isinstance(kv_chunk.prefill_kv_indices, torch.Tensor):
                    kv_chunk.prefill_kv_indices = kv_chunk.prefill_kv_indices.numpy()

                room_transfer_infos = self.transfer_infos.get(room)
                if room_transfer_infos is None:
                    logger.debug(
                        "Skipping chunk for room %s because its transfer metadata "
                        "has been cleared",
                        room,
                    )
                    self.note_send_finished(room, kv_chunk.send_record)
                    self._pop_staging_outstanding(room)
                    if self.enable_deferred_decode_kv_release:
                        self._maybe_ack_drained_abort(room)
                    continue

                # Lazily build a per-worker staging strategy bound to this
                # worker's private staging buffer (matches mooncake).
                if (
                    self.enable_staging
                    and staging_strategy is None
                    and staging_buffer is not None
                ):
                    staging_strategy = self._try_create_staging_strategy(staging_buffer)

                self.update_status(room, KVPoll.Transferring)
                packer = (
                    self._kv_packers[worker_index] if self.enable_kv_packing else None
                )

                reqs_to_be_processed = list(room_transfer_infos.values())
                # Sent after the loop, one pack-buffer window at a time.
                dcp_reqs = []

                # Set when staging allocation/watermark is not yet ready and
                # the chunk has been re-enqueued. We then break out of the
                # per-req loop and `continue` the worker main loop without
                # touching room status -- the next pop will retry.
                staging_deferred = False

                for req in reqs_to_be_processed:
                    assert room == req.room
                    if req.is_dummy:
                        continue

                    assert req.agent_name in self.decode_kv_args_table
                    dst_info = self.decode_kv_args_table[req.agent_name]
                    self.validate_aux_buffers(
                        dst_info.dst_aux_ptrs, dst_info.dst_aux_item_lens
                    )
                    if dst_info.layout_error:
                        raise ValueError(dst_info.layout_error)
                    decode_tp_size = dst_info.decode_tp_size
                    if self.kv_shard_state_peer_only:
                        # Every prefill rank checks, not only the state peer:
                        # a decode that cannot pair would otherwise finish
                        # without its state or with only some KV pages.
                        kv_shard_mismatch = self._kv_shard_peer_mismatch(
                            decode_tp_size
                        ) or self._kv_shard_fan_in_mismatch(req.required_dst_info_num)
                        if kv_shard_mismatch is not None:
                            raise RuntimeError(kv_shard_mismatch)

                    # Skip KV RDMA transfer when there are no pages to send
                    # (e.g., decode-side radix cache matched the entire prefix).
                    # Aux data is still sent below when is_last_chunk=True.
                    if (
                        len(kv_chunk.prefill_kv_indices) > 0
                        and self.kv_args.kv_data_ptrs
                    ):
                        is_dcp_transfer = dst_info.requires_dcp_relayout
                        if not is_dcp_transfer:
                            chunked_dst_kv_indice = req.dst_kv_indices[
                                kv_chunk.index_slice
                            ]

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

                        src_prefill_kv_indices = kv_chunk.prefill_kv_indices

                        # Decide which kv send path to use:
                        #   1. Staging (heterogeneous TP, both sides have
                        #      registered staging, watermark/alloc ready)
                        #   2. send_kvcache (MLA or homogeneous TP)
                        #   3. send_kvcache_slice (heterogeneous TP fallback,
                        #      or staging hard-failed for this chunk)
                        use_staging = (
                            self.enable_staging
                            and staging_strategy is not None
                            and not self.is_mla_backend
                            and not self.is_hybrid_mla_backend
                            and decode_tp_size != self.attn_tp_size
                            and (
                                dst_info.staging_base_ptr != 0
                                or dst_info.staging_total_size != 0
                            )
                        )

                        kv_handles = None
                        if use_staging:
                            kv_handles, deferred, staging_chunk_idx = (
                                self._do_staging_transfer(
                                    staging_strategy,
                                    kv_chunk,
                                    src_prefill_kv_indices,
                                    req,
                                    dst_info,
                                    queue,
                                )
                            )
                            if deferred:
                                # Chunk re-enqueued; stop processing remaining
                                # reqs for this chunk and let the worker loop
                                # pick it up again on the next pop.
                                staging_deferred = True
                                break

                        if kv_handles is None:
                            if is_dcp_transfer:
                                dcp_reqs.append(req)
                            elif (
                                self.is_mla_backend
                                or self.is_hybrid_mla_backend
                                or decode_tp_size == self.attn_tp_size
                            ):
                                if dst_info.kv_xfer_segments is None:
                                    if dst_info.dst_homogeneous_mem_kind is None:
                                        raise RuntimeError(
                                            "Missing NIXL destination KV memory kind"
                                        )
                                    kv_handles = self.send_kvcache(
                                        req.agent_name,
                                        src_prefill_kv_indices,
                                        chunked_dst_kv_indice,
                                    )
                                else:
                                    kv_handles = self.send_kvcache_mixed(
                                        req.agent_name,
                                        src_prefill_kv_indices,
                                        chunked_dst_kv_indice,
                                    )
                            elif (
                                self.enable_kv_packing
                                and self.attn_tp_size < decode_tp_size
                            ):
                                self._send_packed_kvcache(
                                    packer=packer,
                                    peer_name=req.agent_name,
                                    src_pages=src_prefill_kv_indices,
                                    dst_pages=chunked_dst_kv_indice,
                                    handles=handles,
                                )
                            elif (
                                self._cp_slice_pack_buffers
                                and decode_tp_size == self.state_tp_size
                                and not getattr(
                                    self._cp_slice_pack_buffers[worker_index],
                                    "nixl_poisoned",
                                    False,
                                )
                            ):
                                self.send_kvcache_slice_packed(
                                    req.agent_name,
                                    src_prefill_kv_indices,
                                    chunked_dst_kv_indice,
                                    self._cp_slice_pack_buffers[worker_index],
                                    handles,
                                )
                            else:
                                kv_handles = self.send_kvcache_slice(
                                    req.agent_name,
                                    src_prefill_kv_indices,
                                    chunked_dst_kv_indice,
                                )

                        if kv_handles:
                            handles.extend(kv_handles)
                            if use_staging:
                                # The next peer may gather into the same source
                                # staging buffer. Wait before reusing it and
                                # before allowing decode to scatter this write.
                                settled, failed = self._await_handles(
                                    kv_handles, failure_seen=False
                                )
                                if not settled:
                                    settle_timed_out = True
                                if not settled or failed:
                                    raise RuntimeError(
                                        f"NIXL staging transfer failed room={room}"
                                    )
                                self.send_chunk_ready(
                                    room=room,
                                    chunk_idx=staging_chunk_idx,
                                    page_start=kv_chunk.index_slice.start,
                                    num_pages=len(kv_chunk.prefill_kv_indices),
                                    writer_id=req.agent_name,
                                    targets=[(req.endpoint, req.dst_port)],
                                )

                    if kv_chunk.is_last_chunk:
                        dst_info = self.decode_kv_args_table[req.agent_name]
                        if kv_chunk.prefill_aux_index is None:
                            raise RuntimeError("Missing aux index for last chunk")
                        if self.kv_shard_state_peer_only and not self._is_request_peer(
                            dst_info.decode_tp_rank
                        ):
                            # KV pages only; the peer sends state and aux.
                            continue
                        if kv_chunk.state_indices:
                            state_xfer_handles = self.maybe_send_extra(
                                req.agent_name,
                                kv_chunk.state_indices,
                                dst_info.dst_state_data_ptrs,
                                req.dst_state_indices,
                                decode_tp_size,
                                decode_tp_rank=dst_info.decode_tp_rank,
                                dst_state_item_lens=dst_info.dst_state_item_lens,
                                dst_state_dim_per_tensor=dst_info.dst_state_dim_per_tensor,
                                dst_state_layer_ids=dst_info.dst_state_layer_ids,
                                packer=packer,
                                packed_handles=handles,
                            )
                            for state_xfer_handle in state_xfer_handles:
                                handles.append(state_xfer_handle)

                        # One rank per decode slot writes the aux row.
                        if self._is_aux_writer(
                            dst_tp_rank=dst_info.decode_tp_rank,
                            dst_attn_tp_size=dst_info.decode_tp_size,
                        ):
                            handles.extend(
                                self.send_aux(
                                    req.agent_name,
                                    kv_chunk.prefill_aux_index,
                                    dst_info.dst_aux_ptrs,
                                    dst_info.dst_aux_item_lens,
                                    req.dst_aux_index,
                                )
                            )

                if dcp_reqs and not staging_deferred:
                    if not self._send_kvcache_dcp_windows(
                        kv_chunk, dcp_reqs, worker_index, handles
                    ):
                        settle_timed_out = True
                        raise RuntimeError(f"NIXL DCP transfer for room {room} failed")

                settled, failed = self._await_handles(handles, failure_seen=False)
                if not settled:
                    settle_timed_out = True
                    raise _NixlWritesTracked(
                        f"NIXL transfer for room {room} left a handle running "
                        f"{NIXL_ERR_SETTLE_TIMEOUT_S}s after a peer handle failed"
                    )
                if failed:
                    raise RuntimeError(f"SHM transfer for room {room} failed")

                if staging_deferred:
                    # Drain posted writes before the retry reuses this worker's
                    # packing buffers; the re-enqueued chunk stays counted.
                    continue
                # Clear with the decrement: the failure path below reads this
                # flag, so a raise after this point must not uncount twice.
                self.note_send_finished(room, kv_chunk.send_record)
                kv_chunk.staging_counted = False
                self._add_staging_outstanding(room, -1)
                if self.enable_deferred_decode_kv_release:
                    # Handles all DONE => this room's writes landed; ack if it
                    # was aborted and nothing else is outstanding.
                    self._maybe_ack_drained_abort(room)
                if kv_chunk.is_last_chunk:
                    self.conclude_transfer(bootstrap_room=room, status=KVPoll.Success)

                # Drop per-room state only when no chunk is still outstanding and
                # the room has concluded: Success, or a Failed *last* chunk. A
                # non-last Failed chunk keeps the room (more chunks may follow); a
                # late chunk for an already-Failed room is skipped at loop top.
                if self._staging_outstanding.get(room, 0) <= 0 and (
                    self.check_status(room) == KVPoll.Success
                    or (
                        kv_chunk.is_last_chunk
                        and self.check_status(room) == KVPoll.Failed
                    )
                ):
                    self.transfer_infos.pop(room, None)
                    self.req_to_decode_prefix_len.pop(room, None)
                    if self.enable_staging and self._staging_ctx is not None:
                        self._staging_ctx.prefetched_rooms.discard(room)
                        # Snapshot first: the scheduler thread adds concurrently.
                        for k in list(self._staging_ctx.prefetch_requested):
                            if k[0] == room:
                                self._staging_ctx.prefetch_requested.discard(k)
                    # Last: under deferred allocation this releases the room's
                    # Success, and a recompute may then reuse the room.
                    self._pop_staging_outstanding(room)
            except Exception as e:
                # Catch all exceptions to prevent silently killing this
                # worker thread, but still propagate via failure_exception().
                if isinstance(e, _NIXL_TRANSPORT_ERRORS) or isinstance(
                    e.__cause__, _NIXL_TRANSPORT_ERRORS
                ):
                    logger.warning(f"NIXL transport error for room {room}: {e}")
                else:
                    logger.exception(
                        f"Unexpected transfer worker error for room {room}"
                    )
                # An exception raised while the batch was still being built
                # leaves the handles posted so far running, so settle here too
                # rather than only after the barrier.
                notify = False
                if not settle_timed_out:
                    notify, _ = self._await_handles(handles, failure_seen=True)
                if notify:
                    if (
                        isinstance(e, _NixlPostError)
                        and self.enable_deferred_decode_kv_release
                    ):
                        # The rejected request is not in `handles`, so its writes
                        # may still land; leave the room to decode's release timeout.
                        self.poison_deferred_ack_room(room)
                    self.conclude_failure(bootstrap_room=room, failure_reason=str(e))
                    # Every handle settled => the writes are done, but the
                    # normal-path decrement was never reached, so without this
                    # the room's abort ack could never fire.
                    if kv_chunk.staging_counted:
                        kv_chunk.staging_counted = False
                        self._add_staging_outstanding(room, -1)
                    if self.enable_deferred_decode_kv_release:
                        self._maybe_ack_drained_abort(room)
                else:
                    # A handle can still write into the decode's KV pages, so
                    # leave the room to the decode's waiting timeout rather
                    # than telling it those pages are free.
                    self.record_failure(room, str(e))
                    self.update_status(room, KVPoll.Failed)
                    # The final barrier owns all posted handles. An aux create
                    # failure also leaves every earlier write accounted for.
                    try:
                        deferred = not isinstance(
                            e, _NixlPostError
                        ) and self._defer_shm_drain(
                            kv_chunk,
                            handles,
                            writes_tracked=isinstance(e, _NixlWritesTracked),
                        )
                    except Exception:
                        logger.exception(
                            "Cannot establish SHM drain ownership for room %s", room
                        )
                        deferred = False
                    if not deferred:
                        self.poison_deferred_ack_room(room)
                # Settle first; NIXL 1.3.0 undoes a reload when an old handle fails.
                # room_transfer_infos survives the sender's clear() of this room.
                self._reload_invalidated_peers(room_transfer_infos or {})

    def init_engine(self):
        backend = envs.SGLANG_DISAGGREGATION_NIXL_BACKEND.get()
        if self.enable_unified_memory and (
            not get_platform().is_cuda or backend != "UCX"
        ):
            raise ValueError("NIXL unified-memory PD currently requires CUDA and UCX")
        num_threads = 8 if self.disaggregation_mode == DisaggregationMode.PREFILL else 0
        backend_params = json.loads(
            envs.SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS.get()
        )
        if not isinstance(backend_params, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in backend_params.items()
        ):
            raise ValueError(
                "SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS must be a JSON object "
                "with string keys and string values"
            )
        if backend == "UCX" and self.kv_args.ib_device:
            if os.environ.get("UCX_NET_DEVICES"):
                logger.warning(
                    "UCX_NET_DEVICES is set; ignoring --disaggregation-ib-device "
                    "for NIXL UCX. Per-GPU CLI device mappings will not be applied."
                )
            else:
                device_list = _resolve_ucx_device_list(
                    self.kv_args.ib_device, self.kv_args.gpu_id
                )
                if device_list is not None:
                    existing = backend_params.get("device_list")
                    if (
                        existing is not None
                        and ", ".join(name.strip() for name in existing.split(","))
                        != device_list
                    ):
                        raise ValueError(
                            "Conflicting NIXL UCX device_list in "
                            "SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS and "
                            "--disaggregation-ib-device. Configure only one "
                            "device selection or make them agree."
                        )
                    backend_params["device_list"] = device_list
                    logger.info(
                        "NIXL UCX device binding: gpu_id=%s, engine_rank=%s, "
                        "device_list=%s",
                        self.kv_args.gpu_id,
                        self.kv_args.engine_rank,
                        device_list,
                    )
        self.transport = NixlTransport.create(
            backend=backend,
            backend_params=backend_params,
            num_threads=num_threads,
            gpu_id=self.kv_args.gpu_id,
            init_timeout_s=envs.SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT.get(),
        )
        logger.info(f"NIXL KVManager initialized with backend: {backend}")

    def register_buffer_to_engine(self):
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
        devices = _buffer_devices(
            keys=self._local_keys,
            kv_mem_kinds=self.kv_args.kv_data_mem_kinds,
            gpu_id=self.kv_args.gpu_id,
        )
        self.transport.register_all(
            [
                Registration(key=key, ptr=ptr, length=lens[key], device=devices[key])
                for key, ptr in keyed_ptrs
                # A zero-pointer state tensor stays unregistered; nothing writes it.
                if ptr != 0 or key.kind != BufferKind.STATE
            ]
        )

    def _import_peer(self, decode_kv_args: KVArgsRegisterInfo) -> PeerBuffers:
        # Keys follow the registration message's field order, as on decode.
        ptrs = (
            decode_kv_args.dst_kv_ptrs,
            decode_kv_args.dst_aux_ptrs,
            decode_kv_args.dst_state_data_ptrs,
        )
        keys = BufferKeys.for_buffers(*ptrs)
        bases = dict(keys.pair(*ptrs))
        devices = _buffer_devices(
            keys=keys,
            kv_mem_kinds=decode_kv_args.dst_kv_mem_kinds,
            gpu_id=decode_kv_args.gpu_id,
        )
        if decode_kv_args.staging_base_ptr:
            bases[PEER_STAGING_KEY] = decode_kv_args.staging_base_ptr
            devices[PEER_STAGING_KEY] = decode_kv_args.gpu_id
        remote = self.transport.import_registration(
            agent_name=decode_kv_args.agent_name,
            metadata=decode_kv_args.agent_metadata,
            bases=bases,
            devices=devices,
        )
        return PeerBuffers(remote=remote, keys=keys)

    def _add_remote_peer(self, decode_kv_args: KVArgsRegisterInfo):
        agent_name = decode_kv_args.agent_name
        # Once prepared, buffers may still be in use even if a later
        # REGISTER was malformed.
        if agent_name in self._peers:
            logger.info(f"Peer {agent_name} was already registered, ignoring.")
            return
        decode_kv_args.requires_dcp_relayout = self.requires_dcp_relayout(
            decode_kv_args.dst_dcp_size, decode_kv_args.dst_dcp_rank
        )
        decode_kv_args.layout_error = None
        try:
            self._validate_unified_peer(decode_kv_args)
            self._validate_shm_peer(decode_kv_args)
            src_format = self.kv_args.dsa_kv_format
            dst_format = decode_kv_args.dst_dsa_kv_format
            if src_format and dst_format and src_format != dst_format:
                raise ValueError(
                    f"NIXL DSA KV format mismatch: prefill={src_format}, decode={dst_format}"
                )
            if not decode_kv_args.requires_dcp_relayout and (
                self.is_mla_backend
                or self.is_hybrid_mla_backend
                or self.attn_tp_size == decode_kv_args.decode_tp_size
            ):
                src = self.kv_args.kv_item_lens
                indices = self._build_transfer_dst_indices(
                    peer_info=decode_kv_args,
                    n_src=len(src),
                    n_dst=len(decode_kv_args.dst_kv_item_lens),
                )
                dst = [decode_kv_args.dst_kv_item_lens[i] for i in indices]
                # Native host dlists use the source byte count and destination
                # stride separately. With an unmarked DSA peer we cannot tell
                # a wider encoded row from page padding; keep exact strides.
                if any(
                    size > stride
                    or (
                        size < stride
                        and (
                            decode_kv_args.dst_kv_mem_kinds[j] != "DRAM"
                            or src_format != dst_format
                        )
                    )
                    for size, stride, j in zip(src, dst, indices, strict=True)
                ):
                    raise ValueError(
                        f"NIXL KV layout mismatch: prefill item strides {src}, "
                        f"decode item strides {dst}. Configure compatible DSA "
                        "backends and KV layouts on both peers."
                    )
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            decode_kv_args.layout_error = str(exc)
        # Retain rejected metadata only to report the error to later requests;
        # it must never produce KV, state, or aux writes.
        if decode_kv_args.layout_error:
            self.decode_kv_args_table[agent_name] = decode_kv_args
            logger.error(
                "Rejected NIXL peer %s: %s",
                agent_name,
                decode_kv_args.layout_error,
            )
            return
        if decode_kv_args.requires_dcp_relayout:
            self._init_dcp_pack_buffers_once(decode_kv_args.dst_dcp_size)
        self._peers[agent_name] = self._import_peer(decode_kv_args)
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            try:
                self.check_peer_aux_buffer_count(
                    agent_name, len(decode_kv_args.dst_aux_ptrs)
                )
                self._prepare_payload_xfer(decode_kv_args)
                self._prepare_state_xfer(decode_kv_args)
            except Exception:
                # No transfer can use this new peer yet. Allow REGISTER to retry.
                peer = self._peers.pop(agent_name)
                self.transport.discard_registration(peer.remote)
                raise
        self.decode_kv_args_table[agent_name] = decode_kv_args

    def _reload_invalidated_peers(self, room_transfer_infos: Dict[str, Any]) -> None:
        # NIXL drops a peer's metadata after a remote-disconnect error and never
        # restores it; reload it from the registration we already hold.
        for agent_name in list(room_transfer_infos):
            peer = self._peers.get(agent_name)
            # A peer with an incompatible layout is never imported.
            if peer is None:
                continue
            remote = peer.remote
            try:
                if self.transport.is_loaded(remote):
                    continue
                with self._peer_reload_lock:
                    if self.transport.is_loaded(remote):
                        continue
                    now = time.monotonic()
                    last = self._peer_reload_times.get(agent_name)
                    if last is not None and now - last < _PEER_RELOAD_MIN_INTERVAL_S:
                        continue
                    self._peer_reload_times[agent_name] = now
                    logger.warning(
                        "NIXL invalidated remote agent %s; reloading its metadata",
                        agent_name,
                    )
                    # Every room with this peer has the same peer set and shards to
                    # this worker, so none writes to it while reload() rebuilds.
                    # State is planned again after the load: a state dlist that
                    # fails to rebuild leaves state generic, not the peer dropped.
                    self._prepared_state_plans.pop(agent_name, None)
                    self.transport.discard_prepared(remote=remote, layout=_STATE_LAYOUT)
                    self.transport.reload(remote)
                    self._prepare_state_xfer(self.decode_kv_args_table[agent_name])
            except Exception:
                logger.exception(
                    "Failed to reload NIXL metadata for remote agent %s", agent_name
                )

    def _send_kvcache_generic(
        self,
        peer_name: str,
        item_lens: list[int],
        prefill_data_indices: npt.NDArray[np.int32],
        dst_data_indices: npt.NDArray[np.int32],
        state_type: Optional[StateType] = None,
        force_flat: bool = False,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        dst_item_lens: Optional[List[int]] = None,
        *,
        src_keys: Sequence[BufferKey],
        dst_keys: Sequence[BufferKey],
    ) -> List[Handle]:
        """Generic KV cache transfer supporting both MHA and MLA architectures.
        Used by both send_kvcache and maybe_send_extra.

        ``force_flat`` uses the MLA-style flat (single-buffer-per-layer) layout
        even on a non-MLA backend, for K-only state buffers (e.g. MiniMax sparse
        index) whose per-layer list must not be half-split into K/V.
        ``src_keys`` / ``dst_keys`` name the source and destination entries."""
        logger.debug(f"sending kvcache to {peer_name}")
        src_entries = list(range(len(src_keys)))
        dst_entries = list(range(len(dst_keys)))
        if self.is_mla_backend or force_flat or self.enable_unified_memory:
            if src_layer_ids or dst_layer_ids:
                pairs = build_transfer_entry_pairs(
                    src_layer_ids or [],
                    dst_layer_ids or [],
                    len(src_keys),
                    len(dst_keys),
                    allow_positional_fallback=self.pp_size == 1,
                )
                # The source item length is used as the destination stride, so
                # the paired entries must have identical layouts.
                if dst_item_lens is not None:
                    for i, j in pairs:
                        if is_elided_entry(
                            item_lens[i],
                            dst_item_lens,
                            j,
                            allow_dst_elision=state_type == StateType.DSA,
                        ):
                            # A shared-topk layer carries no index-K. One peer
                            # may elide it while the other does not -- HiSparse
                            # runs decode-side only -- and neither reads it.
                            continue
                        if item_lens[i] != dst_item_lens[j]:
                            raise RuntimeError(
                                f"{state_type} item length mismatch for paired "
                                f"entries src[{i}]={item_lens[i]} "
                                f"dst[{j}]={dst_item_lens[j]}"
                            )
                # DSA index-K elision leaves a 0-row buffer on every shared-topk
                # layer. Neither side registered it, so a copy naming it would
                # fail; drop it when either peer elided the entry.
                layers_params = [
                    (i, j, item_lens[i])
                    for i, j in pairs
                    if not is_elided_entry(
                        item_lens[i],
                        dst_item_lens,
                        j,
                        allow_dst_elision=state_type == StateType.DSA,
                    )
                ]
            else:
                src_layers, dst_layers, layers_current_pp_stage = (
                    self.get_mla_kv_ptrs_with_pp(src_entries, dst_entries, state_type)
                )
                mapped_dst_lens = None
                if dst_item_lens is not None:
                    _, mapped_dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
                        item_lens, dst_item_lens, state_type
                    )
                    if state_type == StateType.DSA:
                        for i in range(layers_current_pp_stage):
                            if is_elided_entry(item_lens[i], mapped_dst_lens, i):
                                continue
                            if item_lens[i] != mapped_dst_lens[i]:
                                raise RuntimeError(
                                    f"{state_type} item length mismatch for positional "
                                    f"entry {i}: prefill={item_lens[i]} "
                                    f"decode={mapped_dst_lens[i]}"
                                )
                layers_params = [
                    (
                        src_layers[layer_id],
                        dst_layers[layer_id],
                        item_lens[layer_id],
                    )
                    for layer_id in range(layers_current_pp_stage)
                    if not is_elided_entry(
                        item_lens[layer_id],
                        mapped_dst_lens,
                        layer_id,
                        allow_dst_elision=state_type == StateType.DSA,
                    )
                ]
        else:
            src_k, src_v, dst_k, dst_v, layers_current_pp_stage = (
                self.get_mha_kv_ptrs_with_pp(src_entries, dst_entries)
            )

            layers_params = [
                (src_k[layer_id], dst_k[layer_id], item_lens[layer_id])
                for layer_id in range(layers_current_pp_stage)
            ] + [
                (src_v[layer_id], dst_v[layer_id], item_lens[layer_id])
                for layer_id in range(layers_current_pp_stage)
            ]

        if not layers_params:
            return []

        units = group_units(
            *group_concurrent_contiguous(prefill_data_indices, dst_data_indices)
        )
        copies = [
            Copy(
                src=src_keys[src_entry],
                dst=dst_keys[dst_entry],
                ranges=units * np.uint64(item_len),
            )
            for src_entry, dst_entry, item_len in layers_params
        ]
        return _require_posted(
            self._transfer_copies(peer_name, copies),
            create_msg="KVSender failed to create transfer",
            post_msg="KVSender failed to post transfer",
        )

    def send_kvcache(
        self,
        peer_name: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
    ) -> List[Handle]:
        peer = self._get_shm_peer(peer_name) if self.shm_enabled else None
        if peer is not None:
            with peer.lock:
                mapping = self._ensure_shm_mapping(self.decode_kv_args_table[peer_name])
                if mapping is not None:
                    return [
                        mapping.submit(
                            self.kv_args.kv_data_ptrs,
                            self.kv_args.kv_data_lens,
                            prefill_kv_indices,
                            dst_kv_indices,
                        )
                    ]
        remote = self._peers[peer_name].remote
        info = self.decode_kv_args_table[peer_name]
        if self.transport.is_prepared(
            remote=None, layout=_KV_LAYOUT
        ) and self.transport.is_prepared(remote=remote, layout=_KV_LAYOUT):
            num_slots_dst = (
                info.dst_num_slots
                if info.dst_num_slots is not None
                else self._num_slots_src
            )
            num_layers = len(self.kv_args.kv_item_lens)
            src_indices = repeat_indices_over_layers(
                prefill_kv_indices, num_layers, self._num_slots_src
            )
            dst_indices = repeat_indices_over_layers(
                dst_kv_indices, num_layers, num_slots_dst
            )
            return _require_posted(
                self.transport.write_prepared(
                    src_layout=_KV_LAYOUT,
                    src_indices=src_indices,
                    remote=remote,
                    dst_layout=_KV_LAYOUT,
                    dst_indices=dst_indices,
                ),
                create_msg="KVSender failed to create prepped transfer",
                post_msg="KVSender failed to post prepped transfer",
            )
        if (
            info.dst_homogeneous_mem_kind == "DRAM"
            and self.kv_args.kv_item_lens != info.dst_kv_item_lens
        ):
            # The flat fallback coalesces adjacent pages. Padding breaks
            # contiguity on the destination, so address each page separately.
            indices = self._build_transfer_dst_indices(
                peer_info=info,
                n_src=len(self._local_keys.kv),
                n_dst=len(info.dst_kv_ptrs),
            )
            src_pages = np.asarray(prefill_kv_indices, dtype=np.uint64)
            dst_pages = np.asarray(dst_kv_indices, dtype=np.uint64)
            copies = []
            for src_index, dst_index in enumerate(indices):
                length = self.kv_args.kv_item_lens[src_index]
                stride = info.dst_kv_item_lens[dst_index]
                ranges = np.column_stack(
                    (
                        src_pages * length,
                        dst_pages * stride,
                        np.full_like(src_pages, length),
                    )
                )
                copies.append(
                    Copy(
                        src=self._local_keys.kv[src_index],
                        dst=self._peers[peer_name].keys.kv[dst_index],
                        ranges=ranges,
                    )
                )
            return _require_posted(
                self._transfer_copies(peer_name, copies),
                create_msg="KVSender failed to create transfer",
                post_msg="KVSender failed to post transfer",
            )
        return self._send_kvcache_generic(
            peer_name=peer_name,
            item_lens=self.kv_args.kv_item_lens,
            prefill_data_indices=prefill_kv_indices,
            dst_data_indices=dst_kv_indices,
            src_keys=self._local_keys.kv,
            dst_keys=self._peers[peer_name].keys.kv,
        )

    def _send_kvcache_dcp_windows(
        self,
        kv_chunk: TransferKVChunk,
        dcp_reqs: List[TransferInfo],
        worker_index: int,
        handles: List[Handle],
    ) -> bool:
        """Send the chunk's KV to its DCP relayout peers one pack-buffer window
        at a time. NIXL reads a window's packed regions asynchronously, so its
        writes settle before the next window repacks. Returns False when a
        write did not settle."""
        if kv_chunk.num_kv_tokens is None:
            raise ValueError("PD DCP transfer requires num_kv_tokens")
        pack_buffer = (
            self._dcp_pack_buffers[worker_index] if self._dcp_pack_buffers else None
        )
        windows = dcp_pack_windows(
            kv_chunk.index_slice.start or 0,
            kv_chunk.num_kv_tokens,
            page_size=self.kv_args.page_size,
            max_tokens=self._dcp_pack_max_tokens,
        )
        for pages, src_page_offset, num_kv_tokens in windows:
            window_start = len(handles)
            packed_source_by_dcp_rank = {}
            for req in dcp_reqs:
                dst_info = self.decode_kv_args_table[req.agent_name]
                plan = build_dcp_token_transfer_plan(
                    kv_chunk.prefill_kv_indices[pages],
                    req.dst_kv_indices,
                    physical_page_size=self.kv_args.page_size,
                    dcp_size=dst_info.dst_dcp_size,
                    dcp_rank=dst_info.dst_dcp_rank,
                    src_page_offset=src_page_offset,
                    decode_prefix_len=req.decode_prefix_len or 0,
                    num_kv_tokens=num_kv_tokens,
                    draft_rows_collapsed=dst_info.dst_draft_rows_dcp_collapsed,
                )
                packed_src = self._pack_dcp_rank_once(
                    pack_buffer,
                    dst_info,
                    plan.target_src_token_indices,
                    packed_source_by_dcp_rank,
                )
                handles.extend(
                    self.send_kvcache_dcp(
                        req.agent_name,
                        dst_info,
                        plan,
                        packed_src,
                        pack_buffer=pack_buffer,
                    )
                )
            settled, _ = self._await_handles(handles[window_start:], failure_seen=False)
            if not settled:
                return False
        return True

    def _pack_dcp_rank_once(
        self,
        pack_buffer,
        dst_info: KVArgsRegisterInfo,
        src_token_indices,
        packed_source_by_dcp_rank,
    ):
        """Pack one source region per DCP rank for the current window.

        Note(kpham-sgl): TP ranks may share a DCP rank (`tp_rank % dcp_size`),
        so they reuse one packed source while sending to distinct destination GPUs.
        """
        rank = dst_info.dst_dcp_rank
        if rank in packed_source_by_dcp_rank:
            return packed_source_by_dcp_rank[rank]
        if pack_buffer is None or src_token_indices.size == 0:
            packed_source_by_dcp_rank[rank] = None
            return None

        from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

        token_item_lens = dst_info.dcp_token_item_lens
        assert token_item_lens is not None
        num_target = len(self.kv_args.kv_data_ptrs) - self.kv_args.num_draft_entries
        rank_stride = pack_buffer.get_size() // dst_info.dst_dcp_size
        packed_source_by_dcp_rank[rank] = try_pack_dcp_src(
            pack_buffer=pack_buffer,
            kv_data_ptrs=self.kv_args.kv_data_ptrs[:num_target],
            src_token_indices=src_token_indices,
            token_item_lens=token_item_lens[:num_target],
            pack_offset_bytes=rank * rank_stride,
            pack_capacity_bytes=rank_stride,
        )
        return packed_source_by_dcp_rank[rank]

    def send_kvcache_dcp(
        self,
        peer_name: str,
        dst_info: KVArgsRegisterInfo,
        plan,
        packed_src,
        *,
        pack_buffer=None,
    ) -> List[Handle]:
        if self.src_mem_kind is None:
            raise RuntimeError("Missing NIXL source KV memory kind")
        if dst_info.dst_homogeneous_mem_kind is None:
            raise RuntimeError("Missing NIXL destination KV memory kind")

        token_item_lens = dst_info.dcp_token_item_lens
        assert token_item_lens is not None
        num_draft = self.kv_args.num_draft_entries
        num_target = len(self.kv_args.kv_data_ptrs) - num_draft
        src_keys = self._local_keys.kv
        peer_kv_keys = self._peers[peer_name].keys.kv
        dst_keys = [peer_kv_keys[j] for j in dst_info.dcp_dst_region_indices]

        handles = []
        if plan.target_src_token_indices.size:
            sources = [(key, 0) for key in src_keys[:num_target]]
            src_token_indices = plan.target_src_token_indices
            if packed_src is not None:
                packed_ptrs, src_token_indices = packed_src
                sources = self._dcp_pack_sources(pack_buffer, packed_ptrs)
            handles += _require_posted(
                self._transfer_copies(
                    peer_name,
                    _dcp_entry_copies(
                        sources=sources,
                        dst_keys=dst_keys[:num_target],
                        token_bytes=token_item_lens[:num_target],
                        src_token_indices=src_token_indices,
                        dst_token_indices=plan.target_dst_token_indices,
                    ),
                ),
                create_msg="KVSender failed to create transfer",
                post_msg="KVSender failed to post transfer",
            )
        if num_draft > 0 and plan.draft_src_token_indices.size:
            handles += _require_posted(
                self._transfer_copies(
                    peer_name,
                    _dcp_entry_copies(
                        sources=[(key, 0) for key in src_keys[num_target:]],
                        dst_keys=dst_keys[num_target:],
                        token_bytes=token_item_lens[num_target:],
                        src_token_indices=plan.draft_src_token_indices,
                        dst_token_indices=plan.draft_dst_token_indices,
                    ),
                ),
                create_msg="KVSender failed to create transfer",
                post_msg="KVSender failed to post transfer",
            )
        return handles

    def _dcp_pack_sources(
        self, pack_buffer, packed_ptrs: Sequence[int]
    ) -> List[Tuple[NixlBufferKey, int]]:
        """(key, offset) of each packed entry inside the registered pack buffer."""
        pack_base = pack_buffer.get_ptr()
        pack_key = self._staging_keys[pack_base]
        return [(pack_key, ptr - pack_base) for ptr in packed_ptrs]

    def send_kvcache_mixed(
        self,
        peer_name: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
    ):
        info = self.decode_kv_args_table[peer_name]
        segments = info.kv_xfer_segments
        assert segments is not None
        if not segments:
            raise RuntimeError(f"Missing NIXL mixed KV transfer plan for {peer_name}")

        remote = self._peers[peer_name].remote
        handles = []
        for seg in segments:
            num_layers = seg.end - seg.start
            src_indices = repeat_indices_over_layers(
                prefill_kv_indices, num_layers, self._num_slots_src
            )
            dst_indices = repeat_indices_over_layers(
                dst_kv_indices, num_layers, seg.dst_num_slots
            )
            handles.extend(
                _require_posted(
                    self.transport.write_prepared(
                        src_layout=seg.src_layout,
                        src_indices=src_indices,
                        remote=remote,
                        dst_layout=seg.dst_layout,
                        dst_indices=dst_indices,
                    ),
                    create_msg="KVSender failed to create mixed prepped transfer",
                    post_msg="KVSender failed to post mixed prepped transfer",
                )
            )
        return handles

    def send_kvcache_slice_packed(
        self, peer_name, prefill_kv_indices, dst_kv_indices, pack_buffer, handles
    ):
        """Gather a CP rank's head slice, then coalesce direct-to-KV writes.

        Unlike receiver staging this keeps bootstrap rank pairing unchanged.
        Every posted handle belongs to the caller's failure barrier. Scratch
        remains quarantined after an uncertain post or completion failure.
        """
        from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

        info = self.decode_kv_args_table[peer_name]
        groups = self._slice_src.num_groups
        head_group = self._slice_dst[peer_name].head_group_idx
        page_size = self.kv_args.page_size
        sk, sv, dk, dv, layers = self.get_mha_kv_ptrs_with_pp(
            self.kv_args.kv_data_ptrs, list(self._peers[peer_name].keys.kv)
        )
        src_ptrs = list(sk[:layers]) + list(sv[:layers])
        dst_keys = list(dk[:layers]) + list(dv[:layers])
        num_regions = self._slice_src.num_ptr_pairs
        # The prepared slice path already requires uniform NHD slot geometry.
        src_page_bytes = self.kv_args.kv_item_lens[0]
        dst_page_bytes = info.dst_kv_item_len
        if (
            len(src_ptrs) != num_regions
            or src_page_bytes != groups * dst_page_bytes
            or dst_page_bytes % page_size
            or len(prefill_kv_indices) != len(dst_kv_indices)
        ):
            raise ValueError("Invalid CP head-slice packing geometry")
        token_bytes = dst_page_bytes // page_size
        src_stride = src_page_bytes // page_size
        max_pages = pack_buffer.get_size() // (num_regions * dst_page_bytes)
        if max_pages < 1:
            raise ValueError("CP head-slice pack buffer cannot hold one page")
        adjusted_ptrs = [ptr + head_group * token_bytes for ptr in src_ptrs]
        src_pages = np.asarray(prefill_kv_indices, dtype=np.int64)
        dst_pages = np.asarray(dst_kv_indices, dtype=np.int64)
        for start in range(0, len(src_pages), max_pages):
            pages = src_pages[start : start + max_pages]
            tokens = (
                pages[:, None] * page_size + np.arange(page_size, dtype=np.int64)
            ).reshape(-1)
            packed = try_pack_dcp_src(
                pack_buffer=pack_buffer,
                kv_data_ptrs=adjusted_ptrs,
                src_token_indices=tokens,
                token_item_lens=[token_bytes] * num_regions,
                src_token_item_lens=[src_stride] * num_regions,
            )
            if packed is None:
                raise RuntimeError(
                    "CP head-slice packing unexpectedly exceeded capacity"
                )
            packed_ptrs, _ = packed
            # Set before posting: even a rejected post can leave a NIC read in
            # flight. Retain the allocation and fall back to unpacked sends if
            # completion cannot be proven, rather than overwrite its contents.
            pack_buffer.nixl_poisoned = True
            posted = _require_posted(
                self._transfer_copies(
                    peer_name,
                    _dcp_entry_copies(
                        sources=self._dcp_pack_sources(pack_buffer, packed_ptrs),
                        dst_keys=dst_keys,
                        token_bytes=[dst_page_bytes] * num_regions,
                        src_token_indices=np.arange(len(pages), dtype=np.int64),
                        dst_token_indices=dst_pages[start : start + len(pages)],
                    ),
                ),
                create_msg="KVSender failed to create CP packed transfer",
                post_msg="KVSender failed to post CP packed transfer",
            )
            handles.extend(posted)
            settled, failed = self._await_handles(posted, failure_seen=False)
            if not settled or failed:
                raise RuntimeError(
                    "NIXL CP packed KV transfer did not complete successfully"
                )
            pack_buffer.nixl_poisoned = False

    def send_kvcache_slice(
        self,
        peer_name: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
    ):
        # Prepped path: src dlist is shared per decode_tp_size; dst is per peer.
        src = self._slice_src
        assert src is not None
        assert peer_name in self._slice_dst
        dst = self._slice_dst[peer_name]
        page_size = self.kv_args.page_size
        src_indices = expand_page_indices_for_slice(
            np.asarray(prefill_kv_indices, dtype=np.int32),
            src.num_ptr_pairs,
            src.num_slots,
            page_size,
            num_groups=src.num_groups,
            head_group_idx=dst.head_group_idx,
        )
        dst_indices = expand_page_indices_for_slice(
            np.asarray(dst_kv_indices, dtype=np.int32),
            src.num_ptr_pairs,
            dst.num_slots,
            page_size,
        )
        return _require_posted(
            self.transport.write_prepared(
                src_layout=_KV_SLICE_LAYOUT,
                src_indices=src_indices,
                remote=self._peers[peer_name].remote,
                dst_layout=_KV_SLICE_LAYOUT,
                dst_indices=dst_indices,
            ),
            create_msg="KVSender failed to create prepped slice transfer",
            post_msg="KVSender failed to post prepped slice transfer",
        )

    def _send_packed_kvcache(
        self,
        *,
        packer,
        peer_name,
        src_pages,
        dst_pages,
        handles,
        state_index=None,
    ):
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            resolve_total_kv_heads,
        )

        peer = self.decode_kv_args_table[peer_name]
        peer_buffers = self._peers[peer_name]
        if state_index is None:
            target = _KV_LAYOUT
            src_ptrs, src_lens = self.kv_args.kv_data_ptrs, self.kv_args.kv_item_lens
            dst_keys, dst_lens = peer_buffers.keys.kv, peer.dst_kv_item_lens
            dst_num_slots = (
                peer.dst_num_slots
                if peer.dst_num_slots is not None
                else self._num_slots_src
            )
        else:
            target = f"{_STATE_LAYOUT}:{state_index}"
            src_ptrs = self.kv_args.state_data_ptrs[state_index]
            src_lens = self.kv_args.state_item_lens[state_index]
            dst_keys = peer_buffers.keys.state[state_index]
            dst_lens = peer.dst_state_item_lens[state_index]
            dst_num_slots = min(
                data_len // item_len
                for data_len, item_len in zip(
                    peer.dst_state_data_lens[state_index], dst_lens
                )
            )
        # SWA layers share the full-attention KV head count, as in _send_swa_state_slice.
        total_heads = resolve_total_kv_heads(self.kv_args, self.attn_tp_size)
        head_start, heads, dst_head_start, _ = compute_head_slice_params(
            src_attn_tp_size=self.attn_tp_size,
            dst_attn_tp_size=peer.decode_tp_size,
            src_tp_rank=self.kv_args.engine_rank,
            dst_tp_rank=peer.decode_tp_rank,
            total_kv_heads=total_heads,
        )
        page_size = self.kv_args.page_size
        src_heads = max(1, total_heads // self.attn_tp_size)
        head_bytes = src_lens[0] // (page_size * src_heads)
        # Every tensor is gathered with tensor 0's page geometry (K and V head dims
        # may differ), and packed pages land whole, so the slice must fill a token.
        if (
            len(set(src_lens)) != 1
            or len(set(dst_lens)) != 1
            or dst_head_start != 0
            or dst_lens[0] != page_size * heads * head_bytes
        ):
            raise ValueError("Unsupported NIXL packed KV page geometry")
        packer.send(
            remote=peer_buffers.remote,
            target=target,
            src_ptrs=src_ptrs,
            dst_keys=dst_keys,
            src_pages=np.asarray(src_pages, dtype=np.int64),
            dst_pages=np.asarray(dst_pages, dtype=np.int64),
            src_page_bytes=src_lens[0],
            dst_page_bytes=dst_lens[0],
            page_size=page_size,
            head_offset_bytes=head_start * head_bytes,
            dst_num_slots=dst_num_slots,
            handles=handles,
        )

    def send_kvcache_staged(
        self,
        peer_name: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_staging_offset: int,
        dst_staging_size: int,
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        staging_buffer=None,
    ) -> Optional[List[Handle]]:
        """Transfer KV cache via staging buffers (gather -> bulk RDMA -> scatter on decode)."""
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            compute_staging_layout,
            gather_all_layers_to_staging,
            resolve_total_kv_heads,
        )

        if self.kv_buffer_tensors is None or staging_buffer is None:
            return None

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
            dst_attn_tp_size,
            local_tp_rank,
            dst_tp_rank,
            total_kv_heads,
        )

        num_tokens = len(prefill_kv_indices) * page_size
        per_layer_bytes = num_tokens * num_heads_to_send * head_dim * dtype_size
        per_rank_bytes = per_layer_bytes * num_layers * 2

        num_writers, writer_rank_bytes, total_staging_needed = compute_staging_layout(
            self.attn_tp_size,
            dst_attn_tp_size,
            dst_tp_rank,
            total_kv_heads,
            num_tokens,
            head_dim * dtype_size,
            num_layers,
        )
        writer_idx = local_tp_rank % num_writers if num_writers > 1 else 0
        rank_offset = sum(writer_rank_bytes[:writer_idx])

        if not staging_buffer.fits(per_rank_bytes):
            logger.warning(
                f"Prefill staging too small for {per_rank_bytes} bytes, falling back"
            )
            return None
        if dst_staging_size < total_staging_needed:
            logger.warning(
                f"Decode staging too small: need {total_staging_needed} bytes, "
                f"have {dst_staging_size}, falling back"
            )
            return None

        # gather_all_layers_to_staging() runs the gather kernel on its own
        # dedicated stream and synchronizes that stream before returning, so
        # the staging buffer is fully populated and visible to the NIC by the
        # time we post the RDMA WRITE below. No extra sync needed (matches
        # mooncake's send_kvcache_staged behavior).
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

        dst_write_ptr = (
            self.decode_kv_args_table[peer_name].staging_base_ptr
            + dst_staging_offset
            + rank_offset
        )
        return _require_posted(
            self._transfer_copies(
                peer_name,
                [
                    Copy(
                        src=self._staging_keys[staging_buffer.get_ptr()],
                        dst=PEER_STAGING_KEY,
                        ranges=copy_ranges(
                            [(0, dst_staging_offset + rank_offset, per_rank_bytes)]
                        ),
                    )
                ],
            ),
            create_msg=(
                f"[Staging] Failed to create NIXL bulk transfer "
                f"(src=0x{staging_buffer.get_ptr():x}, dst=0x{dst_write_ptr:x}, "
                f"size={per_rank_bytes})"
            ),
            post_msg="[Staging] NIXL bulk transfer failed to post",
            create_error=RuntimeError,
        )

    def _try_create_staging_strategy(self, staging_buffer):
        """Create a per-worker PrefillStagingStrategy bound to ``staging_buffer``.

        Returns ``None`` if staging is disabled or kv tensors not yet set.
        Caller is expected to keep the returned strategy as a worker-local
        variable; never cache on ``self`` (multiple workers would race on
        the underlying staging ring buffer).
        """
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return None
        from sglang.srt.disaggregation.common.staging_handler import (
            PrefillStagingStrategy,
        )

        return PrefillStagingStrategy(self, staging_buffer)

    def _do_staging_transfer(
        self,
        staging_strategy,
        kv_chunk: TransferKVChunk,
        src_prefill_kv_indices: npt.NDArray[np.int32],
        req: TransferInfo,
        dst_info: KVArgsRegisterInfo,
        queue: FastQueue,
    ):
        """Attempt staging transfer. Returns (handles, deferred, chunk_idx).

        Mirrors mooncake._do_staging_transfer semantics:
          - staging not ready (watermark/alloc pending) -> ``queue.put(kv_chunk)``
            re-enqueue the chunk and return ``(None, True, chunk_idx)``. Caller should
            ``break`` out of the per-req loop and ``continue`` the worker
            main loop without updating room status -- the chunk will be
            retried on the next pop.
          - oversized chunk (will never fit) -> raise RuntimeError.
          - staging successfully posted -> return ``(handles, False, chunk_idx)``.
            The caller waits for DONE before reusing its staging buffer and
            sending ZMQ CHUNK_READY.
          - send_kvcache_staged returned None (chunk cannot fit; decode buffer
            too small, kv_buffer_tensors missing, etc.) -> raise RuntimeError
            instead of falling back to the slice path.
        """
        page_start = kv_chunk.index_slice.start
        num_pages = len(kv_chunk.prefill_kv_indices)

        ready, chunk_idx, c_offset, _, _ = staging_strategy.check_ready(
            req, page_start, num_pages, session_id=req.agent_name
        )
        if not ready:
            from sglang.srt.disaggregation.common.staging_buffer import (
                StagingAllocator,
            )

            if c_offset == StagingAllocator.ALLOC_OVERSIZED:
                raise RuntimeError(
                    f"[Staging] Chunk staging allocation permanently failed: "
                    f"chunk exceeds ring buffer total size "
                    f"(room={kv_chunk.room}). Increase "
                    f"SGLANG_DISAGG_STAGING_POOL_SIZE_MB."
                )
            # Not ready yet: wait (bounded) for a watermark advance, then
            # re-enqueue to retry. A plain block-until-ready would head-of-line
            # block other rooms on this single worker thread.
            with self._staging_ctx.watermark_cv:
                self._staging_ctx.watermark_cv.wait(STAGING_WATERMARK_WAIT_S)
            queue.put(kv_chunk)
            return (None, True, chunk_idx)

        handles = self.send_kvcache_staged(
            req.agent_name,
            src_prefill_kv_indices,
            c_offset,
            dst_info.staging_total_size - c_offset,
            dst_info.decode_tp_rank,
            dst_info.decode_tp_size,
            dst_info.dst_kv_item_len,
            staging_buffer=staging_strategy.staging_buffer,
        )
        if handles is None:
            # A silent slice fallback would leak this chunk's decode-side
            # allocation and pin the ring watermark; with grid-aligned sends
            # not fitting can only mean misconfiguration.
            raise RuntimeError(
                f"[Staging] Staged transfer cannot fit chunk "
                f"(room={kv_chunk.room}, chunk_idx={chunk_idx}, "
                f"pages={num_pages}). Increase "
                f"SGLANG_DISAGG_STAGING_POOL_SIZE_MB or reduce "
                f"chunked_prefill_size."
            )
        return (handles, False, chunk_idx)

    def send_aux(
        self,
        peer_name: str,
        prefill_aux_index: int,
        dst_aux_ptrs: list[int],
        dst_aux_item_lens: Optional[List[int]],
        dst_aux_index: int,
    ) -> List[Handle]:
        self.validate_aux_buffers(dst_aux_ptrs, dst_aux_item_lens)
        prefill_aux_item_lens = self.kv_args.aux_item_lens
        if dst_aux_item_lens is None:
            dst_aux_item_lens = prefill_aux_item_lens

        peer_aux_keys = self._peers[peer_name].keys.aux
        copies = []
        # Stop at the shorter list; see check_peer_aux_buffer_count.
        for i in range(min(len(self.kv_args.aux_data_ptrs), len(dst_aux_ptrs))):
            length = prefill_aux_item_lens[i]
            copies.append(
                Copy(
                    src=self._local_keys.aux[i],
                    dst=peer_aux_keys[i],
                    ranges=copy_ranges(
                        [
                            (
                                length * prefill_aux_index,
                                dst_aux_item_lens[i] * dst_aux_index,
                                length,
                            )
                        ]
                    ),
                )
            )
        handles = self._transfer_copies(peer_name, copies)
        # All aux buffers are host-to-host, so they form a single NIXL write.
        if self.shm_enabled and len(handles) == 1 and handles[0].xfer is None:
            error = handles[0].error
            raise _NixlWritesTracked(
                str(error)
                if error is not None
                else "KVSender failed to create transfer"
            ) from error
        return _require_posted(
            handles,
            create_msg="KVSender failed to create transfer",
            post_msg="KVSender failed to post transfer",
        )

    def _send_slot_state(
        self,
        peer_name: str,
        src_item_lens: list[int],
        dst_item_lens: list[int],
        src_indices: list[int],
        dst_indices: list[int],
        *,
        src_keys: Sequence[BufferKey],
        dst_keys: Sequence[BufferKey],
    ) -> List[Handle]:
        # The PP helper only selects by position: slice entry indices.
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
        return _require_posted(
            self._transfer_copies(peer_name, copies),
            create_msg="KVSender failed to create dsa_tail transfer",
            post_msg="KVSender failed to post dsa_tail transfer",
        )

    def _send_mamba_state(
        self,
        peer_name: str,
        prefill_state_indices: List[int],
        src_state_data_ptrs: list[int],
        src_state_item_lens: list[int],
        dst_state_data_ptrs: list[int],
        dst_state_indices: List[int],
        src_layer_ids: list[int] = None,
        dst_layer_ids: list[int] = None,
        *,
        src_keys: Sequence[BufferKey],
        dst_keys: Sequence[BufferKey],
    ) -> List[Handle]:
        """Transfer Mamba states via RDMA."""
        assert len(prefill_state_indices) == 1, "Mamba should have single state index"
        assert len(dst_state_indices) == len(prefill_state_indices), (
            "State indices count mismatch between Prefill and Decode"
        )

        copies = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_state_data_ptrs),
            len(dst_state_data_ptrs),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            length = src_state_item_lens[i]
            if (
                length == 0
                or src_state_data_ptrs[i] == 0
                or dst_state_data_ptrs[j] == 0
            ):
                continue
            src_offset = length * int(prefill_state_indices[0])
            dst_offset = length * int(dst_state_indices[0])
            copies.append(
                Copy(
                    src=src_keys[i],
                    dst=dst_keys[j],
                    ranges=copy_ranges([(src_offset, dst_offset, length)]),
                )
            )
        return _require_posted(
            self._transfer_copies(peer_name, copies),
            create_msg="Failed to create Mamba state transfer",
            post_msg="Failed to post Mamba state transfer",
        )

    def _send_mamba_state_slice(
        self,
        peer_name: str,
        prefill_state_indices: List[int],
        src_state_data_ptrs: list[int],
        src_state_item_lens: list[int],
        src_state_dim_per_tensor: list[int],
        dst_state_data_ptrs: list[int],
        dst_state_indices: List[int],
        dst_state_item_lens: list[int],
        dst_state_dim_per_tensor: list[int],
        decode_tp_size: int,
        decode_tp_rank: int,
        src_state_conv_shard_groups: list = None,
        src_state_slice_outer_counts: list[int] = None,
        src_layer_ids: list[int] = None,
        dst_layer_ids: list[int] = None,
        *,
        src_keys: Sequence[BufferKey],
        dst_keys: Sequence[BufferKey],
    ) -> List[Handle]:
        """Transfer Mamba states with TP slice support via RDMA.

        When prefill and decode have different attn_tp_size, we slice the
        TP-sharded dimension (3rd dim) of conv_state and temporal_state
        accordingly, mirroring Mooncake's _send_mamba_state_slice. GDN
        conv_state is [query | key | value] with each sub-block head-sharded
        independently, so on the scatter path it is sliced per sub-block via
        ``src_state_conv_shard_groups`` (see
        compute_mamba_state_slice_byte_blocks).
        """
        logger.warning_once(
            "Using Mamba state slice transfer for different TP sizes. "
            f"Prefill attn_tp_size={self.state_tp_size}, "
            f"Decode attn_tp_size={decode_tp_size}."
        )
        assert len(prefill_state_indices) == 1, "Mamba should have single state index"

        if not src_state_dim_per_tensor or not dst_state_dim_per_tensor:
            return self._send_mamba_state(
                peer_name,
                prefill_state_indices,
                src_state_data_ptrs,
                src_state_item_lens,
                dst_state_data_ptrs,
                dst_state_indices,
                src_layer_ids=src_layer_ids,
                dst_layer_ids=dst_layer_ids,
                src_keys=src_keys,
                dst_keys=dst_keys,
            )

        local_tp_rank_in_group = self.kv_args.engine_rank % self.state_tp_size
        dst_tp_rank_in_group = decode_tp_rank % decode_tp_size

        copies = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_state_data_ptrs),
            len(dst_state_data_ptrs),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            src_item_len = src_state_item_lens[i]
            dst_item_len = dst_state_item_lens[j]
            if (
                src_item_len == 0
                or src_state_data_ptrs[i] == 0
                or dst_state_data_ptrs[j] == 0
            ):
                continue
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
            src_slot = src_item_len * int(prefill_state_indices[0])
            dst_slot = dst_item_len * int(dst_state_indices[0])
            blocks = compute_mamba_state_slice_byte_blocks(
                src_item_len=src_item_len,
                dst_item_len=dst_item_len,
                src_dim=src_dim,
                dst_dim=dst_dim,
                outer_count=outer_count,
                src_attn_tp_size=self.state_tp_size,
                dst_attn_tp_size=decode_tp_size,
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
        return _require_posted(
            self._transfer_copies(peer_name, copies),
            create_msg="Failed to create Mamba state slice transfer",
            post_msg="Failed to post Mamba state slice transfer",
        )

    def _send_swa_state_slice(
        self,
        peer_name: str,
        prefill_swa_page_indices: List[int],
        src_state_item_lens: List[int],
        dst_swa_page_indices: List[int],
        dst_state_item_lens: List[int],
        decode_tp_size: int,
        decode_tp_rank: int,
        src_keys: Sequence[BufferKey],
        dst_keys: Sequence[BufferKey],
    ) -> List[Handle]:
        # Zero pointers make the helper's addresses offsets into each entry.
        blocks = self._get_mha_head_slice_blocks(
            src_ptrs=[0] * len(src_keys),
            src_item_lens=src_state_item_lens,
            dst_ptrs=[0] * len(dst_keys),
            dst_item_lens=dst_state_item_lens,
            src_page_indices=np.asarray(prefill_swa_page_indices),
            dst_page_indices=np.asarray(dst_swa_page_indices),
            dst_attn_tp_size=decode_tp_size,
            dst_tp_rank=decode_tp_rank,
        )
        logger.warning_once(
            "Using SWA state head-slice transfer for different attention TP sizes: "
            f"prefill={self.attn_tp_size}, decode={decode_tp_size}."
        )
        # Head-slice blocks follow the K-then-V entry order.
        src_k, src_v, dst_k, dst_v, _ = self.get_mha_kv_ptrs_with_pp(
            list(range(len(src_keys))),
            list(range(len(dst_keys))),
        )
        copies = []
        for src_entry, dst_entry, (src_offsets, dst_offsets, length) in zip(
            src_k + src_v, dst_k + dst_v, blocks, strict=True
        ):
            ranges = np.empty((src_offsets.size, 3), dtype=np.uint64)
            ranges[:, 0] = src_offsets
            ranges[:, 1] = dst_offsets
            ranges[:, 2] = length
            copies.append(
                Copy(src=src_keys[src_entry], dst=dst_keys[dst_entry], ranges=ranges)
            )
        return _require_posted(
            self._transfer_copies(peer_name, copies),
            create_msg="Failed to create SWA state slice transfer",
            post_msg="Failed to post SWA state slice transfer",
        )

    def maybe_send_extra(
        self,
        peer_name: str,
        prefill_state_indices: List[List[int]],
        dst_state_data_ptrs: List[List[int]],
        dst_state_indices: List[List[int]],
        decode_tp_size: int,
        decode_tp_rank: int = 0,
        dst_state_item_lens: List[List[int]] | None = None,
        dst_state_dim_per_tensor: List[List[int]] | None = None,
        dst_state_layer_ids: List[List[int]] | None = None,
        packer=None,
        packed_handles=None,
    ):
        """Yield each state handle to the chunk owner; completion is announced there."""
        rejection = self._state_layout_rejections.get(peer_name)
        if rejection is not None:
            raise RuntimeError(
                f"NIXL state layout rejected for {peer_name}: {rejection}"
            )
        state_types = getattr(self.kv_args, "state_types", []) or []
        prefill_state_indices = align_window_tails(
            self.kv_args, prefill_state_indices, dst_state_indices
        )
        src_state_data_ptrs = self.kv_args.state_data_ptrs or []
        src_state_item_lens = self.kv_args.state_item_lens or []
        src_state_dim_per_tensor = (
            getattr(self.kv_args, "state_dim_per_tensor", []) or []
        )
        src_state_conv_shard_groups = (
            getattr(self.kv_args, "state_conv_shard_groups", []) or []
        )
        src_state_slice_outer_counts = (
            getattr(self.kv_args, "state_slice_outer_counts", []) or []
        )
        src_state_layer_ids = self.kv_args.state_layer_ids
        dst_state_item_lens = dst_state_item_lens or []
        dst_state_dim_per_tensor = dst_state_dim_per_tensor or []
        dst_state_layer_ids = dst_state_layer_ids or []

        plan = self._prepared_state_plans.get(peer_name)
        if plan is not None:
            yield from self._send_prepared_states(
                peer_name=peer_name,
                plan=plan,
                prefill_state_indices=prefill_state_indices,
                dst_state_indices=dst_state_indices,
            )
        prepared_components = plan.components if plan is not None else {}

        for i, st in enumerate(state_types):
            if i in prepared_components:
                continue
            src_indices = (
                prefill_state_indices[i] if i < len(prefill_state_indices) else None
            )
            dst_indices = dst_state_indices[i] if i < len(dst_state_indices) else []
            if (
                st == StateType.DSA
                and self.kv_shard_size > 1
                and src_indices is not None
            ):
                # Indexer pages can span earlier KV chunks of the uncached suffix.
                src_indices, dst_indices = self._prepare_sharded_dsa_indices(
                    src_indices, dst_indices
                )
            if src_indices is None or (
                len(src_indices) == 0 and st != StateType.DSA_TAIL
            ):
                continue
            src_ptrs = src_state_data_ptrs[i] if i < len(src_state_data_ptrs) else []
            src_lens = src_state_item_lens[i] if i < len(src_state_item_lens) else []
            src_dims = (
                src_state_dim_per_tensor[i] if i < len(src_state_dim_per_tensor) else []
            )
            src_conv = (
                src_state_conv_shard_groups[i]
                if i < len(src_state_conv_shard_groups)
                else []
            )
            src_outer_counts = (
                src_state_slice_outer_counts[i]
                if i < len(src_state_slice_outer_counts)
                else []
            )
            src_lids = src_state_layer_ids[i] if i < len(src_state_layer_ids) else []
            dst_ptrs = dst_state_data_ptrs[i] if i < len(dst_state_data_ptrs) else []
            dst_lens = dst_state_item_lens[i] if i < len(dst_state_item_lens) else []
            dst_dims = (
                dst_state_dim_per_tensor[i] if i < len(dst_state_dim_per_tensor) else []
            )
            dst_lids = dst_state_layer_ids[i] if i < len(dst_state_layer_ids) else []
            src_keys = _nth(self._local_keys.state, i)
            dst_keys = _nth(self._peers[peer_name].keys.state, i)

            if st == StateType.MAMBA:
                if self.state_tp_size != decode_tp_size:
                    if 0 in src_dims:
                        raise RuntimeError(
                            "Replicated Mamba PD state transfer currently requires "
                            "matching prefill/decode attention TP sizes"
                        )
                    h = self._send_mamba_state_slice(
                        peer_name,
                        src_indices,
                        src_ptrs,
                        src_lens,
                        src_dims,
                        dst_ptrs,
                        dst_indices,
                        dst_lens,
                        dst_dims,
                        decode_tp_size,
                        decode_tp_rank,
                        src_conv,
                        src_outer_counts,
                        src_layer_ids=src_lids,
                        dst_layer_ids=dst_lids,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
                else:
                    h = self._send_mamba_state(
                        peer_name,
                        src_indices,
                        src_ptrs,
                        src_lens,
                        dst_ptrs,
                        dst_indices,
                        src_layer_ids=src_lids,
                        dst_layer_ids=dst_lids,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
            elif st == StateType.DSA_TAIL:
                h = self._send_slot_state(
                    peer_name,
                    src_lens,
                    dst_lens,
                    list(src_indices),
                    list(dst_indices),
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                )
            elif st in (
                StateType.DRAFT_RING,
                StateType.CORRECTOR_RING,
                StateType.REQUEST_ROW,
            ):
                # PP stages without the draft register empty components.
                if not src_ptrs or not dst_ptrs:
                    continue
                if st == StateType.DRAFT_RING and self.kv_args.draft_kv_ring_paged:
                    # Under CP-TP group sharing the registered TP is the CP size.
                    registered_attn_tp_size = self.attn_tp_size
                    if registered_attn_tp_size != decode_tp_size:
                        (registered_attn_tp_size, _), _ = self._registered_attn_tp_cp()
                    if registered_attn_tp_size != decode_tp_size:
                        raise RuntimeError(
                            "A DFLASH MHA draft KV ring needs the same attention "
                            f"TP size: prefill={registered_attn_tp_size}, "
                            f"decode={decode_tp_size}"
                        )
                if len(src_indices) != len(dst_indices):
                    raise RuntimeError(
                        f"State index length mismatch at component {i}: "
                        f"prefill={len(src_indices)}, dst={len(dst_indices)}"
                    )
                if len(src_ptrs) != len(dst_ptrs) or src_lens != dst_lens:
                    raise RuntimeError(f"{st} buffer layout mismatch")
                if st == StateType.DRAFT_RING:
                    src_indices, dst_indices = draft_kv_ring_row_pairs(
                        src_indices, dst_indices
                    )
                    if not src_indices:
                        continue
                h = self._send_kvcache_generic(
                    peer_name=peer_name,
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                    item_lens=src_lens,
                    prefill_data_indices=np.array(src_indices, dtype=np.int32),
                    dst_data_indices=np.array(dst_indices, dtype=np.int32),
                    state_type=st,
                    force_flat=True,
                    src_layer_ids=src_lids,
                    dst_layer_ids=dst_lids,
                    dst_item_lens=dst_lens,
                )
            elif st == StateType.DSA:
                if len(src_indices) != len(dst_indices):
                    raise RuntimeError(
                        f"State index length mismatch at component {i}: "
                        f"prefill={len(src_indices)}, dst={len(dst_indices)}"
                    )
                if len(dst_lens) != len(dst_ptrs):
                    raise RuntimeError(
                        f"DSA decode published {len(dst_lens)} item lengths for "
                        f"{len(dst_ptrs)} state buffers"
                    )
                h = self._send_kvcache_generic(
                    peer_name=peer_name,
                    item_lens=src_lens,
                    prefill_data_indices=np.array(src_indices, dtype=np.int32),
                    dst_data_indices=np.array(dst_indices, dtype=np.int32),
                    state_type=st,
                    force_flat=True,
                    src_layer_ids=src_lids,
                    dst_layer_ids=dst_lids,
                    dst_item_lens=dst_lens,
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                )
            elif (
                st == StateType.SWA
                and not self.is_mla_backend
                and self.attn_tp_size != decode_tp_size
            ):
                if self.enable_kv_packing and self.attn_tp_size < decode_tp_size:
                    self._send_packed_kvcache(
                        packer=packer,
                        peer_name=peer_name,
                        src_pages=src_indices,
                        dst_pages=dst_indices,
                        handles=packed_handles,
                        state_index=i,
                    )
                    # The packer appends its own handles; skip the shared append.
                    continue
                h = self._send_swa_state_slice(
                    peer_name=peer_name,
                    prefill_swa_page_indices=src_indices,
                    src_state_item_lens=src_lens,
                    dst_swa_page_indices=dst_indices,
                    dst_state_item_lens=dst_lens,
                    decode_tp_size=decode_tp_size,
                    decode_tp_rank=decode_tp_rank,
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                )
            elif st in (
                StateType.SWA,
                StateType.BLOCK_SCALE,
                StateType.BLOCK_SCALE_SWA,
                StateType.QSA_PENDING,
                StateType.QSA_COMPRESSED,
                StateType.SWA_RING,
                StateType.DSV4_REQUEST_STATE,
            ):
                # QSA state is whole on every rank, so it pairs by state TP.
                src_tp_size = (
                    self.state_tp_size
                    if st in (StateType.QSA_PENDING, StateType.QSA_COMPRESSED)
                    else self.attn_tp_size
                )
                if not self.is_mla_backend and src_tp_size != decode_tp_size:
                    raise RuntimeError(
                        f"PD Disaggregation does NOT support PD different TP sizes for non-MLA {st.upper()} hybrid models yet."
                    )
                if (
                    st == StateType.DSV4_REQUEST_STATE
                    and len(src_indices) == 0
                    and len(dst_indices) == 0
                ):
                    continue
                if len(src_indices) != len(dst_indices):
                    raise RuntimeError(
                        f"State index length mismatch at component {i}: "
                        f"prefill={len(src_indices)}, dst={len(dst_indices)}"
                    )
                h = self._send_kvcache_generic(
                    peer_name=peer_name,
                    item_lens=src_lens,
                    prefill_data_indices=np.array(src_indices, dtype=np.int32),
                    dst_data_indices=np.array(dst_indices, dtype=np.int32),
                    state_type=st,
                    force_flat=st in (StateType.QSA_PENDING, StateType.QSA_COMPRESSED),
                    src_layer_ids=src_lids,
                    dst_layer_ids=dst_lids,
                    dst_item_lens=dst_lens,
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                )
            elif st in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
                # Compacted per-stage layer lists pair by global layer id; under
                # PP, build_transfer_entry_pairs rejects a peer without ids.
                if self.attn_tp_size != decode_tp_size:
                    raise RuntimeError(
                        "PD disagg: heterogeneous TP not supported for MiniMax "
                        "state yet."
                    )
                if len(src_indices) != len(dst_indices):
                    raise RuntimeError(
                        f"State index length mismatch at component {i}: "
                        f"prefill={len(src_indices)}, dst={len(dst_indices)}"
                    )
                h = self._send_kvcache_generic(
                    peer_name=peer_name,
                    item_lens=src_lens,
                    prefill_data_indices=np.array(src_indices, dtype=np.int32),
                    dst_data_indices=np.array(dst_indices, dtype=np.int32),
                    state_type=st,
                    force_flat=True,
                    src_layer_ids=src_lids,
                    dst_layer_ids=dst_lids,
                    dst_item_lens=dst_lens,
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                )
            else:
                raise RuntimeError(
                    f"PD Disaggregation via NIXL does NOT support {st} hybrid models yet."
                )
            yield from h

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
        wait_event=None,
        indices_event=None,
        trace_ctx=None,
    ):
        assert self.disaggregation_mode == DisaggregationMode.PREFILL
        assert not is_last_chunk or (is_last_chunk and aux_index is not None)

        if self.request_status.get(bootstrap_room, KVPoll.Failed) == KVPoll.Failed:
            # Failed or already cleared; nothing to enqueue.
            return None

        if wait_event is None and self.shm_enabled:
            wait_event = torch.cuda.Event()
            wait_event.record()
        kv_chunk = TransferKVChunk(
            room=bootstrap_room,
            prefill_kv_indices=kv_indices,
            index_slice=index_slice,
            is_last_chunk=is_last_chunk,
            prefill_aux_index=aux_index,
            state_indices=state_indices,
            num_kv_tokens=num_kv_tokens,
            wait_event=wait_event,
            indices_event=indices_event,
        )
        if self._hold_until_transfer_info(kv_chunk):
            return None
        if bootstrap_room not in self.transfer_infos:
            # Dummy rank; nothing to enqueue.
            return None

        kv_chunk.send_record = self.send_record(bootstrap_room)
        self.note_send_enqueued(bootstrap_room)
        self._queue_transfer_chunk(kv_chunk)
        return None

    def _queue_transfer_chunk(self, kv_chunk: TransferKVChunk) -> None:
        room = kv_chunk.room
        # Prefetch STAGING_REQ to decode before enqueueing so decode has
        # already allocated staging by the time the worker picks up the
        # chunk. Internally a no-op when staging is disabled or no peer
        # in this room needs heterogeneous-TP staging.
        if self.enable_staging and self.kv_buffer_tensors is not None:
            upto_tokens = None
            if envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get():
                upto_tokens = (
                    kv_chunk.index_slice.stop * self.kv_buffer_tensors["page_size"]
                )
            self._prefetch_staging_reqs(room, upto_tokens=upto_tokens)

        # Shard by destination: same dst endpoint(s) -> same worker, keeping
        # a room's chunks on one private staging buffer.
        session_port_sum = sum(
            info.dst_port for info in self.transfer_infos[room].values()
        )
        shard_idx = session_port_sum % len(self.transfer_queues)
        self.transfer_queues[shard_idx].put(kv_chunk)

    def _handle_abort_notification(self, msg: List[bytes]) -> bool:
        if not msg or msg[0] != ABORT_TAG:
            return False
        notification = legacy.parse_abort(msg)
        if notification is not None:
            self._on_abort_notification(notification)
        return True

    def _on_abort_notification(self, notification: AbortNotification) -> None:
        room_to_be_aborted = notification.room

        room_active = (
            room_to_be_aborted in self.request_status
            and self.check_status(room_to_be_aborted) != KVPoll.Success
        )
        if room_active:
            self._mark_aborted_by_decode(room_to_be_aborted)
            logger.debug(
                f"Received abort notification for room {room_to_be_aborted}, "
                f"marked as Failed"
            )
        else:
            logger.debug(
                f"Received abort notification for room {room_to_be_aborted}, "
                f"ignoring (already completed or unknown)"
            )

        self._handle_deferred_abort_ack(notification)

    def _handle_deferred_abort_ack(self, notification: AbortNotification) -> None:
        room_to_be_aborted = notification.room
        if not self.enable_deferred_decode_kv_release:
            return
        ack_target = notification.deferred_ack_target()
        if ack_target is None:
            return

        # The active-room status flip happens before registration. Success or a
        # missing status does not imply quiescence: clear() can remove the room
        # while a counted handle is still writing. The immediate retry closes
        # both races where the worker drains before or during registration.
        self.register_deferred_ack_target(room_to_be_aborted, ack_target)
        self._maybe_ack_drained_abort(room_to_be_aborted)

    def _parse_prefill_inbound(
        self, msg: List[bytes]
    ) -> Optional[nixl_legacy.PrefillInbound]:
        """A message to this prefill rank, as the handlers take it; None or
        ValueError when it is to be dropped. Notes the version the sending
        decode rank speaks, which replies to it use."""
        if not msg or not has_wire_header(msg[0]):
            try:
                body = nixl_legacy.parse_to_prefill(
                    msg, accept_staging=self.enable_staging
                )
            except ValueError as exc:
                agent_name = nixl_legacy.register_agent_name(msg)
                if agent_name is not None:
                    self._invalidate_peer_registration(agent_name, exc)
                raise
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

    def _from_versioned_to_prefill(
        self, inbound: Inbound
    ) -> Optional[nixl_legacy.PrefillInbound]:
        """An hv1 message to this prefill rank as its legacy parse would give
        it; a decode rank's address stands in for its agent name."""
        body = inbound.body
        if isinstance(body, WireRegister):
            endpoint = (body.host, body.port)
            try:
                info = nixl_v1.parse_register(inbound)
            except ValueError as exc:
                agent_name = self._peer_agents.pop(endpoint, None)
                if agent_name is not None:
                    self._invalidate_peer_registration(agent_name, exc)
                raise
            self._peer_agents[endpoint] = info.agent_name
            return info
        if isinstance(body, (WireTransfer, WireWatermark, WireStagingRsp)):
            agent_name = self._peer_agents.get((body.host, body.port))
            if agent_name is None:
                self.drop_from_unregistered(body)
                return None
            if isinstance(body, WireTransfer):
                return nixl_v1.parse_transfer(inbound, agent_name=agent_name)
            return common_v1.staging_to_prefill(body, peer_key=agent_name)
        return body

    def _invalidate_peer_registration(self, agent_name: str, exc: Exception) -> None:
        # A failed REGISTER must not leave stale or partially prepared buffers
        # eligible for subsequent transfers.
        peer_info = self.decode_kv_args_table.get(agent_name)
        if peer_info is not None:
            peer_info.layout_error = f"NIXL peer registration failed: {exc}"

    def _on_prefill_inbound(self, body: nixl_legacy.PrefillInbound) -> None:
        if isinstance(body, Watermark):
            # Staging: decode reports consumption watermark back to prefill
            if self.enable_staging:
                handle_watermark_msg(self._staging_ctx, body)
        elif isinstance(body, StagingRsp):
            # Staging: decode replies with allocated staging offset
            if self.enable_staging:
                handle_staging_rsp(body, self.transfer_infos)
        elif isinstance(body, AbortNotification):
            self._on_abort_notification(body)
        elif isinstance(body, KVArgsRegisterInfo):
            try:
                self._add_remote_peer(body)
            except Exception as exc:
                body.layout_error = f"NIXL peer registration failed: {exc}"
                self.decode_kv_args_table[body.agent_name] = body
                logger.exception("Failed NIXL registration from %s", body.agent_name)
        elif isinstance(body, TransferInfo):
            self._on_transfer(body)
        else:
            logger.error(
                "Dropping unexpected %s on a prefill rank", type(body).__name__
            )

    def _on_transfer(self, info: TransferInfo) -> None:
        room, agent_name = info.room, info.agent_name
        if room not in self.transfer_infos:
            self.transfer_infos[room] = {}
        self.transfer_infos[room][agent_name] = info
        required_dst_info_num = info.required_dst_info_num
        logger.debug(f"got info {room=} {agent_name=} {required_dst_info_num=}")
        if len(self.transfer_infos[room]) == required_dst_info_num:
            logger.debug(f"{room=} is bootstrapped")
            self._on_transfer_info_ready(room)

    def _parse_decode_inbound(
        self, msg: List[bytes]
    ) -> Optional[nixl_legacy.DecodeInbound]:
        """A message to this decode rank, as the handlers take it; None or
        ValueError when it is to be dropped."""
        if has_wire_header(msg[0]):
            return common_v1.staging_to_decode(self.wire_codec.decode(msg).body)
        return nixl_legacy.parse_to_decode(
            msg,
            accept_staging=self.enable_staging,
            accept_abort_ack=self.enable_deferred_decode_kv_release,
            parse_kv_status=self.parse_legacy_kv_status,
        )

    def _on_decode_inbound(self, body: nixl_legacy.DecodeInbound) -> None:
        if isinstance(body, ChunkReady):
            self.on_chunk_ready(body)
        elif isinstance(body, StagingReq):
            if self.enable_staging:
                self._handle_staging_req(body)
        elif isinstance(body, AbortAck):
            if self.enable_deferred_decode_kv_release:
                self.on_abort_ack(body)
        elif isinstance(body, KvStatus):
            self.apply_kv_status(body)
        else:
            logger.error("Dropping unexpected %s on a decode rank", type(body).__name__)

    def _start_bootstrap_thread(self):
        recv = self._make_worker_recv(self.server_socket)

        def bootstrap_thread_guarded():
            try:
                self._serve_control_messages(
                    recv, self._parse_prefill_inbound, self._on_prefill_inbound
                )
            except Exception:
                logger.exception(
                    "prefill bootstrap_thread died on engine_rank=%s; requests to "
                    "this rank will time out in KVPoll.Bootstrapping",
                    self.kv_args.engine_rank,
                )
                raise

        threading.Thread(target=bootstrap_thread_guarded).start()

    def _has_staging_allocator(self) -> bool:
        return self.enable_staging and self._staging_ctx.allocator is not None

    def _registration(self) -> KVArgsRegisterInfo:
        """This decode rank's own REGISTER contents."""
        kv_args = self.kv_args
        if self._has_staging_allocator():
            allocator = self._staging_ctx.allocator
            staging_base_ptr = allocator.get_base_ptr()
            staging_total_size = allocator.get_total_size()
        else:
            staging_base_ptr = staging_total_size = 0
        if kv_args.kv_item_lens:
            dst_kv_item_len = kv_args.kv_item_lens[0]
            dst_num_slots = num_kv_slots(kv_args.kv_data_lens, kv_args.kv_item_lens)
        else:
            dst_kv_item_len = dst_num_slots = 0
        return KVArgsRegisterInfo(
            room="None",
            endpoint=self.local_ip,
            dst_port=self.rank_port,
            agent_name=self.transport.agent_name,
            agent_metadata=self.transport.agent_metadata,
            dst_kv_ptrs=list(kv_args.kv_data_ptrs),
            dst_kv_mem_kinds=list(kv_args.kv_data_mem_kinds),
            dst_aux_ptrs=list(kv_args.aux_data_ptrs),
            dst_aux_item_lens=(
                list(kv_args.aux_item_lens) if self.exchange_aux_item_lens else None
            ),
            dst_state_data_ptrs=[list(ptrs) for ptrs in kv_args.state_data_ptrs or []],
            gpu_id=kv_args.gpu_id,
            decode_tp_size=self.attn_tp_size,
            decode_tp_rank=kv_args.engine_rank,
            dst_kv_item_len=dst_kv_item_len,
            dst_kv_item_lens=list(kv_args.kv_item_lens),
            dst_kv_layer_ids=list(kv_args.kv_layer_ids),
            dst_dcp_size=self.dcp_size,
            dst_dcp_rank=self.dcp_rank,
            dst_draft_rows_dcp_collapsed=kv_args.draft_rows_dcp_collapsed,
            dst_num_slots=dst_num_slots,
            dst_state_item_lens=[list(lens) for lens in kv_args.state_item_lens or []],
            dst_state_dim_per_tensor=[
                list(dims) for dims in kv_args.state_dim_per_tensor or []
            ],
            dst_state_layer_ids=[list(ids) for ids in kv_args.state_layer_ids],
            staging_base_ptr=staging_base_ptr,
            staging_total_size=staging_total_size,
            dst_state_data_lens=[list(lens) for lens in kv_args.state_data_lens or []],
            dst_unified_layout=self._unified_wire_layout(),
            shm_descriptor=self.shm_descriptor,
            dst_dsa_kv_format=kv_args.dsa_kv_format,
        )

    def build_receiver_registration_message(self) -> List[bytes]:
        return nixl_legacy.encode_register(
            self._registration(), has_staging=self._has_staging_allocator()
        )

    def build_registration_frames(self, *, version: WireVersion) -> List[bytes]:
        if version.header_ver == 0:
            return self.build_receiver_registration_message()
        body, blobs = nixl_v1.encode_register(
            self._registration(), version.transport_ver
        )
        return self.wire_codec.encode(body, version=version, blobs=blobs)

    def build_transfer_frames(
        self,
        *,
        version: WireVersion,
        bootstrap_room: int,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        **fields,
    ) -> List[bytes]:
        # NIXL prefill never reads device KV indices, so neither format sends them.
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
        return nixl_legacy.encode_transfer(
            room=bootstrap_room,
            host=self.local_ip,
            port=self.rank_port,
            agent_name=self.transport.agent_name,
            kv_indices=kv_indices,
            aux_index=aux_index,
            state_indices=state_indices,
            required_dst_info_num=required_dst_info_num,
            decode_prefix_len=decode_prefix_len,
            is_dummy=is_dummy,
        )


class NixlKVSender(CommonKVSender):
    @property
    def supports_host_tensor_indices(self) -> bool:
        # Enable only for the whole-entry path; other layouts may inspect or
        # filter host indices on the scheduler before their copy has finished.
        return self.kv_mgr.enable_unified_memory


class NixlKVReceiver(CommonKVReceiver):
    pass


class NixlKVBootstrapServer(CommonKVBootstrapServer):
    pass
