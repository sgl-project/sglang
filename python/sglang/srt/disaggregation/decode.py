"""
Life cycle of a request in the decode server

1. PreallocQueue:
    a. Initialize a receiver for each request
    b. The request handshakes first, and pre-allocate kv once there is available kv.
    c. Move the request to TransferQueue.

2. TransferQueue:
    a. Poll the receiver to check the transfer state
    b. If the transfer has finished, move the request to waiting queue

3. WaitingQueue:
    a. Use the requests in the queue to construct a PrebuiltExtendBatch
    b. Skip the prefill forward but only populate metadata

4. RunningBatch:
    a. Merge the resolved PrebuiltExtendBatch into running batch to run decoding
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import queue
import random
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import msgspec
import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.configs.mamba_utils import Mamba2CacheParams
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import KVTransferDestination, StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    is_health_check_req,
    page_indices_for_request,
)
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVReceiver
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import (
    KVClassType,
    MetadataBuffers,
    NetworkTransferWaiter,
    PeerIncompatibilityError,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    _is_fake_transfer,
    all_reduce_flags,
    build_kv_layer_ids,
    build_staging_slot_metadata,
    defers_decode_allocation,
    end_network_transfer,
    get_dsa_tail_state_indices,
    get_kv_class,
    get_kv_transfer_buf_infos,
    get_pd_kv_layout,
    get_qsa_pending_state_indices,
    is_mla_backend,
    is_unadmitted_reject,
    kv_layout_signature,
    poll_and_all_reduce,
    poll_and_all_reduce_pp,
    poll_and_all_reduce_with_staging,
    prepare_abort,
    record_network_transfer,
    setup_page_row_kv_args,
    setup_state_kv_args,
    state_indices_per_entry,
    tail_transfer_input_len,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
from sglang.srt.layers.dcp.layout import dsa_index_k_page_tokens
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import (
    DecodePressure,
    NextBatchPlan,
    ScheduleBatch,
)
from sglang.srt.managers.scheduler_components.inflight_steps import InflightStep
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    kv_private_tokens,
    kv_private_window_tokens,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    is_war_barrier_enabled,
)
from sglang.srt.mem_cache.allocation_sizing import get_mamba_tracking_slots
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    TreeLock,
    window_sub_pool_of,
)
from sglang.srt.mem_cache.common import (
    decode_retraction_strategy,
    finish_restore_kv_cache,
    kv_to_page_indices,
    match_kv_cache,
    restore_kv_cache,
    retraction_needs_rebootstrap,
    start_restore_kv_cache,
    suffix_page_indices,
)
from sglang.srt.mem_cache.decode_allocation import (
    allocate_decode_receive,
    allocate_host_receive,
    host_receive_reserve,
)
from sglang.srt.mem_cache.decode_prealloc import (
    DecodeLoad,
    DecodePreallocator,
    ReceiveStatus,
    ReclaimShortfall,
    RunningCredit,
    binds_window_tails,
    pre_alloc_fill_len,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    HybridReqToTokenPool,
    KVCache,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.prefill_match import PrefixMatchMode
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.step_span_utils import detailed_annotations_enabled
from sglang.srt.observability.req_time_stats import (
    set_schedule_time_batch,
    set_time_batch,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_PROCESS_QUEUE,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.sampling.watermarking.runtime import (
    pd_watermark_policy,
    seed_pd_watermark,
)
from sglang.srt.utils import is_npu, rank_consensus_checker
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

_is_npu = is_npu()

_DEFER_PUBLISH_DEVICE_TYPES = ("cuda", "xpu")


def _resolve_defer_publish(
    *, enable_hisparse: bool, enable_staging: bool, device_available: bool
) -> bool:
    # A page-index readback on the WAR-fenced schedule stream would wait on the
    # in-flight forward, so publish on the next call, off that stream.
    return (
        envs.SGLANG_ENABLE_DISAGG_DECODE_DEFERRED_PUBLISH.get()
        and get_schedule().launches_before_result
        and not enable_hisparse
        # Staging registers a room only at publish but polls every queued request.
        and not enable_staging
        # XPU also needs SGLANG_ENABLE_WAR_BARRIER, which is on by default only on CUDA.
        and get_device().device in _DEFER_PUBLISH_DEVICE_TYPES
        and device_available
        and is_war_barrier_enabled()
    )


if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.mem_cache.decode_prealloc import PreallocBudget
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
    from sglang.srt.speculative.domino_corrector import CorrectorContext

CLIP_MAX_NEW_TOKEN = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()


class _HostStagedAdmissionStats(msgspec.Struct):
    load: Optional[DecodeLoad] = None


class _ReceiveScan:
    """Reservations for one pass, including takes not yet on the transfer queue."""

    def __init__(self, queue: DecodePreallocQueue):
        self.queue = queue
        self.credit = queue.preallocator.running_credit(
            queue.scheduler.running_batch.reqs
        )
        self.restore_tokens = queue._hicache_pending_restore_tokens()
        self.device_count = 0
        self.remaining = float("inf")
        self._budget = None

    def budget(self) -> PreallocBudget:
        if self._budget is None:
            self._budget = self.queue._admission_budget(
                extra_reserved_reqs=self.device_count,
                credit=self.credit,
                restore_tokens=self.restore_tokens,
            )
        return self._budget

    def prepare(self, req: Req, *, will_match: bool) -> bool:
        if will_match and self.queue.preallocator.price_after_lock:
            self._budget = None
        else:
            self.budget()

        return self.queue.preallocator.prepare_state(req) and self.remaining > 0

    def admit(
        self, req: Req, fill: int, resident: int
    ) -> ReceiveStatus | ReclaimShortfall:
        memory = self.queue.preallocator
        allocated = memory.prepare_receive(req, fill, resident)
        return memory.admit_receive(
            req,
            allocated=allocated,
            resident=resident,
            credit=self.credit,
            budget=self.budget(),
            clip=CLIP_MAX_NEW_TOKEN,
        )

    def record_take(self, restore_tokens: int):
        self.remaining -= 1
        self._budget = None
        self.restore_tokens += restore_tokens


def _is_tail_transfer(req: Req) -> bool:
    """Whether this transfer belongs to the decode-tail mode (RFC #50547).

    Tail reqs run a real extend over the last W prompt tokens and sample
    their own first token, so the prefill handoff token and its logprobs
    are dropped at commit. Module-level: the transfer queue, the prebuilt
    admission and the tail-extend admission all gate on it.
    """
    return (
        get_disagg().disaggregation_decode_tail_tokens > 0
        and not _is_fake_transfer(req)
        and not req.output_ids
    )


def _truncate_to_tail_boundary(req: Req) -> None:
    """Commit only the KV range the prefill actually transferred."""
    req.kv.truncate_committed(
        tail_transfer_input_len(
            len(req.origin_input_ids),
            get_disagg().disaggregation_decode_tail_tokens,
            is_rebootstrap=getattr(req, "disagg_rebootstrap", False),
        )
    )


def _bootstrap_addr(req: Req) -> str:
    # FIXME: make a property of a req
    return NetworkAddress(req.bootstrap_host, req.bootstrap_port).to_host_port_str()


def _next_rebootstrap_room(req: Req) -> int:
    # Every decode rank must derive the same room without a collective. Chain
    # from the previous room since one request can be retracted repeatedly.
    digest = hashlib.blake2b(
        f"{req.bootstrap_room}:{req.rid}".encode(),
        digest_size=8,
        person=b"pd-rebootstrap",
    ).digest()
    # Pick a positive signed int64, skipping the room we just retired.
    room = 1 + int.from_bytes(digest, "little") % ((1 << 63) - 2)
    return room + 1 if room >= req.bootstrap_room else room


def _bind_root_prefix(req: Req, tree_cache: BasePrefixCache) -> None:
    """Start a decode-radix request that owns its whole KV row at the root."""
    req.prefix_len = 0
    req.last_node = tree_cache.root_node_handle(req.extra_key)
    req.last_host_node = req.last_node
    req.best_match_node = req.last_node
    req.lock = None
    req.kv.clear_tree_prefix()
    req.num_matched_prefix_tokens = 0
    req.host_hit_length = 0


class ResidentRowLifecycle(Protocol):
    """Device row bindings for requests admitted to a decode batch."""

    def available(self) -> int: ...

    def admit(self, req_ids: List[int]) -> None: ...

    def release(self, req_id: int) -> None: ...

    def clear(self) -> None: ...


class DecodeReqToTokenPool:
    """
    The difference of DecodeReqToTokenPool and ReqToTokenPool is that
    DecodeReqToTokenPool subscribes memory for pre-allocated requests.

    In ReqToTokenPool, if `--max-running-requests` is 8,
    #pre-allocated + #transfer + #running <= 8, but there are in fact more memory can carry pre-allocated requests.

    In DecodeReqToTokenPool, if `--max-running-requests` is 8,
    #running <= 8, #pre-allocated + #transfer <= pre_alloc_size, so we can use the free memory to pre-allocate requests to unblock prefill.
    """

    # Mirrors ReqToTokenPool.register_on_alloc_rows.
    _on_alloc_rows: Optional[Callable[[List[int]], None]] = None
    resident_row_lifecycle: Optional[ResidentRowLifecycle] = None
    # No recurrent state (`ReqToTokenPool.mamba_pool`, `ReqToTokenPool.state`).
    holds_state_slots = False
    state = None
    mamba_pool = None
    mamba_allocator = None
    mamba_ckpt_pool = None

    def __init__(
        self,
        size: int,
        row_width: int,
        device: str,
        enable_memory_saver: bool,
        pre_alloc_size: int,
    ):
        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )

        self.size = size
        # +1 padding row at index 0; see ReqToTokenPool for rationale.
        self._alloc_size = size + pre_alloc_size + 1
        self.device = device
        self.pre_alloc_size = pre_alloc_size
        with memory_saver_adapter.region(tag=GPU_MEMORY_TYPE_KV_CACHE):
            self.req_to_token = torch.zeros(
                (self._alloc_size, row_width),
                dtype=torch.int32,
                device=device,
            )

        self.free_slots = list(range(1, self._alloc_size))
        # Slot-reuse generation counter; mirrors ReqToTokenPool. Required even
        # here: HybridMambaDecodeReqToTokenPool borrows this __init__ while
        # inheriting ReqToTokenPool.alloc, which bumps it.
        self.req_generation = torch.zeros(self._alloc_size, dtype=torch.int64)
        self._aux_cache: Any = None

    @property
    def row_width(self) -> int:
        """See ReqToTokenPool.row_width."""
        return self.req_to_token.shape[1]

    def write(self, indices, values):
        self.req_to_token[indices] = values

    def available_size(self):
        return len(self.free_slots)

    def reset_aux_cache_allocator(self) -> None:
        pass

    def schedulable_token_capacity(self, physical_capacity: int) -> int:
        return physical_capacity

    def alloc_aux_to_lengths(
        self,
        *,
        req_pool_indices_cpu: torch.Tensor,
        target_seq_lens_cpu: torch.Tensor,
    ) -> None:
        pass

    def alloc(self, reqs: List[Req]) -> Optional[List[int]]:
        # Indices of reqs that already have a req_pool_idx and will reuse
        # their existing slot (e.g. chunked prefill continuing across chunks).
        reusing = [i for i, r in enumerate(reqs) if r.kv.holds_kv]
        assert all(reqs[i].kv.kv_allocated_len > 0 for i in reusing), (
            "a reused row must carry allocated KV"
        )

        need_size = len(reqs) - len(reusing)
        if need_size > len(self.free_slots):
            return None
        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        if self._on_alloc_rows is not None and select_index:
            self._on_alloc_rows(select_index)
        offset = 0
        for r in reqs:
            if not r.kv.holds_kv:
                r.kv.req_pool_idx = select_index[offset]
                self.req_generation[r.kv.req_pool_idx] += 1
                offset += 1
        return [r.kv.req_pool_idx for r in reqs]

    def free(self, req: Req):
        assert req.kv.holds_kv, "request must have req_pool_idx"
        if self.resident_row_lifecycle is not None:
            self.resident_row_lifecycle.release(req.kv.req_pool_idx)
        self.free_slots.append(req.kv.req_pool_idx)
        req.kv.req_pool_idx = None

    def clear(self):
        if self.resident_row_lifecycle is not None:
            self.resident_row_lifecycle.clear()
        self.free_slots = list(range(1, self._alloc_size))
        # req_generation must stay monotonic; see ReqToTokenPool.clear().

    def register_on_alloc_rows(self, hook: Callable[[List[int]], None]) -> None:
        assert self._on_alloc_rows is None
        self._on_alloc_rows = hook

    def register_resident_row_lifecycle(self, lifecycle: ResidentRowLifecycle) -> None:
        self.resident_row_lifecycle = lifecycle


class HybridMambaDecodeReqToTokenPool(HybridReqToTokenPool):
    def __init__(
        self,
        size: int,
        row_width: int,
        device: str,
        enable_memory_saver: bool,
        cache_params: Mamba2CacheParams,
        mamba_layer_ids: List[int],
        speculative_num_draft_tokens: int,
        enable_mamba_extra_buffer: bool,
        pre_alloc_size: int,
        enable_overlap_schedule: bool,
        mamba_size: int = None,
        start_layer: int = None,
        speculative_eagle_topk: Optional[int] = None,
        linear_replayssm_cache_len: int = 16,
        mamba_envelope_layout: bool = False,
        enable_linear_replayssm_spec: bool = False,
        allocate_intermediate_ssm: bool = True,
        enable_linear_lossless_verify: bool = False,
        short_conv_layer_ids: Optional[List[int]] = None,
        short_conv_state_shape: Optional[Tuple[int, int]] = None,
        ngram_context_len: int = 0,
        ngram_eos_token_id: int = 0,
        replayssm_request_ring: bool = False,
        max_verify_batch_size: Optional[int] = None,
        mamba_post_capture: bool = False,
    ):
        DecodeReqToTokenPool.__init__(
            self,
            size=size,
            row_width=row_width,
            device=device,
            enable_memory_saver=enable_memory_saver,
            pre_alloc_size=pre_alloc_size,
        )

        self.mamba_ping_pong_track_buffer_size = get_mamba_tracking_slots(
            extra_buffer=True, overlap=enable_overlap_schedule
        )
        self.mamba_initial_tracking_slots = get_mamba_tracking_slots(
            extra_buffer=enable_mamba_extra_buffer,
            overlap=enable_overlap_schedule,
            lazy=False,
        )
        self.enable_mamba_extra_buffer = enable_mamba_extra_buffer
        self.enable_memory_saver = enable_memory_saver
        # Each request needs 1 main mamba slot + ping-pong slots when extra_buffer is enabled.
        # Cap the pool at max concurrent requests * slots_per_req to avoid allocating failed.
        slots_per_req = 1 + self.mamba_initial_tracking_slots
        max_slots_needed = (size + pre_alloc_size) * slots_per_req
        if mamba_size is not None:
            effective_mamba_size = max(mamba_size, max_slots_needed)
            if mamba_size < max_slots_needed:
                logger.warning(
                    "mamba_size (%d) is less than decode side's max_slots_needed (%d = %d reqs * %d slots/req), "
                    "raising effective_mamba_size to %d",
                    mamba_size,
                    max_slots_needed,
                    size + pre_alloc_size,
                    slots_per_req,
                    effective_mamba_size,
                )
        else:
            effective_mamba_size = max_slots_needed
        self.mamba_post_capture = mamba_post_capture
        self.mamba_min_slots = max_slots_needed
        self.start_layer = start_layer if start_layer is not None else 0
        # In-transfer reqs never verify, so the scratch only needs padded verify rows;
        # ReplaySSM-spec rings and PP-spec stable rows index it by req_pool_idx.
        mamba_spec_state_size = (
            size if max_verify_batch_size is None else max_verify_batch_size
        )
        if enable_linear_replayssm_spec or pp_spec_stable_rows_enabled():
            mamba_spec_state_size = max(mamba_spec_state_size, size + pre_alloc_size)
        self._init_mamba_pool(
            mamba_size=effective_mamba_size,
            mamba_spec_state_size=mamba_spec_state_size,
            cache_params=cache_params,
            mamba_layer_ids=mamba_layer_ids,
            device=device,
            enable_mamba_extra_buffer=self.enable_mamba_extra_buffer,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            speculative_eagle_topk=speculative_eagle_topk,
            linear_replayssm_cache_len=linear_replayssm_cache_len,
            mamba_envelope_layout=mamba_envelope_layout,
            enable_linear_replayssm_spec=enable_linear_replayssm_spec,
            allocate_intermediate_ssm=allocate_intermediate_ssm,
            enable_linear_lossless_verify=enable_linear_lossless_verify,
            short_conv_layer_ids=short_conv_layer_ids,
            short_conv_state_shape=short_conv_state_shape,
            replayssm_request_ring=replayssm_request_ring,
            ngram_context_len=ngram_context_len,
            ngram_eos_token_id=ngram_eos_token_id,
        )

    def clear(self):
        self.free_slots = list(range(1, self._alloc_size))
        self.state.slots.clear()


@dataclass
class DecodeRequest:
    req: Req
    kv_receiver: CommonKVReceiver
    waiting_for_input: bool = False
    metadata_buffer_index: int = -1
    is_rebootstrap: bool = False
    # Its receiver waits for the prefill DP rank to resolve before init.
    awaiting_prefill_dp_rank: bool = False
    # Failed prefill parallel-info attempts while it waited.
    prefill_info_attempts: int = 0
    host_staged: bool = False
    # Queued for transfer but its destination not yet sent to any prefill rank.
    awaiting_publish: bool = False
    # Overlap without the deferred publish: (ready event, send_metadata args,
    # kwargs) until the forward and any pinned metadata readback are done.
    pending_metadata: Optional[Tuple[Any, tuple, dict]] = None
    # The receive rows of that held send, while no peer has their ids.
    pending_receive: Optional[_PendingReceive] = None
    # When a page move first saw this rank's receive fail (`time.monotonic()`);
    # the release timeout of a later hold starts there.
    receive_failed_at: Optional[float] = None

    # HiCache Status
    prefix_match: Optional[DecodePrefixMatch] = None
    hicache_restored_kv_indices: Optional[torch.Tensor] = None
    # The lock held on the restored node until the commit hands it to the req.
    hicache_restore_lock: Optional[TreeLock] = None
    hicache_load_consumer_index: int = -1
    hicache_restore_status: HiCacheRestoreResult = HiCacheRestoreResult.PENDING


class _PendingPublish(msgspec.Struct, frozen=True):
    # A torch.cuda.Event on CUDA, which does not subclass torch.Event.
    allocated: Any
    decode_req: DecodeRequest
    dst_kv_indices: torch.Tensor
    prefix_len: int
    total_prefix_len: int
    fill_len: int
    # The pool's page-move count at allocation (`move_epoch`).
    move_epoch: int = 0


class _PendingReceive(msgspec.Struct, frozen=True):
    """Receive rows held until their destination is sent; a page move since
    ``move_epoch`` makes the send re-read their ids (``refresh``)."""

    move_epoch: int
    page_size: int
    refresh: Callable[[], Tuple[Any, Optional[List]]]


def _stage_payload_to_host(payload):
    if isinstance(payload, torch.Tensor):
        if payload.numel() == 0:
            return torch.empty(payload.shape, dtype=payload.dtype).numpy()
        src = payload if payload.is_contiguous() else payload.contiguous()
        host = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
        host.copy_(src, non_blocking=True)
        return host.numpy()
    if isinstance(payload, (list, tuple)):
        return type(payload)(_stage_payload_to_host(item) for item in payload)
    return payload


class _AsyncMetadataSender:
    """Single-threaded FIFO worker offloading ZMQ send_metadata off the scheduler."""

    def __init__(self, max_pending: int = 16) -> None:
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        # Bound outstanding sends while always leaving room for the stop sentinel.
        self._pending_slots = threading.BoundedSemaphore(max_pending)
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._closed = False

    def submit(self, receiver: CommonKVReceiver, args: tuple, kwargs: dict) -> None:
        if receiver._is_send_cancelled():
            return
        with self._lock:
            if not self._closed and self._pending_slots.acquire(blocking=False):
                if self._thread is None:
                    self._thread = threading.Thread(
                        target=self._run,
                        name="disagg-decode-metadata-sender",
                        daemon=True,
                    )
                    self._thread.start()
                # Mark published before the worker can send so abort can arm drain.
                receiver.init_time = time.time()
                self._queue.put((receiver, args, kwargs))
                return
        # Restore inline backpressure when the worker is saturated or closed.
        receiver.send_metadata(*args, **kwargs)

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            self._thread = None
            if thread is not None:
                self._queue.put(None)
        if thread is not None and threading.current_thread() is not thread:
            thread.join(timeout=timeout)

    def _run(self) -> None:
        while (item := self._queue.get()) is not None:
            receiver, args, kwargs = item
            try:
                if not receiver._is_send_cancelled():
                    receiver.send_metadata(*args, **kwargs, timeout_started=True)
            except Exception as e:
                logger.exception(
                    "Async send_metadata failed for bootstrap_room=%s",
                    receiver.bootstrap_room,
                )
                receiver._record_async_failure(f"Async send_metadata failed: {e}")
            finally:
                # Drop pinned payloads before freeing a slot or waiting for more work.
                del item, args, kwargs, receiver
                self._pending_slots.release()


class DecodePreallocQueue(DecodeHiCachePreallocMixin):
    """
    Store the requests that are preallocating.
    """

    corrector_context: Optional[CorrectorContext] = None
    corrector_on_wire: bool = False

    _defer_publish: bool = False

    # Destinations published, and those starting past a cached prefix
    # (decode_prefix_len > 0) with their prefix tokens: /server_info reports
    # them (decode_prefix_reuse), so a test can tell decode prefix reuse happened.
    published_destinations: int = 0
    prefix_destinations: int = 0
    prefix_destination_tokens: int = 0

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        draft_token_to_kv_pool: Optional[KVCache],
        req_to_metadata_buffer_idx_allocator: ReqToMetadataIdxAllocator,
        metadata_buffers: MetadataBuffers,
        scheduler: Scheduler,
        request_retirer: RequestRetirer,
        transfer_queue: DecodeTransferQueue,
        tree_cache: BasePrefixCache,
        gpu_id: int,
        bootstrap_port: int,
        max_total_num_tokens: int,
        num_reserved_decode_tokens: int,
        transfer_backend: TransferBackend,
        draft_kv_ring: Optional[DFlashDraftKVRing],
        corrector_context: Optional[CorrectorContext] = None,
        corrector_on_wire: bool = False,
    ):
        parallel = get_parallel()
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.token_to_kv_pool = token_to_kv_pool_allocator.get_kvcache()
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self.draft_kv_ring = draft_kv_ring
        self.corrector_context = corrector_context
        self.corrector_on_wire = corrector_on_wire
        self.is_mla_backend = is_mla_backend(self.token_to_kv_pool)
        # Whether the last move_preallocated stopped on a full host staging pool.
        self.host_pool_blocked = False
        self.metadata_buffers = metadata_buffers
        self.req_to_metadata_buffer_idx_allocator = req_to_metadata_buffer_idx_allocator
        self.scheduler = scheduler
        self.request_retirer = request_retirer
        self.transfer_queue = transfer_queue
        self.tree_cache = tree_cache
        self.host_pool = None
        self.host_reserved_tokens = 0
        self.host_window_entries = []
        self.gloo_group = parallel.attn_tp_group.cpu_group
        self._device_module = scheduler.device_module
        # Destinations published or deferred, but not yet on the transfer queue.
        self._num_published_destinations = 0
        self._defer_publish = _resolve_defer_publish(
            enable_hisparse=scheduler.enable_hisparse,
            enable_staging=transfer_queue.enable_staging,
            device_available=self._device_module.is_available(),
        )
        if parallel.tp_rank == 0:
            logger.info(
                "Decode deferred destination publish: %s",
                "enabled" if self._defer_publish else "disabled",
            )
        self._pending_publish: List[_PendingPublish] = []
        # Assumes nothing else in-process draws priority -1 (true for srt on CUDA
        # and XPU), so this cannot alias a stream that waits on the forward; on ROCm,
        # high-priority NCCL streams share the pool, a slot repeating every 32 draws.
        self._publish_stream = (
            self._device_module.Stream(priority=-1) if self._defer_publish else None
        )
        self.tp_rank = parallel.tp_rank
        self.gpu_id = gpu_id
        self.bootstrap_port = bootstrap_port
        self.pp_rank = parallel.pp_rank
        self.pp_size = parallel.pp_size
        worker = scheduler.tp_worker
        self.preallocator = DecodePreallocator(
            req_to_token_pool,
            token_to_kv_pool_allocator,
            num_reserved_decode_tokens,
            tree_cache=tree_cache,
            full_counters=worker.is_hybrid_swa,
            logical_capacity=(
                (lambda: worker.model_runner.max_token_pool_size)
                if scheduler.enable_hisparse
                else None
            ),
            hisparse=scheduler.hisparse_coordinator,
            bind_window_tails=binds_window_tails(
                self.token_to_kv_pool, token_to_kv_pool_allocator
            ),
        )
        self.transfer_backend = transfer_backend
        # Queue for requests pending pre-allocation
        self.queue = IndexedReqList(
            ListKind.PD_PREALLOC,
            abort=self._abort_prealloc,
            req_of=lambda x: x.req,
        )
        self.retracted_queue = IndexedReqList(
            ListKind.PD_RETRACTED, abort=self._abort_retracted
        )
        # In-flight authoritative room -> DP-rank lookups, consumed below.
        self._prefill_dp_rank_queries: Dict[
            str, Tuple[Tuple[int, ...], Future[Dict[str, int]]]
        ] = {}
        self._max_ensure_retries: int = 15  # attempts per request
        self._ensure_last_attempt_time: Dict[str, float] = {}
        self._ensure_retry_interval: float = 1.0  # seconds
        # Retracted requests staged for rebootstrap while generation is paused.
        # Enqueued into ``self.queue`` only on ``continue_generation`` so the
        # prefix KV is recomputed under the post-retract (updated) weights.
        self.held_rebootstrap_reqs = IndexedReqList(
            ListKind.PD_HELD, abort=self._abort_held
        )
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        if self.enable_staging and self.is_mla_backend:
            raise RuntimeError(
                "SGLANG_DISAGG_STAGING_BUFFER is designed for non-MLA models "
                "(e.g. GQA, MHA). MLA models should not set this flag."
            )
        self.kv_manager = self._init_kv_manager()
        if self.enable_staging:
            self.transfer_queue._init_staging_handler(self.kv_manager)

        self.max_total_num_tokens = self.preallocator.input_capacity(
            max_total_num_tokens,
            worker.model_runner.swa_max_total_num_tokens
            if worker.is_hybrid_swa
            else None,
        )

        enable_kv_checksum = get_disagg().disaggregation_enable_kv_checksum
        self.kv_checksum_signature = 0
        # Test-only mismatch injector. Its own generator, seeded per rank: the
        # global `random` is seeded identically on every TP rank, so drawing
        # from it would inject the same requests everywhere and never exercise
        # the mismatch all-reduce, while skipping draws on some ranks would
        # desync that shared stream.
        self.kv_checksum_mismatch_injector = random.Random(
            hash((self.scheduler.random_seed, get_parallel().attn_tp_rank))
        )
        if enable_kv_checksum:
            kv_args = self.kv_manager.kv_args
            self.kv_checksum_signature = kv_layout_signature(kv_args)
            self.scheduler.kv_checksum_computer = KvChecksumComputer.for_kv_args(
                kv_args, torch.device(f"cuda:{get_device().gpu_id}")
            )
        else:
            self.scheduler.kv_checksum_computer = None

    def _storage(self):
        return kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator)

    def _init_kv_manager(self) -> CommonKVManager:
        kv_args_class = get_kv_class(self.transfer_backend, KVClassType.KVARGS)
        kv_args = kv_args_class()
        kv_args.watermark_policy = pd_watermark_policy(
            self.scheduler.tp_worker.model_runner.watermark
        )

        attn_tp_size = get_parallel().attn_tp_size
        kv_args.engine_rank = self.tp_rank % (attn_tp_size)

        kv_args.pp_rank = self.pp_rank
        kv_args.system_dp_rank = get_parallel().dp_rank
        kv_args.kv_cache_dtype_str = (
            self.scheduler.tp_worker.model_runner.kv_cache_dtype_str
        )
        kv_args.kv_layout = get_pd_kv_layout(self.token_to_kv_pool)
        transfer_kv_pool = (
            self.scheduler.hisparse_coordinator.mem_pool_host
            if self.scheduler.enable_hisparse
            else self.token_to_kv_pool
        )
        storage = kv_storage_of(
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            draft_token_to_kv_pool=self.draft_token_to_kv_pool,
            num_hidden_layers=self.scheduler.model_config.num_hidden_layers,
        )
        # HiSparse registers its host pool instead; unified memory refuses it.
        kv_data_ptrs, kv_data_lens, kv_item_lens = (
            transfer_kv_pool.get_contiguous_buf_infos()
            if self.scheduler.enable_hisparse
            else get_kv_transfer_buf_infos(storage)
        )
        kv_data_mem_kinds = (
            ["DRAM"] * len(kv_data_ptrs)
            if self.scheduler.enable_hisparse
            else ["VRAM"] * len(kv_data_ptrs)
        )
        if self.scheduler.enable_hisparse and isinstance(
            self.token_to_kv_pool, DeepSeekV4TokenToKVPool
        ):
            device_kv_data_ptrs, device_kv_data_lens, device_kv_item_lens = (
                self.token_to_kv_pool.get_contiguous_buf_infos()
            )
            c4_layer_num = self.scheduler.hisparse_coordinator.mem_pool_host.layer_num
            kv_data_ptrs += device_kv_data_ptrs[c4_layer_num:]
            kv_data_lens += device_kv_data_lens[c4_layer_num:]
            kv_item_lens += device_kv_item_lens[c4_layer_num:]
            kv_data_mem_kinds += ["VRAM"] * len(device_kv_data_ptrs[c4_layer_num:])
        num_draft_entries = 0
        if self.draft_token_to_kv_pool is not None:
            # Draft KV shares target virtual ids. Unified target KV is transferred
            # with physical ids, so it needs a separate draft index vector.
            draft_kv_data_ptrs, draft_kv_data_lens, draft_kv_item_lens = (
                self.draft_token_to_kv_pool.get_contiguous_buf_infos()
            )
            kv_data_ptrs += draft_kv_data_ptrs
            kv_data_lens += draft_kv_data_lens
            kv_item_lens += draft_kv_item_lens
            kv_data_mem_kinds += ["VRAM"] * len(draft_kv_data_ptrs)
            num_draft_entries = len(draft_kv_data_ptrs)

        kv_args.kv_data_ptrs = kv_data_ptrs
        kv_args.kv_data_lens = kv_data_lens
        kv_args.kv_item_lens = kv_item_lens
        kv_args.num_draft_entries = num_draft_entries
        kv_args.draft_rows_dcp_collapsed = (
            self.draft_token_to_kv_pool is not None
            and self.draft_token_to_kv_pool.rows_are_dcp_collapsed
        )
        kv_args.kv_layer_ids = build_kv_layer_ids(
            token_to_kv_pool=self.token_to_kv_pool,
            draft_token_to_kv_pool=self.draft_token_to_kv_pool,
            num_draft_entries=num_draft_entries,
            num_hidden_layers=self.scheduler.model_config.num_hidden_layers,
            storage=storage,
        )
        if self.transfer_backend == TransferBackend.NIXL:
            kv_args.kv_data_mem_kinds = kv_data_mem_kinds
        setup_page_row_kv_args(
            kv_args,
            token_to_kv_pool=self.token_to_kv_pool,
            transfer_backend=self.transfer_backend,
        )
        kv_args.page_size = self.token_to_kv_pool.page_size

        kv_args.aux_data_ptrs, kv_args.aux_data_lens, kv_args.aux_item_lens = (
            self.metadata_buffers.get_buf_infos()
        )

        setup_state_kv_args(
            kv_args,
            storage,
            self.draft_token_to_kv_pool,
            total_kv_layers=self.scheduler.model_config.num_hidden_layers,
            window_tails=storage.retained_window_lengths(),
            draft_kv_ring=self.draft_kv_ring,
            empty_draft_kv_ring=get_spec().speculative_dflash_draft_kv_ring,
            corrector_context=self.corrector_context,
            empty_corrector_context=self.corrector_on_wire,
        )
        if get_disagg().disaggregation_decode_host_receive_threshold < 1:
            pool = self.token_to_kv_pool
            group = self.tree_cache.host_pool_group
            # Each window state entry lands in its window's host pool, named by
            # the entry's sub-pool.
            entry_sub_pools = list(
                getattr(kv_args, "state_sub_pools", None)
                or [None] * len(kv_args.state_types or [])
            )
            if kv_args.state_types and (
                storage is None
                or any(
                    state_type != StateType.SWA for state_type in kv_args.state_types
                )
            ):
                raise ValueError("Host receive supports full KV and paged window pools")
            # A unified pool's window entry names its sub-pool; a static pool's
            # one window entry names none and stands for its window pool.
            window_names = [
                (
                    sub_pool
                    if sub_pool is not None
                    else window_sub_pool_of(self.token_to_kv_pool_allocator)
                )
                for sub_pool in entry_sub_pools
            ]
            window_sub_pools = [
                storage.wire_entries()[i].sub_pool if sub_pool is None else sub_pool
                for i, sub_pool in enumerate(entry_sub_pools)
            ]
            window_host_pools = [storage.host_pool_name(name) for name in window_names]
            if any(
                spec.indices_from_pool not in (PoolName.KV, *window_host_pools)
                for spec in self.tree_cache.sidecar_pool_specs
            ):
                raise ValueError("Host receive supports full KV and paged window pools")
            self.host_pool = group.get_pool(PoolName.KV)
            self.host_reserved_tokens = host_receive_reserve(
                self.req_to_token_pool, pool, self.host_pool, pool.page_size
            )

            def pool_names(source):
                return {source} | {
                    spec.pool_name
                    for spec in self.tree_cache.sidecar_pool_specs
                    if spec.indices_from_pool == source
                }

            # A shared host pool publishes the physical ids of pages it
            # relocates, while sidecars are restored from its logical ids;
            # a peer would write sidecar rows restoration never reads.
            if any(
                group.get_pool(spec.indices_from_pool).shared_allocation_domain
                is not None
                for spec in self.tree_cache.sidecar_pool_specs
            ):
                raise ValueError(
                    "Host receive does not support sidecar pools indexed "
                    "by a shared host pool"
                )
            # TODO(ch-wan): a receive lands only in a window whose host pool shares
            # the full KV pool's host backing (the chain's end windows). Others keep
            # their own backing with no peer-write gate, or a per-layer layout that
            # cannot match their envelope registration; receiving into them needs a
            # per-window envelope host layout and a gate on each distinct backing.
            kv_backing = self.host_pool.shared_allocation_domain
            if kv_backing is not None:
                apart = [
                    name
                    for name in window_host_pools
                    if group.get_pool(name).shared_allocation_domain is not kv_backing
                ]
                if apart:
                    raise ValueError(
                        "Host receive needs every window host pool to share the "
                        f"full KV pool's host backing; {apart} do not. Turn off "
                        "host receive for a pool with these windows: "
                        "--disaggregation-decode-host-receive-threshold 1."
                    )
            # A shared host pool offers its pages to the transfer peer only
            # behind this gate; the window pools share the KV pool's backing.
            self.host_pool.set_peer_write_gate(self._host_destinations_quiescent)
            device_buffers, host_buffers = group.get_contiguous_buf_infos(
                pool_names(PoolName.KV)
            )
            if device_buffers != (
                kv_args.kv_data_ptrs,
                kv_args.kv_data_lens,
                kv_args.kv_item_lens,
            ):
                raise ValueError(
                    "Host receive buffers must match the KV transfer layout"
                )
            (
                kv_args.host_kv_data_ptrs,
                kv_args.host_kv_data_lens,
                kv_args.host_kv_item_lens,
            ) = host_buffers
            # (host pool name, host pool, retraction reserve tokens, window length),
            # one per window state entry, in state entry order.
            window_lengths = storage.retained_window_lengths()
            self.host_window_entries = []
            host_state = ([], [], [])
            for i, (sub_pool, name) in enumerate(
                zip(window_sub_pools, window_host_pools)
            ):
                host_pool = group.get_pool(name)
                window = window_lengths[window_names[i]]
                reserved = host_receive_reserve(
                    self.req_to_token_pool,
                    storage.view(sub_pool),
                    host_pool,
                    pool.page_size,
                    window=window,
                    name=name,
                )
                device_state, entry_host_state = group.get_contiguous_buf_infos(
                    pool_names(name)
                )
                if device_state != (
                    kv_args.state_data_ptrs[i],
                    kv_args.state_data_lens[i],
                    kv_args.state_item_lens[i],
                ):
                    raise ValueError(
                        f"Host receive buffers must match the {name!r} transfer layout"
                    )
                for values, entry_values in zip(host_state, entry_host_state):
                    values.append(entry_values)
                self.host_window_entries.append((name, host_pool, reserved, window))
            if self.host_window_entries:
                (
                    kv_args.host_state_data_ptrs,
                    kv_args.host_state_data_lens,
                    kv_args.host_state_item_lens,
                ) = host_state

        kv_args.ib_device = get_disagg().disaggregation_ib_device
        kv_args.gpu_id = get_device().gpu_id
        kv_manager_class = get_kv_class(self.transfer_backend, KVClassType.MANAGER)
        kv_manager = kv_manager_class(
            kv_args,
            DisaggregationMode.DECODE,
            self.scheduler.server_args,
            self.is_mla_backend,
        )
        if (
            get_disagg().disaggregation_decode_host_receive_threshold < 1
            and not kv_manager.supports_host_destination
        ):
            raise ValueError(
                "Transfer backend does not support decode host KV destinations"
            )
        # Staging buffer setup (only when heterogeneous TP staging is enabled)
        if self.enable_staging and not self.is_mla_backend:
            kv_pool_for_heads = self.token_to_kv_pool.layer_router.view(
                IdSpaceKind.FULL
            )
            per_rank_kv_heads = getattr(kv_pool_for_heads, "head_num", 0)
            if per_rank_kv_heads > 0:
                kv_args.kv_head_num = per_rank_kv_heads
                kv_args.total_kv_head_num = (
                    self.scheduler.model_config.get_total_num_kv_heads()
                )
            if hasattr(kv_manager, "set_kv_buffer_tensors"):
                kv_pool = kv_pool_for_heads
                staging_slots = build_staging_slot_metadata(
                    kv_layer_ids=kv_args.kv_layer_ids,
                    num_draft_entries=num_draft_entries,
                    kv_pool=kv_pool,
                    draft_kv_pool=self.draft_token_to_kv_pool,
                )
                if staging_slots is not None:
                    k_buffers, v_buffers, slot_layer_ids = staging_slots
                    kv_manager.set_kv_buffer_tensors(
                        k_buffers,
                        v_buffers,
                        kv_pool.page_size,
                        slot_layer_ids=slot_layer_ids,
                    )
        return kv_manager

    def add(
        self,
        req: Req,
        is_retracted: bool = False,
        is_rebootstrap: bool = False,
    ) -> None:
        """Add a request to the pending queue, moving it out of the list it is
        in; one refused at the door is finished and leaves for no list.

        ``is_rebootstrap`` marks a PD true-retraction request whose prefix KV
        must be recomputed by the original prefill worker under the current
        weights (rather than resumed from stale CPU KV). It otherwise follows the
        same bootstrap-handshake path as a fresh request. Early allocation
        dispatches ``/generate`` after ``send_metadata``; deferred allocation
        dispatches once the peer is resolved, before waiting for completion.
        """
        # See `PrefillBootstrapQueue.add`. A retracted or rebootstrapping
        # request owns a host KV backup that `retracted_queue` releases, and by
        # this point carries none of the markers `is_unadmitted_reject` reads,
        # so take the caller's word for it rather than sniffing.
        if not is_retracted and not is_rebootstrap and is_unadmitted_reject(req):
            self.request_retirer.retire_unadmitted(req)
            return
        if is_retracted and retraction_needs_rebootstrap(
            self.token_to_kv_pool_allocator
        ):
            req.time_stats.set_retract_time()
            is_retracted = False
            is_rebootstrap = True

        if self._check_if_req_exceed_kv_capacity(req):
            return

        if is_retracted:
            req.retraction_mb_id = None
            move([req], self.retracted_queue)
        else:
            if (
                is_rebootstrap
                and req.bootstrap_room is not None
                and not _is_fake_transfer(req)
            ):
                # Early allocation sends metadata before the recompute POST.
                # Prefill drops metadata for the previous, already closed room.
                req.bootstrap_room = _next_rebootstrap_room(req)
            decode_req = self._create_receiver_and_enqueue(
                req, is_rebootstrap=is_rebootstrap
            )

            # NOTE: fake transfer does not need to resolve prefill dp rank in the pending queue
            if _is_fake_transfer(req):
                decode_req.kv_receiver.init(0)
                return

            # Fast path: cache-only lookup, no network calls
            prefill_dp_rank = self._resolve_prefill_dp_rank(req)
            logger.debug(f"prefill_dp_rank: {prefill_dp_rank}")
            if prefill_dp_rank is not None:
                self._init_receiver(decode_req, prefill_dp_rank)
                return

            decode_req.awaiting_prefill_dp_rank = True

    def _match_prefix_and_lock(self, req: Req) -> DecodePrefixMatch:
        max_prefix_len = self.preallocator.prefix_limit(req)
        if req.bidir_prefix_len >= 0:
            # Question tokens attend to each other; only the state block is reusable.
            max_prefix_len = (
                req.bidir_prefix_len
                if max_prefix_len is None
                else min(max_prefix_len, req.bidir_prefix_len)
            )
        # Match and lock only reusable FULL KV. The entire SWA tail must be
        # freshly allocated, including when the prefix comes from L2/L3.
        result = match_kv_cache(
            req,
            self.tree_cache,
            req.origin_input_ids,
            match_mode=PrefixMatchMode.PREFILL,
            max_prefix_len=max_prefix_len,
        )
        req.lock = self.tree_cache.lock(result.last_device_node)
        return self._build_decode_prefix_match(
            req, result, max_prefix_len=max_prefix_len
        )

    def _resolve_prefill_dp_rank(self, req: Req) -> Optional[int]:
        prefill_info = self.kv_manager.prefill_info_table.get(_bootstrap_addr(req))
        # If None, it will go to the slow path and resolve prefill_info by _ensure_prefill_info then cache it
        if prefill_info is None:
            return None

        if req.disagg_prefill_dp_rank is not None:
            return req.disagg_prefill_dp_rank

        if prefill_info.dp_size == 1:
            return 0

        if (
            prefill_info.follow_bootstrap_room
            and not envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.get()
        ):
            return req.bootstrap_room % prefill_info.dp_size

        return None

    def _create_receiver_and_enqueue(
        self,
        req: Req,
        is_rebootstrap: bool = False,
    ) -> DecodeRequest:
        backend = (
            TransferBackend.FAKE if _is_fake_transfer(req) else self.transfer_backend
        )
        kv_receiver_class = get_kv_class(backend, KVClassType.RECEIVER)

        kv_receiver = kv_receiver_class(
            mgr=self.kv_manager,
            bootstrap_addr=_bootstrap_addr(req),
            bootstrap_room=req.bootstrap_room,
        )

        decode_req = DecodeRequest(
            req=req, kv_receiver=kv_receiver, is_rebootstrap=is_rebootstrap
        )
        move([decode_req], self.queue)
        return decode_req

    def hold_rebootstrap(self, req: Req) -> None:
        """Stage a retracted request for rebootstrap without enqueuing it yet.

        Retraction is always paired with a weight update
        (``pause_generation(mode="retract")`` -> ``update_weights`` ->
        ``continue_generation``). Enqueuing the rebootstrap into ``self.queue``
        here would leave the preallocation queue non-empty, which makes the
        scheduler non-idle so ``update_weights``' post-update cache flush
        asserts and crashes the decode worker. Instead we hold the request and
        enqueue it from ``enqueue_held_rebootstrap`` on resume, so its prefix KV
        is recomputed by the prefill worker under the updated weights.
        """
        move([req], self.held_rebootstrap_reqs)

    def enqueue_held_rebootstrap(self) -> None:
        """Move all staged rebootstrap requests into the pending queue when
        generation resumes."""
        for req in list(self.held_rebootstrap_reqs):
            self.add(req, is_rebootstrap=True)

    def _check_if_req_exceed_kv_capacity(self, req: Req) -> bool:
        """Whether the request can never fit; one that cannot is finished."""
        message = self.preallocator.ceiling_error(
            req, capacity=self.max_total_num_tokens
        )
        if message is not None:
            logger.error(message)
            prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
            self.request_retirer.retire_unadmitted(req)
            return True
        return False

    def _abort_prealloc(self, recv_req: AbortReq) -> None:
        for decode_req in self.queue.items():
            if recv_req.matches(decode_req.req.rid):
                logger.debug(f"Abort prealloc queue request. {decode_req.req.rid=}")
                decode_req.kv_receiver.abort()
                if get_parallel().pp_size > 1:
                    prepare_abort(decode_req.req, "Aborted by AbortReq.")

    def _abort_retracted(self, recv_req: AbortReq) -> None:
        # Retracted requests hold a KV backup.
        for req in [r for r in self.retracted_queue if recv_req.matches(r.rid)]:
            self.request_retirer.abort(req)

    def _abort_held(self, recv_req: AbortReq) -> None:
        # Held requests hold no KV.
        for req in [r for r in self.held_rebootstrap_reqs if recv_req.matches(r.rid)]:
            self.request_retirer.abort(req, finished_reason=recv_req.finished_reason)

    def request_lists(self) -> Dict[ListKind, ReqList]:
        return {
            ListKind.PD_PREALLOC: self.queue,
            ListKind.PD_RETRACTED: self.retracted_queue,
            ListKind.PD_HELD: self.held_rebootstrap_reqs,
        }

    def release_memory_occupation(self):
        self._cancel_prefill_dp_rank_queries()
        if self._pending_publish:
            storage = self._storage()
            for entry in self._pending_publish:
                storage.end_receive_hold(entry.decode_req.req)
        self._pending_publish.clear()
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()

    def move_resumed(
        self, dst: ReqList, rids_to_check: Optional[List[str]] = None
    ) -> List[Req]:
        """Move the retracted requests that fit again into `dst`, and return them."""
        if not self.retracted_queue:
            return []

        resumed_reqs = []
        for req in self.retracted_queue:
            if rids_to_check is not None and req.rid not in rids_to_check:
                continue

            if self.req_to_token_pool.available_size() <= 0:
                break

            budget = self._admission_budget(
                credit=None, extra_reserved_reqs=len(resumed_reqs)
            )
            if not self.preallocator.admit_resume(req, budget):
                break

            resumed_reqs.append(req)
            req.is_retracted = False
            self._pre_alloc(req)
            # Its ring and corrector window rows were not backed up.
            self._reset_window_floors(req)

            if get_schedule().launches_before_result:
                # A request that finished last step can still have its forward in
                # flight, writing slots this request was just given.
                self.scheduler.schedule_stream.wait_stream(
                    self.scheduler.forward_stream
                )
            restore_kv_cache(
                req,
                self.tree_cache,
                self.req_to_token_pool,
                self.token_to_kv_pool_allocator,
                get_disagg().disaggregation_decode_retraction_backup,
            )
            # _pre_alloc marks the whole row committed and sets extend_end to
            # the full prompt. A tail request whose first sample was lost to a
            # retraction must not re-enter the prebuilt path with that full
            # committed length; restore the transferred boundary here.
            if _is_tail_transfer(req):
                _truncate_to_tail_boundary(req)

        move(resumed_reqs, dst)

        return resumed_reqs

    def _init_receiver(self, decode_req: DecodeRequest, prefill_dp_rank: int) -> None:
        decode_req.awaiting_prefill_dp_rank = False
        decode_req.kv_receiver.init(prefill_dp_rank)
        decode_req.req.disagg_prefill_dp_rank = prefill_dp_rank
        if (
            defers_decode_allocation()
            and decode_req.kv_receiver.conclude_state != KVPoll.Failed
        ):
            # Deferred allocation cannot precede the recompute that makes its
            # source ready. Keep the existing leader election and error path.
            if decode_req.is_rebootstrap:
                self._submit_prefill_recompute(decode_req)

    def _submit_prefill_recompute(self, decode_req: DecodeRequest) -> None:
        # A fake transfer has no prefill; its receiver completes once metadata is sent.
        if _is_fake_transfer(decode_req.req):
            return
        self.kv_manager.submit_prefill_recompute(
            decode_req.kv_receiver, decode_req.req.build_rebootstrap_payload()
        )

    def _update_handshake_waiters(
        self,
        rids_to_check: Optional[List[str]] = None,
        pp_good_rids: Optional[List[str]] = None,
        pp_bad_rids: Optional[List[str]] = None,
    ) -> None:
        if not self.queue:
            return

        # Receiver polling observes asynchronous failures while KV allocation
        # is blocked.
        if self.pp_size > 1:
            polls = poll_and_all_reduce_pp(
                (req.rid for req in self.queue),
                KVPoll.WaitingForInput,
                pp_good_rids,
                pp_bad_rids,
            )
        else:
            polls = poll_and_all_reduce(
                [decode_req.kv_receiver for decode_req in self.queue.items()],
                self.gloo_group,
            )

        for decode_req, poll in zip(self.queue.items(), polls):
            if poll is None:
                continue
            if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
                continue

            if poll == KVPoll.Bootstrapping:
                pass
            elif poll == KVPoll.WaitingForInput:
                decode_req.waiting_for_input = True
                decode_req.req.time_stats.set_bootstrap_done_time()
            elif poll == KVPoll.Failed:
                error_message = f"Decode handshake failed for request rank={self.tp_rank} {decode_req.req.rid=} {decode_req.req.bootstrap_room=}"
                is_propagated = False
                try:
                    decode_req.kv_receiver.failure_exception()
                except Exception as e:
                    error_message += f" with exception {e}"
                    is_propagated = getattr(e, "is_from_another_rank", False)
                # Mute error message for propagated exceptions to avoid duplicate logging
                if is_propagated:
                    logger.debug(error_message)
                else:
                    logger.error(error_message)
                prepare_abort(
                    decode_req.req,
                    error_message,
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                if self.scheduler.metrics_reporter.enable_metrics:
                    self.scheduler.metrics_collector.increment_bootstrap_failed_reqs()
            else:
                raise ValueError(f"Unexpected poll case: {poll}")

    def _ensure_prefill_info(
        self, addr_to_reqs: Dict[str, List[DecodeRequest]]
    ) -> Dict[str, List[DecodeRequest]]:
        """Non-blocking ensure parallel info for each addr; return the ready ones."""
        ready: Dict[str, List[DecodeRequest]] = {}

        now = time.monotonic()
        for bootstrap_addr, reqs in addr_to_reqs.items():
            last_attempt = self._ensure_last_attempt_time.get(bootstrap_addr)
            if (
                last_attempt is not None
                and now - last_attempt < self._ensure_retry_interval
                and not self.kv_manager.has_parallel_info(bootstrap_addr)
            ):
                continue

            self._ensure_last_attempt_time[bootstrap_addr] = now

            try:
                info_ready = self.kv_manager.try_ensure_parallel_info(bootstrap_addr)
            except PeerIncompatibilityError as e:
                logger.error("Incompatible prefill peer %s: %s", bootstrap_addr, e)
                for decode_req in reqs:
                    decode_req.awaiting_prefill_dp_rank = False
                    if decode_req.kv_receiver is not None:
                        decode_req.kv_receiver.abort()
                self._ensure_last_attempt_time.pop(bootstrap_addr, None)
                continue

            if info_ready:
                if bootstrap_addr in self._ensure_last_attempt_time:
                    del self._ensure_last_attempt_time[bootstrap_addr]
                ready[bootstrap_addr] = reqs
                continue

            # Each request gets its own attempts: one that arrives later does not
            # inherit those of requests that waited and left.
            expired = []
            for decode_req in reqs:
                decode_req.prefill_info_attempts += 1
                if decode_req.prefill_info_attempts >= self._max_ensure_retries:
                    expired.append(decode_req)
            if expired:
                error_msg = f"Could not fetch prefill parallel info from {bootstrap_addr} after {self._max_ensure_retries} attempts"
                logger.error(error_msg)
                for decode_req in expired:
                    # Its receiver fails, and the request leaves the queue.
                    decode_req.awaiting_prefill_dp_rank = False
                    decode_req.kv_receiver.abort()
                if len(expired) == len(reqs):
                    # No request waits on the address any more.
                    del self._ensure_last_attempt_time[bootstrap_addr]

        return ready

    def prefetch_prefill_dp_rank_queries(self) -> None:
        """Start DP-rank lookups before their normal consume point."""
        pending = self._reqs_awaiting_prefill_dp_rank()
        if not pending:
            return

        queries = self._prefill_dp_rank_queries

        addr_to_reqs: Dict[str, List[DecodeRequest]] = {}
        for decode_req in pending:
            addr = _bootstrap_addr(decode_req.req)
            addr_to_reqs.setdefault(addr, []).append(decode_req)

        for bootstrap_addr in set(queries) - set(addr_to_reqs):
            _, stale_future = queries.pop(bootstrap_addr)
            stale_future.cancel()

        for bootstrap_addr, decode_reqs in addr_to_reqs.items():
            if bootstrap_addr in queries:
                continue
            if self.kv_manager.prefill_info_table.get(bootstrap_addr) is None:
                continue

            rooms = tuple(
                decode_req.req.bootstrap_room
                for decode_req in decode_reqs
                if self._resolve_prefill_dp_rank(decode_req.req) is None
            )
            if not rooms:
                continue

            future = self.kv_manager._ensure_prefill_recompute_executor().submit(
                CommonKVReceiver.query_prefill_dp_ranks,
                bootstrap_addr,
                list(rooms),
            )
            queries[bootstrap_addr] = (rooms, future)

    def _reqs_awaiting_prefill_dp_rank(self) -> List[DecodeRequest]:
        return [d for d in self.queue.items() if d.awaiting_prefill_dp_rank]

    def _cancel_prefill_dp_rank_queries(self) -> None:
        for _, future in self._prefill_dp_rank_queries.values():
            future.cancel()
        self._prefill_dp_rank_queries.clear()

    def _resolve_pending_reqs(self) -> None:
        """Batch-resolve prefill_dp_ranks for pending requests and initialize receivers."""
        pending = self._reqs_awaiting_prefill_dp_rank()
        if not pending:
            self._cancel_prefill_dp_rank_queries()
            return

        # Group pending requests by bootstrap_addr
        addr_to_reqs: Dict[str, List[DecodeRequest]] = {}
        for decode_req in pending:
            addr = _bootstrap_addr(decode_req.req)
            addr_to_reqs.setdefault(addr, []).append(decode_req)

        # Pass 1: ensure parallel info for each addr
        ready_addrs = self._ensure_prefill_info(addr_to_reqs)

        resolved: List[Tuple[DecodeRequest, int]] = []
        for bootstrap_addr, decode_reqs in ready_addrs.items():
            need_query: List[DecodeRequest] = []
            for decode_req in decode_reqs:
                prefill_dp_rank = self._resolve_prefill_dp_rank(decode_req.req)
                if prefill_dp_rank is not None:
                    resolved.append((decode_req, prefill_dp_rank))
                else:
                    need_query.append(decode_req)

            # Pass 2: resolve dp rank for addrs whose info is available
            if need_query:
                rooms = [decode_req.req.bootstrap_room for decode_req in need_query]
                prefetched = self._prefill_dp_rank_queries.pop(bootstrap_addr, None)
                prefetched_rooms = prefetched[0] if prefetched is not None else ()
                if (
                    prefetched is not None
                    and tuple(rooms[: len(prefetched_rooms)]) == prefetched_rooms
                ):
                    room_to_rank = prefetched[1].result()
                    remaining_rooms = rooms[len(prefetched_rooms) :]
                    if remaining_rooms:
                        room_to_rank.update(
                            CommonKVReceiver.query_prefill_dp_ranks(
                                bootstrap_addr, remaining_rooms
                            )
                        )
                else:
                    if prefetched is not None:
                        prefetched[1].cancel()
                    room_to_rank = CommonKVReceiver.query_prefill_dp_ranks(
                        bootstrap_addr, rooms
                    )
                for decode_req in need_query:
                    prefill_dp_rank = room_to_rank.get(
                        str(decode_req.req.bootstrap_room)
                    )
                    if prefill_dp_rank is not None:
                        resolved.append((decode_req, int(prefill_dp_rank)))
            else:
                prefetched = self._prefill_dp_rank_queries.pop(bootstrap_addr, None)
                if prefetched is not None:
                    prefetched[1].cancel()

        for decode_req, prefill_dp_rank in resolved:
            self._init_receiver(decode_req, prefill_dp_rank)

    def _max_prealloc_per_step(self) -> int:
        """Maximum device preallocations admitted in one step (0 = unlimited)."""
        return 0

    def _try_preallocate_batch(
        self,
        *,
        queue: List[DecodeRequest],
        indices_to_remove: set[int],
        rids_to_check: Optional[set[str]],
        max_prealloc_per_step: int,
        scan: _ReceiveScan,
    ) -> Optional[List[DecodeRequest]]:
        """Optional batched preallocation fast path; return None for per-request loop."""
        return None

    def move_preallocated(
        self,
        dst: ReqList,
        pp_good_rids: Optional[List[str]] = None,
        pp_bad_rids: Optional[List[str]] = None,
    ) -> Tuple[List[DecodeRequest], List[DecodeRequest]]:
        """Move the preallocated requests from the pending queue (FIFO) into
        `dst`, the transfer queue's list; return them and the failed ones."""
        is_pp_mode = self.pp_size > 1
        if is_pp_mode and (pp_good_rids is None or pp_bad_rids is None):
            raise ValueError("PP consensus is required when pp_size > 1")

        self._resolve_pending_reqs()
        self._update_handshake_waiters(None, pp_good_rids, pp_bad_rids)
        rids_to_check = set(pp_good_rids) | set(pp_bad_rids) if is_pp_mode else None
        if not self.queue:
            # Nothing to preallocate: skip the capacity budgets below.
            return [], []

        failed_reqs = []
        preallocated_reqs = []
        indices_to_remove = set()
        scan = _ReceiveScan(self)

        # Sort by priority before any index-based bookkeeping so that both the
        # abort-scan loop and the preallocation loop operate on the same order.
        queue = list(self.queue.items())
        if self.scheduler.enable_priority_scheduling:
            priority_sign = (
                1 if self.scheduler.schedule_low_priority_values_first else -1
            )
            queue.sort(key=lambda r: r.req.priority * priority_sign)
            self.queue.reorder(queue)

        # First, remove all failed requests from the queue
        for i, decode_req in enumerate(queue):
            if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
                continue
            if isinstance(decode_req.req.finished_reason, FINISH_ABORT):
                self.scheduler.output_streamer.stream_output(
                    [decode_req.req],
                    decode_req.req.return_logprob,
                )
                decode_req.kv_receiver.clear()
                decode_req.kv_receiver = None
                failed_reqs.append(decode_req)
                indices_to_remove.add(i)

        # Waiting requests already have their device buffers.
        limit = self.preallocator.device_limit()
        if limit is not None:
            scan.remaining = max(0, limit - len(self.transfer_queue.queue))

        if self.scheduler.enable_lora:
            running_batches = (
                self.scheduler.running_mbs
                if is_pp_mode
                else (self.scheduler.running_batch,)
            )
            # Include finished requests; GPU work may still use their adapters.
            running_loras = {
                req.lora_id for batch in running_batches for req in batch.reqs
            }
            running_loras.update(req.lora_id for req in self.transfer_queue.queue)
            running_loras.update(req.lora_id for req in self.scheduler.waiting_queue)

        # Then, preallocate the remaining requests if possible
        self.host_pool_blocked = False
        max_prealloc_per_step = self._max_prealloc_per_step()
        batched_preallocated = self._try_preallocate_batch(
            queue=queue,
            indices_to_remove=indices_to_remove,
            rids_to_check=rids_to_check,
            max_prealloc_per_step=max_prealloc_per_step,
            scan=scan,
        )
        if batched_preallocated is not None:
            preallocated_reqs.extend(batched_preallocated)
            scan.device_count += len(batched_preallocated)
            queue = []
        for i, decode_req in enumerate(queue):
            if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
                continue

            if i in indices_to_remove:
                continue

            if not decode_req.waiting_for_input:
                continue

            if max_prealloc_per_step > 0 and scan.device_count >= max_prealloc_per_step:
                break

            if self.req_to_metadata_buffer_idx_allocator.available_size() <= 0:
                break

            if self.scheduler.enable_lora and not self.scheduler.can_schedule_lora_req(
                decode_req.req, running_loras
            ):
                continue

            if (
                get_disagg().disaggregation_decode_host_receive_threshold < 1
                and not decode_req.is_rebootstrap
                and not _is_fake_transfer(decode_req.req)
                and decode_req.kv_receiver.supports_host_destination
                and self.scheduler.pool_stats_observer.get_pool_stats().full_token_usage
                >= get_disagg().disaggregation_decode_host_receive_threshold
            ):
                if not self._pre_alloc_host(decode_req):
                    self.host_pool_blocked = True
                    break
                preallocated_reqs.append(decode_req)
                indices_to_remove.add(i)
                if self.scheduler.enable_lora:
                    running_loras.add(decode_req.req.lora_id)
                continue

            if self.req_to_token_pool.available_size() <= 0:
                break

            use_decode_radix_cache = (
                get_disagg().disaggregation_decode_enable_radix_cache
                and not decode_req.is_rebootstrap
            )
            if not scan.prepare(decode_req.req, will_match=use_decode_radix_cache):
                break
            fill_len = pre_alloc_fill_len(decode_req.req)
            prefix_match = (
                self._match_prefix_and_lock(decode_req.req)
                if use_decode_radix_cache
                else None
            )
            prefix_indices = (
                prefix_match.prefix_indices if prefix_match is not None else None
            )
            prefix_len = prefix_match.l1_prefix_len if prefix_match is not None else 0
            result = scan.admit(decode_req.req, fill_len, prefix_len)
            if result is not ReceiveStatus.READY:
                if prefix_len > 0:
                    self.tree_cache.unlock(decode_req.req.lock)
                    decode_req.req.lock = None
                if result is ReceiveStatus.NO_ROOM:
                    break
                logger.error(result.reason)
                prepare_abort(
                    decode_req.req,
                    result.reason,
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
                self.scheduler.output_streamer.stream_output(
                    [decode_req.req], decode_req.req.return_logprob
                )
                # Tell prefill before dropping the receiver.
                decode_req.kv_receiver.abort()
                decode_req.kv_receiver.clear()
                decode_req.kv_receiver = None
                failed_reqs.append(decode_req)
                indices_to_remove.add(i)
                continue

            if self.scheduler.enable_decode_hicache:
                # Prefill is promised only the L3 span the prefetch took.
                self._start_hicache_prefetch(decode_req.req, prefix_match)
            total_prefix_len = (
                prefix_match.decode_prefix_len if prefix_match is not None else 0
            )
            # Prefill is responsible for storing this prefix; no persistence ACK is required.
            prefill_info = getattr(decode_req.kv_receiver, "prefill_info", None)
            decode_req.req.linker_offload_skip_prefix_len = (
                pre_alloc_fill_len(decode_req.req)
                if prefill_info is not None and prefill_info.stores_to_linker
                else 0
            )
            dst_kv_indices = self._pre_alloc(
                decode_req.req,
                prefix_indices,
                prefix_len,
                total_prefix_len,
            )
            if (
                self.draft_kv_ring is not None or self.corrector_context is not None
            ) and _is_fake_transfer(decode_req.req):
                # No prefill sends this request's floors.
                self._reset_window_floors(decode_req.req)
            decode_req.prefix_match = prefix_match
            scan.record_take(total_prefix_len - prefix_len)
            decode_req.req.kv.protect_prefix(total_prefix_len)

            if self._defer_publish:
                decode_req.metadata_buffer_index = (
                    self.req_to_metadata_buffer_idx_allocator.alloc()
                )
                assert decode_req.metadata_buffer_index is not None
                decode_req.awaiting_publish = True
                decode_req.req.time_stats.set_decode_transfer_queue_entry_time()
                # Counted as published until moved to the transfer queue.
                self._num_published_destinations += 1
                # A take of pages a forward may still use (freed while it ran)
                # queued its wait for that forward on this stream first, so this
                # event, and the readback the publish gates on it, follow it.
                allocated = self._device_module.Event()
                allocated.record()
                storage = self._storage()
                # The publish reads these rows' ids back later, off the
                # schedule stream; a move since orders it after (`move_epoch`).
                storage.hold_receive_rows(
                    decode_req.req,
                    token_start=total_prefix_len,
                    token_end=fill_len,
                    signal=allocated,
                )
                move_epoch = storage.move_epoch()
                self._pending_publish.append(
                    _PendingPublish(
                        allocated=allocated,
                        decode_req=decode_req,
                        dst_kv_indices=dst_kv_indices,
                        prefix_len=prefix_len,
                        total_prefix_len=total_prefix_len,
                        fill_len=fill_len,
                        move_epoch=move_epoch,
                    )
                )
            else:
                self._publish_destination(
                    decode_req=decode_req,
                    dst_kv_indices=dst_kv_indices,
                    prefix_len=prefix_len,
                    total_prefix_len=total_prefix_len,
                    fill_len=fill_len,
                )
            scan.device_count += 1
            preallocated_reqs.append(decode_req)
            indices_to_remove.add(i)
            if self.scheduler.enable_lora:
                running_loras.add(decode_req.req.lora_id)

        for decode_req in failed_reqs:
            self.request_retirer.release(decode_req.req, checkpoint=False)
            if self.kv_manager.enable_deferred_decode_kv_release:
                self.kv_manager.clear_deferred_abort_state(
                    decode_req.req.bootstrap_room
                )

        move(preallocated_reqs, dst)
        self.note_destinations_queued(len(preallocated_reqs))

        return preallocated_reqs, failed_reqs

    def publish_pending_destinations(self) -> None:
        """Send the destinations allocated by an earlier `move_preallocated`,
        one iteration later. A forward still running is kept off the peer's
        writes by the allocation itself: a take waits for the forwards that
        may still touch the pages it hands out."""
        if not self._pending_publish:
            return
        pending, self._pending_publish = self._pending_publish, []
        # Same list on every attn-TP rank; a request the transfer queue released
        # has no receiver and polls as failed.
        polls = all_reduce_flags(
            flags=[
                int(
                    KVPoll.Failed
                    if entry.decode_req.kv_receiver is None
                    else entry.decode_req.kv_receiver.poll()
                )
                for entry in pending
            ],
            group=self.gloo_group,
            op=dist.ReduceOp.MIN,
        )
        storage = self._storage()
        for entry, poll in zip(pending, polls):
            if poll == KVPoll.Failed:
                # Aborted before its destination was published: nothing to send,
                # the transfer queue releases it.
                storage.end_receive_hold(entry.decode_req.req)
                continue
            entry.decode_req.awaiting_publish = False
            if storage.move_epoch() == entry.move_epoch:
                # Gate the readback on this allocation only, not on the forward
                # the schedule stream has been fenced behind since.
                self._publish_stream.wait_event(entry.allocated)
            else:
                # A page move since the allocation rebinds these ids on the
                # schedule stream: read them back after it.
                self._publish_stream.wait_stream(self._device_module.current_stream())
            # End the prealloc hold before publishing so _send_kv_metadata can
            # either record the peer transfer or take a single fresh readback hold.
            storage.end_receive_hold(entry.decode_req.req)
            with self._device_module.stream(self._publish_stream):
                self._publish_destination(
                    decode_req=entry.decode_req,
                    dst_kv_indices=entry.dst_kv_indices,
                    prefix_len=entry.prefix_len,
                    total_prefix_len=entry.total_prefix_len,
                    fill_len=entry.fill_len,
                    metadata_buffer_preassigned=True,
                )
            # The publish counted it again; the transfer queue has held it since.
            self.note_destinations_queued(1)
        # Order the publish stream's writes (e.g. request-state clears) before
        # later schedule-stream work, which the forwards wait on.
        self._device_module.current_stream().wait_stream(self._publish_stream)

    def state_transfer_payloads(
        self,
        req: Req,
        *,
        total_prefix_len: int,
        seq_len: int,
        on_device: bool = False,
    ) -> List:
        """One transfer payload per registered state entry: the rows of req
        that prefill writes past total_prefix_len, up to seq_len. The KV
        checksum digests the same rows."""

        def _mamba_payload():
            state_ids = self.token_to_kv_pool_allocator.state_ids(
                self.req_to_token_pool.state_sub_pool
            )
            indices = state_ids.ids(
                self.req_to_token_pool.req_index_to_mamba_index_mapping[
                    req.kv.req_pool_idx
                ]
            )
            return [indices if on_device else indices.cpu().numpy()]

        def _swa_payload(sub_pool=None):
            storage = kv_storage_of(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            )
            if sub_pool is None:
                sub_pool = window_sub_pool_of(self.token_to_kv_pool_allocator)
            resume = storage.resume_units(
                sub_pool,
                req,
                token_start=total_prefix_len,
                token_boundary=seq_len,
            )
            return resume.unit_ids if on_device else resume.unit_ids.cpu().numpy()

        def _full_kv_pages_payload():
            kv_indices_full = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, :seq_len
            ]
            # Indexer lives on device pool; always use device page_size
            device_page_size = self.token_to_kv_pool.page_size
            return kv_to_page_indices(
                kv_indices_full, device_page_size, on_device=on_device
            )

        def _kv_suffix_pages_payload():
            # Block scales and full-band labels follow the KV pages past
            # the page-aligned prefix already cached on decode.
            return suffix_page_indices(
                self.req_to_token_pool.req_to_token,
                req.kv.req_pool_idx,
                total_prefix_len,
                seq_len,
                self.token_to_kv_pool.page_size,
                on_device=on_device,
            )

        def _minimax_payload():
            return minimax_index_transfer_pages(
                self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :seq_len],
                page_size=self.token_to_kv_pool.page_size,
                prefix_len=total_prefix_len,
                on_device=on_device,
            )

        def _dsa_pages_payload():
            # Mirror of prefill _dsa_pages_payload: the cached prefix keeps
            # its own indexer rows, and rows still being restored by
            # HiCache are not written until the restore commits.
            return suffix_page_indices(
                self.req_to_token_pool.req_to_token,
                req.kv.req_pool_idx,
                total_prefix_len,
                seq_len,
                dsa_index_k_page_tokens(self.token_to_kv_pool.page_size),
                on_device=on_device,
            )

        def _dsa_tail_payload():
            return get_dsa_tail_state_indices(
                self.token_to_kv_pool,
                req.kv.req_pool_idx,
                seq_len,
            )

        def _qsa_pending_payload():
            # Match the prefill request-pool row positionally; the two
            # req_pool_idx values need not be equal.
            return get_qsa_pending_state_indices(req)

        def _swa_ring_payload():
            # Mirror of prefill _swa_ring_payload using this side's req_pool_idx.
            # Same window positions and order -> positional match with prefill.
            ring_stride = self.token_to_kv_pool.unified_swa_ring_size
            window_size = self.token_to_kv_pool.unified_swa_window
            window_start = max(0, seq_len - window_size)
            positions = np.arange(window_start, seq_len, dtype=np.int64)
            state_slot = int(req.kv.req_pool_idx)
            ring_rows = state_slot * ring_stride + (positions % ring_stride)
            return ring_rows.astype(np.int32)

        def _request_state_payload():
            return self.token_to_kv_pool.request_state_transfer_indices(
                int(req.kv.req_pool_idx), seq_len
            )

        def _draft_ring_payload():
            return self.draft_kv_ring.transfer_rows(int(req.kv.req_pool_idx), seq_len)

        def _corrector_ring_payload():
            if self.corrector_context is None:
                return None
            return self.corrector_context.transfer_rows(
                int(req.kv.req_pool_idx), seq_len
            )

        def _request_row_payload():
            return np.array([req.kv.req_pool_idx], dtype=np.int32)

        payloads = {
            StateType.MAMBA: _mamba_payload,
            StateType.QSA_PENDING: _qsa_pending_payload,
            StateType.QSA_COMPRESSED: _full_kv_pages_payload,
            StateType.SWA: _swa_payload,
            StateType.DSA: _dsa_pages_payload,
            StateType.DSA_TAIL: _dsa_tail_payload,
            StateType.MINIMAX_INDEX_K: _minimax_payload,
            StateType.MINIMAX_DENSE_KV: _full_kv_pages_payload,
            StateType.SWA_RING: _swa_ring_payload,
            StateType.DRAFT_RING: _draft_ring_payload,
            StateType.CORRECTOR_RING: _corrector_ring_payload,
            StateType.DSV4_REQUEST_STATE: _request_state_payload,
            StateType.REQUEST_ROW: _request_row_payload,
            StateType.BLOCK_SCALE: _kv_suffix_pages_payload,
            StateType.BLOCK_SCALE_SWA: _swa_payload,
        }
        if _is_npu and isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool):
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                dsv4_state_payloads,
            )

            payloads.update(
                dsv4_state_payloads(
                    self.req_to_token_pool,
                    req.kv.req_pool_idx,
                    seq_len,
                    self.token_to_kv_pool_allocator.page_size,
                    prefix_len=total_prefix_len,
                )
            )
        return state_indices_per_entry(
            self.kv_manager.kv_args,
            self.kv_manager.kv_args.state_types,
            payloads,
            _swa_payload,
            suffix_payload=_kv_suffix_pages_payload,
        )

    def _publish_destination(
        self,
        decode_req: DecodeRequest,
        *,
        dst_kv_indices: torch.Tensor,
        prefix_len: int,
        total_prefix_len: int,
        fill_len: int,
        metadata_buffer_preassigned: bool = False,
    ) -> None:
        page_size = self.token_to_kv_pool_allocator.page_size
        kv_transfer_page_size = page_size
        raw_kv_indices = self.req_to_token_pool.req_to_token[
            decode_req.req.kv.req_pool_idx
        ][total_prefix_len:fill_len]
        if self.scheduler.enable_hisparse:
            # Direct-to-host sends host/C4 rows; keep allocator.page_size
            # logical and use the compressed page size only for these indices.
            if isinstance(
                self.token_to_kv_pool_allocator,
                DeepSeekV4HiSparseTokenToKVPoolAllocator,
            ):
                kv_transfer_page_size = (
                    self.token_to_kv_pool_allocator.hisparse_page_size
                )
            kv_indices = dst_kv_indices[: fill_len - prefix_len]
        else:
            # Only send delta indices (beyond prefix) to prefill.
            kv_indices = (
                self.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                    raw_kv_indices
                )
            )

        seq_len = fill_len

        state_types = self.kv_manager.kv_args.state_types
        non_blocking_state_types = set(state_types) <= {
            StateType.MAMBA,
            StateType.SWA,
        }
        # Under deferred publish, `_publish_stream` is gated behind `entry.allocated`
        # (which follows an in-flight forward whenever pages were reused). A blocking
        # `.cpu()` readback on `_publish_stream` stalls the scheduler CPU thread for
        # the full forward duration; async pinned D2H + `readback_ready` avoids it.
        deferred_non_blocking = (
            self._defer_publish
            and metadata_buffer_preassigned
            and kv_indices.is_cuda
            and not self.scheduler.enable_hisparse
            and non_blocking_state_types
            and not _is_fake_transfer(decode_req.req)
        )
        non_blocking_metadata = deferred_non_blocking or (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
            and not self.scheduler.enable_hisparse
            and torch.cuda.is_available()
            and not _is_fake_transfer(decode_req.req)
        )

        state_indices: Optional[List] = self.state_transfer_payloads(
            decode_req.req,
            total_prefix_len=total_prefix_len,
            seq_len=seq_len,
            on_device=non_blocking_metadata,
        )

        device_page_indices = None
        if (
            self.scheduler.enable_hisparse
            and (
                isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool)
                or self.draft_token_to_kv_pool is not None
            )
            and not _is_fake_transfer(decode_req.req)
        ):
            # alloc_logical_only() already allocated the shared logical pages
            # used by the indexer and draft KV. These device buffers do not
            # use target sparse physical slots; carry logical page IDs beside
            # the independently allocated target host page IDs.
            full_kv_indices = self.req_to_token_pool.req_to_token[
                decode_req.req.kv.req_pool_idx,
                prefix_len:fill_len,
            ]
            device_page_indices = kv_to_page_indices(
                full_kv_indices,
                page_size,
            ).astype(np.int32)
            if self.transfer_backend != TransferBackend.MOONCAKE:
                raise NotImplementedError(
                    "HiSparse device-only PD transfer currently requires the "
                    "Mooncake backend"
                )
        metadata_kwargs = {"decode_prefix_len": total_prefix_len}
        self.published_destinations += 1
        if total_prefix_len > 0:
            self.prefix_destinations += 1
            self.prefix_destination_tokens += total_prefix_len
        if device_page_indices is not None:
            metadata_kwargs["device_kv_indices"] = device_page_indices

        def refresh():
            # The same rows' physical ids and state payloads, read again
            # after a page move.
            fresh_kv_indices = (
                kv_indices
                if self.scheduler.enable_hisparse
                else self.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                    raw_kv_indices
                )
            )
            return fresh_kv_indices, self.state_transfer_payloads(
                decode_req.req,
                total_prefix_len=total_prefix_len,
                seq_len=seq_len,
                on_device=False,
            )

        reset_state = None
        if StateType.DSV4_REQUEST_STATE in state_types and isinstance(
            self.token_to_kv_pool, DeepSeekV4TokenToKVPool
        ):
            reset_state = partial(
                self.token_to_kv_pool.clear_request_scoped_state,
                int(decode_req.req.kv.req_pool_idx),
            )
        self._send_kv_metadata(
            decode_req,
            kv_indices,
            kv_transfer_page_size,
            state_indices,
            metadata_buffer_preassigned=metadata_buffer_preassigned,
            non_blocking=non_blocking_metadata,
            receive_rows=(total_prefix_len, fill_len),
            refresh=refresh,
            reset_state=reset_state,
            **metadata_kwargs,
        )

    def _record_receive(
        self, decode_req, page_indices, page_size, state_indices
    ) -> None:
        """The peer writes these rows by physical id from now on; a failed
        transfer is done with them at its deferred release."""
        record_network_transfer(
            self._storage(),
            decode_req.req,
            peer=decode_req,
            writes=True,
            page_indices=page_indices,
            page_size=page_size,
            state_types=self.kv_manager.kv_args.state_types,
            state_indices=state_indices,
        )

    def held_receive_args(self, decode_req, args: tuple) -> tuple:
        """A held send's args once it may go: ids re-read after a page move,
        and the rows recorded as the peer's in place of the hold."""
        receive = decode_req.pending_receive
        if receive is None:
            return args
        decode_req.pending_receive = None
        storage = self._storage()
        page_indices, metadata_index, state_indices = args
        if storage.move_epoch() != receive.move_epoch:
            kv_indices, state_indices = receive.refresh()
            page_indices = self._transfer_page_indices(
                decode_req, kv_indices, receive.page_size
            )
        self._record_receive(decode_req, page_indices, receive.page_size, state_indices)
        storage.end_receive_hold(decode_req.req)
        return page_indices, metadata_index, state_indices

    def _reset_before_send(
        self, reset_state: Callable[[], None], *, on_forward_stream: bool
    ) -> None:
        """Run ``reset_state`` after the row's previous owner, before the peer.

        Under overlap the previous owner may still have a forward in flight.
        For a device destination published in this iteration, reset on the
        forward stream before recording the event that gates the send.
        Otherwise none is left: a deferred publish runs an iteration after its
        allocation, without overlap forwards run on this stream, and under PP a
        row is freed only after its owner's result (`d2h_event`, behind this
        stage's forward via `launch_event`)."""
        if not on_forward_stream:
            reset_state()
            return
        with self.scheduler.device_module.stream(self.scheduler.forward_stream):
            reset_state()

    def _send_kv_metadata(
        self,
        decode_req,
        kv_indices,
        page_size,
        state_indices=None,
        metadata_buffer_preassigned: bool = False,
        non_blocking: bool = False,
        receive_rows: Optional[Tuple[int, int]] = None,
        refresh: Optional[Callable[[], Tuple[Any, Optional[List]]]] = None,
        reset_state: Optional[Callable[[], None]] = None,
        **metadata_kwargs,
    ) -> None:
        """Send ``decode_req``'s destination, or hold it until the forward in
        flight is done; a held send's rows (``receive_rows``) are held, not
        recorded as the peer's, and re-read at the send (``refresh``).
        ``reset_state`` runs before the send goes out."""
        if not metadata_buffer_preassigned:
            decode_req.metadata_buffer_index = (
                self.req_to_metadata_buffer_idx_allocator.alloc()
            )
        assert decode_req.metadata_buffer_index is not None
        to_device = metadata_kwargs.get("destination") != KVTransferDestination.HOST
        if non_blocking:
            assert to_device and receive_rows is not None and refresh is not None
        wait_for_forward = (
            get_schedule().launches_before_result
            and not self._defer_publish
            and to_device
        )
        held = wait_for_forward and not non_blocking
        if reset_state is not None:
            self._reset_before_send(reset_state, on_forward_stream=wait_for_forward)
        readback_ready = None
        if non_blocking:
            # Hold the rows until readback finishes, then record them by host ids.
            device_pages = self._transfer_page_indices_on_device(
                decode_req, kv_indices, page_size
            )
            page_indices = _stage_payload_to_host(device_pages)
            state_indices = _stage_payload_to_host(state_indices)
            # Fence both the D2H and the prior forward before exposing reused pages.
            device_module = self.scheduler.device_module
            if wait_for_forward:
                forward_done = device_module.Event()
                forward_done.record(stream=self.scheduler.forward_stream)
                device_module.current_stream().wait_event(forward_done)
            readback_ready = device_module.Event()
            readback_ready.record()
        else:
            page_indices = self._transfer_page_indices(
                decode_req, kv_indices, page_size
            )
            if (
                reset_state is not None
                and not held
                and (kv_indices.device.type == "cpu" or kv_indices.numel() == 0)
            ):
                # A device readback waited for the reset; empty indices (a short
                # HiSparse request) or host indices did not.
                self.scheduler.device_module.current_stream().synchronize()
        ready = readback_ready
        if held:
            # A forward still in flight may write pages this request was just
            # given, and prefill's RDMA follows no stream: send once it is done.
            ready = self.scheduler.device_module.Event()
            ready.record(stream=self.scheduler.forward_stream)
        if (
            ready is not None
            and to_device
            and receive_rows is not None
            and refresh is not None
        ):
            storage = self._storage()
            storage.hold_receive_rows(
                decode_req.req,
                token_start=receive_rows[0],
                token_end=receive_rows[1],
                signal=ready,
            )
            decode_req.pending_receive = _PendingReceive(
                move_epoch=storage.move_epoch(), page_size=page_size, refresh=refresh
            )
        elif to_device:
            self._record_receive(decode_req, page_indices, page_size, state_indices)
        if (
            metadata_kwargs.get("destination") != KVTransferDestination.HOST
            and self.transfer_queue.enable_staging
            and hasattr(decode_req.kv_receiver, "require_staging")
            and decode_req.kv_receiver.require_staging
        ):
            # Register before send_metadata, which triggers the STAGING_REQ
            # prefetch (dropped for an unregistered room); tiny race, correct order.
            self.transfer_queue.staging_handler.register_decode_req(
                decode_req.req.bootstrap_room, decode_req
            )
        args = (page_indices, decode_req.metadata_buffer_index, state_indices)
        if ready is not None:
            decode_req.pending_metadata = (ready, args, metadata_kwargs)
        else:
            self.transfer_queue.dispatch_send_metadata(
                decode_req, args, metadata_kwargs
            )
        if (
            decode_req.is_rebootstrap
            and get_disagg().disaggregation_decode_allocation_policy == "early"
            and decode_req.pending_metadata is None
        ):
            self._submit_prefill_recompute(decode_req)
        self._num_published_destinations += 1
        if not metadata_buffer_preassigned:
            # Deferred publishes record this when the transfer queue takes the request.
            decode_req.req.time_stats.set_decode_transfer_queue_entry_time()

    def _pre_alloc_host(self, decode_req: DecodeRequest) -> bool:
        req = decode_req.req
        backup = allocate_host_receive(
            tree_cache=self.tree_cache,
            full_pool=self.host_pool,
            full_reserve=self.host_reserved_tokens,
            window_entries=self.host_window_entries,
            seq_len=len(req.origin_input_ids),
        )
        if backup is None:
            return False
        # A later allocation can relocate earlier pages. Resolve peer slots
        # only after all the windows are backed.
        state_indices = None
        if self.host_window_entries:
            state_indices = [
                kv_to_page_indices(
                    host_pool.peer_write_indices(transfer.host_indices),
                    self.host_pool.page_size,
                )
                for (_, host_pool, _, _), transfer in zip(
                    self.host_window_entries, backup.pool_transfers
                )
            ]
        assert req.kv.retraction_backup is None
        req.kv.retraction_backup = backup
        if get_disagg().disaggregation_decode_enable_radix_cache:
            _bind_root_prefix(decode_req.req, self.tree_cache)
        self._send_kv_metadata(
            decode_req,
            self.host_pool.peer_write_indices(backup.host_indices),
            self.token_to_kv_pool_allocator.page_size,
            state_indices,
            decode_prefix_len=0,
            destination=KVTransferDestination.HOST,
        )
        decode_req.host_staged = True
        if self.scheduler.metrics_reporter.current_scheduler_metrics_enabled:
            self.scheduler.metrics_collector.increment_decode_host_receive_reqs()
        return True

    def allocate_host_staged(
        self,
        decode_req: DecodeRequest,
        *,
        stats: Optional[_HostStagedAdmissionStats] = None,
    ) -> bool:
        if self.req_to_token_pool.available_size() <= 0:
            return False
        req = decode_req.req
        if stats is None or stats.load is None:
            credit = self.preallocator.running_credit(self.scheduler.running_batch.reqs)
            load = self._decode_load(credit=credit)
            if stats is not None:
                stats.load = load
        else:
            load = stats.load
        if not self.preallocator.admit_host_restore(req, load, clip=CLIP_MAX_NEW_TOKEN):
            return False
        self._pre_alloc(req)
        decode_req.host_staged = False
        load.active += 1
        return True

    def _host_destinations_quiescent(self) -> bool:
        """Whether no transfer peer can be writing a host-pool destination:
        none published but not yet queued, none receiving on the transfer
        queue, and no failed transfer awaiting its drain."""
        return not (
            self.has_published_destinations
            or any(
                decode_req.host_staged
                for decode_req in self.transfer_queue.queue.items()
            )
            or self.transfer_queue.has_pending_deferred_releases()
        )

    @property
    def has_published_destinations(self) -> bool:
        return self._num_published_destinations > 0

    def note_destinations_queued(self, count: int) -> None:
        """Hand `count` published destinations over to the transfer queue."""
        self._num_published_destinations = max(
            0, self._num_published_destinations - count
        )

    @property
    def num_tokens_pending_prealloc(self):
        return sum(pre_alloc_fill_len(req) for req in self.queue) + sum(
            pre_alloc_fill_len(req) for req in self.retracted_queue
        )

    @property
    def num_tokens_pre_allocated(self):
        return sum(
            decode_req.req.extend_end
            for decode_req in self.transfer_queue.queue.items()
            if not decode_req.host_staged
        )

    def pre_allocated_token_counts(
        self, windows: Sequence[str] = ()
    ) -> Tuple[int, Dict[str, int]]:
        """(full, per-window) KV slots reserved for incoming transfers, not yet
        running; charged as the pool stats charge a request's private KV."""
        page_size = self.token_to_kv_pool_allocator.page_size
        full_tokens = 0
        window_tokens = {sub_pool: 0 for sub_pool in windows}
        for decode_req in self.transfer_queue.queue.items():
            if decode_req.host_staged:
                continue
            kv = decode_req.req.kv
            full_tokens += kv_private_tokens(kv, page_size)
            for sub_pool in windows:
                window_tokens[sub_pool] += kv_private_window_tokens(
                    kv, page_size, sub_pool
                )
        return full_tokens, window_tokens

    def _decode_load(
        self,
        *,
        credit: Optional[RunningCredit],
        extra_reserved_reqs: int = 0,
        restore_tokens: int = 0,
    ) -> DecodeLoad:
        running = self.scheduler.running_batch.reqs
        transfers = [
            decode_req.req
            for decode_req in self.transfer_queue.queue.items()
            if not decode_req.host_staged
        ]
        prebuilt = self._prebuilt_reqs()
        load = DecodeLoad(
            active=len(running)
            + len(transfers)
            + len(self.scheduler.waiting_queue)
            + extra_reserved_reqs,
            prebuilt=len(prebuilt),
            running=running,
            retracted=self.retracted_queue if credit is not None else (),
            credit=credit,
            restore_tokens=restore_tokens,
        )
        if get_disagg().disaggregation_decode_retraction_backup == "none":
            load.max_running = self.scheduler.max_running_requests
            load.unreleased = self.transfer_queue.num_pending_deferred_releases()
            # The takes of this pass (`extra_reserved_reqs`) are not yet listed.
            load.held = (
                *running,
                *transfers,
                *self.scheduler.waiting_queue,
                *prebuilt,
            )
        return load

    def _admission_budget(
        self,
        *,
        credit: Optional[RunningCredit],
        extra_reserved_reqs: int = 0,
        restore_tokens: int = 0,
    ) -> PreallocBudget:
        load = self._decode_load(
            credit=credit,
            extra_reserved_reqs=extra_reserved_reqs,
            restore_tokens=restore_tokens,
        )
        return self.preallocator.budget(load, clip=CLIP_MAX_NEW_TOKEN)

    def _prebuilt_reqs(self) -> Sequence[Req]:
        # A just-finished prebuilt batch is temporarily absent from every queue.
        last_batch = self.scheduler.last_batch
        if last_batch and last_batch.forward_mode.is_prebuilt():
            return last_batch.reqs
        return ()

    def _transfer_page_indices(
        self, decode_req: DecodeRequest, kv_indices: torch.Tensor, page_size: int
    ) -> np.ndarray:
        # int32 for ZMQ serialization -- from_zmq reads np.int32.
        return kv_to_page_indices(kv_indices, page_size).astype(np.int32)

    def _transfer_page_indices_on_device(
        self, decode_req: DecodeRequest, kv_indices: torch.Tensor, page_size: int
    ) -> torch.Tensor | np.ndarray:
        """Device-side int32 page ids for non-blocking pinned readback, or
        host page ids when a subclass overrides ``_transfer_page_indices``."""
        if (
            type(self)._transfer_page_indices
            is DecodePreallocQueue._transfer_page_indices
            and "_transfer_page_indices" not in self.__dict__
        ):
            return (kv_indices[::page_size] // page_size).int()
        return self._transfer_page_indices(decode_req, kv_indices, page_size)

    def _reset_window_floors(self, req: Req) -> None:
        for window in (self.draft_kv_ring, self.corrector_context):
            if window is not None:
                window.reset_floor(int(req.kv.req_pool_idx), pre_alloc_fill_len(req))

    def _pre_alloc(
        self,
        req: Req,
        prefix_indices: Optional[torch.Tensor] = None,
        prefix_len: Optional[int] = None,
        total_prefix_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Pre-allocate the memory for req_to_token and token_kv_pool.

        ``prefix_len`` is the L1 device-resident prefix length (already
        backed by ``prefix_indices``). ``total_prefix_len`` is the full
        prefix committed to prefill as ``decode_prefix_len`` (L1 + L2 + L3);
        the ``[prefix_len, total_prefix_len)`` gap is filled later by HiCache
        loadback.
        """
        if prefix_len is None:
            prefix_len = 0
        if total_prefix_len is None:
            total_prefix_len = prefix_len

        destination = allocate_decode_receive(
            self.preallocator,
            req,
            prefix_indices=prefix_indices,
            prefix_len=prefix_len,
            total_prefix_len=total_prefix_len,
        )
        # Truncate fill_len to kv_committed_len so checkpoint only
        # inserts committed KV into the radix tree. The last output token
        # hasn't had KV committed yet (output_ids is 1 ahead).
        req.full_untruncated_fill_ids = req.origin_input_ids + req.output_ids
        # Decode-disagg allocates before batch assembly, so it binds the prefix
        # here instead of in init_next_round_input.
        req.prefix_len = prefix_len
        req.extend_end = req.kv.kv_committed_len
        self.tree_cache.maybe_hand_to_session(req)

        return destination


def _generate_fake_prefill_handoff_output_id(req: Req) -> int:
    """Generate a deterministic synthetic handoff token for fake-PD requests.

    Fake-PD skips prefill and KV transfer, so its allocated prompt KV has no
    request-specific state and its metadata output token remains zero. Reusing
    token 0 for every request can unrealistically correlate decode workloads.
    Hash the request ID so every TP rank gets the same request-diverse token.
    """
    if req.vocab_size is None or req.vocab_size <= 0:
        raise ValueError("Fake-PD requests require a positive vocabulary size")
    digest = hashlib.blake2b(
        req.rid.encode(), digest_size=8, person=b"fake-pd"
    ).digest()
    return int.from_bytes(digest, byteorder="little") % req.vocab_size


class DecodeTransferQueue(DecodeHiCacheTransferMixin):
    """
    Store the requests that is polling kv
    """

    enable_host_receive: bool = False
    enable_staging: bool = False
    _metadata_sender: Optional[_AsyncMetadataSender] = None
    _on_disagg_decode_commit = None

    def __init__(
        self,
        req_to_metadata_buffer_idx_allocator: ReqToMetadataIdxAllocator,
        metadata_buffers: MetadataBuffers,
        scheduler: Scheduler,
        request_retirer: RequestRetirer,
        tree_cache: BasePrefixCache,
    ):
        self.queue = IndexedReqList(
            ListKind.PD_RECEIVING,
            abort=self._abort_receiving,
            req_of=lambda x: x.req,
        )
        # Host-staged transfers whose KV landed but wait for device admission,
        # as of the last move_transferred.
        self.num_host_staged_landed = 0
        self.gloo_group = get_parallel().attn_tp_group.cpu_group
        self.req_to_metadata_buffer_idx_allocator = req_to_metadata_buffer_idx_allocator
        self.tp_rank = get_parallel().tp_rank
        self.metadata_buffers = metadata_buffers
        self.scheduler = scheduler
        self.request_retirer = request_retirer
        self.enable_host_receive = (
            get_disagg().disaggregation_decode_host_receive_threshold < 1
        )
        self.tree_cache = tree_cache
        full_pool = tree_cache.token_to_kv_pool_allocator.get_kvcache()
        if isinstance(full_pool, HybridLinearKVPool):
            full_pool = full_pool.full_kv_pool
        tail_cache = (
            full_pool.request_tail_cache
            if isinstance(full_pool, DSATokenToKVPool)
            else None
        )
        self._on_disagg_decode_commit = (
            tail_cache.on_disagg_decode_commit if tail_cache is not None else None
        )
        self.spec_algorithm = scheduler.spec_algorithm
        # Prefill layouts whose digests cannot be compared, logged once each.
        self._skipped_checksum_signatures: set = set()
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        self.staging_handler = None
        self.enable_deferred_kv_release = (
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get()
        )
        self.deferred_kv_release_timeout = (
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT.get()
        )
        # Aborted-mid-transfer requests whose KV pages/slot are held until drained
        # or timed out. Entries:
        # (decode_req, start_time, deadline, metadata_idx, required_acks).
        self._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda x: x[0].req
        )
        # A page move that cannot avoid a row a receive writes waits, on the
        # host, until every rank's receive is done writing it.
        kv_storage_of(
            tree_cache.req_to_token_pool, tree_cache.token_to_kv_pool_allocator
        ).set_network_waiter(
            NetworkTransferWaiter(
                self._receive_done,
                (self.gloo_group,),
                heartbeat=self.scheduler.feed_watchdog,
            )
        )

    def request_lists(self) -> Dict[ListKind, ReqList]:
        return {
            ListKind.PD_RECEIVING: self.queue,
            # Aborted, with KV held until the transfer drains.
            ListKind.PD_RELEASING: self._deferred_releases,
        }

    def _abort_receiving(self, recv_req: AbortReq) -> None:
        for decode_req in self.queue.items():
            if recv_req.matches(decode_req.req.rid):
                logger.debug(f"Abort transfer queue request. {decode_req.req.rid=}")
                if decode_req.host_staged:
                    # Keep the host destination alive until prefill stops writing.
                    prepare_abort(decode_req.req, "Aborted by AbortReq.")
                    continue
                # The receiver arms drain-ack accounting before sending the
                # ABORT (see CommonKVReceiver._send_abort_notification), so
                # an ack racing back is never dropped.
                decode_req.kv_receiver.abort()

    def _kv_checksum_comparable(self, signature: int) -> bool:
        """Digests compare only when the prefill digested this decode's layout.
        One with another TP width or a PP stage is admitted unverified and
        logged once, not aborted on every request. A prefill that wrote no
        digest (signature 0) is skipped silently; its registration already
        logged the buffer-count mismatch."""
        mine = self.scheduler.disagg_decode_prealloc_queue.kv_checksum_signature
        if signature == mine:
            return True
        if signature and signature not in self._skipped_checksum_signatures:
            self._skipped_checksum_signatures.add(signature)
            logger.warning(
                "KV checksum skipped: prefill layout signature %#x differs from "
                "this decode's %#x (TP width, PP stage, or page size); its "
                "requests are admitted unverified.",
                signature,
                mine,
            )
        return False

    def _stamp_canary_labels(
        self, req: Req, *, first_output_id: int, committed_prefix: int
    ) -> None:
        """Recreate the labels a real prefill transfer would have supplied."""
        canary = self.scheduler.tp_worker.model_runner.canary_manager
        if canary is None:
            return

        from sglang.srt.kv_canary.pd_labels import stamp_fake_transfer_handoff

        stamp_fake_transfer_handoff(
            req=req,
            committed_prefix=committed_prefix,
            first_output_id=first_output_id,
            storage=kv_storage_of(
                self.tree_cache.req_to_token_pool,
                self.tree_cache.token_to_kv_pool_allocator,
            ),
            target_canary=canary,
            draft_worker=self.scheduler.spec_worker,
        )

    def _spec_uses_metadata_tensors(self) -> bool:
        """Whether speculative decoding consumes topk/hidden-state metadata."""
        return not self.spec_algorithm.is_none()

    def _commit_transfer_to_req(self, decode_req: DecodeRequest):
        # Keep the checksum before the metadata slot is freed; it is verified
        # when the request enters a batch.
        idx = decode_req.metadata_buffer_index
        if self.scheduler.kv_checksum_computer is not None:
            digest, signature = self.metadata_buffers.get_kv_checksum(idx)
            decode_req.req.expected_kv_checksum = (
                digest if self._kv_checksum_comparable(signature) else 0
            )
        req = decode_req.req
        mb = self.metadata_buffers
        if (
            isinstance(mb, MetadataBuffers)
            and not _is_fake_transfer(req)
            and not decode_req.is_rebootstrap
            and not req.return_logprob
            and not req.return_sampling_mask
            and not self._spec_uses_metadata_tensors()
            and self._on_disagg_decode_commit is None
        ):
            # Fast path: read only the scalars needed from the pinned CPU
            # metadata row before the slot is released, avoiding 10x .clone()
            # on unused logprob / speculative / hidden-state buffers.
            actual_room = int(mb.bootstrap_room[idx, 0].item())
            expected_room = req.bootstrap_room if req.bootstrap_room is not None else 0
            if actual_room == 0:
                logger.error(
                    f"Metadata unexpectedly not ready after readiness gate: "
                    f"request {req.rid}, bootstrap_room={expected_room}, "
                    f"metadata_buffer_index={idx}"
                )
                prepare_abort(
                    req,
                    "Metadata unexpectedly not ready after readiness gate "
                    "(bootstrap_room=0)",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                decode_req.kv_receiver.clear()
                decode_req.kv_receiver = None
                return
            if actual_room != expected_room:
                error_msg = (
                    f"Context corruption detected: Request {req.rid} "
                    f"(bootstrap_room={expected_room}) received metadata from "
                    f"bootstrap_room={actual_room}. "
                    f"Metadata buffer index: {idx}. "
                    f"This indicates metadata buffer index collision."
                )
                logger.error(error_msg)
                prepare_abort(
                    req,
                    "Metadata corruption detected - bootstrap_room mismatch",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                decode_req.kv_receiver.clear()
                decode_req.kv_receiver = None
                return

            self._commit_hicache_local_restore_to_req(decode_req)
            committed_output_id = int(mb.output_ids[idx, 0].item())
            customized_info = mb.get_customized_info(idx)
            if customized_info is not None:
                if req.customized_info is None:
                    req.customized_info = {}
                for key, values in customized_info.items():
                    req.customized_info.setdefault(key, []).extend(values)
            self.scheduler.batch_result_processor.commit_handoff_token(
                req,
                committed_output_id,
                logprob_token_id=None,
                logprob=None,
                top_logprobs_val=None,
                top_logprobs_idx=None,
                sampling_mask_idx=None,
                sampling_mask_logprobs=None,
            )
            ct = mb.cached_tokens[idx, :7].tolist()
            req.cached_tokens = ct[0]
            req.already_computed = ct[0]
            req.cached_tokens_device = ct[1]
            req.cached_tokens_host = ct[2]
            req.cached_tokens_storage = ct[3]
            req.mm_image_tokens = ct[4]
            req.mm_audio_tokens = ct[5]
            req.mm_video_tokens = ct[6]
            req.mm_token_counts_ready = True
            decode_req.kv_receiver.clear()
            decode_req.kv_receiver = None
            req.time_stats.set_wait_queue_entry_time()
            return

        (
            output_id,
            cached_tokens,
            output_token_logprobs_val,
            output_token_logprobs_idx,
            output_top_logprobs_val,
            output_top_logprobs_idx,
            output_token_sampling_mask_len,
            output_token_sampling_mask_idx,
            output_token_sampling_logprobs,
            output_topk_p,
            output_topk_index,
            output_hidden_states,
            output_dsa_topk_indices,
            output_bootstrap_room,
        ) = self.metadata_buffers.get_buf(idx)

        # Validate bootstrap_room to detect context corruption
        actual_room = output_bootstrap_room[0].item()
        expected_room = (
            decode_req.req.bootstrap_room
            if decode_req.req.bootstrap_room is not None
            else 0
        )

        is_fake = _is_fake_transfer(decode_req.req)
        if is_fake:
            pass
        elif actual_room == 0:
            # Should never happen: _poll_with_metadata_gate already confirmed
            # readiness on all TP ranks. Abort deterministically to avoid
            # cross-rank queue divergence.
            logger.error(
                f"Metadata unexpectedly not ready after readiness gate: "
                f"request {decode_req.req.rid}, bootstrap_room={expected_room}, "
                f"metadata_buffer_index={idx}"
            )
            prepare_abort(
                decode_req.req,
                "Metadata unexpectedly not ready after readiness gate "
                "(bootstrap_room=0)",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            decode_req.kv_receiver.clear()
            decode_req.kv_receiver = None
            return
        elif actual_room != expected_room:
            # Real corruption detected (mismatch)
            # Abort the request and remove from the queue
            error_msg = (
                f"Context corruption detected: Request {decode_req.req.rid} "
                f"(bootstrap_room={expected_room}) received metadata from "
                f"bootstrap_room={actual_room}. "
                f"Metadata buffer index: {idx}. "
                f"This indicates metadata buffer index collision."
            )
            logger.error(error_msg)
            prepare_abort(
                decode_req.req,
                "Metadata corruption detected - bootstrap_room mismatch",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            decode_req.kv_receiver.clear()
            decode_req.kv_receiver = None
            return

        self._commit_hicache_local_restore_to_req(decode_req)
        if self._on_disagg_decode_commit is not None:
            self._on_disagg_decode_commit(
                slot=decode_req.req.kv.req_pool_idx,
                seq_len=pre_alloc_fill_len(decode_req.req),
                is_fake_transfer=is_fake,
            )

        # Case 3: Success - commit the transfer
        # A rebootstrap resumes from its last output id, already committed; the
        # prefill's sampled token is dropped.
        resumes_output = decode_req.is_rebootstrap and bool(decode_req.req.output_ids)
        if resumes_output:
            assert len(decode_req.req.output_ids) > 0, decode_req.req.rid
        elif _is_tail_transfer(decode_req.req):
            # Tail mode: the decode worker recomputes the last W prompt
            # tokens from a real extend and samples the first token itself,
            # so the prefill's handoff token is dropped here (grammar,
            # penalties and logprobs apply on decode's own sample).
            _truncate_to_tail_boundary(decode_req.req)
        else:
            if is_fake:
                committed_output_id = _generate_fake_prefill_handoff_output_id(
                    decode_req.req
                )
                self._stamp_canary_labels(
                    decode_req.req,
                    first_output_id=committed_output_id,
                    # The prefix the bootstrap committed: rows the decode held.
                    committed_prefix=(
                        0
                        if decode_req.prefix_match is None
                        else decode_req.prefix_match.decode_prefix_len
                    ),
                )
            else:
                committed_output_id = output_id[0].item()
                customized_info = self.metadata_buffers.get_customized_info(idx)
                if customized_info is not None:
                    if decode_req.req.customized_info is None:
                        decode_req.req.customized_info = {}
                    for key, values in customized_info.items():
                        decode_req.req.customized_info.setdefault(key, []).extend(
                            values
                        )
            req = decode_req.req
            logprob_token_id = logprob = top_logprobs_val = top_logprobs_idx = None
            if req.return_logprob:
                top_logprobs_num = req.logprob.top_logprobs_num
                logprob_token_id = output_token_logprobs_idx[0].item()
                logprob = output_token_logprobs_val[0].item()
                top_logprobs_val = output_top_logprobs_val[:top_logprobs_num].tolist()
                top_logprobs_idx = output_top_logprobs_idx[:top_logprobs_num].tolist()
            sampling_mask_idx = sampling_mask_logprobs = None
            if req.return_sampling_mask:
                assert output_token_sampling_mask_idx is not None, (
                    "sampling mask buffer disabled on decode side"
                )
                sampling_mask_len = int(output_token_sampling_mask_len[0].item())
                num_logprobs = (
                    sampling_mask_len if req.sampling_logprobs_mode == "support" else 1
                )
                sampling_mask_idx = (
                    output_token_sampling_mask_idx[:sampling_mask_len].cpu().numpy()
                )
                sampling_mask_logprobs = (
                    output_token_sampling_logprobs[:num_logprobs].cpu().numpy()
                )
            self.scheduler.batch_result_processor.commit_handoff_token(
                req,
                committed_output_id,
                logprob_token_id=logprob_token_id,
                logprob=logprob,
                top_logprobs_val=top_logprobs_val,
                top_logprobs_idx=top_logprobs_idx,
                sampling_mask_idx=sampling_mask_idx,
                sampling_mask_logprobs=sampling_mask_logprobs,
            )
        decode_req.req.cached_tokens = cached_tokens[0].item()
        # The prefill node already reported its prefix-cache hit in
        # cached_tokens[0]. Seed already_computed with it so that
        # prepare_for_prebuilt's `cached_tokens += pre_len - already_computed`
        # only adds decode-side reuse *beyond* what prefill counted, instead of
        # double-counting the shared prompt prefix (which would make
        # cached_tokens exceed prompt_tokens when decode radix cache is on).
        decode_req.req.already_computed = decode_req.req.cached_tokens
        decode_req.req.cached_tokens_device = cached_tokens[1].item()
        decode_req.req.cached_tokens_host = cached_tokens[2].item()
        decode_req.req.cached_tokens_storage = cached_tokens[3].item()
        # Multimodal prompt token counts packed into cached_tokens slots 4-6
        # by the prefill node (see MetadataBuffers.set_buf).
        decode_req.req.mm_image_tokens = cached_tokens[4].item()
        decode_req.req.mm_audio_tokens = cached_tokens[5].item()
        decode_req.req.mm_video_tokens = cached_tokens[6].item()
        decode_req.req.mm_token_counts_ready = True
        if not self.spec_algorithm.is_none():
            decode_req.req.output_topk_p = output_topk_p
            decode_req.req.output_topk_index = output_topk_index
            decode_req.req.hidden_states_tensor = output_hidden_states
            if (
                output_dsa_topk_indices is not None
                and torch.all(output_dsa_topk_indices < 0).item()
            ):
                output_dsa_topk_indices = None
            decode_req.req.output_dsa_topk_indices = output_dsa_topk_indices

        decode_req.kv_receiver.clear()
        decode_req.kv_receiver = None
        decode_req.req.time_stats.set_wait_queue_entry_time()
        return

    def _pollers(self) -> list:
        if self.scheduler.enable_decode_hicache:
            return [HiCacheRestoreGatedKVReceiver(dr) for dr in self.queue.items()]
        return [dr.kv_receiver for dr in self.queue.items()]

    def _poll_with_metadata_gate(self) -> List[int]:
        return poll_and_all_reduce(
            self._pollers(),
            self.gloo_group,
            decode_reqs=list(self.queue.items()),
            metadata_buffers=self.metadata_buffers,
        )

    def _poll_with_staging(self) -> list:
        return poll_and_all_reduce_with_staging(
            list(self.queue.items()),
            self.staging_handler,
            self.gloo_group,
            metadata_buffers=self.metadata_buffers,
            pollers=self._pollers(),
        )

    def _init_staging_handler(self, kv_manager):
        """Create staging handler from kv_manager. Must be called exactly once."""
        from sglang.srt.disaggregation.common.staging_handler import (
            DecodeStagingHandler,
        )

        self.staging_handler = DecodeStagingHandler.create(
            kv_manager, self.scheduler, self.tp_rank
        )
        kv_manager._staging_handler = self.staging_handler

    def _is_host_destination(self, decode_req: DecodeRequest) -> bool:
        return self.enable_host_receive and decode_req.host_staged

    def _record_transfer_failure(self, failure_reason: str) -> None:
        if self.scheduler.metrics_reporter.enable_metrics:
            self.scheduler.metrics_collector.increment_transfer_failed_reqs()

    def _abort_failed_transfer(self, decode_req: DecodeRequest) -> None:
        if self._is_host_destination(decode_req):
            decode_req.kv_receiver.abort()

    def move_transferred(self, dst: ReqList) -> List[Req]:
        transferred_reqs, _ = self.move_transferred_with_outcomes(dst)
        return transferred_reqs

    def close(self) -> None:
        sender = self._metadata_sender
        self._metadata_sender = None
        if sender is not None:
            sender.close()

    def dispatch_send_metadata(
        self, decode_req: DecodeRequest, args: tuple, kwargs: dict
    ) -> None:
        receiver = decode_req.kv_receiver
        if (
            envs.SGLANG_ENABLE_DISAGG_DECODE_ASYNC_SEND_METADATA.get()
            and not decode_req.is_rebootstrap
            and not self.enable_staging
            and kwargs.get("destination", KVTransferDestination.DEVICE)
            == KVTransferDestination.DEVICE
            and isinstance(receiver, CommonKVReceiver)
            and receiver.bootstrap_infos is not None
        ):
            if not receiver._is_send_cancelled():
                if self._metadata_sender is None:
                    self._metadata_sender = _AsyncMetadataSender()
                self._metadata_sender.submit(receiver, args, kwargs)
            return
        receiver.send_metadata(*args, **kwargs)

    def publish_pending_metadata(self, polls: Optional[List[int]] = None) -> None:
        pending = []
        ready = []
        for i, decode_req in enumerate(self.queue.items()):
            metadata = decode_req.pending_metadata
            if metadata is None:
                continue
            poll = polls[i] if polls is not None else decode_req.kv_receiver.poll()
            pending.append(decode_req)
            ready.append(int(poll != KVPoll.Failed and metadata[0].query()))
        # Publish on every rank together so an abort cannot leave only some
        # ranks waiting for acknowledgements from a published destination.
        ready = all_reduce_flags(
            flags=ready, group=self.gloo_group, op=dist.ReduceOp.MIN
        )
        for decode_req, publish in zip(pending, ready):
            if publish:
                _, args, kwargs = decode_req.pending_metadata
                decode_req.pending_metadata = None
                if decode_req.pending_receive is not None:
                    args = (
                        self.scheduler.disagg_decode_prealloc_queue.held_receive_args(
                            decode_req, args
                        )
                    )
                self.dispatch_send_metadata(decode_req, args, kwargs)
                if (
                    decode_req.is_rebootstrap
                    and get_disagg().disaggregation_decode_allocation_policy == "early"
                ):
                    self.scheduler.disagg_decode_prealloc_queue._submit_prefill_recompute(
                        decode_req
                    )

    def move_transferred_with_outcomes(
        self, dst: ReqList, rids_to_check: Optional[Dict[str, bool]] = None
    ) -> Tuple[List[Req], Dict[str, bool]]:
        """Move the admitted requests into `dst`; return them and {rid: failed}
        for every request concluded here. rids_to_check is the PP consensus as {rid: failed}: only
        these rids are concluded, and a rid failed on any stage is concluded as
        failed on every stage, whatever this stage's own receiver reports."""
        if not self.queue:
            self.num_host_staged_landed = 0
            return [], {}

        if self.scheduler.enable_decode_hicache:
            self._process_hicache_local_restores(
                [
                    decode_req
                    for decode_req in self.queue.items()
                    if rids_to_check is None or decode_req.req.rid in rids_to_check
                ]
            )

        if self.enable_staging:
            polls = self._poll_with_staging()
        else:
            polls = self._poll_with_metadata_gate()

        transferred_reqs = []
        indices_to_remove = set()
        # Queue-removed but held for deferred release; excluded from the metadata
        # teardown below.
        deferred_indices = set()
        failed: List[Tuple[int, DecodeRequest, bool]] = []
        outcomes: Dict[str, bool] = {}
        admission_stats = None
        num_host_staged_landed = 0
        queue = list(self.queue.items())
        for i, (decode_req, poll) in enumerate(zip(queue, polls)):
            if rids_to_check is not None:
                if decode_req.req.rid not in rids_to_check:
                    continue
                # Conclude with the stage-consensus outcome: another stage may
                # have failed this transfer (e.g. its prefill stage aborted).
                if rids_to_check[decode_req.req.rid]:
                    poll = KVPoll.Failed

            if poll == KVPoll.Failed:
                outcomes[decode_req.req.rid] = True
                self._abort_failed_transfer(decode_req)
                error_message = (
                    f"Decode transfer failed for request rank={self.tp_rank} "
                    f"{decode_req.req.rid=} {decode_req.req.bootstrap_room=}"
                )
                is_propagated = False
                failure_reason = "KV transfer failed"
                try:
                    decode_req.kv_receiver.failure_exception()
                except Exception as e:
                    error_message += f" with exception {e}"
                    is_propagated = getattr(e, "is_from_another_rank", False)
                    failure_reason = getattr(e, "failure_reason", str(e))
                if decode_req.hicache_restore_status == HiCacheRestoreResult.FAILED:
                    is_propagated = False
                    failure_reason = "HiCache restore failed"
                    error_message += " (HiCache local restore failed on this rank)"
                self._clean_hicache_prefetch_resources(decode_req)
                # Mute error message for propagated exceptions to avoid duplicate logging
                if is_propagated:
                    logger.debug(error_message)
                else:
                    logger.error(error_message)
                prepare_abort(
                    decode_req.req,
                    error_message,
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                self.scheduler.output_streamer.stream_output(
                    [decode_req.req],
                    decode_req.req.return_logprob,
                )
                requires_host_drain = self._is_host_destination(decode_req)
                deferred_release_enabled = (
                    self.enable_deferred_kv_release
                    and decode_req.kv_receiver.kv_mgr.enable_deferred_decode_kv_release
                )
                # No prefill rank can write to a destination it was never sent,
                # whether the publish was deferred or the send is still held.
                deferrable = (
                    deferred_release_enabled
                    and not decode_req.awaiting_publish
                    and decode_req.pending_metadata is None
                )
                if deferrable and not decode_req.kv_receiver.abort_notified:
                    # A failure decode did not initiate (prefill fault, transport
                    # error, hicache restore failure) can still have sibling-rank
                    # writes in flight toward these pages. force_arm: a partial
                    # send_metadata leaves init_time None though earlier ranks
                    # already hold destinations; this path always reaches
                    # _do_release, which clears the tracker.
                    decode_req.kv_receiver.ensure_abort_notified(force_arm=True)
                failed.append(
                    (
                        i,
                        decode_req,
                        self._should_defer_release(
                            decode_req,
                            requires_host_drain=requires_host_drain,
                            deferrable=deferrable,
                        ),
                    )
                )
                indices_to_remove.add(i)
                self._record_transfer_failure(failure_reason)
                continue
            elif poll == KVPoll.Success:
                if self._is_host_destination(decode_req):
                    if isinstance(decode_req.req.finished_reason, FINISH_ABORT):
                        self.scheduler.output_streamer.stream_output(
                            [decode_req.req], decode_req.req.return_logprob
                        )
                        self.request_retirer.release(decode_req.req, checkpoint=False)
                        decode_req.kv_receiver.clear()
                        decode_req.kv_receiver = None
                        indices_to_remove.add(i)
                        outcomes[decode_req.req.rid] = True
                        continue
                    prealloc_queue = self.scheduler.disagg_decode_prealloc_queue
                    if admission_stats is None:
                        admission_stats = _HostStagedAdmissionStats()
                    if not prealloc_queue.allocate_host_staged(
                        decode_req, stats=admission_stats
                    ):
                        num_host_staged_landed += 1
                        continue
                self._commit_transfer_to_req(decode_req)
                # The peer wrote its last byte.
                end_network_transfer(
                    kv_storage_of(
                        self.tree_cache.req_to_token_pool,
                        self.tree_cache.token_to_kv_pool_allocator,
                    ),
                    decode_req.req,
                )
                indices_to_remove.add(i)
                # Check if request was aborted due to corruption
                outcomes[decode_req.req.rid] = isinstance(
                    decode_req.req.finished_reason, FINISH_ABORT
                )
                if isinstance(decode_req.req.finished_reason, FINISH_ABORT):
                    self.scheduler.output_streamer.stream_output(
                        [decode_req.req],
                        decode_req.req.return_logprob,
                    )
                    self._clean_hicache_prefetch_resources(decode_req)
                    self.request_retirer.release(decode_req.req, checkpoint=False)
                    self._record_transfer_failure(
                        decode_req.req.finished_reason.message
                    )
                else:
                    transferred_reqs.append(decode_req.req)
            elif poll in [
                KVPoll.Bootstrapping,
                KVPoll.WaitingForInput,
                KVPoll.Transferring,
            ]:
                pass
            else:
                raise ValueError(f"Unexpected poll case: {poll}")

        # Notification state is rank-local. If any rank must hold a failed
        # transfer, all must retain its capacity so admission stays identical.
        held = all_reduce_flags(
            flags=[hold for _, _, hold in failed],
            group=self.gloo_group,
            op=torch.distributed.ReduceOp.MAX,
        )
        for (i, decode_req, _), hold in zip(failed, held):
            if hold:
                self._defer_release(decode_req)
                deferred_indices.add(i)
            else:
                # FIXME: without deferred release, a failed receive's device
                # destination is released at once, with no proof that the
                # remote writer stopped; a late write can land in reused pages.
                # Unregister first: a chunk scattered for a room still registered
                # would index the row the release clears, i.e. other requests' KV.
                self._unregister_staging_room(decode_req.req.bootstrap_room)
                decode_req.pending_metadata = None
                decode_req.pending_receive = None
                self.request_retirer.release(decode_req.req, checkpoint=False)
                receiver = decode_req.kv_receiver
                receiver.clear()
                decode_req.kv_receiver = None
                if (
                    self.enable_deferred_kv_release
                    and receiver.kv_mgr.enable_deferred_decode_kv_release
                ):
                    # The abort or clear() can arm ACK tracking no drain resolves.
                    receiver.kv_mgr.clear_deferred_abort_state(
                        decode_req.req.bootstrap_room
                    )

        for i in indices_to_remove:
            if i in deferred_indices:
                # Held for deferred release; metadata buffer freed at resolve time.
                continue
            self._unregister_staging_room(queue[i].req.bootstrap_room)
            idx = queue[i].metadata_buffer_index
            assert idx != -1
            # Reset so the next owner sees actual_room == 0 ("not yet written")
            # instead of the stale value, avoiding a false-positive mismatch.
            self.metadata_buffers.clear_slot(idx)
            self.req_to_metadata_buffer_idx_allocator.free(idx)

        move(transferred_reqs, dst)
        polls = [poll for i, poll in enumerate(polls) if i not in indices_to_remove]

        self.publish_pending_metadata(polls)

        if rids_to_check is not None:
            for rid, rid_failed in outcomes.items():
                rank_consensus_checker.assert_same(
                    "pp disagg decode transfer concluded rid=%s failed=%s",
                    rid,
                    rid_failed,
                )
        self.num_host_staged_landed = num_host_staged_landed
        return transferred_reqs, outcomes

    def _should_defer_release(
        self,
        decode_req: DecodeRequest,
        *,
        requires_host_drain: bool,
        deferrable: bool,
    ) -> bool:
        return requires_host_drain or (
            deferrable and decode_req.kv_receiver.abort_notified
        )

    def _defer_release(self, decode_req: DecodeRequest) -> None:
        # The timeout runs from the first sight of the failure, so a page move
        # that saw it before this hold keeps the same deadline.
        start_time = decode_req.receive_failed_at
        if start_time is None:
            start_time = time.monotonic()
        deadline = start_time + self.deferred_kv_release_timeout
        # Host-capable receivers own their drain tracking. Device destinations
        # snapshot the number of prefill acknowledgements required by the manager.
        # A rank that only holds for a peer has no local acknowledgements to await.
        move(
            [
                (
                    decode_req,
                    start_time,
                    deadline,
                    decode_req.metadata_buffer_index,
                    self._required_abort_acks(decode_req),
                )
            ],
            self._deferred_releases,
        )

    def _required_abort_acks(self, decode_req: DecodeRequest) -> int:
        """Prefill acks an aborted receive waits for before its rows may be
        reused: one per prefill rank for a notified device destination."""
        if (
            self._is_host_destination(decode_req)
            or decode_req.awaiting_publish
            or decode_req.pending_metadata is not None
            or not decode_req.kv_receiver.abort_notified
        ):
            return 0
        return len(decode_req.kv_receiver.bootstrap_infos)

    def _receive_done(self, decode_req: DecodeRequest) -> bool:
        """Whether this rank's receive no longer writes ``decode_req``'s rows:
        it succeeded (staging scatter done), or failed and is quiescent."""
        receiver = decode_req.kv_receiver
        if receiver is None:
            return True
        staged = self.enable_staging and receiver.require_staging
        if staged and not self.staging_handler.is_done(decode_req):
            self.staging_handler.advance_scatter(decode_req)
        poll = receiver.poll()
        if staged and self.staging_handler.is_failed(decode_req):
            poll = KVPoll.Failed
        if poll == KVPoll.Success:
            return not staged or self.staging_handler.is_done(decode_req)
        if poll != KVPoll.Failed:
            return False
        return self._failed_receive_quiescent(decode_req)

    def _failed_receive_quiescent(self, decode_req: DecodeRequest) -> bool:
        """Whether no prefill rank still writes a failed receive's rows, by
        deferred release's rule: every bootstrap peer's ack, or the deadline
        from the first sight of the failure, which a later hold keeps."""
        # TODO(ch-wan): neither the deadline nor a release without deferred
        # release proves the remote writer stopped, so the network waiter can
        # let rows be moved or reused while a late write still lands in them.
        receiver = decode_req.kv_receiver
        if not (
            self.enable_deferred_kv_release
            and receiver.kv_mgr.enable_deferred_decode_kv_release
        ):
            return True
        if self._is_host_destination(decode_req):
            return receiver.is_abort_release_safe()
        hold = next(
            (e for e in self._deferred_releases.items() if e[0] is decode_req), None
        )
        if hold is not None:
            _, _, deadline, _, required_acks = hold
        elif decode_req.awaiting_publish or decode_req.pending_metadata is not None:
            return True  # no peer has these rows' addresses
        else:
            receiver.ensure_abort_notified(force_arm=True)
            required_acks = len(getattr(receiver, "bootstrap_infos", None) or ())
            if decode_req.receive_failed_at is None:
                decode_req.receive_failed_at = time.monotonic()
            deadline = decode_req.receive_failed_at + self.deferred_kv_release_timeout
        # Once the deadline passes the answer stays true, so ranks that saw
        # the failure at different times still agree in the waiter's reduction.
        return (
            receiver.kv_mgr.is_abort_release_safe(
                decode_req.req.bootstrap_room, required_acks
            )
            or time.monotonic() >= deadline
        )

    def _unregister_staging_room(self, room: int) -> None:
        if self.enable_staging and self.staging_handler.is_staging_room(room):
            self.staging_handler.unregister_decode_req(room)

    def _do_release(self, decode_req: DecodeRequest, idx: int) -> None:
        room = decode_req.req.bootstrap_room
        self._unregister_staging_room(room)
        # release pre-allocated kv cache, but don't insert into the tree since it's failed
        self.request_retirer.release(decode_req.req, checkpoint=False)
        self.metadata_buffers.clear_slot(idx)
        self.req_to_metadata_buffer_idx_allocator.free(idx)
        if not self._is_host_destination(decode_req):
            decode_req.kv_receiver.kv_mgr.clear_deferred_abort_state(room)
        decode_req.kv_receiver.clear()
        decode_req.kv_receiver = None

    def has_pending_deferred_releases(self) -> bool:
        return bool(self._deferred_releases)

    def num_pending_deferred_releases(self) -> int:
        return len(self._deferred_releases)

    def _observe_deferred_kv_release(
        self, duration_seconds: float, outcome: str
    ) -> None:
        if self.scheduler.metrics_reporter.enable_metrics:
            self.scheduler.metrics_collector.observe_decode_deferred_kv_release(
                duration_seconds=duration_seconds,
                outcome=outcome,
            )

    def resolve_deferred_releases(self) -> None:
        """Release drained transfers; device destinations may also time out."""
        # FIXME: a device destination released at its deadline has no proof
        # that the remote writer stopped. Its pages can then be handed out
        # again while a late write still lands in them.
        if not self._deferred_releases:
            return
        now = time.monotonic()
        drained = []
        ready = []
        releases = list(self._deferred_releases.items())
        for decode_req, _, deadline, _, required_acks in releases:
            if self._is_host_destination(decode_req):
                # A timeout cannot prove that a remote write has stopped.
                is_drained = decode_req.kv_receiver.is_abort_release_safe()
                is_ready = is_drained
            else:
                is_drained = decode_req.kv_receiver.kv_mgr.is_abort_release_safe(
                    decode_req.req.bootstrap_room, required_acks
                )
                is_ready = is_drained or now >= deadline
            drained.append(is_drained)
            ready.append(is_ready)
        # Acks and deadlines are rank-local. Releasing only on some ranks would
        # diverge admission and the sizes of subsequent polling collectives.
        # Entries are appended from agreed holds, so every rank reduces the same
        # list in the same order.
        ready = all_reduce_flags(
            flags=ready, group=self.gloo_group, op=torch.distributed.ReduceOp.MIN
        )
        to_release = []
        for entry, is_ready, is_drained in zip(releases, ready, drained):
            decode_req, start_time, _, idx, _ = entry
            if is_ready:
                to_release.append(
                    (
                        decode_req,
                        start_time,
                        idx,
                        decode_req.req.bootstrap_room,
                        is_drained,
                    )
                )
        # Each release takes its entry out; a failed one is abandoned, not retried,
        # so the ranks' lists stay the same.
        for decode_req, start_time, idx, room, drained in to_release:
            if not drained:
                logger.warning(
                    f"Deferred KV release for room {room} timed out after "
                    f"{self.deferred_kv_release_timeout}s without a full drain "
                    f"ack from prefill; releasing anyway."
                )
            outcome = "drained" if drained else "timeout"
            try:
                self._do_release(decode_req, idx)
            except Exception as error:
                # Isolate a failed release so the rest still run.
                self.request_retirer.abandon(decode_req.req, error)
                outcome = "error"
            self._observe_deferred_kv_release(
                duration_seconds=max(0.0, now - start_time),
                outcome=outcome,
            )


_NO_SPAN = contextlib.nullcontext()


def _decode_span(name: str, step: int) -> contextlib.AbstractContextManager:
    if detailed_annotations_enabled():
        return torch.profiler.record_function(f"disagg.{name} step={step}")
    return _NO_SPAN


class SchedulerDisaggregationDecodeMixin:
    @torch.no_grad()
    def event_loop_normal_disagg_decode(self: Scheduler):
        """A normal scheduler loop for decode worker in disaggregation mode."""

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            # Pending rooms from the prior cycle can overlap request intake and
            # the tail of the in-flight decode graph.
            if not self.pause_state.paused:
                self.disagg_decode_prealloc_queue.prefetch_prefill_dp_rank_queries()
            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue
            self.process_decode_queue()

            # Get the next batch to run
            plan = self.get_next_disagg_decode_batch_to_run(
                running_batch=self.running_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            batch = self.ngram_embedding_manager.prepare_for_forward(
                batch, chunked_req=self.chunked_req
            )
            self.cur_batch_for_debug = batch
            self._flush_staging_scatters()

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                # When the server is idle, do self-check and re-init some states
                self._sched_idled = True
                self.on_idle()

            # Update last_batch
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    @staticmethod
    def _nonblocking_admit_enabled() -> bool:
        return (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
            and envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.get()
        ) or envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.get()

    def _process_previous_decode_step(self: Scheduler) -> None:
        step = self.inflight_steps.popleft()
        with _decode_span(name="process_result", step=step.batch.forward_iter):
            self.process_batch_result(step.batch, step.result)

    @torch.no_grad()
    def event_loop_overlap_disagg_decode(self: Scheduler):
        self.last_batch: Optional[ScheduleBatch] = None
        defer_prealloc = self._nonblocking_admit_enabled()

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            # Pending rooms from the prior cycle can overlap request intake and
            # the tail of the in-flight decode graph.
            if not self.pause_state.paused:
                self.disagg_decode_prealloc_queue.prefetch_prefill_dp_rank_queries()
            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue
            prealloc_deferred = self.process_decode_queue(defer_prealloc=defer_prealloc)

            # overlap + spec + grammar is unsupported (would desync DP ranks).
            if self.should_process_last_batch_early(self.last_batch):
                self._process_previous_decode_step()

            with _decode_span(name="select_batch", step=self.forward_ct + 1):
                plan = self.get_next_disagg_decode_batch_to_run(
                    running_batch=self.running_batch, overlap=True
                )
                # Selection may have consumed the previous step.
                process_after_launch = bool(self.inflight_steps)
                self.running_batch = plan.running_batch
                batch = plan.batch_to_run
                batch = self.ngram_embedding_manager.prepare_for_forward(
                    batch, chunked_req=self.chunked_req
                )
                self.cur_batch_for_debug = batch
                self._flush_staging_scatters()

            prealloc_now = (
                prealloc_deferred
                and not self.disagg_decode_prealloc_queue.retracted_queue
            )

            # Launch the current batch
            if batch:
                with _decode_span(name="forward", step=self.forward_ct + 1):
                    batch_result = self.run_batch(batch)
                # A sweep can still be reading the window mapping that
                # allocation evicts. Keep the ordinary overlap otherwise.
                late_read = self._consume_canary_late_shared_read()
                if prealloc_now and not late_read:
                    self._preallocate_new_requests()
                with _decode_span(name="queue_result", step=batch.forward_iter):
                    self._apply_war_barrier(canary_late_read=late_read)
                    if prealloc_now and late_read:
                        self._preallocate_new_requests()
                    self.inflight_steps.push(InflightStep(batch.copy(), batch_result))
            else:
                if prealloc_now:
                    self._preallocate_new_requests()
                self._sched_idled = True

            # Process the last batch
            if process_after_launch:
                self._process_previous_decode_step()
            elif self.last_batch is None and batch is None:
                self.on_idle()

            # Update last_batch
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def _flush_staging_scatters(self: Scheduler) -> None:
        handler = self.disagg_decode_transfer_queue.staging_handler
        if handler is not None and handler._defer_scatter:
            handler.flush_pending_scatters(self.forward_stream)

    def _run_batch_prebuilt(
        self: Scheduler, batch: ScheduleBatch
    ) -> GenerationBatchResult:
        if batch.inner_idle_batch is not None:
            idle_batch = batch.inner_idle_batch
            # Reset the inner idle batch to avoid reusing it.
            batch.inner_idle_batch = None
            return self.run_batch(idle_batch)

        return GenerationBatchResult()

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_disagg_decode_batch_to_run(
        self: Scheduler, running_batch: ScheduleBatch, *, overlap: bool = False
    ) -> NextBatchPlan:
        """Process prebuilt batch and schedule the next decode batch."""
        # A tail-extend batch ran last iteration: merge its requests into the
        # running decode batch (the standard prefill->decode transition).
        last = self.last_batch
        if last is not None and getattr(last, "pd_tail_extend", False):
            last.pd_tail_extend = False
            last_bs = last.batch_size()
            last.filter_batch()
            if last.batch_size() < last_bs:
                running_batch.batch_is_full = False
            if last is not running_batch and not last.is_empty():
                move(
                    [req for req in last.reqs if req not in self.running_reqs],
                    self.running_reqs,
                )
                if running_batch.is_empty():
                    running_batch = last
                else:
                    running_batch.merge_batch(last)

        # Poll on the shared path so sustained tail batches cannot stall
        # requests waiting to enter the decode preallocation queue.
        if self.grammar_manager.has_waiting_grammars():
            for req in self.grammar_manager.get_ready_grammar_requests():
                self._add_request_to_queue(req)

        # Overlap merges a tail extend before its result finishes its requests,
        # and back-to-back tail batches bypass update_running_batch. Filter
        # finished requests from running_batch before checking tail capacity.
        if not running_batch.is_empty():
            running_bs = running_batch.batch_size()
            running_batch.filter_batch()
            if running_batch.batch_size() < running_bs:
                running_batch.batch_is_full = False

        # Decode-tail reqs run a real extend first: they become ordinary
        # decode reqs through the standard result processor on this batch.
        tail_extend_batch = self._get_new_tail_extend_batch(running_batch)
        if tail_extend_batch is not None:
            return NextBatchPlan(
                batch_to_run=tail_extend_batch, running_batch=running_batch
            )

        # Process pending prebuilt batch: output processing + filter + merge
        new_prebuilt_batch = self.get_new_prebuilt_batch(running_batch)
        if new_prebuilt_batch:
            assert self.chunked_req is None
            self.batch_result_processor.process_batch_result_prebuilt(
                new_prebuilt_batch
            )
            new_prebuilt_batch.filter_batch()
            if not new_prebuilt_batch.is_empty():
                lifecycle = getattr(
                    self.req_to_token_pool, "resident_row_lifecycle", None
                )
                if lifecycle is not None:
                    row_ids = [req.kv.req_pool_idx for req in new_prebuilt_batch.reqs]
                    if overlap:
                        with self.forward_stream_ctx:
                            lifecycle.admit(row_ids)
                    else:
                        lifecycle.admit(row_ids)
                if running_batch.is_empty():
                    running_batch = new_prebuilt_batch
                    if self.enable_hisparse:
                        running_batch.hisparse_coordinator = self.hisparse_coordinator
                else:
                    running_batch.merge_batch(new_prebuilt_batch)
                    if self.sort_running_longest_kv_first:
                        running_batch.sort_longest_kv_first()

        ret = None
        if not running_batch.is_empty():
            ret = self._try_update_running_batch(running_batch)
            if isinstance(ret, DecodePressure):
                # Snapshot recurrent state and token history at the same step.
                settle = False
                if overlap and self.inflight_steps:
                    backend = get_disagg().disaggregation_decode_retraction_backup
                    strategy = decode_retraction_strategy(
                        allocator=self.token_to_kv_pool_allocator, backend=backend
                    )
                    settle = strategy == "snapshot"
                offload = self.decode_offload_manager
                with (
                    offload.defer_incremental_offloads(self.running_reqs)
                    if settle and offload is not None
                    else contextlib.nullcontext()
                ):
                    if settle:
                        assert len(self.inflight_steps) == 1
                        self._process_previous_decode_step()
                    ret = self._resolve_decode_pressure(
                        pressure=ret, result_processed=settle
                    )
            if ret is not None and ret.is_empty():
                ret = None

        ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(ret)
        if ret:
            set_schedule_time_batch(ret)
        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def get_new_prebuilt_batch(
        self, running_batch: ScheduleBatch
    ) -> Optional[ScheduleBatch]:
        batch = self._get_new_prebuilt_batch(running_batch)
        if batch is None:
            return None
        nonblocking = self._nonblocking_admit_in_scope(batch)
        if get_schedule().launches_before_result and not nonblocking:
            # A finished request can still have a redundant forward writing a
            # row the admitted request will seed.
            self.schedule_stream.wait_stream(self.forward_stream)
        # Verify after host restore and before process_prebuilt caches any KV.
        self._verify_kv_checksums(batch)
        if batch.is_empty():
            return None
        self.ngram_embedding_manager.prepare_for_forward(
            batch, chunked_req=self.chunked_req
        )
        if nonblocking:
            # Reused FutureMap rows are seeded after the previous forward and
            # before the next one, without parking the host behind that forward.
            self.forward_stream.wait_stream(self.schedule_stream)
        with self.forward_stream_ctx if nonblocking else contextlib.nullcontext():
            if get_exec().features.enable_watermark:
                seed_pd_watermark(
                    self.tp_worker.model_runner.watermark,
                    self.sampling_params_pool.watermark_candidates(batch.reqs),
                )
            batch.process_prebuilt(self.future_map)
        if nonblocking:
            batch.req_pool_indices.record_stream(self.forward_stream)
            batch.seq_lens.record_stream(self.forward_stream)
        if self.spec_algorithm.is_ngram() and self.spec_worker is not None:
            # No extend ran here, so the decode corpus has none of the prompt yet.
            self.spec_worker.insert_prompt_tails(batch)
        return batch

    def _nonblocking_admit_in_scope(self: Scheduler, batch: ScheduleBatch) -> bool:
        # EAGLE's seed uses pinned async_h2d_stack already. Other seed paths,
        # host restores and grammar may read device results back to the host.
        return (
            self._nonblocking_admit_enabled()
            and get_schedule().launches_before_result
            and self.spec_algorithm.is_eagle()
            and not self.enable_hisparse
            # Cache checkpointing may free/rebind allocator pages on this stream;
            # keep that work ordered with the scheduler's subsequent allocations.
            and not get_disagg().disaggregation_decode_enable_radix_cache
            and get_disagg().disaggregation_decode_host_receive_threshold == 1
            and all(
                req.grammar is None
                and req.output_dsa_topk_indices is None
                and req.kv.retraction_backup is None
                and req.hidden_states_tensor is not None
                for req in batch.reqs
            )
        )

    def _verify_kv_checksums(self, batch: ScheduleBatch) -> None:
        keep_indices = self._kv_checksum_keep_indices(batch.reqs)
        if keep_indices is not None:
            batch.filter_batch(keep_indices=keep_indices)

    def _kv_checksum_keep_indices(self, reqs: List[Req]) -> Optional[List[int]]:
        """Retire checksum failures; return survivors only if any rank dropped a request."""
        computer: Optional[KvChecksumComputer] = self.kv_checksum_computer
        if computer is None:
            return

        prealloc_queue = self.disagg_decode_prealloc_queue
        kv_manager = prealloc_queue.kv_manager
        mismatch_prob = envs.SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB.get()
        mismatched = [0] * len(reqs)
        messages: Dict[int, str] = {}
        for i, req in enumerate(reqs):
            expected = req.expected_kv_checksum
            if (
                expected == 0
                or is_health_check_req(req)
                or not kv_manager.should_verify_kv_checksum(_bootstrap_addr(req))
            ):
                continue
            # Verified once. A retraction restores the row after decode has
            # written its own tokens into the last page, so the handoff digest
            # no longer describes it.
            req.expected_kv_checksum = 0
            # Tail mode transfers [0, N - W): the digest covers the committed
            # range, not the full prompt the request will eventually hold.
            # Otherwise the rows this decode published: a request rebootstrapped
            # with its outputs kept receives them past its input, like its prompt.
            seq_len = (
                req.kv.kv_committed_len
                if _is_tail_transfer(req)
                else pre_alloc_fill_len(req)
            )
            # The tree cache owns [0, cache_protected_len): the prefix this
            # decode promised at bootstrap, so prefill sent and digested only
            # what follows it.
            start_idx = req.kv.cache_protected_len
            page_indices_gpu = page_indices_for_request(
                self, req, seq_len, start_idx=start_idx
            )
            state_payloads = prealloc_queue.state_transfer_payloads(
                req, total_prefix_len=start_idx, seq_len=seq_len
            )
            actual = computer.compute(page_indices_gpu, state_payloads)
            if (
                mismatch_prob > 0
                and prealloc_queue.kv_checksum_mismatch_injector.random()
                < mismatch_prob
            ):
                actual ^= 1
            if actual != expected:
                mismatched[i] = 1
                messages[i] = (
                    f"KV checksum mismatch req={req.rid} "
                    f"bootstrap_room={req.bootstrap_room} "
                    f"expected={expected:#x} got={actual:#x}"
                )

        # Corruption is per rank. Agree on the drop set first, or the TP ranks
        # run different batches and hang on the next collective.
        mismatched = all_reduce_flags(
            mismatched, self.attn_tp_cpu_group, dist.ReduceOp.MAX
        )
        if not any(mismatched):
            return
        for i, req in enumerate(reqs):
            if mismatched[i]:
                msg = messages.get(
                    i,
                    f"KV checksum mismatch on a peer rank req={req.rid} "
                    f"bootstrap_room={req.bootstrap_room}",
                )
                logger.error(msg)
                self._handle_kv_checksum_mismatch(req, msg)
        return [i for i, bad in enumerate(mismatched) if not bad]

    def _handle_kv_checksum_mismatch(self, req: Req, msg: str) -> None:
        # A mismatch means the KV this worker received is not what prefill sent,
        # so the cause is hardware or transport rather than the request. Serving
        # keeps going and drops just this request; CI fails instead, because a
        # single aborted request is easy to miss in a passing run -- unless the
        # mismatch was injected to exercise this very path.
        if (
            envs.SGLANG_IS_IN_CI.get()
            and envs.SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB.get() == 0
        ):
            raise RuntimeError(msg)
        prepare_abort(
            req,
            "KV checksum mismatch",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )
        self.output_streamer.stream_output([req], req.return_logprob)
        self.request_retirer.release(req, checkpoint=False)
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_transfer_failed_reqs()

    def _get_new_tail_extend_batch(
        self: Scheduler, running_batch: ScheduleBatch
    ) -> Optional[ScheduleBatch]:
        """Admit transferred requests that run a real extend over the last W
        prompt tokens (decode-tail mode, RFC #50547).

        The transferred KV covers [0, N - W) and lives in the request's
        preallocated rows; the tail W tokens run through the ordinary extend
        forward so sampling, grammar and penalties use decode's own state.
        """
        if get_disagg().disaggregation_decode_tail_tokens <= 0:
            return None
        if len(self.waiting_queue) == 0:
            return None

        curr_batch_size = running_batch.batch_size()
        batch_size = min(self.req_to_token_pool.size, self.max_running_requests)
        num_not_used_batch = batch_size - curr_batch_size
        # The tail forward is W tokens per request; keep the batch inside the
        # chunked-prefill budget the same way a local prefill would be.
        tail = get_disagg().disaggregation_decode_tail_tokens
        schedule = get_schedule()
        token_budget = schedule.max_prefill_tokens
        if (
            schedule.chunked_prefill_size is not None
            and schedule.chunked_prefill_size > 0
        ):
            token_budget = min(token_budget, schedule.chunked_prefill_size)
        max_admit = min(num_not_used_batch, token_budget // tail)
        if max_admit <= 0:
            return None

        if self.enable_priority_scheduling:
            self.waiting_queue.reorder(
                self.schedule_planner.calc_priority(
                    self.waiting_queue, running_batch.reqs
                )
            )

        # A retraction restored into the host pool leaves a completion event
        # on the row. Finalize it before admission, or this request would be
        # skipped here and skipped by the prebuilt path for being a tail req.
        restores_ready = self._host_restores_ready()
        can_run_list: List[Req] = []
        for req in self.waiting_queue:
            if not _is_tail_transfer(req):
                continue
            restoring = req.kv.restore_done_event is not None
            if restoring and id(req) not in restores_ready:
                continue
            if len(can_run_list) >= max_admit:
                continue
            if restoring:
                finish_restore_kv_cache(req, self.tree_cache)
            can_run_list.append(req)

        if len(can_run_list) == 0:
            return None
        move(can_run_list, self.running_reqs)
        set_time_batch(can_run_list, "set_forward_entry_time")

        # Verify before initializing the batch, so its request-derived flags
        # (including grammar) describe only requests with intact KV.
        keep_indices = self._kv_checksum_keep_indices(can_run_list)
        if keep_indices is not None:
            can_run_list = [can_run_list[i] for i in keep_indices]
        if not can_run_list:
            return None

        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.spec_algorithm,
            device=self.device,
        )
        new_batch.prepare_for_tail_extend()
        self.sampling_params_pool.admit(new_batch.reqs)
        return new_batch

    def _get_new_prebuilt_batch(
        self: Scheduler, running_batch: ScheduleBatch
    ) -> Optional[ScheduleBatch]:
        """Create a schedulebatch for fake completed prefill"""
        if len(self.waiting_queue) == 0:
            return None

        if self.enable_priority_scheduling:
            self.waiting_queue.reorder(
                self.schedule_planner.calc_priority(
                    self.waiting_queue, running_batch.reqs
                )
            )

        host_restore = get_disagg().disaggregation_decode_host_receive_threshold < 1
        restores_ready = set()
        if host_restore:
            self._start_host_restores()
            restores_ready = self._host_restores_ready()

        curr_batch_size = running_batch.batch_size()

        batch_size = min(self.req_to_token_pool.size, self.get_max_running_requests())

        num_not_used_batch = batch_size - curr_batch_size
        if num_not_used_batch <= 0:
            return None
        lifecycle = getattr(self.req_to_token_pool, "resident_row_lifecycle", None)
        if lifecycle is not None:
            # P/D may finish receiving KV while all resident rows are in use.
            num_not_used_batch = min(num_not_used_batch, lifecycle.available())
            if num_not_used_batch <= 0:
                return None

        admit_cap = self.disagg_decode_admit_cap
        if admit_cap is not None:
            admit_cap.front_resumed(self.waiting_queue)
            num_not_used_batch = admit_cap.allowance(
                waiting_queue=self.waiting_queue,
                running_reqs=running_batch.reqs,
                free_slots=num_not_used_batch,
            )

        # pop req from waiting queue
        can_run_list: List[Req] = []

        for req in self.waiting_queue:
            if _is_tail_transfer(req):
                # Tail reqs run a real extend over the last W prompt tokens;
                # _get_new_tail_extend_batch admits them instead.
                continue
            # A request restored from host memory waits until its copy has finished.
            if len(can_run_list) < num_not_used_batch and (
                not host_restore
                or req.kv.restore_done_event is None
                or id(req) in restores_ready
            ):
                can_run_list.append(req)
                if req.kv.restore_done_event is not None:
                    finish_restore_kv_cache(req, self.tree_cache)
                # `move_preallocated` matched and locked new requests; a retracted or
                # rebootstrapped one owns its row, and a re-match here takes no lock.
                if get_disagg().disaggregation_decode_enable_radix_cache:
                    if req.last_node is None:
                        _bind_root_prefix(req, self.tree_cache)
                    tree_cache = None
                else:
                    tree_cache = self.tree_cache
                req.init_next_round_input(tree_cache)
                # Truncate fill_len to kv_committed_len so checkpoint
                # only sees committed KV (full array includes one uncommitted
                # token because init_next_round_input rebuilt it as full).
                if req.kv.kv_committed_len is not None:
                    req.extend_end = req.kv.kv_committed_len

        if admit_cap is not None:
            admit_cap.on_admitted(can_run_list)
        if len(can_run_list) == 0:
            return None
        # They run from here on; one the checksum or the prebuilt result ends
        # leaves again before the merge.
        move(can_run_list, self.running_reqs)

        set_time_batch(can_run_list, "set_forward_entry_time")

        # construct a schedule batch with those requests and mark as decode
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.spec_algorithm,
            device=self.device,
        )

        # construct fake completed prefill
        new_batch.prepare_for_prebuilt()
        # Replays the prefill node's output token into the penalty history.
        self.sampling_params_pool.admit(new_batch.reqs)
        return new_batch

    def _start_host_restores(self: Scheduler) -> None:
        """Start the host-to-device copy of every waiting request received into
        host memory. A request joins a batch only once its copy has finished on
        every rank that shares it (`_host_restores_ready`), so the scheduler does
        not wait for a copy on the host; under PP, admission waits for it there."""
        reqs = [
            req for req in self.waiting_queue if req.kv.retraction_backup is not None
        ]
        if not reqs:
            return
        engine = self.tree_cache.cache_controller.l2_transfer_engine
        # With the kernel backend, the copies and their index kernels run on the
        # stream the forwards run on: after the in-flight forward (a copy may
        # write a reused row) and before this iteration's forward, never beside
        # one. The direct backend reads the device indices on the host while
        # preparing a copy, which there would wait for the in-flight forward, so
        # its copies stay on the transfer engine's streams. Either way the ids a
        # copy is recorded by are built on the schedule stream, where page moves
        # read them: on the forward stream they would not exist yet.
        on_forward = get_memory().hicache_io_backend == "kernel"
        if not on_forward and get_schedule().launches_before_result:
            # A finished request can still have one redundant forward in flight,
            # and a copy may write a reused row: order the copies after it. Fence
            # only the copy stream, as HiCache loads do: index preparation must
            # not wait for the forward (the direct backend reads it on the host).
            engine.host_to_device_stream.wait_stream(self.forward_stream)
        for req in reqs:
            start_restore_kv_cache(
                req,
                self.tree_cache,
                copy_stream=self.forward_stream if on_forward else None,
            )

    def _host_restores_ready(self: Scheduler) -> set[int]:
        """Ids of the waiting requests whose restore copy has finished on every
        rank that shares them. Each rank admits requests on its own and all must
        admit the same ones, so a copy that has finished on only some ranks keeps
        the request waiting on all of them: the attention-TP ranks, then the
        attention-CP ranks, agree through a MIN all-reduce.

        PP stages cannot agree here: a stage selects a microbatch's batch before
        the next stage starts that microbatch, so a collective would deadlock.
        Under PP every pending restore counts as ready, and admission
        (`finish_restore_kv_cache`) waits for the copy on the host, as the
        synchronous restore did, so every stage admits the same requests."""
        pending = [
            req for req in self.waiting_queue if req.kv.restore_done_event is not None
        ]
        if not pending:
            return set()
        if get_parallel().pp_size > 1:
            return {id(req) for req in pending}
        ready = torch.tensor(
            [int(req.kv.restore_done_event.query()) for req in pending],
            dtype=torch.int32,
        )
        for group in (self.attn_tp_cpu_group, self.attn_cp_cpu_group):
            if group is not None and torch.distributed.get_world_size(group) > 1:
                torch.distributed.all_reduce(
                    ready, op=torch.distributed.ReduceOp.MIN, group=group
                )
        return {id(req) for req, done in zip(pending, ready.tolist()) if done}

    def _preallocate_new_requests(self: Scheduler) -> None:
        self.disagg_decode_prealloc_queue.move_preallocated(
            self.disagg_decode_transfer_queue.queue
        )

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def process_decode_queue(self: Scheduler, defer_prealloc: bool = False) -> bool:
        """Return whether the overlap loop must preallocate after its launch."""
        if self.enable_decode_hicache:
            self.tree_cache.check_hicache_events()
        elif (
            getattr(self.tree_cache, "linker", None) is not None
            and self.tree_cache.linker.pending_offloads
        ):
            self.tree_cache.check_hicache_events()

        if get_disagg().disaggregation_decode_enable_offload_kvcache:
            self.decode_offload_manager.check_offload_progress()

        # Resolve held releases every iteration (before the retraction/polling
        # gates below) so their timeouts fire under memory pressure.
        self.disagg_decode_transfer_queue.resolve_deferred_releases()
        # Before the retraction gate below, so a deferred publish never waits on it.
        self.disagg_decode_prealloc_queue.publish_pending_destinations()
        self.disagg_decode_transfer_queue.publish_pending_metadata()

        # try to resume retracted requests if there are enough space for another `num_reserved_decode_tokens` decode steps
        self.disagg_decode_prealloc_queue.move_resumed(self.waiting_queue)
        # if there are still retracted requests, we do not allocate new requests;
        # transfers already hold their pages and are still polled, so they can finish
        has_retracted = len(self.disagg_decode_prealloc_queue.retracted_queue) > 0

        if not hasattr(self, "polling_count"):
            self.polling_count = 0
            self.polling_interval = get_disagg().disaggregation_decode_polling_interval

        self.polling_count = (self.polling_count + 1) % self.polling_interval

        prealloc_deferred = False
        if self.polling_count % self.polling_interval == 0:
            if (
                not has_retracted
                and get_disagg().disaggregation_decode_host_receive_threshold == 1
            ):
                if defer_prealloc:
                    prealloc_deferred = True
                else:
                    self._preallocate_new_requests()
            # The requests whose KV has arrived.
            transferred_reqs = self.disagg_decode_transfer_queue.move_transferred(
                self.waiting_queue
            )
            if self.enable_hisparse:
                for req in transferred_reqs:
                    # Direct-to-host: KV data already in host pool, skip staging
                    self.hisparse_coordinator.admit_request_direct(req)
            if (
                not has_retracted
                and get_disagg().disaggregation_decode_host_receive_threshold < 1
            ):
                # Give completed host transfers device space before new arrivals.
                self._preallocate_new_requests()
        return prealloc_deferred
