"""
Life cycle of a request in the prefill server

1. Bootstrap Queue
    a. Initialize a sender for each request
    b. Use the queue to store requests whose bootstrap (handshake and preallocation) has not finished
    c. Poll senders to check bootstrap state
    d. Once bootstrap is complete, move request to Waiting Queue

2. Waiting Queue
    a. Use PrefillAdder to pop requests
    b. Run forward
    c. Add the request to Transfer Queue

3. Transfer Queue
    a. Poll (non-blocking) the sender of the request
    b. Once the transfer has finished, return the request
"""

from __future__ import annotations

import hashlib
import logging
import time
from array import array
from collections import deque
from functools import partial
from http import HTTPStatus
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

import numpy as np
import torch

from sglang.srt.disaggregation import pd_prefill_early_result as _early_result
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation import late_bind as _late_bind
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    is_health_check_req,
    page_indices_for_request,
    state_indices_for_request,
)
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.utils import (
    CustomizedInfoError,
    KVClassType,
    MetadataBuffers,
    NetworkTransferWaiter,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    all_reduce_flags,
    answered_by_prefill,
    build_kv_layer_ids,
    build_staging_slot_metadata,
    get_dsa_tail_state_indices,
    get_kv_class,
    get_kv_transfer_buf_infos,
    get_pd_kv_layout,
    get_qsa_pending_state_indices,
    is_aborted,
    is_mla_backend,
    is_unadmitted_reject,
    kv_layout_signature,
    poll_and_all_reduce_attn_cp_tp_group,
    poll_and_all_reduce_prefill_pp,
    poll_and_all_reduce_prefill_pp_sections,
    prepare_abort,
    record_network_transfer,
    setup_page_row_kv_args,
    setup_state_kv_args,
    state_indices_per_entry,
)
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import get_cp_sharded_padded_cache_transfer_indices
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import NextBatchPlan, Req, ScheduleBatch
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import (
    stream_then_release,
)
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    window_sub_pool_of,
)
from sglang.srt.mem_cache.common import (
    checkpoint_kv_cache,
    kv_to_page_indices,
    kv_to_page_num,
    release_kv_cache,
    suffix_page_indices,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.observability.req_time_stats import set_schedule_time_batch
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_PROCESS_QUEUE,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.utils import is_npu
from sglang.srt.utils.device import async_d2h
from sglang.srt.utils.rank_consensus_checker import rank_consensus

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import KVCache
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing

logger = logging.getLogger(__name__)

# TP=1 yield between polls of a pending result. An initial heuristic rather
# than a tuned value: long enough that the bootstrap, transfer and cache
# threads reliably win the GIL even when the input socket is empty, and far
# below the duration of any prefill forward, so it adds no visible latency.
PREFILL_INPUT_POLL_INTERVAL_S = 0.0001

# Pacing of the regular prefill loop's transfer polls while a forward runs. Each
# pass runs two CPU collectives (forward readiness, transfer status); 1 ms keeps
# a finished transfer's release within about a millisecond of its completion at
# a negligible CPU and GIL cost next to a prefill forward.
PREFILL_TRANSFER_POLL_INTERVAL_S = 0.001

# While the regular loop launches a forward with KV transfers in flight, every
# Nth decoder layer polls them. A prefill forward is launched eagerly and is
# host-bound for most of its wall time (hundreds of ms), so a transfer that
# finishes then would otherwise wait for the launch to return. Every rank runs
# the same layers in the same order, so the polls stay rank-synchronous.
PREFILL_TRANSFER_POLL_LAYER_STRIDE = 8

_is_npu = is_npu()


def should_force_retry(req: Req) -> bool:
    """Test hook to force a request into optimistic prefill retry."""
    retry_prob = envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.get()
    # Force only before/during the first attempt (count is 1 while it runs).
    if retry_prob <= 0 or req.prefill_attempt_count > 1 or req.is_retracted:
        return False

    digest = hashlib.sha256(str(req.rid).encode()).digest()
    return int.from_bytes(digest[:8], "big") < retry_prob * 2**64


def clamp_kv_send_end(
    req: Req,
    cache: BasePrefixCache,
    *,
    last_chunk: bool = False,
    end_idx: Optional[int] = None,
) -> Optional[int]:
    """Keep non-final transfers within the prefix protected from deduplication."""
    if last_chunk or not cache.supports_prefix_sharing() or req.skip_radix_cache_insert:
        return end_idx
    # A checkpoint can stop short of the computed chunk (e.g. at an SWA
    # branch). A later checkpoint may deduplicate and free the unprotected
    # tail. Keep checkpointing for SWA reclamation and send that tail later.
    if end_idx is None:
        end_idx = min(req.extend_end, len(req.origin_input_ids))
    return min(end_idx, req.kv.cache_protected_len)


def _uses_write_through_cache(cache: object) -> bool:
    return (
        isinstance(cache, UnifiedRadixCache)
        and cache.cache_controller is not None
        and cache.cache_controller.write_policy == "write_through"
    )


def _transfer_start_layer(*, pool, hf_text_config) -> int:
    # A pool wrapping one token KV view (its other layers hold state) counts all
    # layers in start_layer, but peer KV lists contain only full-attention
    # layers, so translate to a full-attention-relative offset.
    if pool.layer_router.wrapped_view() is None:
        return pool.start_layer
    return sum(
        1 for lid in hf_text_config.full_attention_layer_ids if lid < pool.start_layer
    )


class _DeviceRows:
    """Device state rows for a host-index sender: the send takes an async host
    copy, and the page-move ledger takes the device ids."""

    __slots__ = ("ids",)

    def __init__(self, ids: torch.Tensor):
        self.ids = ids


def _rows_on_host(payload):
    if isinstance(payload, list):
        return [_rows_on_host(part) for part in payload]
    if isinstance(payload, _DeviceRows):
        return async_d2h(payload.ids).numpy()
    return payload


def _rows_on_device(payload):
    if isinstance(payload, list):
        return [_rows_on_device(part) for part in payload]
    if isinstance(payload, _DeviceRows):
        return payload.ids
    return payload


def max_bootstrap_input_len(*, capacity: int, page_size: int, shard_size: int) -> int:
    """Bootstrap prompt limit: the longest prompt admission can ever fit on an
    empty pool. Nothing downstream drops a longer one; it would wait at the
    head of the queue forever."""
    # Strictest path, add_one_req_ignore_eos: page-rounded prompt, one page per
    # shard, 1 new token and 1 spare token must stay below capacity.
    return (capacity - shard_size * page_size - 3) // page_size * page_size


def maybe_release_metadata_buffer(
    req: Req, allocator: ReqToMetadataIdxAllocator
) -> None:
    """
    Release the metadata buffer index allocated for a request in prefill disaggregation mode.

    This function safely releases the metadata buffer index if it was allocated.

    Args:
        req: The request object that may have a metadata_buffer_index allocated
        allocator: The ReqToMetadataIdxAllocator instance to free the index
    """
    if req.metadata_buffer_index >= 0:
        allocator.free(req.metadata_buffer_index)
        req.metadata_buffer_index = -1


def _send_peer(sender):
    """What a page move judges a send about to be queued by: its sender and
    how many sends of its room were queued before it."""
    if not isinstance(sender.kv_mgr, CommonKVManager):
        return None  # an engine without a transfer worker touches nothing later
    queued, _ = sender.kv_mgr.send_counts(sender.bootstrap_room)
    return sender, queued


def _send_done(peer) -> bool:
    """Whether this rank's transfer worker is done with a send: finished (in
    queue order), never queued, or its room failed or was cleared."""
    if peer is None:
        return True
    sender, queued_before = peer
    manager, room = sender.kv_mgr, sender.bootstrap_room
    if manager.request_status.get(room, KVPoll.Failed) == KVPoll.Failed:
        # TODO(ch-wan): a failed or cleared room's send is released without
        # quiescence, so a move or reuse can land under a send still reading;
        # those bytes reach only the failed request's never-served destination.
        return True
    queued, finished = manager.send_counts(room)
    return queued <= queued_before or finished > queued_before


def _send_waiter(scheduler) -> NetworkTransferWaiter:
    """The host waiter for sends, reduced over the attention TP ranks only:
    they record the same rows and reach each wait together; CP ranks do not."""
    return NetworkTransferWaiter(
        _send_done, (scheduler.attn_tp_cpu_group,), heartbeat=scheduler.feed_watchdog
    )


class PrefillBootstrapQueue:
    """
    Store the requests in bootstrapping
    """

    def __init__(
        self,
        token_to_kv_pool: KVCache,
        draft_token_to_kv_pool: Optional[KVCache],
        req_to_metadata_buffer_idx_allocator: ReqToMetadataIdxAllocator,
        metadata_buffers: MetadataBuffers,
        gpu_id: int,
        bootstrap_port: int,
        max_total_num_tokens: int,
        scheduler: Scheduler,
        scheduler_stage_metrics: SchedulerStageMetricsRecorder,
        transfer_backend: TransferBackend,
        draft_kv_ring: Optional[DFlashDraftKVRing],
    ):
        parallel = get_parallel()
        self.token_to_kv_pool = token_to_kv_pool
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self.draft_kv_ring = draft_kv_ring
        self.is_mla_backend = is_mla_backend(token_to_kv_pool)
        self.metadata_buffers = metadata_buffers
        self.req_to_metadata_buffer_idx_allocator = req_to_metadata_buffer_idx_allocator
        self.tp_rank = parallel.tp_rank
        self.pp_rank = parallel.pp_rank
        self.pp_size = parallel.pp_size
        self.gpu_id = gpu_id
        self.bootstrap_port = bootstrap_port
        self.queue = IndexedReqList(ListKind.PD_BOOTSTRAP, abort=self._abort)
        self.scheduler = scheduler
        self.scheduler_stage_metrics = scheduler_stage_metrics
        # Each rank owns a subset of logical KV pages, so capacity widens by N.
        self.max_total_num_tokens = (
            self.scheduler.tp_worker.model_runner.effective_logical_max_total_num_tokens
            * self.scheduler.kv_shard_widening
        )
        self.max_input_len = max_bootstrap_input_len(
            capacity=self.max_total_num_tokens,
            page_size=self.scheduler.token_to_kv_pool_allocator.page_size,
            shard_size=self.scheduler.kv_shard_widening,
        )
        self.transfer_backend = transfer_backend
        # The PP loop runs pp_size + pp_async_batch_depth rounds deep; the poll
        # forwards must stay un-waited that long or they lock the ranks together.
        self.pp_poll_send_window = PPSyncSendWindow(
            parallel.pp_size + parallel.pp_async_batch_depth
        )
        # Retraction recomputes whose room's previous request has not been
        # released yet; see add().
        self.room_waiters = IndexedReqList(
            ListKind.PD_ROOM_WAITERS,
            abort=self._abort_room_waiters,
            req_of=lambda waiter: waiter[0],
        )
        if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
            if self.is_mla_backend:
                raise RuntimeError(
                    "SGLANG_DISAGG_STAGING_BUFFER is designed for non-MLA models "
                    "(e.g. GQA, MHA). MLA models should not set this flag."
                )
            page_size = self.scheduler.token_to_kv_pool_allocator.page_size
            # Same source as send_kv_chunk's staging grid below, so validation
            # and the grid cannot disagree after a post-publish override.
            chunked_prefill_size = get_schedule().chunked_prefill_size
            cps = chunked_prefill_size or 8192
            # Staging slices each send into a fixed page-aligned grid, so an
            # unbounded (-1) or non-page-aligned chunk size has no valid grid.
            if cps <= 0 or cps % page_size != 0:
                raise RuntimeError(
                    f"SGLANG_DISAGG_STAGING_BUFFER requires a positive "
                    f"chunked_prefill_size that is a multiple of page_size "
                    f"({page_size}); got {chunked_prefill_size}."
                )
            if self.pp_size > 1 and self.transfer_backend != TransferBackend.MOONCAKE:
                raise RuntimeError(
                    "SGLANG_DISAGG_STAGING_BUFFER with pp_size > 1 is only "
                    "supported by Mooncake."
                )
        self.kv_manager = self._init_kv_manager()
        kv_storage_of(
            self.scheduler.req_to_token_pool, self.scheduler.token_to_kv_pool_allocator
        ).set_network_waiter(_send_waiter(self.scheduler))
        self.kv_checksum_signature = 0
        if get_disagg().disaggregation_enable_kv_checksum:
            kv_args = self.kv_manager.kv_args
            self.kv_checksum_signature = kv_layout_signature(kv_args)
            self.scheduler.kv_checksum_computer = KvChecksumComputer.for_kv_args(
                kv_args, torch.device(f"cuda:{get_device().gpu_id}")
            )
        else:
            self.scheduler.kv_checksum_computer = None

    def _init_kv_manager(self) -> CommonKVManager:
        kv_args_class = get_kv_class(self.transfer_backend, KVClassType.KVARGS)
        kv_args = kv_args_class()
        kv_args.engine_rank = self.tp_rank
        kv_args.pp_rank = self.pp_rank
        kv_args.system_dp_rank = get_parallel().dp_rank
        kv_args.rust_http_port = (
            self.scheduler.rust_server.http_port
            if self.scheduler.rust_server is not None
            else None
        )
        kv_args.kv_cache_dtype_str = (
            self.scheduler.tp_worker.model_runner.kv_cache_dtype_str
        )
        kv_args.kv_layout = get_pd_kv_layout(self.token_to_kv_pool)
        layer_shard_enabled = getattr(
            self.token_to_kv_pool, "layer_shard_enabled", False
        )
        layer_shard_rank = getattr(self.token_to_kv_pool, "layer_shard_rank", None)
        layer_shard_size = getattr(self.token_to_kv_pool, "layer_shard_size", 1)
        transfer_draft_cache = (
            not layer_shard_enabled or layer_shard_rank == layer_shard_size - 1
        )
        kv_args.prefill_start_layer = (
            getattr(
                self.token_to_kv_pool,
                "layer_shard_start",
                self.token_to_kv_pool.start_layer,
            )
            if layer_shard_enabled
            else _transfer_start_layer(
                pool=self.token_to_kv_pool,
                hf_text_config=self.scheduler.model_config.hf_text_config,
            )
        )
        storage = kv_storage_of(
            self.scheduler.req_to_token_pool,
            self.scheduler.token_to_kv_pool_allocator,
            draft_token_to_kv_pool=(
                self.draft_token_to_kv_pool if transfer_draft_cache else None
            ),
            num_hidden_layers=self.scheduler.model_config.num_hidden_layers,
        )
        kv_data_ptrs, kv_data_lens, kv_item_lens = get_kv_transfer_buf_infos(storage)
        if layer_shard_enabled:
            # NPU MLA pools report one entry per layer per buffer group
            # (latent k/v, indexer k, fp8 index scale), so the layer span is
            # the entry count divided by the group count, not the raw count.
            span = getattr(self.token_to_kv_pool, "get_kv_transfer_layer_span", None)
            kv_args.prefill_end_layer = kv_args.prefill_start_layer + (
                span(len(kv_data_ptrs)) if span is not None else len(kv_data_ptrs)
            )
        else:
            kv_args.prefill_end_layer = getattr(
                self.token_to_kv_pool, "end_layer", None
            )

        draft_kv_pool = (
            self.draft_token_to_kv_pool
            if transfer_draft_cache
            and (not _is_npu or get_parallel().pp_group.is_last_rank)
            else None
        )
        num_draft_entries = 0
        if draft_kv_pool is not None:
            # Draft KV shares target virtual ids. Unified target KV is transferred
            # with physical ids, so it needs a separate draft index vector.
            draft_kv_data_ptrs, draft_kv_data_lens, draft_kv_item_lens = (
                draft_kv_pool.get_contiguous_buf_infos()
            )
            kv_data_ptrs += draft_kv_data_ptrs
            kv_data_lens += draft_kv_data_lens
            kv_item_lens += draft_kv_item_lens
            num_draft_entries = len(draft_kv_data_ptrs)

        dcp_remote_decode_layout = []
        if self.transfer_backend == TransferBackend.ASCEND:
            for pool in (self.token_to_kv_pool, draft_kv_pool):
                get_layout = getattr(pool, "get_dcp_remote_decode_layout", None)
                if get_layout is not None:
                    dcp_remote_decode_layout.extend(get_layout())

        kv_args.kv_data_ptrs = kv_data_ptrs
        kv_args.kv_data_lens = kv_data_lens
        kv_args.kv_item_lens = kv_item_lens
        kv_args.num_draft_entries = num_draft_entries
        # Read by the DCP fan-in send: a collapsed draft row sits on its
        # position's DCP owner at the target's local row.
        kv_args.draft_rows_dcp_collapsed = (
            draft_kv_pool is not None and draft_kv_pool.rows_are_dcp_collapsed
        )
        kv_args.kv_layer_ids = build_kv_layer_ids(
            token_to_kv_pool=self.token_to_kv_pool,
            draft_token_to_kv_pool=draft_kv_pool,
            num_draft_entries=num_draft_entries,
            num_hidden_layers=self.scheduler.model_config.num_hidden_layers,
            storage=storage,
        )
        if not self.is_mla_backend:
            kv_args.kv_head_num = self.token_to_kv_pool.head_num
            kv_args.total_kv_head_num = (
                self.scheduler.model_config.get_total_num_kv_heads()
            )
        draft_window_pages = 0
        if (
            draft_kv_pool is not None
            and self.scheduler.spec_algorithm.is_dflash_family()
        ):
            from sglang.srt.speculative.dflash_utils import dflash_draft_window_pages

            # A rank holding a draft pool hosts the draft runner and its config.
            draft_window_pages = dflash_draft_window_pages(
                self.scheduler.draft_worker.draft_model_runner.model_config.hf_config,
                page_size=self.token_to_kv_pool.page_size,
            )
        setup_page_row_kv_args(
            kv_args,
            token_to_kv_pool=self.token_to_kv_pool,
            transfer_backend=self.transfer_backend,
            draft_token_to_kv_pool=draft_kv_pool,
            draft_window_pages=draft_window_pages,
        )
        kv_args.page_size = self.token_to_kv_pool.page_size

        kv_args.aux_data_ptrs, kv_args.aux_data_lens, kv_args.aux_item_lens = (
            self.metadata_buffers.get_buf_infos()
        )
        kv_args.ib_device = get_disagg().disaggregation_ib_device
        kv_args.gpu_id = get_device().gpu_id

        setup_state_kv_args(
            kv_args,
            storage,
            self.draft_token_to_kv_pool if transfer_draft_cache else None,
            self.scheduler.model_config.num_hidden_layers,
            window_tails=storage.retained_window_lengths(),
            draft_kv_ring=self.draft_kv_ring,
            empty_draft_kv_ring=get_spec().speculative_dflash_draft_kv_ring,
        )

        kv_manager_class = get_kv_class(self.transfer_backend, KVClassType.MANAGER)
        kv_manager_kwargs = (
            {"dcp_remote_decode_layout": dcp_remote_decode_layout}
            if self.transfer_backend == TransferBackend.ASCEND
            else {}
        )
        kv_manager = kv_manager_class(
            kv_args,
            DisaggregationMode.PREFILL,
            self.scheduler.server_args,
            self.is_mla_backend,
            **kv_manager_kwargs,
        )
        # main_kv_page_row implies the Mooncake manager, the only one that packs.
        if kv_args.main_kv_page_row and kv_args.draft_kv_head_num:
            kv_manager.set_draft_kv_tensors(
                draft_kv_pool.k_buffer + draft_kv_pool.v_buffer
            )
        # Pass KV pool tensor refs to the manager for GPU gather (staging mode)
        if (
            envs.SGLANG_DISAGG_STAGING_BUFFER.get()
            and hasattr(kv_manager, "set_kv_buffer_tensors")
            and not self.is_mla_backend
        ):
            kv_pool = self.token_to_kv_pool.layer_router.view(IdSpaceKind.FULL)
            staging_slots = build_staging_slot_metadata(
                kv_layer_ids=kv_args.kv_layer_ids,
                num_draft_entries=num_draft_entries,
                kv_pool=kv_pool,
                draft_kv_pool=draft_kv_pool,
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

    def create_sender(self, req: Req, num_kv_heads: int) -> None:
        """Create a KV sender for the request without enqueuing it."""
        backend = (
            TransferBackend.FAKE
            if req.bootstrap_host == FAKE_BOOTSTRAP_HOST
            or answered_by_prefill(
                req,
                disaggregation_mode=self.scheduler.disaggregation_mode,
                transfer_backend=self.transfer_backend,
            )
            else self.transfer_backend
        )
        kv_sender_class = get_kv_class(backend, KVClassType.SENDER)

        req.disagg_kv_sender = kv_sender_class(
            mgr=self.kv_manager,
            bootstrap_addr=f"{req.bootstrap_host}:{self.bootstrap_port}",
            bootstrap_room=req.bootstrap_room,
            req_has_disagg_prefill_dp_rank=req.disagg_prefill_dp_rank is not None,
        )
        req.pending_bootstrap = True

    def ensure_metadata_buffer(self, req: Req) -> bool:
        if req.metadata_buffer_index >= 0:
            return True

        if self.req_to_metadata_buffer_idx_allocator.available_size() == 0:
            return False
        req.metadata_buffer_index = self.req_to_metadata_buffer_idx_allocator.alloc()
        assert req.metadata_buffer_index is not None
        return True

    def finalize_bootstrap(self, req: Req) -> bool:
        """Initialize the sender after bootstrap completes.
        Returns False if no metadata buffer is available (non-terminal)."""
        assert req.pending_bootstrap, "finalize_bootstrap is not idempotent"
        if not self.ensure_metadata_buffer(req):
            return False

        req.time_stats.set_bootstrap_done_time()
        decode_prefix_len = req.disagg_kv_sender.pop_decode_prefix_len()
        req.start_send_idx = decode_prefix_len
        # Base of the staging chunk grid (suffix-relative send coordinates).
        req.disagg_decode_prefix_len = decode_prefix_len
        num_pages = self._num_pages_to_send(req, decode_prefix_len)
        req.disagg_kv_sender.init(num_pages, req.metadata_buffer_index)
        req.pending_bootstrap = False
        return True

    def _num_pages_to_send(self, req: Req, decode_prefix_len: int) -> int:
        return kv_to_page_num(
            len(req.origin_input_ids) - decode_prefix_len,
            self.scheduler.token_to_kv_pool_allocator.page_size,
        )

    def add(self, req: Req, num_kv_heads: int) -> None:
        """Queue a request for bootstrap, or among the room waiters, moving it
        out of the list it is in; one refused at the door is finished and leaves
        for no list."""
        # Rejected at intake: `set_finish_with_abort` left the verdict in
        # `to_finish`, which `finished()` does not read, and swapped the prompt
        # for a one-token stub. Bootstrapping it costs a handshake, a metadata
        # buffer and a forward pass before anything unwinds it.
        if is_unadmitted_reject(req):
            self.scheduler.request_retirer.retire_unadmitted(req)
            return
        deferred = self.kv_manager.deferred_bootstrap
        if (
            deferred is not None
            and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
            and deferred.awaits_release(req.bootstrap_room)
        ):
            # Decode heard the previous request's Success from the transfer
            # worker and recomputes before this side released the room. Every
            # PP stage releases at the same loop iteration, so they agree.
            move([(req, num_kv_heads)], self.room_waiters)
            return
        if self._check_if_req_exceed_kv_capacity(req):
            return
        self.create_sender(req, num_kv_heads)
        move([req], self.queue)

    def admit_room_waiters(self) -> None:
        """Enqueue the waiting recomputes whose rooms have been released."""
        if not self.room_waiters:
            return
        deferred = self.kv_manager.deferred_bootstrap
        for req, num_kv_heads in list(self.room_waiters.items()):
            if deferred.awaits_release(req.bootstrap_room):
                continue
            # A refused request is retired out of room_waiters.
            if self._check_if_req_exceed_kv_capacity(req):
                continue
            self.create_sender(req, num_kv_heads)
            move([req], self.queue)

    def _abort_room_waiters(self, recv_req: AbortReq) -> None:
        # Waiters have no sender yet and hold no KV.
        for req in [r for r in self.room_waiters if recv_req.matches(r.rid)]:
            logger.debug(f"Abort room-waiting request. {req.rid=}")
            self.scheduler.request_retirer.abort(
                req, finished_reason=recv_req.finished_reason
            )

    def _abort(self, recv_req: AbortReq) -> None:
        for req in self.queue:
            if recv_req.matches(req.rid):
                logger.debug(f"Abort bootstrap queue request. {req.rid=}")
                # Only marks the abort; the exit that releases the request detaches it.
                req.disagg_kv_sender.abort()
                if get_parallel().pp_size > 1:
                    prepare_abort(req, "Aborted by AbortReq.")

    def _check_if_req_exceed_kv_capacity(self, req: Req) -> bool:
        if len(req.origin_input_ids) > self.max_input_len:
            message = f"Request {req.rid} exceeds the maximum number of tokens: {len(req.origin_input_ids)} > {self.max_input_len}"
            logger.error(message)
            prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
            self.scheduler.request_retirer.retire_unadmitted(req)
            return True
        return False

    def can_prefill_before_bootstrap(self, req: Req) -> bool:
        """Check eligibility; pause and metadata admission stay in the shared queue."""
        return (
            req.prefill_attempt_count < get_disagg().optimistic_prefill_attempts
            or get_disagg().disaggregation_decode_allocation_policy
            == "prefill_complete"
        ) and not (
            _uses_write_through_cache(self.scheduler.tree_cache)
            and req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen > req.kv.cache_protected_len
        )

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def move_bootstrapped(
        self, dst: ReqList, polls: Optional[List[int]] = None
    ) -> List[Req]:
        """Move the reqs which have finished bootstrapping into `dst`, and
        return them.

        ``polls`` is a PP consensus poll of ``self.queue`` the caller already synced.
        """

        if polls is None:
            self.admit_room_waiters()
        bootstrapped_reqs = []

        if len(self.queue) == 0:
            return []

        # The polls are reduced across ranks in this order.
        queue = list(self.queue)
        if polls is not None:
            pass
        elif self.pp_size > 1:
            polls = poll_and_all_reduce_prefill_pp(
                [req.disagg_kv_sender for req in queue],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
                self.scheduler.pp_group,
                self.pp_rank,
                self.pp_size,
                self.pp_poll_send_window,
                P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
            )
        else:
            polls = poll_and_all_reduce_attn_cp_tp_group(
                [req.disagg_kv_sender for req in queue],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
            )

        blocked_reqs = []
        for req, poll in zip(queue, polls):
            if poll == KVPoll.Failed:
                self.scheduler.handle_bootstrap_failure(req)
            elif poll == KVPoll.Bootstrapping:
                if not req.is_retracted and self.can_prefill_before_bootstrap(req):
                    if not self.ensure_metadata_buffer(req):
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                    bootstrapped_reqs.append(req)
                    req.time_stats.set_wait_queue_entry_time()
                    req.arrival_processed_tokens = (
                        self.scheduler.processed_tokens_counter
                    )
                else:
                    # Late binding: it can only run once its decode peer
                    # bootstraps, which waits for its bind chunk.
                    blocked_reqs.append(req)
            elif poll == KVPoll.WaitingForInput:
                if should_force_retry(req):  # skip checking for testing
                    if not self.ensure_metadata_buffer(req):
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                elif not self.finalize_bootstrap(req):
                    continue
                bootstrapped_reqs.append(req)
                req.time_stats.set_wait_queue_entry_time()
                req.arrival_processed_tokens = self.scheduler.processed_tokens_counter
            else:
                raise RuntimeError(
                    f"Unexpected poll state {poll} for req {req.rid} in move_bootstrapped"
                )

        move(bootstrapped_reqs, dst)
        if blocked_reqs:
            self.scheduler.late_bind_signal(blocked_reqs, "blocked")

        return bootstrapped_reqs

    def release_memory_occupation(self):
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()


class SchedulerDisaggregationPrefillMixin:
    """
    Mixin for Scheduler to handle disaggregation prefill
    """

    # ---- PD late binding (disaggregation/late_bind.py) ----

    def late_bind_on(self: Scheduler) -> bool:
        cfg = getattr(self, "_late_bind_cfg", None)
        if cfg is None:
            disagg = get_disagg()
            on = _late_bind.enabled() and (
                disagg.optimistic_prefill_attempts > 0
                or disagg.disaggregation_decode_allocation_policy == "prefill_complete"
            )
            if _late_bind.enabled() and not on:
                logger.warning(
                    "SGLANG_PD_LATE_BIND needs --optimistic-prefill-attempts >= 1; "
                    "late binding stays off"
                )
            cfg = self._late_bind_cfg = {
                "on": on,
                "point": _late_bind.bind_point(),
                "stats": _late_bind.LateBindStats(),
                "stream": None,
            }
            if on:
                logger.info(
                    "PD prefill late binding on: bind point %s, optimistic prefill "
                    "attempts %d, parked KV sends from a side stream",
                    cfg["point"],
                    disagg.optimistic_prefill_attempts,
                )
        return cfg["on"]

    @property
    def late_bind_point(self: Scheduler) -> str:
        self.late_bind_on()
        return self._late_bind_cfg["point"]

    @property
    def late_bind_stats(self: Scheduler) -> "_late_bind.LateBindStats":
        self.late_bind_on()
        return self._late_bind_cfg["stats"]

    def late_bind_signal(self: Scheduler, reqs: List[Req], where: str) -> None:
        """Stream the bind chunk of requests that wait for their decode peer.

        The chunk releases the prefill handler's bootstrap yield, which routes
        the decode leg. Sent once per request; only while its bootstrap is
        pending. All ranks call this with the same requests.
        """
        if not reqs or not self.late_bind_on():
            return
        out = [
            req
            for req in reqs
            if req.pending_bootstrap
            and req.stream
            and not getattr(req, "late_bind_signaled", False)
            and not req.finished()
            and not is_aborted(req)
        ]
        if not out:
            return
        for req in out:
            req.late_bind_signaled = True
        self.late_bind_stats.on_signal(out, where)
        self.output_streamer.stream_output(out, False, None)

    def _late_bind_side_stream(self: Scheduler):
        cfg = self._late_bind_cfg
        if cfg["stream"] is None and torch.cuda.is_available():
            cfg["stream"] = self.device_module.Stream()
        return cfg["stream"]

    def late_bind_send_parked(self: Scheduler, req: Req, where: str) -> None:
        """Send the KV of a parked request whose bootstrap just finalized.

        With late binding the decode peer usually arrives while a later forward
        runs. The send's index reads go to a side stream so they do not queue
        behind that forward: the parked request's pages, rows and state are
        complete (its forward was synchronized) and no forward writes them.
        """
        if not self.late_bind_on():
            self.send_kv_chunk(req, last_chunk=True)
            return
        stream = self._late_bind_side_stream()
        if stream is None:
            self.send_kv_chunk(req, last_chunk=True)
        else:
            with self.device_module.stream(stream):
                self.send_kv_chunk(req, last_chunk=True)
        self.late_bind_stats.on_send(req, where, stream is not None)

    def late_bind_send_bootstrapped_parked(self: Scheduler) -> None:
        """Launch-time poll: send parked KV whose decode peer has bootstrapped.

        Runs between layer launches. It only finalizes the sender and issues
        the send; failures, retirement and releases stay with the regular poll.
        The park-time checkpoint already published the request's KV (write-back
        cache), so the second checkpoint of `handle_pending_bootstrap` is
        skipped; a write-through cache publishes only after bootstrap, so its
        requests wait for the regular poll.
        """
        if _uses_write_through_cache(self.tree_cache):
            return
        parked = [
            req
            for req in self.disagg_prefill_transfer_queue
            if req.pending_bootstrap and not is_aborted(req)
        ]
        if not parked:
            return
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in parked],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        for req, poll in zip(parked, polls):
            if poll != KVPoll.WaitingForInput or should_force_retry(req):
                continue
            if not self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req):
                continue
            self.late_bind_send_parked(req, "launch_poll")

    def maybe_prefetch_staging_for_batch(self: Scheduler, batch: ScheduleBatch) -> None:
        """Pre-send STAGING_REQ so decode allocates staging during GPU forward."""
        bootstrap_queue = self.disagg_prefill_bootstrap_queue
        kv_mgr = bootstrap_queue.kv_manager
        prefetch = getattr(kv_mgr, "_prefetch_staging_reqs", None)
        if prefetch is None:
            return
        lazy = envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
        for req in batch.reqs:
            if (
                lazy
                and req.pending_bootstrap
                and bootstrap_queue.transfer_backend == TransferBackend.NIXL
            ):
                # NIXL reserves at send time if the decode prefix arrives after forward.
                continue
            room = req.bootstrap_room
            if room is not None and room in kv_mgr.transfer_infos:
                if lazy and req.extend_end is not None:
                    upto_tokens = max(0, req.extend_end - req.disagg_decode_prefix_len)
                    prefetch(room, upto_tokens=upto_tokens)
                else:
                    prefetch(room)

    def checkpoint_disagg_prefill(self: Scheduler, req: Req) -> None:
        cache = self.tree_cache
        if req.pending_bootstrap and _uses_write_through_cache(cache):
            cache.advance_unpublished_req(req)
            req.prefix_len = req.extend_end
            return

        checkpoint_kv_cache(req, cache)

    def release_prefill_sender(
        self: Scheduler, req: Req, *, abort_sender: bool
    ) -> None:
        """Release a retiring request's KV send and its metadata buffer.
        ``abort_sender`` aborts a live sender and clears its room; a failed one
        already concluded through ``failure_exception``."""
        if abort_sender and req.disagg_kv_sender is not None:
            try:
                req.disagg_kv_sender.abort()
            except Exception:
                # Transport notification is best effort; local ownership must
                # still be released or the next idle invariant check will fail.
                logger.exception("Failed to notify KV sender of abort for %s", req.rid)
            try:
                req.disagg_kv_sender.clear()
            except Exception:
                logger.exception("Failed to clear KV sender for %s", req.rid)
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        req.pending_bootstrap = False

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def resolve_waiting_queue_bootstrap(self: Scheduler) -> None:
        """Resolve bootstrap status for waiting prefill requests before admission.

        Covers the window between leaving the bootstrap queue and being admitted
        into a running batch: aborts requests whose decode peer died, and
        finalizes optimistic requests whose bootstrap completed so they skip
        the post-forward bootstrap check.
        """
        candidates = [req for req in self.waiting_queue if not is_aborted(req)]
        if not candidates:
            return
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in candidates],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        for req, poll in zip(candidates, polls):
            if poll == KVPoll.Failed:
                self.handle_bootstrap_failure(req)
            elif (
                poll == KVPoll.WaitingForInput
                and req.pending_bootstrap
                and not should_force_retry(req)
            ):
                # Optimistic requests reserved a metadata buffer when popped, so
                # finalize cannot fail here; if it ever does, the request stays
                # pending and the post-forward check resolves it.
                self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)

    def has_bootstrapped_parked_chunk(self: Scheduler) -> bool:
        """A bootstrapped request between two chunks that got no chunk in the
        last admission pass: its extend_end stays at prefix_len."""
        req = self.chunked_req
        return (
            req is not None
            and not req.pending_bootstrap
            and not is_aborted(req)
            and req.extend_end == req.prefix_len
        )

    def has_bootstrapped_waiting_req(self: Scheduler) -> bool:
        return any(
            not req.pending_bootstrap and not is_aborted(req)
            for req in self.waiting_queue
        )

    def yield_storage_prefetch(self: Scheduler) -> None:
        """Make room for the parked storage hit of a bootstrapped request.

        A buffer-mode prefetch holds host staging and an anchor pin until its
        request is admitted. Parked hits commit in scheduler order:
        bootstrapped requests first, because they hold their decode
        reservation. While the hit of one of them cannot commit, one request
        without a reservation gives up its prefetch per call and starts the
        lookup again."""
        pipeline = self.tree_cache.buffer_pipeline
        if (
            pipeline is None
            or not pipeline.pending_hit_allocs
            or get_parallel().pp_size > 1
            or get_disagg().disaggregation_decode_allocation_policy
            == "prefill_complete"
        ):
            return
        bootstrapped = [req for req in self.waiting_queue if not req.pending_bootstrap]
        unreserved = [
            *(req for req in self.waiting_queue if req.pending_bootstrap),
            *self.disagg_prefill_bootstrap_queue.queue,
        ]
        # The two queues hold every live owner of a parked hit. A hit of another
        # handle is left over from an ended attempt: it leads the line, where
        # the next drain drops it.
        blocked = pipeline.order_parked_hits(
            [req.cache_request_handle for req in (*bootstrapped, *unreserved)]
        )
        if not any(
            req.cache_request_handle == blocked and not is_aborted(req)
            for req in bootstrapped
        ):
            return
        # The request farthest from prefill yields first.
        for req in reversed(unreserved):
            if not pipeline.holds_staging(req.cache_request_handle):
                continue
            logger.info(
                f"Req {req.rid} yields its L3 prefetch to a bootstrapped request"
            )
            self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
            req.advance_cache_request_handle()
            self._prefetch_kvcache(req)
            return

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_disagg_prefill_batch_to_run(
        self: Scheduler,
        running_batch: ScheduleBatch,
        last_batch: Optional[ScheduleBatch],
        should_retry_storage_prefetch: bool = True,
    ) -> NextBatchPlan:
        self.process_pending_chunked_abort()
        self._process_hicache_events(
            should_retry_storage_prefetch=should_retry_storage_prefetch
        )
        if self.enable_hicache_storage:
            self.yield_storage_prefetch()

        # HACK (byronhsu): reset the batch_is_full flag because we never enter update_running_batch which resets it
        # Otherwise, it hangs under high concurrency
        running_batch.batch_is_full = False

        self.resolve_waiting_queue_bootstrap()

        # Skip repeated chunk processing while polling a pending batch.
        if last_batch is None or not last_batch.prefill_chunk_processed:
            self.process_prefill_chunk(
                last_batch=last_batch, running_batch=running_batch
            )
            if last_batch is not None:
                last_batch.prefill_chunk_processed = True

        prefill_plan = self.get_new_batch_prefill(running_batch)
        batch = prefill_plan.batch_to_run
        running_batch = prefill_plan.running_batch
        batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)

        if batch:
            set_schedule_time_batch(batch)

        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    @torch.no_grad()
    def event_loop_normal_disagg_prefill(self: Scheduler) -> None:
        """A normal scheduler loop for prefill worker in disaggregation mode.

        While a forward runs, finished KV transfers are retired (see
        `_retire_transfers_during_forward`), so a request's output finishes as
        soon as its KV reaches the decode side rather than after the next forward.
        """
        forward_done_status = torch.empty(1, dtype=torch.int32, device="cpu")
        self.layer_transfer_polls_active = False
        num_poll_layers = self._install_layer_transfer_polls()
        logger.info(
            "PD prefill regular loop: finished KV transfers retire while a "
            "forward runs (disagg prefill wait-poll; layer polls at %d layers)",
            num_poll_layers,
        )
        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue
            self.disagg_prefill_bootstrap_queue.move_bootstrapped(self.waiting_queue)

            # Get the next batch to run
            plan = self.get_next_disagg_prefill_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            batch = self.ngram_embedding_manager.prepare_for_forward(
                batch, chunked_req=self.chunked_req
            )
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                if self.enable_staging:
                    self.maybe_prefetch_staging_for_batch(batch)
                # The queue is identical on a shard's ranks: all of them poll at
                # the same layers or none does.
                self.layer_transfer_polls_active = bool(
                    self.disagg_prefill_transfer_queue
                )
                try:
                    result = self.run_batch(batch)
                finally:
                    self.layer_transfer_polls_active = False
                if self.late_bind_on() and self.late_bind_point == "launch":
                    # The last forward of these requests is launched: bind
                    # now, so the handshake overlaps its GPU tail.
                    self.late_bind_signal(
                        [r for r in batch.reqs if r is not batch.chunked_req],
                        "launch",
                    )
                self._retire_transfers_during_forward(result, forward_done_status)
                self.process_batch_result(batch, result)
            else:
                self._sched_idled = True
                self.on_idle()

            self.process_disagg_prefill_transfer_queue()
            if self.late_bind_on():
                self.late_bind_stats.maybe_log(
                    parked=sum(
                        1 for r in self.disagg_prefill_transfer_queue if r.pending_bootstrap
                    ),
                    log=get_parallel().attn_tp_rank == 0,
                )

            # Update last_batch
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def _install_layer_transfer_polls(self: Scheduler) -> int:
        """Register the launch-time transfer polls on every Nth decoder layer.

        Returns the number of layers that poll (0 when the model exposes no
        decoder layer list).
        """
        if getattr(self, "_layer_transfer_poll_handles", None) is not None:
            return len(self._layer_transfer_poll_handles)
        self._layer_transfer_poll_handles = []
        try:
            model = self.tp_worker.model_runner.model
        except AttributeError:
            return 0
        layers = None
        # A causal LM keeps its decoder stack at `model.layers`; a multimodal
        # wrapper at `language_model.model.layers`.
        for owner in (model, getattr(model, "language_model", None)):
            layers = getattr(getattr(owner, "model", None), "layers", None)
            if isinstance(layers, torch.nn.ModuleList):
                break
        else:
            return 0
        stride = PREFILL_TRANSFER_POLL_LAYER_STRIDE
        for index, layer in enumerate(layers):
            if index % stride == stride - 1:
                self._layer_transfer_poll_handles.append(
                    layer.register_forward_pre_hook(self._poll_transfers_at_layer)
                )
        return len(self._layer_transfer_poll_handles)

    def _poll_transfers_at_layer(self: Scheduler, module, args) -> None:
        """Forward pre-hook: stream outputs whose KV transfer has concluded."""
        if not self.layer_transfer_polls_active:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        self.stream_transferred_outputs()
        if self.late_bind_on():
            self.late_bind_send_bootstrapped_parked()

    def stream_transferred_outputs(self: Scheduler) -> List[Req]:
        """Finish and stream requests whose transfer has succeeded on every rank.

        Called while a forward is being launched, so it changes no memory state:
        the request keeps its pages, metadata buffer and queue slot until the
        regular poll after the forward retires it (and skips its output then).
        A collective over the shard, like `process_disagg_prefill_transfer_queue`.
        """
        queue = list(self.disagg_prefill_transfer_queue)
        if not queue:
            return []
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        done = [
            req
            for req, poll in zip(queue, polls)
            if poll == KVPoll.Success
            and not req.pending_bootstrap
            and not getattr(req, "disagg_output_streamed", False)
            and not isinstance(req.finished_reason, FINISH_ABORT)
            # These attach per-request outputs at retirement.
            and not req.return_logprob
            and not req.return_routed_experts
            # The regular poll finishes a prefill-answered request from its sample.
            and not answered_by_prefill(
                req,
                disaggregation_mode=self.disaggregation_mode,
                transfer_backend=self.transfer_backend,
            )
        ]
        if not done:
            return []
        for req in done:
            req.finish_outside_step(FINISH_LENGTH(length=0))
            req.time_stats.set_prefill_kv_transfer_finish_time()
            req.time_stats.set_completion_time()
            req.disagg_output_streamed = True
        # The send fills a missing finished_len; the release after the forward
        # must see the value from before it (as in `stream_then_release`).
        lens_before = [req.finished_len for req in done]
        try:
            self.output_streamer.stream_output(done, False, None)
        finally:
            for req, finished_len in zip(done, lens_before):
                req.finished_len = finished_len
        return done

    def _forward_done_event(self: Scheduler, result: GenerationBatchResult):
        """The event that `process_batch_result` waits on, or one marking the forward.

        Returns None when the result is not submitted yet (delayed sampling).
        """
        if result.delay_sample_func is not None:
            return None
        if result.copy_done is not None:
            return result.copy_done
        # Nothing to copy yet: the forward is the work the result processing
        # waits for. The event only paces the polls below; the result
        # processing keeps its own synchronization.
        event = self.device_module.Event()
        event.record()
        return event

    def _retire_transfers_during_forward(
        self: Scheduler,
        result: GenerationBatchResult,
        forward_done_status: torch.Tensor,
    ) -> None:
        """Poll in-flight KV transfers until the launched forward finishes.

        The regular loop otherwise polls once per step, after the blocking result
        processing. A transfer that completes early in a long forward (a prefill
        chunk takes hundreds of milliseconds) was retired only after it, which
        delays the request's finished output, and with it the client stream that
        waits for both the prefill and the decode response, by up to one forward.

        Every pass first reduces the forward's readiness over the shard, so all
        ranks run the same transfer polls (collectives) and leave together, as
        in the overlap loop's result wait. The transfer queue is identical on a
        shard's ranks, and a request is retired only once its poll reduces to
        Success on all of them, as after the forward.
        """
        if not self.disagg_prefill_transfer_queue:
            return
        event = self._forward_done_event(result)
        if event is None:
            return
        while self.disagg_prefill_transfer_queue:
            local_state = 2 if event.query() else 1
            if (
                self._reduce_result_wait_state(local_state, forward_done_status)
                == 2
            ):
                return
            self.process_disagg_prefill_transfer_queue()
            time.sleep(PREFILL_TRANSFER_POLL_INTERVAL_S)

    def _supports_result_wait_polling(self: Scheduler) -> bool:
        """Whether the overlap loop can wait for a result without blocking.

        The wait runs only collectives within one attention-DP shard, so shards may
        leave it on different passes; attention CP peers sit outside the shard.
        """
        parallel = get_parallel()
        return (
            parallel.attn_cp_size == 1
            and self.spec_algorithm.is_none()
            and self.is_generation
            and self.dllm_config is None
        )

    def _is_continuous_input_polling_enabled(self: Scheduler) -> bool:
        """Check support once on entry to the prefill overlap loop."""
        if not envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.get():
            return False
        enabled = self._supports_result_wait_polling()
        # Intake and batch creation run TP-wide collectives on per-shard arrivals.
        enabled &= get_parallel().attn_dp_size == 1
        if not enabled:
            logger.warning(
                "Continuous prefill input polling requires attention DP=CP=1 and "
                "non-speculative autoregressive generation; using the regular overlap loop."
            )
        return enabled

    def _is_hicache_wait_polling_enabled(self: Scheduler) -> bool:
        """Check support once on entry to the prefill overlap loop."""
        if not envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING.get():
            return False
        enabled = self._supports_result_wait_polling()
        if not enabled:
            logger.warning(
                "Polling HiCache while a forward result is pending requires "
                "attention CP=1 and non-speculative autoregressive generation; "
                "HiCache events drain between forwards."
            )
        return enabled

    def _war_barrier_is_coarse(self: Scheduler) -> bool:
        # Same condition as Scheduler._apply_war_barrier's whole-forward fallback.
        if not self._war_barrier_enabled:
            return False
        ev = self.model_worker.last_shared_read_runner.shared_read_done_event
        return ev is None or envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get()

    def _yield_gil_if_needed(self: Scheduler) -> None:
        if self.dp_tp_group.world_size == 1:
            # No collective parks this thread at shard size 1. A bounded sleep lets
            # bootstrap, transfer and cache workers reacquire the GIL.
            time.sleep(PREFILL_INPUT_POLL_INTERVAL_S)

    @torch.no_grad()
    def event_loop_overlap_disagg_prefill(self: Scheduler) -> None:
        """Run intake while pending copies finish, keeping at most two forwards.

        A deferred pause stops preparation until the current result wait finishes.
        Shutdown stops new launches; a wait finishes through the blocking handler.
        After a failed preparation, only new input or bootstrap arrivals retry
        during the wait; other readiness is checked after a result finishes.
        """
        self.enable_continuous_input_polling = (
            self._is_continuous_input_polling_enabled()
        )
        poll_hicache_while_waiting = self._is_hicache_wait_polling_enabled()
        self.result_queue = deque()
        batch_result_completion_status = torch.empty(1, dtype=torch.int32, device="cpu")
        # True when intake repeats while the oldest batch result is unfinished.
        waiting_for_batch_result = False
        # Avoid retrying failed batch preparation after every copy poll.
        skip_batch_creation = False
        # Keep the newer forward's sampling context across unfinished-result passes.
        batch = None
        batch_result = None
        war_barrier_pending = False
        # Process a complete older result before the next launch.
        early_result = self._early_result_enabled(
            continuous_input_polling=self.enable_continuous_input_polling,
            poll_transfers_while_waiting=False,
            poll_hicache_while_waiting=poll_hicache_while_waiting,
        )
        # The loop retires finished transfers while a result is pending, except
        # under the early result, which sends a finished result's KV before the
        # next launch instead and keeps two forwards in flight.
        poll_transfers_while_waiting = not early_result
        early_stats = _early_result.EarlyResultStats(
            enabled=_early_result.STATS_ENABLED,
            reorder=early_result,
            rank_tag=f" [DP{get_parallel().attn_dp_rank} TP{get_parallel().tp_rank}]",
        )
        # Polling with the stock order: the check is skipped (it would need a
        # shard collective outside the existing wait protocol).
        early_check = early_result or (
            early_stats.enabled
            and not (
                self.enable_continuous_input_polling
                or poll_transfers_while_waiting
                or poll_hicache_while_waiting
            )
        )

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()
            processed_early = False

            # A result wait takes new work only with continuous input polling.
            should_ingest_requests = (
                not waiting_for_batch_result or self.enable_continuous_input_polling
            )
            # Stop dispatching at pause requests while waiting for a batch result.
            received_inputs = should_ingest_requests and self.ingest_requests(
                stop_at_pause=waiting_for_batch_result
            )
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                self._yield_gil_if_needed()
                continue
            bootstrapped_reqs = (
                self.disagg_prefill_bootstrap_queue.move_bootstrapped(
                    self.waiting_queue
                )
                if should_ingest_requests
                else []
            )
            # Resume batch creation on completion, new/ready requests, or an idle step.
            if not waiting_for_batch_result or received_inputs or bootstrapped_reqs:
                skip_batch_creation = False

            # Keep at most two batches in flight. On shutdown, launch nothing new
            # except the one selection whose MLP-sync gather carries this rank's
            # ShutdownReq to the other attention-DP ranks.
            if (
                should_ingest_requests
                and len(self.result_queue) < 2
                and (
                    not self.gracefully_exit
                    or self.dp_attn_adapter.shutdown_vote_pending()
                )
                and self.pause_state.may_launch()
                and not skip_batch_creation
            ):
                # Get the next batch to run
                plan = self.get_next_disagg_prefill_batch_to_run(
                    running_batch=self.running_batch,
                    last_batch=self.last_batch,
                    # Storage retry deadlines count scheduling steps, not copy polls.
                    should_retry_storage_prefetch=not waiting_for_batch_result,
                )
                self.running_batch = plan.running_batch
                batch = plan.batch_to_run
                batch = self.ngram_embedding_manager.prepare_for_forward(
                    batch, chunked_req=self.chunked_req
                )
                self.cur_batch_for_debug = batch
                # Skip batch creation next round to avoid repeated preparation failures.
                skip_batch_creation = batch is None

                # Launch the current batch
                if batch:
                    if self.enable_staging:
                        self.maybe_prefetch_staging_for_batch(batch)
                    processed_early = early_check and self._process_ready_result_early(
                        batch,
                        batch_result_completion_status,
                        early_stats,
                        reorder=early_result,
                    )
                    early_stats.run_begin()
                    batch_result = self.run_batch(batch)
                    early_stats.run_end()
                    if processed_early:
                        # Submit the backups queued by that processing where the
                        # stock order does: after the launch, so their copies are
                        # fenced behind this forward as before.
                        self.tree_cache.flush_pending_backups()
                    if early_result or self._war_barrier_is_coarse():
                        # Defer the barrier past result processing: it and the
                        # transfer queue mutate no request in this forward (a
                        # continuing chunked one is only read). The early result send defers
                        # the per-shared-read barrier too, so a send's host-index
                        # copy never queues behind this forward.
                        war_barrier_pending = True
                    else:
                        self._apply_war_barrier()
                    self.result_queue.append((batch.copy(), batch_result))
                else:
                    batch_result = None
                    processed_early = False

            if self.last_batch:
                # L3 I/O (fenced on forward_stream) also makes the wait poll, so
                # prefetch completions and write acks land during the forward.
                pump_hicache = (
                    poll_hicache_while_waiting
                    and self.enable_hierarchical_cache
                    and self.enable_hicache_storage
                    and isinstance(self.tree_cache, UnifiedRadixCache)
                )
                # Poll until the oldest result is ready on all shard ranks while there
                # is input to take, a transfer to retire or L3 I/O; otherwise block.
                if (
                    self.enable_continuous_input_polling
                    or pump_hicache
                    or (poll_transfers_while_waiting and self.disagg_prefill_transfer_queue)
                ):
                    oldest_batch_result = self.result_queue[0][1]
                    if (
                        not self.gracefully_exit
                        and not self.is_disagg_prefill_batch_result_ready(
                            oldest_batch_result, batch_result_completion_status
                        )
                    ):
                        waiting_for_batch_result = True
                        self.process_disagg_prefill_transfer_queue()
                        if war_barrier_pending:
                            self._apply_war_barrier()
                            war_barrier_pending = False
                        if pump_hicache:
                            self._process_hicache_events(
                                should_retry_storage_prefetch=False
                            )
                        self._yield_gil_if_needed()
                        continue
                if not processed_early:
                    # Process the oldest batch result.
                    oldest_batch, oldest_batch_result = self.result_queue.popleft()
                    t_pbr = time.perf_counter()
                    self.process_batch_result(oldest_batch, oldest_batch_result)
                    if early_check:
                        early_stats.note_process(
                            False, (time.perf_counter() - t_pbr) * 1e3, t_pbr
                        )
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            self.process_disagg_prefill_transfer_queue()

            if war_barrier_pending:
                self._apply_war_barrier()
                war_barrier_pending = False

            # Run sample of the current batch
            # It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.
            self.launch_batch_sample_if_needed(batch_result, batch)

            # Update last_batch and scheduler status
            self._sched_idled = batch is None
            self.last_batch = batch
            waiting_for_batch_result = False
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def _early_result_enabled(
        self: Scheduler,
        *,
        continuous_input_polling: bool,
        poll_transfers_while_waiting: bool,
        poll_hicache_while_waiting: bool,
    ) -> bool:
        """Whether to process a complete result before the next launch.

        Only in the plain overlap loop: the wait-polling modes have their own
        readiness protocol. The decision is shared by the attention-DP shard;
        attention-CP peers sit outside it, so CP must be 1.
        """
        if not _early_result.ENABLED:
            return False
        reasons = []
        if (
            continuous_input_polling
            or poll_transfers_while_waiting
            or poll_hicache_while_waiting
        ):
            reasons.append("a result-wait polling mode is on")
        if get_parallel().attn_cp_size != 1:
            reasons.append("attention CP > 1")
        if not self.is_generation or self.dllm_config is not None:
            reasons.append("not autoregressive generation")
        if reasons:
            logger.warning(
                "early prefill result processing disabled: %s",
                "; ".join(reasons),
            )
            return False
        logger.info(
            "early prefill result processing on: a complete result is "
            "processed (and its KV sent) before the next forward launch"
        )
        return True

    def _process_ready_result_early(
        self: Scheduler,
        next_batch: ScheduleBatch,
        status_buf: torch.Tensor,
        stats: "_early_result.EarlyResultStats",
        *,
        reorder: bool,
    ) -> bool:
        """Process the oldest result now if its forward is complete on every
        rank of the attention-DP shard. Never waits for the GPU.

        ``next_batch`` is selected but not launched yet. Result processing reads
        ``Req.inflight_steps`` (a chunked request whose final chunk is in the
        next batch has left the chunked slot and is told apart from a yielded
        one by its step in flight), and launch is what counts that step. It is
        counted here for the duration of the processing, so the result sees the
        request state of the stock order, where the next batch is launched first.
        """
        if not self.last_batch or not self.result_queue:
            return False
        oldest_batch, oldest_result = self.result_queue[0]
        state = _early_result.local_result_state(oldest_result)
        ready_local = state == 2
        if not reorder:
            # Stats only (stock order): no collective, no action.
            stats.note_check(ready_local, ready_local)
            return False
        if self.dp_tp_group.world_size > 1:
            status_buf.fill_(state)
            torch.distributed.all_reduce(
                status_buf,
                op=torch.distributed.ReduceOp.MIN,
                group=self.dp_tp_cpu_group,
            )
            state = int(status_buf.item())
        ready = state == 2
        stats.note_check(ready_local, ready)
        if not ready:
            return False
        self.result_queue.popleft()
        t_pbr = time.perf_counter()
        pending = tuple(next_batch.reqs)
        for req in pending:
            req.inflight_steps += 1
        try:
            self.process_batch_result(oldest_batch, oldest_result, flush_backups=False)
        finally:
            for req in pending:
                req.inflight_steps -= 1
        stats.note_process(True, (time.perf_counter() - t_pbr) * 1e3, t_pbr)
        return True

    def is_disagg_prefill_batch_result_ready(
        self: Scheduler,
        batch_result: GenerationBatchResult,
        batch_result_completion_status: torch.Tensor,
    ) -> bool:
        # 0: sampling/copy has not been submitted, so polling cannot make progress.
        state = 0
        if (
            batch_result.copy_done is not None
            and batch_result.delay_sample_func is None
        ):
            # 1: copy unfinished; 2: copy finished locally.
            state = 2 if batch_result.copy_done.query() else 1
        state = self._reduce_result_wait_state(state, batch_result_completion_status)
        if state == 0:
            # Every rank must submit delayed sampling before entering this wait.
            raise RuntimeError("Prefill result copy must be submitted before polling")
        return state == 2

    def _reduce_result_wait_state(
        self: Scheduler, state: int, status: torch.Tensor
    ) -> int:
        """The minimum of a result wait's local state over every rank that polls with it."""
        if self.dp_tp_group.world_size > 1:
            status.fill_(state)
            torch.distributed.all_reduce(
                status,
                op=torch.distributed.ReduceOp.MIN,
                group=self.dp_tp_cpu_group,
            )
            state = status.item()
        parallel = get_parallel()
        if parallel.attn_dp_enabled and parallel.attn_cp_size > 1:
            # The wait's transfer poll also reduces over attention-CP peers, which
            # sit outside dp_tp_group under attention DP: they leave on one pass too.
            (state,) = all_reduce_flags(
                [state], self.attn_cp_cpu_group, torch.distributed.ReduceOp.MIN
            )
        return state

    def process_batch_result_disagg_prefill(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        """
        Transfer kv for prefill completed requests and add it into disagg_prefill_transfer_queue
        Adapted from process_batch_result_prefill
        """
        (
            logits_output,
            next_token_ids,
            extend_input_len_per_req,
            extend_logprob_start_len_per_req,
            copy_done,
        ) = (
            result.logits_output,
            result.next_token_ids,
            result.extend_input_len_per_req,
            result.extend_logprob_start_len_per_req,
            result.copy_done,
        )

        if copy_done is not None:
            copy_done.synchronize()
        auxiliary_output_starts = (
            self.batch_result_processor.snapshot_auxiliary_output_starts(batch, result)
        )
        auxiliary_output = result.auxiliary_host_output
        if result.routed_experts_output is not None:
            result.routed_experts_output.finalize()
            result.routed_experts_output = None
        if result.indexer_topk_output is not None:
            result.indexer_topk_output.finalize()
            result.indexer_topk_output = None
        if (record := result.kv_weight_version_record) is not None:
            record.finalize(tracker=self.kv_weight_version_tracker)
            result.kv_weight_version_record = None

        logprob_pt = 0
        aborted_reqs: List[Req] = []
        parked_reqs: List[Req] = []
        assert batch.spec_info is result.next_draft_input
        draft_input = result.next_draft_input
        draft_hidden_states_cpu = None
        draft_dsa_topk_indices_cpu = None
        if self.spec_algorithm.is_eagle() and draft_input is not None:
            draft_hidden_states_cpu = draft_input.hidden_states.to(
                "cpu", non_blocking=False
            )
            if batch.spec_info.dsa_topk_indices is not None:
                draft_dsa_topk_indices_cpu = batch.spec_info.dsa_topk_indices.to(
                    "cpu", non_blocking=False
                )
        # Transfer kv for prefill completed requests and add it into disagg_prefill_transfer_queue
        next_token_ids = result.next_token_ids.tolist()
        self.batch_result_processor.move_logprobs_to_cpu(
            batch=batch,
            logits_output=logits_output,
        )
        if logits_output is not None and logits_output.sampling_mask_output is not None:
            self.batch_result_processor.materialize_sampling_mask_output(
                batch.reqs, logits_output
            )

        def advance_logprob_pt(i: int, req: Req) -> None:
            nonlocal logprob_pt
            if not req.return_logprob or extend_input_len_per_req is None:
                return
            extend_logprob_start_len = extend_logprob_start_len_per_req[i]
            extend_input_len = extend_input_len_per_req[i]
            if extend_logprob_start_len < extend_input_len:
                logprob_pt += extend_input_len - extend_logprob_start_len

        for i, (req, next_token_id) in enumerate(
            zip(batch.reqs, next_token_ids, strict=True)
        ):
            if req is not batch.chunked_req:
                req.time_stats.set_prefill_finished_time()

                # Its KV never landed: abort instead of sending it to decode.
                if req.discard_output_reason is not None:
                    req.request_finish(req.discard_output_reason)
                if is_aborted(req):
                    if self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
                    advance_logprob_pt(i, req)
                    continue

                # Test hook: exercise the release/requeue retry path.
                if req.pending_bootstrap and should_force_retry(req):
                    self.optimistic_release_and_requeue(req)
                    advance_logprob_pt(i, req)
                    continue

                sampling_mask_finish_reason = None
                if req.return_sampling_mask:
                    assert logits_output is not None
                    statuses = logits_output.next_token_sampling_mask_status
                    status = None if statuses is None else statuses[i]
                    sampling_mask_finish_reason = (
                        self.batch_result_processor.get_sampling_mask_finish_reason(
                            status=status
                        )
                    )
                if sampling_mask_finish_reason is not None:
                    req.request_finish(sampling_mask_finish_reason)
                    req.time_stats.trace_ctx.abort(
                        abort_info={"reason": sampling_mask_finish_reason.message}
                    )
                    if self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
                    advance_logprob_pt(i, req)
                    continue

                req.output_ids.append(next_token_id)
                if req.grammar is not None:
                    try:
                        req.grammar.accept_token(next_token_id)
                    except ValueError as e:
                        error_message = f"Grammar accept_token failed for req {req.rid} with token {next_token_id}: {e}"
                        prepare_abort(
                            req,
                            error_message,
                            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                    req.grammar.finished = req.finished()
                    if is_aborted(req):
                        if self._retire_aborted_prefill_result(req):
                            req.time_stats.set_completion_time()
                            aborted_reqs.append(req)
                        advance_logprob_pt(i, req)
                        continue

                self.batch_result_processor._maybe_collect_customized_info(
                    i, req, logits_output
                )
                self.checkpoint_disagg_prefill(req)
                move(
                    [req],
                    self.disagg_prefill_transfer_queue,
                )
                if self.spec_algorithm.is_eagle() and draft_input is not None:
                    req.output_topk_p = draft_input.topk_p[i]
                    req.output_topk_index = draft_input.topk_index[i]
                    req.hidden_states_tensor = draft_hidden_states_cpu[i].clone()
                    if draft_dsa_topk_indices_cpu is not None:
                        req.output_dsa_topk_indices = draft_dsa_topk_indices_cpu[
                            i
                        ].clone()
                    else:
                        req.output_dsa_topk_indices = None
                else:
                    req.hidden_states_tensor = None
                    req.output_dsa_topk_indices = None
                if req.return_logprob:
                    assert extend_logprob_start_len_per_req is not None
                    assert extend_input_len_per_req is not None
                    extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                    extend_input_len = extend_input_len_per_req[i]
                    num_input_logprobs = extend_input_len - extend_logprob_start_len
                    self.batch_result_processor.logprob_result_processor.add_logprob_return_values(
                        i,
                        req,
                        logprob_pt,
                        next_token_ids,
                        num_input_logprobs,
                        logits_output,
                    )
                    logprob_pt += num_input_logprobs
                if req.return_sampling_mask:
                    self.batch_result_processor.add_sampling_mask_return_values(
                        i, req, logits_output
                    )
                if (
                    get_disagg().disaggregation_decode_allocation_policy
                    == "prefill_complete"
                ):
                    req.disagg_kv_sender.mark_prefill_complete()
                if not req.pending_bootstrap:
                    self.send_kv_chunk(req, last_chunk=True)
                elif self.late_bind_on():
                    self.late_bind_stats.on_park(req)
                    parked_reqs.append(req)
                req.time_stats.set_prefill_transfer_queue_entry_time()

            else:
                # being chunked reqs' prefill is not finished
                # Still chunking while it holds the chunked slot or has another
                # step in flight; otherwise it yielded, and this was its last step.
                still_chunking = self.chunked_req is req or req.inflight_steps > 1
                # Abort is terminal. Do not requeue an aborted optimistic
                # request merely because bootstrap is still pending.
                if is_aborted(req):
                    if not still_chunking and self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
                    advance_logprob_pt(i, req)
                    req.time_stats.set_last_chunked_prefill_finish_time()
                    continue

                # Only a yield leaves the chunked slot before the final chunk; the
                # yield is not undone by a bootstrap that completes meanwhile.
                if not still_chunking:
                    self.optimistic_release_and_requeue(req)
                    advance_logprob_pt(i, req)
                    req.time_stats.set_last_chunked_prefill_finish_time()
                    continue

                if req.return_logprob:
                    extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                    extend_input_len = extend_input_len_per_req[i]
                    if extend_logprob_start_len < extend_input_len:
                        num_input_logprobs = extend_input_len - extend_logprob_start_len
                        self.batch_result_processor.logprob_result_processor.add_input_logprob_return_values(
                            i,
                            req,
                            logits_output,
                            logprob_pt,
                            num_input_logprobs,
                            last_prefill_chunk=False,
                        )
                        logprob_pt += num_input_logprobs

                # In non-overlap-mode, KV is sent in process_prefill_chunk
                # Only send when req's sender is initialized
                if self.enable_overlap and not req.pending_bootstrap:
                    assert req.metadata_buffer_index >= 0, (
                        f"Req {req.rid} does not have metadata buffer allocated"
                    )
                    self.send_kv_chunk(req, last_chunk=False, end_idx=req.tmp_end_idx)
                req.time_stats.set_last_chunked_prefill_finish_time()

        if auxiliary_output is not None:
            self.batch_result_processor.consume_auxiliary_output(
                batch,
                auxiliary_output,
                auxiliary_output_starts,
            )

        if aborted_reqs:
            self.output_streamer.stream_output(
                aborted_reqs,
                any(req.return_logprob for req in aborted_reqs),
            )
        if parked_reqs:
            # Prefill done, decode peer not chosen yet: bind now.
            self.late_bind_signal(parked_reqs, "complete")

        can_run_cuda_graph = result.can_run_cuda_graph
        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )
        self.maybe_send_health_check_signal()

    def _abort_prefill_transfer(self: Scheduler, recv_req: AbortReq) -> None:
        for req in self.disagg_prefill_transfer_queue:
            if recv_req.matches(req.rid):
                logger.debug(f"Abort transfer queue request. {req.rid=}")
                if hasattr(req.disagg_kv_sender, "abort"):
                    req.disagg_kv_sender.abort()

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    @rank_consensus(same_results=["[req.rid for req in result]"])
    def process_disagg_prefill_transfer_queue(self: Scheduler) -> List[Req]:
        """
        Poll the requests in the middle of transfer. If done, return the request.
        """
        if len(self.disagg_prefill_transfer_queue) == 0:
            return []

        done_reqs = []
        # Concluded transfers' releases, run after their outputs are sent.
        release_ops: List[Callable[[], None]] = []

        parallel = get_parallel()
        # The polls are reduced across ranks in this order.
        transfer_queue = list(self.disagg_prefill_transfer_queue)
        if parallel.pp_size > 1:
            # Parked requests resolve on the bootstrap consensus poll instead
            # (move_bootstrapped_and_resolve_parked_pp): none has started
            # sending, so a failure on any stage fails them at once. Every
            # stage parks and finalizes the same requests on that poll.
            transfer_queue = [
                req for req in transfer_queue if not req.pending_bootstrap
            ]
            if not transfer_queue:
                return []
        senders = [req.disagg_kv_sender for req in transfer_queue]
        if parallel.pp_size > 1:
            # PP0 decides from every stage's status and forwards the decision,
            # so every stage releases the same requests the same way.
            polls = poll_and_all_reduce_prefill_pp(
                senders,
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
                self.pp_group,
                parallel.pp_rank,
                parallel.pp_size,
                self.pp_transfer_poll_send_window,
                P2PTag.DISAGG_TRANSFER_PP_SYNC,
                release=True,
            )
            if parallel.pp_rank > 0:
                for sender, poll in zip(senders, polls):
                    if poll in (KVPoll.Success, KVPoll.Failed):
                        # Only for the sender's conclusion side effects (trace
                        # end, transfer latency); PP0 made the decision.
                        sender.poll()
        else:
            polls = poll_and_all_reduce_attn_cp_tp_group(
                senders,
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
            )

        # Check .poll() for the reqs in disagg_prefill_transfer_queue. If Success, respond to the client and remove it from the queue
        for req, poll in zip(transfer_queue, polls):
            if req.pending_bootstrap:
                # Parked: prefill finished before bootstrap completed.
                if self.handle_pending_bootstrap(req, poll):
                    self.late_bind_send_parked(req, "loop")
                elif (
                    poll == KVPoll.Bootstrapping
                    and get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.req_to_token_pool.available_size() == 0
                    and (
                        self.waiting_queue
                        or (
                            self.disagg_prefill_bootstrap_queue.queue
                            and self.req_to_metadata_buffer_idx_allocator.available_size()
                            == 0
                        )
                    )
                ):
                    # Decode may have admitted different requests. Yield one
                    # slot so they can prefill, including peers still waiting
                    # for a metadata buffer in the bootstrap queue.
                    # It also serves a refused admission pass: no second yield.
                    self.prefill_admission_no_token = False
                    self.optimistic_release_and_requeue(req)
                elif (
                    poll == KVPoll.Bootstrapping
                    and get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.prefill_admission_no_token
                ):
                    # Admission refused a request for lack of KV. A bootstrapped
                    # one holds its decode reservation while parked KV keeps it
                    # out: one parked request yields per refused pass.
                    self.prefill_admission_no_token = False
                    if (
                        self.has_bootstrapped_waiting_req()
                        or self.has_bootstrapped_parked_chunk()
                    ):
                        self.optimistic_release_and_requeue(req)
                continue

            if poll in [KVPoll.WaitingForInput, KVPoll.Transferring]:
                # todo: set Transferring correctly in backend
                pass
            elif poll == KVPoll.Success:  # transfer done
                if not getattr(req, "disagg_output_streamed", False):
                    if req.return_routed_experts:
                        self.batch_result_processor._maybe_collect_routed_experts(
                            req
                        )
                    if not isinstance(req.finished_reason, FINISH_ABORT):
                        if answered_by_prefill(
                            req,
                            disaggregation_mode=self.disaggregation_mode,
                            transfer_backend=self.transfer_backend,
                        ):
                            # This output is the whole response, not a handoff.
                            req.update_finish_state()
                            assert req.finished(), f"{req.rid=} sampled no final token"
                        else:
                            req.finish_outside_step(FINISH_LENGTH(length=0))
                    req.time_stats.set_prefill_kv_transfer_finish_time()
                release_ops.append(partial(self._release_transferred_req, req))
                done_reqs.append(req)
            elif poll == KVPoll.Failed:
                self.handle_inflight_transfer_failure(req)
                release_ops.append(
                    partial(self.request_retirer.release, req, checkpoint=False)
                )
                done_reqs.append(req)
            else:
                raise RuntimeError(
                    f"Unexpected poll state {poll} for req {req.rid} in transfer queue"
                )

        for req in done_reqs:
            if not getattr(req, "disagg_output_streamed", False):
                req.time_stats.set_completion_time()

        for req in done_reqs:
            if isinstance(req.finished_reason, FINISH_ABORT):
                continue
            if req.bootstrap_host == FAKE_BOOTSTRAP_HOST:
                continue
            kv_mgr = getattr(req.disagg_kv_sender, "kv_mgr", None)
            if kv_mgr and getattr(kv_mgr, "is_dummy_cp_rank", False):
                continue
            metrics = req.time_stats.compute_and_observe_kv_transfer_metrics(
                req.disagg_kv_sender.get_transfer_metric()
            )
            if metrics:
                # Update last-value for REST API
                if "latency_ms" in metrics:
                    self.metrics_reporter.kv_transfer_latency_ms = metrics["latency_ms"]
                if "speed_gb_s" in metrics:
                    self.metrics_reporter.kv_transfer_speed_gb_s = metrics["speed_gb_s"]

        # Stream requests which have finished transfer, except those whose
        # output a launch-time poll already streamed.
        to_stream = [
            req
            for req in done_reqs
            if not getattr(req, "disagg_output_streamed", False)
        ]
        stream_then_release(
            stream=lambda: (
                self.output_streamer.stream_output(
                    to_stream,
                    any(req.return_logprob for req in to_stream),
                    None,
                )
                if to_stream
                else None
            ),
            reqs=done_reqs,
            release_ops=release_ops,
        )
        for req in done_reqs:
            req: Req

            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )
            self._release_mm_inputs(req)

        return done_reqs

    def _release_transferred_req(self: Scheduler, req: Req) -> None:
        self.request_retirer.release(req, checkpoint=True)
        # FIXME: clean up req's data in transfer engine
        req.disagg_kv_sender.clear()

    def handle_inflight_transfer_failure(
        self: Scheduler, req: Req
    ) -> Optional[Exception]:
        """Conclude an inflight request whose KV transfer failed; the caller
        releases it."""
        error_message = (
            f"Prefill transfer failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=}"
        )
        exc: Optional[Exception] = None
        try:
            req.disagg_kv_sender.failure_exception()
        except Exception as e:
            exc = e
            error_message += f" with exception {e}"
        # Mute error message for propagated exceptions to avoid duplicate logging
        if getattr(exc, "is_from_another_rank", False):
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        if not isinstance(req.finished_reason, FINISH_ABORT):
            prepare_abort(
                req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
            )
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_transfer_failed_reqs()
        return exc

    def _retire_aborted_prefill_result(self: Scheduler, req: Req) -> bool:
        """Release an aborted request when its last prefill result is safe."""
        owns_resources = (
            req.kv.holds_kv or req.kv.holds_mamba or req.metadata_buffer_index >= 0
        )
        if not owns_resources:
            # A bootstrap failure or earlier abort already retired it.
            return False

        if req.to_finish is not None and not req.finished():
            req.update_finish_state()
        self.release_prefill_sender(req, abort_sender=True)
        self.request_retirer.release(req, checkpoint=False)
        return True

    def handle_bootstrap_failure(self: Scheduler, req: Req) -> None:
        error_message = (
            f"Prefill bootstrap failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=}"
        )
        is_propagated = False
        try:
            req.disagg_kv_sender.failure_exception()
        except Exception as e:
            error_message += f" with exception {e}"
            is_propagated = getattr(e, "is_from_another_rank", False)
        # Mute error message for propagated exceptions to avoid duplicate logging
        if is_propagated:
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        prepare_abort(req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
        self.release_prefill_sender(req, abort_sender=False)
        self.request_retirer.release(req, checkpoint=False)
        self.output_streamer.stream_output([req], req.return_logprob)
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_bootstrap_failed_reqs()

    def handle_pending_bootstrap(self: Scheduler, req: Req, poll: KVPoll) -> bool:
        """Return True when bootstrap is finalized and KV transfer can proceed."""
        if poll == KVPoll.Failed:
            self.handle_bootstrap_failure(req)
            return False
        elif poll == KVPoll.Bootstrapping:
            return False
        elif poll == KVPoll.WaitingForInput:
            if should_force_retry(req):  # test hook
                return False
            # Metadata buffer was allocated in move_bootstrapped before
            # the request entered the waiting queue, so finalize should not fail.
            finalized = self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)
            assert finalized
            self.checkpoint_disagg_prefill(req)
            return True
        else:
            raise RuntimeError(
                f"Unexpected poll state {poll} for req {req.rid} in handle_pending_bootstrap"
            )

    def check_bootstrap(self: Scheduler, req: Req) -> bool:
        """Check bootstrap status for an optimistic prefilled request.
        Returns True if bootstrap is finished."""
        if not req.pending_bootstrap:
            return True
        if get_parallel().pp_size > 1:
            # A stage-local poll would let PP stages diverge on this request;
            # it resolves after prefill in move_bootstrapped_and_resolve_parked_pp.
            return False
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        return self.handle_pending_bootstrap(req, polls[0])

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def move_bootstrapped_and_resolve_parked_pp(
        self: Scheduler, dst: ReqList
    ) -> List[Req]:
        """Move bootstrapped requests into `dst` and resolve pending ones on one
        PP consensus poll.

        One poll sync per loop iteration: pp_poll_send_window keeps the PP
        loop's depth of iterations un-waited, and a second sync per iteration
        would halve that depth and tie the stages together again.
        """
        bootstrap_queue = self.disagg_prefill_bootstrap_queue
        # Before the poll sections are fixed: the queue must match on every stage.
        bootstrap_queue.admit_room_waiters()
        # A pending chunked_req resolves once parked: freeing it here would race
        # its earlier chunks still queued on the forward stream.
        waiting = [
            req
            for req in self.waiting_queue
            if req.pending_bootstrap and not is_aborted(req)
        ]
        parked = [
            req for req in self.disagg_prefill_transfer_queue if req.pending_bootstrap
        ]
        if not (bootstrap_queue.queue or waiting or parked):
            return []
        queued_polls, waiting_polls, parked_polls = (
            poll_and_all_reduce_prefill_pp_sections(
                [
                    [req.disagg_kv_sender for req in reqs]
                    for reqs in (bootstrap_queue.queue, waiting, parked)
                ],
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
                self.pp_group,
                bootstrap_queue.pp_rank,
                bootstrap_queue.pp_size,
                bootstrap_queue.pp_poll_send_window,
                P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
            )
        )
        self._drop_failed_waiting_bootstrap(waiting=waiting, polls=waiting_polls)
        bootstrapped = bootstrap_queue.move_bootstrapped(dst, polls=queued_polls)
        self._resolve_parked_bootstrap(parked=parked, polls=parked_polls)
        return bootstrapped

    def _drop_failed_waiting_bootstrap(
        self: Scheduler, *, waiting: List[Req], polls: List[int]
    ) -> None:
        # A failed request leaves the waiting queue through the retirer.
        for req, poll in zip(waiting, polls, strict=True):
            if poll == KVPoll.Failed:
                self.handle_bootstrap_failure(req)

    def _resolve_parked_bootstrap(
        self: Scheduler, *, parked: List[Req], polls: List[int]
    ) -> None:
        """Finalize or fail parked requests on a PP consensus poll.

        Finalizing re-checkpoints the request into the radix cache, so every PP
        stage must act on the same poll in the same loop iteration. A failed
        request leaves the transfer queue through the retirer.
        """
        for req, poll in zip(parked, polls, strict=True):
            if self.handle_pending_bootstrap(req, poll):
                self.send_kv_chunk(req, last_chunk=True)

    def process_prefill_chunk(
        self: Scheduler,
        last_batch: Optional[ScheduleBatch],
        running_batch: ScheduleBatch,
    ) -> None:
        reqs_to_exclude = set()
        if (req := self.chunked_req) is not None:
            reqs_to_exclude.add(req)
            # A parked chunk (add_chunked_req found no budget) leaves extend_end
            # at prefix_len: it computed no new KV to checkpoint or send.
            computed = req.extend_end > req.prefix_len
            if computed:
                self.checkpoint_disagg_prefill(req)

            if not self.check_bootstrap(req):
                # A failed bootstrap released the request, emptying the slot.
                if (
                    not is_aborted(req)
                    and get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.has_bootstrapped_waiting_req()
                ):
                    # optimistic request yields to waiting requests; with a step
                    # in flight, it is requeued once its last step is processed.
                    move([req], self.prefill_launched_reqs)
                    if req.inflight_steps == 0:
                        self.optimistic_release_and_requeue(req)
                # else: still bootstrapping, keep computing without sending
            elif computed and self.enable_overlap:
                # Delay KV transfer to process_batch_result_disagg_prefill when overlap is enabled to ensure results are resolved
                req.tmp_end_idx = min(
                    req.extend_end,
                    len(req.origin_input_ids),
                )
            elif computed:
                self.send_kv_chunk(req)

            if self.chunked_req is not None:
                running_batch.batch_is_full = False

        if last_batch and last_batch.forward_mode.is_extend():
            if last_batch.chunked_req:
                # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
                # We need to discard it.
                reqs_to_exclude.add(last_batch.chunked_req)

            last_bs = last_batch.batch_size()
            last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
            if last_batch.batch_size() < last_bs:
                running_batch.batch_is_full = False

    def maybe_send_cached_prefix_chunk(
        self: Scheduler, req: Req, allow_send: bool = True
    ) -> None:
        if not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get():
            return

        # Staging sends into positional grid slots, so the early-send boundary
        # must stay stable across the request's batches: snapshot the at-rest
        # prefix on the first batch. Non-staging reads the live prefix.
        if self.enable_staging and req.early_send_prefix_end is None:
            req.early_send_prefix_end = max(0, req.prefix_len - req.host_hit_length)

        # allow_send=False: a HiCache load-back from this build may still be writing
        # pages matched as device prefix; the post-forward send covers them (#44070).
        if req.pending_bootstrap or not allow_send:
            return

        # Device-resident prefix only; page-aligned so start_send_idx stays exact.
        cached_end = (
            req.early_send_prefix_end
            if self.enable_staging
            else req.prefix_len - req.host_hit_length
        )
        if cached_end <= req.start_send_idx:
            return
        if cached_end % self.token_to_kv_pool_allocator.page_size != 0:
            # DCP radix hits can end on a logical cache-page boundary that is
            # not a complete physical DCP page. The regular final send covers
            # the full range; only skip this optional early-send optimization.
            return
        # Early-send issues the KV read before this step's forward is enqueued,
        # but under overlap scheduling the PRIOR step's prefill forward may still
        # be writing these prefix pages on forward_stream. Record a completion
        # event now so the transfer worker can wait on those writes before the
        # RDMA read, instead of racing them.
        if self.enable_overlap:
            ev = self.device_module.Event()
            ev.record(self.forward_stream)
            req.disagg_kv_sender._early_send_wait_event = ev
        self.send_kv_chunk(req, last_chunk=False, end_idx=cached_end)

    def send_kv_chunk(
        self,
        req: Req,
        last_chunk: bool = False,
        end_idx: Optional[int] = None,
    ) -> None:
        computer: Optional[KvChecksumComputer] = self.kv_checksum_computer
        if last_chunk and computer is not None:
            if is_health_check_req(req):
                digest = signature = 0
            else:
                if end_idx is None:
                    end_idx = min(req.extend_end, len(req.origin_input_ids))
                # Only the pages this prefill sends; decode digests the same
                # range of its row, past the prefix it promised at bootstrap.
                start_idx = req.disagg_decode_prefix_len
                page_indices_gpu = page_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                state_indices = state_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                digest = computer.compute(page_indices_gpu, state_indices)
                signature = self.disagg_prefill_bootstrap_queue.kv_checksum_signature
            self.disagg_metadata_buffers.set_kv_checksum(req, digest, signature)
        self._send_kv_chunk(req, last_chunk=last_chunk, end_idx=end_idx)

    def _send_kv_chunk(
        self: Scheduler,
        req: Req,
        last_chunk: bool = False,
        end_idx: Optional[int] = None,
    ) -> None:
        """
        Send a prefilled chunk to the decode server
        """
        page_size = self.token_to_kv_pool_allocator.page_size
        start_idx = req.start_send_idx
        transfer_input_len = len(req.origin_input_ids)
        end_idx = (
            end_idx if end_idx is not None else min(req.extend_end, transfer_input_len)
        )

        if not last_chunk:
            end_idx = clamp_kv_send_end(req, self.tree_cache, end_idx=end_idx)
            # if not the last chunk and the last page is partial, delay the last partial page to the next send
            end_idx = end_idx - end_idx % page_size
            if self.enable_staging:
                # Staging identifies chunks positionally against a uniform
                # prefetched grid, so non-last sends must end on a grid
                # boundary; the remainder rides with the next send.
                grid_tokens = staging_grid_tokens(
                    get_schedule().chunked_prefill_size, page_size
                )
                base = req.disagg_decode_prefix_len
                end_idx = base + ((end_idx - base) // grid_tokens) * grid_tokens

        if end_idx < start_idx:
            logger.debug(
                "send_kv_chunk skip: rid=%s start_send_idx=%s end_idx=%s",
                req.rid,
                start_idx,
                end_idx,
            )
            return

        sender = req.disagg_kv_sender
        # The schedule stream may wait on the in-flight forward. A sender that takes
        # host-tensor indices waits on their copy's event itself. CP and shard
        # filtering read the indices on the scheduler before that wait, so those
        # paths need a completed host copy even with CP-TP group sharing.
        host_indices = (
            getattr(sender, "supports_host_tensor_indices", False)
            and sender.kv_mgr.kv_shard_size <= 1
            and not (
                sender.kv_mgr.enable_all_cp_ranks_for_transfer
                and not get_parallel().enable_dsa_cache_layer_split
            )
        )

        def page_indices_of(kv_indices: torch.Tensor):
            """The pages a send takes, and the same pages for the page-move
            ledger (the device pages, while a host copy is in flight)."""
            if not host_indices:
                pages = kv_to_page_indices(kv_indices, page_size)
                return pages, pages
            pages = kv_indices[::page_size] // page_size
            return async_d2h(pages), pages

        def state_page_indices(kv_indices: torch.Tensor):
            if not host_indices:
                return kv_to_page_indices(kv_indices, page_size)
            # Copied to the host for the send below, behind the device ids.
            return _DeviceRows(kv_indices[::page_size] // page_size)

        state_indices: Optional[List] = None
        ledger_state_indices: Optional[List] = None
        state_types = ()
        if last_chunk:
            try:
                self.disagg_metadata_buffers.set_buf(req)
            except CustomizedInfoError as exc:
                # customized_info may be unserializable or exceed the transfer buffer.
                req.customized_info = None
                prepare_abort(
                    req, str(exc), status_code=HTTPStatus.INTERNAL_SERVER_ERROR
                )
                req.disagg_kv_sender.abort()
                return

            # Most state payloads read token-pool rows and should match the KV
            # range actually materialized on prefill. C128 state is request
            # scoped, so its transfer index must use the logical input length
            # that decode used to register the destination row.
            seq_len = min(req.extend_end, transfer_input_len)
            c128_seq_len = transfer_input_len

            def _mamba_payload():
                state_ids = self.token_to_kv_pool_allocator.state_ids(
                    self.req_to_token_pool.state_sub_pool
                )
                return [
                    state_ids.ids(
                        self.req_to_token_pool.req_index_to_mamba_index_mapping[
                            req.kv.req_pool_idx
                        ]
                    )
                    .cpu()
                    .numpy()
                ]

            def _swa_payload(sub_pool=None):
                storage = kv_storage_of(
                    self.req_to_token_pool, self.token_to_kv_pool_allocator
                )
                if sub_pool is None:
                    sub_pool = window_sub_pool_of(self.token_to_kv_pool_allocator)
                # The whole tail the decode keeps, readers reaching further
                # back than the window included.
                resume = storage.resume_units(
                    sub_pool,
                    req,
                    token_start=req.disagg_decode_prefix_len,
                    token_boundary=seq_len,
                )
                units = resume.unit_ids
                return _DeviceRows(units) if host_indices else units.cpu().numpy()

            def _full_kv_pages_payload():
                kv_indices_full = self.req_to_token_pool.req_to_token[
                    req.kv.req_pool_idx, :seq_len
                ]
                return state_page_indices(kv_indices_full)

            def _minimax_payload():
                return minimax_index_transfer_pages(
                    self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :seq_len],
                    page_size=page_size,
                    prefix_len=req.disagg_decode_prefix_len,
                )

            def _dsa_pages_payload():
                # Decode already holds the indexer rows of the prefix it cached
                # (decode_prefix_len, page-aligned), and its rows for a prefix
                # still being restored point at no page yet: send only the
                # suffix, positionally matching decode's _dsa_pages_payload.
                return suffix_page_indices(
                    self.req_to_token_pool.req_to_token,
                    req.kv.req_pool_idx,
                    req.disagg_decode_prefix_len,
                    seq_len,
                    page_size,
                )

            def _dsa_tail_payload():
                return get_dsa_tail_state_indices(
                    self.token_to_kv_pool_allocator.get_kvcache(),
                    req.kv.req_pool_idx,
                    seq_len,
                )

            def _qsa_pending_payload():
                # Raw index-K/RoPE state is one full compression-group ring per
                # request, addressed by the request-pool slot rather than KV pages.
                return get_qsa_pending_state_indices(req)

            def _swa_ring_payload():
                # Unified_kv SWA ring rows (req_pool_idx*ring_stride + pos%ring_stride)
                # for the last `window` positions, in ascending position order so
                # decode (its own req_pool_idx) matches positionally.
                _pool = self.token_to_kv_pool_allocator.get_kvcache()
                ring_stride = _pool.unified_swa_ring_size
                window_size = _pool.unified_swa_window
                window_start = max(0, seq_len - window_size)
                positions = np.arange(window_start, seq_len, dtype=np.int64)
                state_slot = int(req.kv.req_pool_idx)
                ring_rows = state_slot * ring_stride + (positions % ring_stride)
                return ring_rows.astype(np.int32)

            def _request_state_payload():
                kvcache = self.token_to_kv_pool_allocator.get_kvcache()
                return kvcache.request_state_transfer_indices(
                    int(req.kv.req_pool_idx), c128_seq_len
                )

            def _draft_ring_payload():
                ring = self.disagg_prefill_bootstrap_queue.draft_kv_ring
                if ring is None:
                    return None
                return ring.transfer_rows(int(req.kv.req_pool_idx), seq_len)

            def _request_row_payload():
                return np.array([req.kv.req_pool_idx], dtype=np.int32)

            state_types = (
                self.disagg_prefill_bootstrap_queue.kv_manager.kv_args.state_types
            )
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
                StateType.DSV4_REQUEST_STATE: _request_state_payload,
                StateType.REQUEST_ROW: _request_row_payload,
                StateType.BLOCK_SCALE: _full_kv_pages_payload,
                StateType.BLOCK_SCALE_SWA: _swa_payload,
            }
            if _is_npu and isinstance(
                self.token_to_kv_pool_allocator.get_kvcache(),
                DeepSeekV4TokenToKVPool,
            ):
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                    dsv4_state_payloads,
                )

                payloads.update(
                    dsv4_state_payloads(
                        self.req_to_token_pool,
                        req.kv.req_pool_idx,
                        seq_len,
                        page_size,
                        prefix_len=req.disagg_decode_prefix_len,
                    )
                )
            state_indices = state_indices_per_entry(
                self.disagg_prefill_bootstrap_queue.kv_manager.kv_args,
                state_types,
                payloads,
                _swa_payload,
            )
            # State rides the last segment's send, whose indices_event is
            # recorded behind these copies on the same stream. The host
            # arrays fill only then, so the page-move ledger takes the device
            # ids instead.
            ledger_state_indices = [_rows_on_device(p) for p in state_indices]
            state_indices = [_rows_on_host(p) for p in state_indices]

        transfer_chunk_tokens = req.disagg_kv_sender.get_max_transfer_tokens()
        if self.enable_staging:
            # One sender.send per grid slot; the sender's cumulative page
            # counter marks only the final sub-send of the final chunk as
            # is_last, routing aux/state correctly.
            transfer_chunk_tokens = staging_grid_tokens(
                get_schedule().chunked_prefill_size, page_size
            )
        if transfer_chunk_tokens is not None:
            # Prefill cache hits can leave more KV to transfer than the DCP pack buffer holds.
            segments = compute_grid_segments(
                start_idx,
                end_idx,
                req.disagg_decode_prefix_len,
                transfer_chunk_tokens,
            )
        else:
            segments = [(start_idx, end_idx)]

        for seg_start, seg_end in segments:
            is_final_segment = seg_end == end_idx
            raw_kv_indices = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, seg_start:seg_end
            ]
            # Unified memory: req_to_token holds VIRTUAL ids; the transfer needs
            # physical ones. Per segment, since each is its own gather.
            if is_cp_sharded_padded():
                raw_kv_indices = get_cp_sharded_padded_cache_transfer_indices(
                    raw_kv_indices
                )
            kv_indices = (
                self.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                    raw_kv_indices
                )
            )
            page_indices, ledger_page_indices = page_indices_of(kv_indices)
            indices_event = None
            if host_indices:
                indices_event = self.device_module.Event()
                indices_event.record(self.device_module.current_stream())
            segment_is_last = last_chunk and is_final_segment
            if not sender.should_send_kv_chunk(len(page_indices), segment_is_last):
                continue
            send_state_indices = state_indices if segment_is_last else None
            # The engine reads these rows by physical id until it is done.
            record_network_transfer(
                kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator),
                req,
                peer=_send_peer(sender),
                writes=False,
                page_indices=ledger_page_indices,
                page_size=page_size,
                state_types=state_types if segment_is_last else (),
                state_indices=ledger_state_indices if segment_is_last else None,
            )
            if indices_event is not None:
                sender.send(
                    page_indices,
                    send_state_indices,
                    num_kv_tokens=seg_end - seg_start,
                    indices_event=indices_event,
                )
            else:
                sender.send(
                    page_indices,
                    send_state_indices,
                    num_kv_tokens=seg_end - seg_start,
                )
        req.start_send_idx = end_idx

    def optimistic_release_and_requeue(self: Scheduler, req: Req) -> None:
        """Release KV cache and requeue an optimistic prefill request."""
        max_attempts = get_disagg().optimistic_prefill_attempts
        # Publish the computed prefix before releasing it. A write-through cache
        # keeps optimistic KV request-owned only to keep the backup off the
        # decode bootstrap path; a yielded request has no bootstrap to delay, and
        # publishing backs its KV up to L3 so the retry fetches it back instead
        # of recomputing it once the device copy is evicted.
        checkpoint_kv_cache(req, self.tree_cache)
        # The cached prefix is evictable once the KV is released. Its length
        # (capped at what a retry can match) seeds the retry's storage baseline,
        # so an evicted prefix is looked up in L3 once before it is recomputed.
        yielded_prefix_len = (
            0
            if req.skip_radix_cache_insert
            else min(
                req.kv.cache_protected_len,
                req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
            )
        )
        # The request is requeued, not aborted: keep its multimodal inputs (the
        # re-prefill embeds its image tokens again) and its streaming session.
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        # The checkpoint above already handed the prefill KV to the tree; the
        # request is not finished, so the release only frees the rest.
        release_kv_cache(req, self.tree_cache, checkpoint=False)
        if req.output_ids:
            # A parked request sampled its first token. The retry samples it
            # again, so drop what the discarded token left on the request.
            if req.grammar is not None:
                req.grammar.rollback(len(req.output_ids))
                req.grammar.finished = False
            if req.return_logprob:
                req.logprob.output_token_logprobs_val.clear()
                req.logprob.output_token_logprobs_idx.clear()
                req.logprob.output_top_logprobs_val.clear()
                req.logprob.output_top_logprobs_idx.clear()
                req.logprob.output_token_ids_logprobs_val.clear()
                req.logprob.output_token_ids_logprobs_idx.clear()
            if req.return_sampling_mask:
                req.sampling_mask_rows.take()
        req.reset_for_retract()
        req.output_ids = array("q")
        req.customized_info = None
        req.start_send_idx = 0
        req.tmp_end_idx = -1
        req.disagg_decode_prefix_len = 0
        req.early_send_prefix_end = None
        req.hidden_states_tensor = None
        req.output_dsa_topk_indices = None
        req.pending_bootstrap = True
        req.time_stats.reset_prefill_retry_time()
        req.advance_cache_request_handle()
        # A fresh lookup budget for the new attempt, as after a retraction.
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = yielded_prefix_len or None
        if (
            req.prefill_attempt_count >= max_attempts
            and get_disagg().disaggregation_decode_allocation_policy
            != "prefill_complete"
        ):
            logger.info(
                f"Req {req.rid} exhausted optimistic prefill attempts "
                "falling back to bootstrap queue"
            )
            # Reset it so the next real bootstrap done can be recorded.
            req.time_stats.bootstrap_done_time = 0.0
            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )
            move([req], self.disagg_prefill_bootstrap_queue.queue)
        else:
            req.prefill_attempt_count += 1
            logger.info(
                f"Req {req.rid} optimistic prefill yielded "
                f"({req.prefill_attempt_count}/{max_attempts} attempts used)"
            )
            if self.metrics_reporter.enable_metrics:
                self.metrics_collector.increment_prefill_retries(1)
            req.time_stats.set_wait_queue_entry_time()
            req.arrival_processed_tokens = self.processed_tokens_counter
            move([req], self.waiting_queue, at=0)
