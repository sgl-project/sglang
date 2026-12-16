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
import os
import time
from array import array
from collections import deque
from contextlib import ExitStack, contextmanager
from functools import partial
from http import HTTPStatus
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, List, Mapping, Optional

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    is_health_check_req,
    page_indices_for_request,
    state_indices_for_request,
)
from sglang.srt.disaggregation.common.conn import CommonKVManager, KVTransferError
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.utils import (
    ABORT_REASON_PEER,
    CustomizedInfoError,
    KVClassType,
    MetadataBuffers,
    NetworkTransferWaiter,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    all_reduce_attn_tp_cp,
    all_reduce_flags,
    answered_by_prefill,
    build_kv_layer_ids,
    build_staging_slot_metadata,
    get_dsa_tail_state_indices,
    get_kv_class,
    get_kv_transfer_buf_infos,
    get_pd_kv_layout,
    get_qsa_pending_state_indices,
    is_abort_failure_reason,
    is_aborted,
    is_mla_backend,
    is_unadmitted_reject,
    kv_layout_signature,
    poll_and_all_reduce_attn_cp_tp_group,
    poll_and_all_reduce_prefill_pp,
    poll_and_all_reduce_prefill_pp_sections,
    poll_and_all_reduce_transfer_release,
    poll_and_all_reduce_transfer_release_pp,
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
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.managers.async_d2h_copy_worker import HostCopyDone
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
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
    get_memory,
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
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import KVCache
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
    from sglang.srt.speculative.domino_corrector import CorrectorContext

logger = logging.getLogger(__name__)

# TP=1 yield between polls of a pending result. An initial heuristic rather
# than a tuned value: long enough that the bootstrap, transfer and cache
# threads reliably win the GIL even when the input socket is empty, and far
# below the duration of any prefill forward, so it adds no visible latency.
PREFILL_INPUT_POLL_INTERVAL_S = 0.0001
PREFILL_MULTI_RANK_POLL_INTERVAL_S = 0.0002

# Scoped waiting-queue bootstrap polling parameters (rank-uniform across TP/CP).
SCOPED_WAITING_BOOTSTRAP_POLL_WINDOW = 32
SCOPED_WAITING_BOOTSTRAP_FULL_POLL_INTERVAL = 16

_is_npu = is_npu()


def _coalesced_swa_free_enabled() -> bool:
    raw = os.environ.get("SGLANG_OPT_DSV41_COALESCED_SWA_FREE")
    if not raw:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


@contextmanager
def _maybe_coalesced_free_group(allocator):
    use_group = (
        _coalesced_swa_free_enabled()
        and allocator is not None
        and getattr(allocator, "free_group", object()) is None
        and hasattr(allocator, "free_group_begin")
        and hasattr(allocator, "free_group_end")
    )
    if not use_group:
        yield
        return
    allocator.free_group_begin()
    try:
        yield
    finally:
        allocator.free_group_end()


def _pd_send_after_own_forward_enabled() -> bool:
    raw = os.environ.get("SGLANG_OPT_DSV41_PD_SEND_AFTER_OWN_FORWARD")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return dsv41_sm90_on("pd")


def _pd_cp_wait_poll_enabled() -> bool:
    raw = os.environ.get("SGLANG_OPT_DSV41_PD_CP_WAIT_POLL")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return dsv41_sm90_on("pd")


def _env_opt_in(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _pd_retry_on_retire_enabled() -> bool:
    # Opt-in: a transfer retired during a result wait retries batch preparation
    # on the next continuous-intake pass instead of after the result.
    return _env_opt_in("SGLANG_OPT_DSV41_PD_RETRY_ON_RETIRE")


def _pd_elide_polled_copy_wait_enabled() -> bool:
    # Opt-in: skip a result's copy_done wait once its own poll saw the event complete.
    return _env_opt_in("SGLANG_OPT_DSV41_PD_ELIDE_POLLED_COPY_WAIT")


def _depth2_intake_enabled(
    *, continuous_input_polling: bool, defer_dspark_war: bool
) -> bool:
    """Whether intake keeps running while both launch slots hold a pending result."""
    safe = envs.SGLANG_OPT_DSV41_PREFILL_DEPTH2_INTAKE_SAFE.get()
    if not (envs.SGLANG_OPT_DSV41_PREFILL_DEPTH2_INTAKE.get() or safe):
        return False
    if not continuous_input_polling or (defer_dspark_war and not safe):
        # At depth two a deferred DSpark read fence is still pending, and control
        # dispatch must run behind it; without polling the loop blocks on results.
        logger.warning(
            "SGLANG_OPT_DSV41_PREFILL_DEPTH2_INTAKE needs continuous input polling "
            "and no deferred DSpark WAR barrier (or SGLANG_OPT_DSV41_PREFILL_DEPTH2_INTAKE_SAFE); "
            "intake pauses at two pending results."
        )
        return False
    return True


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
    end_idx: Optional[int] = None,
) -> Optional[int]:
    """Clamp the end of a send that is not the request's last to the prefix
    protected from deduplication."""
    if not cache.supports_prefix_sharing() or req.skip_radix_cache_insert:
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


def _sender_takes_host_indices(sender) -> bool:
    """Whether sender takes host-tensor indices and waits on their copy's event
    itself. CP and shard filtering read the indices on the scheduler before that
    wait, so those paths need a completed host copy even with CP-TP group sharing."""
    return (
        getattr(sender, "supports_host_tensor_indices", False)
        and sender.kv_mgr.kv_shard_size <= 1
        and not (
            sender.kv_mgr.enable_all_cp_ranks_for_transfer
            and not get_parallel().enable_dsa_cache_layer_split
        )
    )


def _may_send_last_chunk_early(req: Req) -> bool:
    """The part of early-send eligibility every PP stage and rank sees alike: what
    the request asks for and how its sender takes indices."""
    # No pending_bootstrap check: held frees are applied only on the inflight
    # Success/Failed path, which a parked request skips. That relies on optimistic
    # prefill being off for pp_size > 1, the only setting this loop runs in.
    return (
        not req.return_logprob
        and not req.return_sampling_mask
        and req.grammar is None
        and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
        # Without host indices the send would read them on this thread.
        and _sender_takes_host_indices(req.disagg_kv_sender)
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


def _cp_filtered_send_takes_host_indices(
    *, transfer_backend: TransferBackend, enable_staging: bool
) -> bool:
    """Whether a CP all-ranks sender may take host indices whose copy is in flight.

    On the scheduler, CommonKVSender.send only slices them by position
    (filter_kv_indices_for_cp_rank) and takes their length; the Mooncake worker
    reads the values after indices_event. Mooncake's metrics read DSA state
    values under KV-cache sharding, and staging is unaudited, so both keep the
    completed copy.
    """
    eligible = (
        transfer_backend == TransferBackend.MOONCAKE
        and not enable_staging
        and not get_parallel().enable_kv_cache_sharding
    )
    if eligible:
        logger.info_once("Prefill async prep: CP KV sends take async host page ids")
    else:
        logger.warning_once(
            "SGLANG_OPT_DSV41_PREFILL_ASYNC_PREP has no effect: CP KV sends need "
            "Mooncake without staging or KV-cache sharding"
        )
    return eligible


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

    corrector_context: Optional[CorrectorContext] = None
    corrector_on_wire: bool = False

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
        request_retirer: RequestRetirer,
        scheduler_stage_metrics: SchedulerStageMetricsRecorder,
        transfer_backend: TransferBackend,
        draft_kv_ring: Optional[DFlashDraftKVRing],
        corrector_context: Optional[CorrectorContext] = None,
        corrector_on_wire: bool = False,
    ):
        parallel = get_parallel()
        self.token_to_kv_pool = token_to_kv_pool
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self.draft_kv_ring = draft_kv_ring
        self.corrector_context = corrector_context
        self.corrector_on_wire = corrector_on_wire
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
        self.request_retirer = request_retirer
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
        # Requests whose room may still hold the previous request; see
        # admit_room_waiters().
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
            # Same source as send_kv's staging grid below, so validation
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
        # DSV4's draft is its own wire component (its SWA ring), which every
        # rank must register for the per-stage state wires to pair — a rank
        # without the component would be refused by the bootstrap's wire check.
        draft_shares_target_components = not isinstance(
            self.draft_token_to_kv_pool, DeepSeekV4TokenToKVPool
        )
        transfer_draft_cache = (
            not layer_shard_enabled
            or not draft_shares_target_components
            or layer_shard_rank == layer_shard_size - 1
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
            corrector_context=self.corrector_context,
            empty_corrector_context=self.corrector_on_wire,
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
        self.init_sender(req, req.disagg_kv_sender.pop_decode_prefix_len())
        req.pending_bootstrap = False
        return True

    def init_sender(self, req: Req, decode_prefix_len: int) -> None:
        """Size the sender for the KV past the prefix decode already holds."""
        req.start_send_idx = decode_prefix_len
        # Base of the staging chunk grid (suffix-relative send coordinates).
        req.disagg_decode_prefix_len = decode_prefix_len
        num_pages = self._num_pages_to_send(req, decode_prefix_len)
        req.disagg_kv_sender.init(num_pages, req.metadata_buffer_index)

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
            self.request_retirer.retire_unadmitted(req)
            self.fail_before_handoff(req, req.finished_reason.message)
            return
        if (
            self.kv_manager.deferred_bootstrap is not None
            and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
        ):
            # Its room may still hold the previous request; admit_room_waiters
            # checks every rank in one reduce per loop iteration.
            move([(req, num_kv_heads)], self.room_waiters)
            return
        if self._check_if_req_exceed_kv_capacity(req):
            return
        self.create_sender(req, num_kv_heads)
        move([req], self.queue)

    def admit_room_waiters(self) -> None:
        """Enqueue the waiters whose rooms every attention TP and CP rank has
        released.

        Decode may hear a request's Success from the transfer worker and
        recompute it before this side released the room. Each rank's worker
        concludes the room on its own clock, so the ranks agree here; every PP
        stage releases at the same loop iteration.
        """
        if not self.room_waiters:
            return
        deferred = self.kv_manager.deferred_bootstrap
        waiters = list(self.room_waiters.items())
        released = all_reduce_attn_tp_cp(
            [
                int(not deferred.awaits_release(req.bootstrap_room))
                for req, _ in waiters
            ],
            self.scheduler.attn_cp_cpu_group,
            self.scheduler.attn_tp_cpu_group,
        )
        for (req, num_kv_heads), is_released in zip(waiters, released):
            if not is_released:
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
            self.request_retirer.abort(req, finished_reason=recv_req.finished_reason)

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
            self.request_retirer.retire_unadmitted(req)
            self.fail_before_handoff(req, message)
            return True
        return False

    def fail_before_handoff(self, req: Req, failure_reason: str) -> None:
        """Tell decode about a request retired before it got a KV sender;
        otherwise decode waits for KV until its own waiting timeout."""
        if req.bootstrap_room is None or req.bootstrap_host == FAKE_BOOTSTRAP_HOST:
            return
        self.kv_manager.fail_room_before_handoff(
            bootstrap_room=req.bootstrap_room, failure_reason=failure_reason
        )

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
                batch_worker_health=True,
            )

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
                # A sender past the handshake while its request still waits here
                # (a racing n>1 fan-out) fails that request, not the scheduler.
                logger.warning(
                    f"Unexpected poll state {poll} for req {req.rid} in "
                    "move_bootstrapped; failing the request."
                )
                self.scheduler.handle_bootstrap_failure(req)

        move(bootstrapped_reqs, dst)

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

    # Rids whose last KV chunk this stage sent when its forward ended
    # (SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND); the PP prefill loop sets a real set.
    disagg_prefill_early_sent_rids: frozenset = frozenset()
    # Whether every PP stage runs early send; the PP prefill loop sets it.
    disagg_prefill_early_send_on: bool = False
    # Counters are created only when the PP prefill loop enables early send.
    disagg_prefill_early_send_stats: Optional[dict[str, int]] = None
    # Results' checkpoint device frees held until their transfer ends, by request.
    disagg_prefill_deferred_frees: Mapping[Req, list] = MappingProxyType({})
    # Event of the newest forward launched before the current iteration of the PP
    # prefill loop, which sets it.
    disagg_prefill_result_wait_event: Optional[object] = None
    _waiting_bootstrap_poll_step: int = 0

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

    def _select_waiting_bootstrap_poll_candidates(
        self: Scheduler, all_candidates: List[Req]
    ) -> List[Req]:
        if not envs.SGLANG_OPT_DSV41_SCOPED_WAITING_BOOTSTRAP_POLL.get():
            return all_candidates
        # Every TP/CP rank in the DP shard runs resolve_waiting_queue_bootstrap
        # in lock-step on an identical waiting_queue and is_aborted state, so
        # this step counter and selected list stay strictly rank-uniform.
        step = self._waiting_bootstrap_poll_step + 1
        self._waiting_bootstrap_poll_step = step
        if (
            step % SCOPED_WAITING_BOOTSTRAP_FULL_POLL_INTERVAL == 0
            or len(all_candidates) <= SCOPED_WAITING_BOOTSTRAP_POLL_WINDOW
        ):
            return all_candidates
        # Under prefill_complete, decode allocates KV only after prefill finishes,
        # so waiting requests stay pending_bootstrap=True and cannot finalize here;
        # tail liveness is still checked on every full-poll step.
        include_pending = (
            get_disagg().disaggregation_decode_allocation_policy != "prefill_complete"
        )
        if not include_pending:
            return all_candidates[:SCOPED_WAITING_BOOTSTRAP_POLL_WINDOW]
        return [
            req
            for idx, req in enumerate(all_candidates)
            if idx < SCOPED_WAITING_BOOTSTRAP_POLL_WINDOW or req.pending_bootstrap
        ]

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def resolve_waiting_queue_bootstrap(self: Scheduler) -> None:
        """Resolve bootstrap status for waiting prefill requests before admission.

        Covers the window between leaving the bootstrap queue and being admitted
        into a running batch: aborts requests whose decode peer died, and
        finalizes optimistic requests whose bootstrap completed so they skip
        the post-forward bootstrap check.
        """
        all_candidates = [req for req in self.waiting_queue if not is_aborted(req)]
        if not all_candidates:
            return
        candidates = self._select_waiting_bootstrap_poll_candidates(all_candidates)
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in candidates],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
            batch_worker_health=True,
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
        """A normal scheduler loop for prefill worker in disaggregation mode."""
        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()
            self.disagg_prefill_bootstrap_queue.kv_manager.note_scheduler_tick()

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
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                self._sched_idled = True
                self.on_idle()

            self.process_disagg_prefill_transfer_queue()

            # Update last_batch
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def _supports_result_wait_polling(self: Scheduler) -> bool:
        """Whether the overlap loop can wait for a result without blocking.

        The wait runs collectives within one attention-DP shard by default, so
        shards may leave it on different passes. With ``SGLANG_OPT_DSV41_PD_CP_WAIT_POLL``
        enabled (default under SM90 ``pd``), CP>1 (with ``attn_dp_size == 1``,
        ``pp_size == 1``) and DSpark prefill also participate in lock-step via
        ``is_disagg_prefill_batch_result_ready`` consensus across ``attn_cp_cpu_group``.
        """
        parallel = get_parallel()
        cp_and_spec_ok = (
            parallel.attn_cp_size == 1 and self.spec_algorithm.is_none()
        )
        if not cp_and_spec_ok and _pd_cp_wait_poll_enabled():
            cp_ok = parallel.attn_cp_size == 1 or (
                parallel.attn_cp_size > 1
                and parallel.attn_dp_size == 1
                and parallel.pp_size == 1
            )
            spec_ok = self.spec_algorithm.is_none() or (
                self.spec_algorithm.is_dspark() and parallel.pp_size == 1
            )
            cp_and_spec_ok = cp_ok and spec_ok
        return (
            cp_and_spec_ok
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

    def _is_transfer_wait_polling_enabled(self: Scheduler) -> bool:
        """Check support once on entry to the prefill overlap loop."""
        if not envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.get():
            return False
        enabled = self._supports_result_wait_polling()
        if not enabled:
            logger.warning(
                "Polling KV transfers while a forward result is pending requires "
                "attention CP=1 and non-speculative autoregressive generation; "
                "finished transfers retire between forwards."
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
        elif self.enable_continuous_input_polling:
            # A Gloo/SHM poll can complete immediately even on an empty shard.
            time.sleep(PREFILL_MULTI_RANK_POLL_INTERVAL_S)

    @torch.no_grad()
    def event_loop_overlap_disagg_prefill(self: Scheduler) -> None:
        """Run intake while pending copies finish, keeping at most two forwards.

        A deferred pause stops preparation until the current result wait finishes.
        Shutdown stops new launches; a wait finishes through the blocking handler.
        After a failed preparation, only new input or bootstrap arrivals retry
        during the wait (and, with ``SGLANG_OPT_DSV41_PD_RETRY_ON_RETIRE``, a
        transfer retired by the wait); other readiness is checked after a result
        finishes.
        """
        # Keep a launched forward fenced even if result handling raises or the
        # loop exits during a wait. At most one callback can be outstanding.
        with ExitStack() as pending_war_barrier:
            self._run_disagg_prefill_overlap_loop(pending_war_barrier)

    def _run_disagg_prefill_overlap_loop(
        self: Scheduler, pending_war_barrier: ExitStack
    ) -> None:
        self.enable_continuous_input_polling = (
            self._is_continuous_input_polling_enabled()
        )
        # PP has a separate loop. Here DSpark publishes its read event after
        # the draft KV injection, even when the target published an earlier one.
        # Paged SWA trees can mutate full_to_swa_index_mapping via rehome_window
        # during checkpoint_disagg_prefill, so restrict deferral to non-paged-SWA
        # caches.
        tree_cache = getattr(self, "tree_cache", None)
        has_paged_swa_tree = (
            tree_cache is not None
            and callable(getattr(tree_cache, "supports_swa", None))
            and (tree_cache.supports_swa() is True)
        )
        defer_dspark_war = (
            envs.SGLANG_OPT_DSV41_PREFILL_DEFER_WAR_BARRIER.get()
            and self.spec_algorithm.is_dspark()
            and self._war_barrier_enabled
            and not has_paged_swa_tree
        )
        poll_transfers_while_waiting = self._is_transfer_wait_polling_enabled()
        poll_hicache_while_waiting = self._is_hicache_wait_polling_enabled()
        self.result_queue = deque()
        retry_on_retire = _pd_retry_on_retire_enabled()
        depth2_intake_safe = envs.SGLANG_OPT_DSV41_PREFILL_DEPTH2_INTAKE_SAFE.get()
        depth2_intake = _depth2_intake_enabled(
            continuous_input_polling=self.enable_continuous_input_polling,
            defer_dspark_war=defer_dspark_war,
        )
        batch_result_completion_status = torch.empty(1, dtype=torch.int32, device="cpu")
        # True when intake repeats while the oldest batch result is unfinished.
        waiting_for_batch_result = False
        # Avoid retrying failed batch preparation after every copy poll.
        skip_batch_creation = False
        # Keep the newer forward's batch across unfinished-result passes.
        batch = None

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()
            self.disagg_prefill_bootstrap_queue.kv_manager.note_scheduler_tick()

            # A full queue (or a held pause) cannot consume another arrival.
            # Resume intake on retirement, in the same order on every rank.
            # depth2_intake only queues arrivals; the launch below still needs a free slot.
            should_ingest_requests = not waiting_for_batch_result or (
                self.enable_continuous_input_polling
                and (len(self.result_queue) < 2 or depth2_intake)
                and self.pause_state.may_launch()
            )
            # Stop dispatching at pause requests while waiting for a batch result.
            # With depth2_intake_safe and a deferred DSpark WAR fence, also hold
            # any control request behind the pending read fence until retirement.
            stop_at_control = (
                depth2_intake_safe and waiting_for_batch_result and defer_dspark_war
            )
            if should_ingest_requests:
                if stop_at_control:
                    received_inputs = self.ingest_requests(
                        stop_at_pause=waiting_for_batch_result,
                        stop_at_control=True,
                    )
                else:
                    received_inputs = self.ingest_requests(
                        stop_at_pause=waiting_for_batch_result
                    )
            else:
                received_inputs = False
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
                    try:
                        batch_result = self.run_batch(batch)
                    except BaseException:
                        if defer_dspark_war:
                            # A partial launch may only have the target's event.
                            runner = self.model_worker.last_shared_read_runner
                            runner.shared_read_done_event = None
                            self.wait_for_launched_forward()
                        raise
                    defer_war = defer_dspark_war or self._war_barrier_is_coarse()
                    if defer_war:
                        pending_war_barrier.callback(self._apply_war_barrier)
                    self._record_disagg_prefill_own_forward_event(batch, batch_result)
                    if not defer_war:
                        self._apply_war_barrier()
                    self.result_queue.append((batch.copy(), batch_result))

            if self.last_batch:
                # At depth two only the older result and transfers can retire.
                # HiCache can reclaim slots. Drain it at the next preparation
                # behind the DSpark barrier, leaving this stream free for the send.
                hold_war_for_send = defer_dspark_war and len(self.result_queue) >= 2
                pump_hicache = (
                    poll_hicache_while_waiting
                    and not hold_war_for_send
                    and self.enable_hierarchical_cache
                    and self.enable_hicache_storage
                    and isinstance(self.tree_cache, UnifiedRadixCache)
                )
                # Poll until the oldest result is ready on all shard ranks while there
                # is input to take, a transfer to retire or L3 I/O; otherwise block.
                if (
                    self.enable_continuous_input_polling
                    or pump_hicache
                    or (
                        poll_transfers_while_waiting
                        and self.disagg_prefill_transfer_queue
                    )
                ):
                    oldest_batch_result = self.result_queue[0][1]
                    if (
                        not self.gracefully_exit
                        and not self.is_disagg_prefill_batch_result_ready(
                            oldest_batch_result, batch_result_completion_status
                        )
                    ):
                        waiting_for_batch_result = True
                        retired = None
                        if poll_transfers_while_waiting:
                            retired = self.process_disagg_prefill_transfer_queue()
                            # The retired set is reduced across the shard's ranks, so
                            # every rank takes this retry on the same pass.
                            if retry_on_retire and retired:
                                skip_batch_creation = False
                        if not hold_war_for_send:
                            pending_war_barrier.close()
                        if pump_hicache:
                            self._process_hicache_events(
                                should_retry_storage_prefetch=False
                            )
                        if self.dp_tp_group.world_size == 1 or not (
                            received_inputs or bootstrapped_reqs or retired
                        ):
                            self._yield_gil_if_needed()
                        continue
                # Process the oldest batch result.
                oldest_batch, oldest_batch_result = self.result_queue.popleft()
                self.process_batch_result(oldest_batch, oldest_batch_result)
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            self.process_disagg_prefill_transfer_queue()

            # The completed request owns its checkpoint/release row. A chunk
            # also present in the newer forward sends only the completed prefix.
            # Fence before control dispatch or any new batch allocation.
            pending_war_barrier.close()

            # Update last_batch and scheduler status
            self._sched_idled = batch is None
            self.last_batch = batch
            waiting_for_batch_result = False
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def _record_disagg_prefill_own_forward_event(
        self: Scheduler,
        batch: ScheduleBatch,
        batch_result: Optional[GenerationBatchResult],
    ) -> None:
        """Record a per-batch CUDAEvent right after ``batch``'s forward (and any
        HiCache L2->L1 load-back #44070 / side stream) without stalling
        ``forward_stream``, so overlap result processing can fence RDMA sends on
        ``batch`` alone instead of stalling behind the next prefill batch."""
        if (
            batch_result is None
            or not get_schedule().launches_before_result
            or not _pd_send_after_own_forward_enabled()
            or getattr(self, "device", None) == "cpu"
            or getattr(self, "forward_stream", None) is None
        ):
            return
        device_mod = getattr(self, "device_module", torch.cuda)
        if not hasattr(device_mod, "Event"):
            return
        tp_worker = getattr(self, "tp_worker", None)
        counter = (
            getattr(tp_worker, "hicache_layer_transfer_counter", None)
            if tp_worker is not None
            else None
        )
        if counter is None and tp_worker is not None:
            target_worker = getattr(tp_worker, "target_worker", None)
            if target_worker is not None:
                counter = getattr(
                    target_worker, "hicache_layer_transfer_counter", None
                )
        hicache_finish_ev = None
        consumer_idx = getattr(batch, "hicache_consumer_index", -1)
        events = getattr(counter, "events", None) if counter is not None else None
        if events is not None and 0 <= consumer_idx < len(events):
            hicache_finish_ev = getattr(events[consumer_idx], "finish_event", None)
        side_done = getattr(batch_result, "side_stream_done", None)
        extra_events = [e for e in (hicache_finish_ev, side_done) if e is not None]
        if not extra_events:
            ev = device_mod.Event()
            ev.record(self.forward_stream)
            batch_result._pd_own_forward_event = ev
            return
        if hasattr(device_mod, "Stream"):
            # Join forward_stream + extra_events on a dedicated fence stream so
            # forward_stream never blocks the next prefill batch on HiCache/side work.
            fwd_ev = device_mod.Event()
            fwd_ev.record(self.forward_stream)
            fence_stream = getattr(self, "_pd_own_forward_fence_stream", None)
            if fence_stream is None:
                fence_stream = device_mod.Stream()
                self._pd_own_forward_fence_stream = fence_stream
            fence_stream.wait_event(fwd_ev)
            for extra_ev in extra_events:
                fence_stream.wait_event(extra_ev)
            ev = device_mod.Event()
            ev.record(fence_stream)
            batch_result._pd_own_forward_event = ev
            return
        for extra_ev in extra_events:
            self.forward_stream.wait_event(extra_ev)
        ev = device_mod.Event()
        ev.record(self.forward_stream)
        batch_result._pd_own_forward_event = ev

    def is_disagg_prefill_batch_result_ready(
        self: Scheduler,
        batch_result: GenerationBatchResult,
        batch_result_completion_status: torch.Tensor,
    ) -> bool:
        # 0: the copy has not been submitted, so polling cannot make progress.
        state = 0
        if getattr(self, "gracefully_exit", False):
            state = 2
        elif batch_result.copy_done is not None:
            # 1: copy unfinished; 2: copy finished locally.
            copy_finished = batch_result.copy_done.query()
            state = 2 if copy_finished else 1
            # A HostCopyDone reports its worker's failure only from synchronize().
            if (
                copy_finished is True
                and not isinstance(batch_result.copy_done, HostCopyDone)
                and _pd_elide_polled_copy_wait_enabled()
            ):
                batch_result._pd_polled_copy_done = batch_result.copy_done
        cp_group = (
            getattr(self, "attn_cp_cpu_group", None)
            if _pd_cp_wait_poll_enabled() and get_parallel().attn_cp_size > 1
            else None
        )
        if cp_group is not None:
            flags = [state]
            parallel = get_parallel()
            if (
                self.dp_tp_group.world_size > 1
                and getattr(self, "dp_tp_cpu_group", None) is not None
                and self.dp_tp_cpu_group is not cp_group
                and (
                    parallel.attn_dp_size > 1
                    or self.dp_tp_group.world_size != parallel.attn_cp_size
                )
            ):
                flags = all_reduce_flags(
                    flags, self.dp_tp_cpu_group, torch.distributed.ReduceOp.MIN
                )
            flags = all_reduce_flags(
                flags, cp_group, torch.distributed.ReduceOp.MIN
            )
            state = flags[0]
        elif self.dp_tp_group.world_size > 1:
            batch_result_completion_status.fill_(state)
            torch.distributed.all_reduce(
                batch_result_completion_status,
                op=torch.distributed.ReduceOp.MIN,
                group=self.dp_tp_cpu_group,
            )
            state = batch_result_completion_status.item()
        if state == 0:
            # Every rank must submit its copy before entering this wait.
            raise RuntimeError("Prefill result copy must be submitted before polling")
        return state == 2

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

        # Set only by this rank's poll, once it saw this very event complete.
        polled_copy_done = getattr(result, "_pd_polled_copy_done", None)
        if copy_done is not None and copy_done is not polled_copy_done:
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
        # A final send writes the request's customized_info into the metadata
        # row decode reads. The consumer of the step's auxiliary output may add
        # to it, so with such an output these sends wait until it is consumed.
        held_final_sends: List[Req] = []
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

        own_forward_event = getattr(result, "_pd_own_forward_event", None)
        allocator = getattr(self, "token_to_kv_pool_allocator", None)
        with _maybe_coalesced_free_group(allocator):
            for i, (req, next_token_id) in enumerate(
                zip(batch.reqs, next_token_ids, strict=True)
            ):
                if own_forward_event is not None:
                    req._pd_last_forward_event = own_forward_event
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
                    # A prefill-only batch sampled no token for its grammar to accept.
                    if req.grammar is not None and not batch.is_prefill_only:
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
                    if self.disagg_prefill_early_send_on and _may_send_last_chunk_early(
                        req
                    ):
                        self._checkpoint_holding_frees(req)
                    else:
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
                        if req.pending_bootstrap and self._can_send_kv_on_transfer_info():
                            self.send_kv_on_transfer_info(req)
                        req.disagg_kv_sender.mark_prefill_complete()
                    if get_parallel().pp_size > 1:
                        # The checkpoint may have rebound the row to the slots of a
                        # chunk launched after this request. The request's next send,
                        # below or once its bootstrap completes, waits for that forward.
                        req.disagg_kv_sender._next_send_wait_event = (
                            self.disagg_prefill_result_wait_event
                        )
                    if not req.pending_bootstrap:
                        # A request prefill answers by itself writes no metadata
                        # row, so its send has nothing to wait for.
                        if auxiliary_output is None or answered_by_prefill(
                            req,
                            disaggregation_mode=self.disaggregation_mode,
                            transfer_backend=self.transfer_backend,
                        ):
                            self.send_kv(req)
                        else:
                            held_final_sends.append(req)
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
                    if get_schedule().launches_before_result and not req.pending_bootstrap:
                        assert req.metadata_buffer_index >= 0, (
                            f"Req {req.rid} does not have metadata buffer allocated"
                        )
                        self.send_kv(req, end_idx=req.end_send_idx)
                    req.time_stats.set_last_chunked_prefill_finish_time()

        if auxiliary_output is not None:
            self.batch_result_processor.consume_auxiliary_output(
                batch,
                auxiliary_output,
                auxiliary_output_starts,
            )
            for req in held_final_sends:
                self.send_kv(req)

        if aborted_reqs:
            self.output_streamer.stream_output(
                aborted_reqs,
                any(req.return_logprob for req in aborted_reqs),
            )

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
            # PP0 decides from every stage's status; each stage applies the
            # decision so all stages release the same requests the same way.
            polls, requested_aborts = poll_and_all_reduce_transfer_release_pp(
                senders,
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
                self.pp_group,
                parallel.pp_rank,
                parallel.pp_size,
                self.pp_transfer_poll_send_window,
                P2PTag.DISAGG_TRANSFER_PP_SYNC,
            )
            if parallel.pp_rank > 0:
                for sender, poll in zip(senders, polls):
                    if poll in (KVPoll.Success, KVPoll.Failed):
                        # Only for the sender's conclusion side effects (trace
                        # end, transfer latency); PP0 made the decision.
                        sender.poll()
        else:
            polls, requested_aborts = poll_and_all_reduce_transfer_release(
                senders,
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
                batch_worker_health=True,
            )

        # Check .poll() for the reqs in disagg_prefill_transfer_queue. If Success, respond to the client and remove it from the queue
        has_retiring_work = any(
            req.pending_bootstrap or poll in (KVPoll.Success, KVPoll.Failed)
            for req, poll in zip(transfer_queue, polls)
        )
        allocator = (
            getattr(self, "token_to_kv_pool_allocator", None)
            if has_retiring_work
            else None
        )
        with _maybe_coalesced_free_group(allocator):
            for i, (req, poll) in enumerate(zip(transfer_queue, polls)):
                if (
                    req.pending_bootstrap
                    and req.kv_sent_on_transfer_info
                    and poll != KVPoll.Bootstrapping
                ):
                    # The event queued its send: the request is handled below as
                    # one in transfer, a failure included.
                    self.finish_bootstrap_after_send(req)
                if req.pending_bootstrap:
                    # Parked: prefill finished before bootstrap completed.
                    if self.handle_pending_bootstrap(req, poll):
                        self.send_kv(req)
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
                    if req.return_routed_experts:
                        self.batch_result_processor._maybe_collect_routed_experts(req)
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
                    release_ops.append(partial(self._release_transferred_req, req))
                    done_reqs.append(req)
                    req.time_stats.set_prefill_kv_transfer_finish_time()
                elif poll == KVPoll.Failed:
                    self._apply_deferred_frees(req)
                    self.handle_inflight_transfer_failure(
                        req, requested_abort=i in requested_aborts
                    )
                    release_ops.append(
                        partial(self.request_retirer.release, req, checkpoint=False)
                    )
                    done_reqs.append(req)
                else:
                    raise RuntimeError(
                        f"Unexpected poll state {poll} for req {req.rid} in transfer queue"
                    )

        for req in done_reqs:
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

        # Stream requests which have finished transfer
        stream_then_release(
            stream=lambda: self.output_streamer.stream_output(
                done_reqs,
                any(req.return_logprob for req in done_reqs),
                None,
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
        self._apply_deferred_frees(req)
        self.request_retirer.release(req, checkpoint=True)
        # FIXME: clean up req's data in transfer engine
        req.disagg_kv_sender.clear()

    def handle_inflight_transfer_failure(
        self: Scheduler, req: Req, requested_abort: bool = False
    ) -> None:
        """Conclude an inflight request whose KV transfer failed."""
        error_message = (
            f"Prefill transfer failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=}"
        )
        # requested_abort is agreed across ranks; this rank's own exception is
        # only logged, since a rank that succeeded locally has none.
        already_aborted = isinstance(req.finished_reason, FINISH_ABORT)
        aborted = already_aborted or requested_abort
        exc: Optional[KVTransferError] = None
        try:
            req.disagg_kv_sender.failure_exception()
        except Exception as e:
            error_message += f" with exception {e}"
            if isinstance(e, KVTransferError):
                exc = e
        propagated = exc is not None and exc.is_from_another_rank
        if propagated or aborted:
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        if not aborted:
            prepare_abort(
                req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
            )
        elif not already_aborted:
            # This rank's own reason when it recorded one; a rank that
            # succeeded locally only knows a peer recorded an abort.
            reason = exc.failure_reason if exc is not None else None
            prepare_abort(
                req, reason if is_abort_failure_reason(reason) else ABORT_REASON_PEER
            )
        if self.metrics_reporter.enable_metrics and not aborted:
            self.metrics_collector.increment_transfer_failed_reqs()

    def _retire_aborted_prefill_result(self: Scheduler, req: Req) -> bool:
        """Release an aborted request when its last prefill result is safe."""
        # An early-sent last chunk still in flight is released like any other
        # in-flight chunk of an aborted request.
        self._forget_early_sent_last_chunk(req)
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
            # As in move_bootstrapped: fail the request, not the scheduler.
            logger.warning(
                f"Unexpected poll state {poll} for req {req.rid} in "
                "handle_pending_bootstrap; failing the request."
            )
            self.handle_bootstrap_failure(req)
            return False

    def _can_send_kv_on_transfer_info(self: Scheduler) -> bool:
        """PP resolves parked requests on a cross-stage poll, and unified memory
        may move the rows a held send pins."""
        return get_parallel().pp_size == 1 and not get_memory().enable_unified_memory

    def send_kv_on_transfer_info(self: Scheduler, req: Req) -> None:
        """Build a parked request's last send now, on the scheduler thread; the
        KV manager holds it and queues it when decode's transfer info arrives.
        Under prefill_complete decode holds no prefix, and startup admits no
        write-through prefill cache, so finalize's second checkpoint is not needed."""
        self.disagg_prefill_bootstrap_queue.init_sender(req, decode_prefix_len=0)
        self.send_kv(req)
        req.kv_sent_on_transfer_info = True

    def finish_bootstrap_after_send(self: Scheduler, req: Req) -> None:
        """The room left Bootstrapping with the held send queued, or failed; only
        the bookkeeping is left."""
        req.time_stats.set_bootstrap_done_time()
        req.pending_bootstrap = False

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
            protected_len = req.kv.cache_protected_len
            if self.handle_pending_bootstrap(req, poll):
                # The sender carries the wait event of the request's result. If the
                # checkpoint above published more of the request, as the first one
                # behind a write-through cache does, it rebound the row after that.
                if req.kv.cache_protected_len > protected_len:
                    req.disagg_kv_sender._next_send_wait_event = (
                        self.disagg_prefill_result_wait_event
                    )
                self.send_kv(req)

    def process_prefill_chunk(
        self: Scheduler,
        last_batch: Optional[ScheduleBatch],
        running_batch: ScheduleBatch,
        hold_chunk: bool = False,
    ) -> None:
        """``hold_chunk``: the chunk's KV still awaits a PP linker load verdict,
        so it is neither cached nor transferred yet; the next call does both."""
        reqs_to_exclude = set()
        if (req := self.chunked_req) is not None:
            reqs_to_exclude.add(req)
            if not hold_chunk:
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
                elif computed and get_schedule().launches_before_result:
                    # Delay KV transfer to process_batch_result_disagg_prefill when overlap is enabled to ensure results are resolved
                    req.end_send_idx = min(
                        req.extend_end,
                        len(req.origin_input_ids),
                    )
                elif computed:
                    if get_parallel().pp_size > 1:
                        # The loop processes this chunk's microbatch result later,
                        # so its forward may still be writing the KV: the transfer
                        # worker waits on the loop's event for its newest launch.
                        req.disagg_kv_sender._next_send_wait_event = self.launch_event
                    self.send_kv(req)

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

    def maybe_send_cached_prefix(
        self: Scheduler,
        req: Req,
        allow_send: bool = True,
        *,
        wait_event: Optional[object] = None,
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
        # A held chunk's KV may still be failed by its PP linker load verdict.
        if req.pending_bootstrap or not allow_send or req.pp_linker_verdict_pending:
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
            # not a complete physical DCP page. The request's last send covers
            # the full range; only skip this optional early-send optimization.
            return
        # Early-send issues the KV read before this step's forward is enqueued,
        # but under overlap scheduling the PRIOR step's prefill forward may still
        # be writing these prefix pages on forward_stream: the transfer worker
        # waits on an event recorded behind it. (Under PP this runs inside
        # forward_stream_ctx, so the send's own index copy already follows
        # every earlier forward.)
        if get_schedule().launches_before_result:
            if wait_event is not None:
                req.disagg_kv_sender._next_send_wait_event = wait_event
            else:
                ev = self.device_module.Event()
                ev.record(self.forward_stream)
                req.disagg_kv_sender._next_send_wait_event = ev
        self.send_kv(req, end_idx=cached_end)

    def _checkpoint_holding_frees(self: Scheduler, req: Req) -> None:
        """Checkpoint a result whose last chunk some PP stage may have sent at forward
        end. That transfer may still read pages the checkpoint's dedup frees, so the
        frees wait for the inflight release. Every stage and rank decides this from
        the same inputs, never from whether it sent early itself, so their trees and
        pools change alike."""
        self.disagg_prefill_early_send_stats["deferred"] += 1
        frees = []
        with self.tree_cache.defer_device_frees(frees):
            self.checkpoint_disagg_prefill(req)
        if frees:
            self.disagg_prefill_deferred_frees[req] = frees

    def _apply_deferred_frees(self: Scheduler, req: Req) -> None:
        frees = self.disagg_prefill_deferred_frees.get(req)
        if frees is not None:
            del self.disagg_prefill_deferred_frees[req]
            self.tree_cache.apply_deferred_frees(frees)

    def _forget_early_sent_last_chunk(self: Scheduler, req: Req) -> bool:
        """Whether req's last chunk already left at forward end."""
        if req.rid not in self.disagg_prefill_early_sent_rids:
            return False
        self.disagg_prefill_early_sent_rids.discard(req.rid)
        return True

    def send_kv(self, req: Req, end_idx: Optional[int] = None) -> None:
        """Send the request's KV computed so far, or up to end_idx. The send that
        reaches the end of the input is the request's last."""
        if end_idx is None:
            end_idx = min(req.extend_end, len(req.origin_input_ids))
        if end_idx == len(req.origin_input_ids) and self._forget_early_sent_last_chunk(
            req
        ):
            return  # Sent when this stage's forward of it ended.
        computer: Optional[KvChecksumComputer] = self.kv_checksum_computer
        if computer is not None and end_idx == len(req.origin_input_ids):
            if is_health_check_req(req):
                digest = signature = 0
            else:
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
        self._send_kv(req, end_idx)

    def _send_kv(
        self: Scheduler,
        req: Req,
        end_idx: int,
        first_output_id: Optional[int] = None,
        send_aux: bool = True,
    ) -> None:
        """Send the request's KV from start_send_idx up to end_idx to decode. A
        send ending before the input does stops at the protected prefix and a
        page boundary; the last send, ending at the input's end, carries all KV
        not yet sent, with its metadata and state. An early send supplies the
        first token or leaves aux to the last PP stage with send_aux=False."""
        page_size = self.token_to_kv_pool_allocator.page_size
        start_idx = req.start_send_idx
        transfer_input_len = len(req.origin_input_ids)
        last = end_idx == transfer_input_len

        if not last:
            end_idx = clamp_kv_send_end(req, self.tree_cache, end_idx=end_idx)
            # if not the last send and the last page is partial, delay the last partial page to the next send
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
                "send_kv skip: rid=%s start_send_idx=%s end_idx=%s",
                req.rid,
                start_idx,
                end_idx,
            )
            return

        sender = req.disagg_kv_sender
        if envs.SGLANG_OPT_DSV41_PREFILL_FAST_FAKE_SEND.get() and isinstance(
            sender, FakeKVSender
        ):
            if last:
                try:
                    if send_aux and not answered_by_prefill(
                        req,
                        disaggregation_mode=self.disaggregation_mode,
                        transfer_backend=self.transfer_backend,
                    ):
                        if first_output_id is not None:
                            self.disagg_metadata_buffers.set_buf(req, first_output_id)
                        else:
                            self.disagg_metadata_buffers.set_buf(req)
                except CustomizedInfoError as exc:
                    # customized_info may be unserializable or exceed the transfer buffer.
                    req.customized_info = None
                    prepare_abort(
                        req, str(exc), status_code=HTTPStatus.INTERNAL_SERVER_ERROR
                    )
                    req.disagg_kv_sender.abort()
                    return
            num_kv_tokens = max(0, end_idx - start_idx)
            num_pages = (
                0 if num_kv_tokens == 0 else kv_to_page_num(num_kv_tokens, page_size)
            )
            if num_pages > 0 or last:
                sender.send(
                    np.empty(0, dtype=np.int32),
                    None,
                    num_kv_tokens=num_kv_tokens,
                )
            req.start_send_idx = end_idx
            return
        own_forward_event = (
            getattr(req, "_pd_last_forward_event", None)
            if get_schedule().launches_before_result
            and _pd_send_after_own_forward_enabled()
            else None
        )
        # The schedule stream may wait on the in-flight forward. A sender that takes
        # host-tensor indices waits on their copy's event itself. Shard filtering
        # reads the indices on the scheduler before that wait, so it needs a
        # completed host copy even with CP-TP group sharing (unless the sender
        # filters a shard's indices itself once they land); CP filtering only
        # slices them by position.
        host_indices = getattr(sender, "supports_host_tensor_indices", False) and (
            getattr(sender, "filters_shard_indices_after_copy", False)
            if sender.kv_mgr.kv_shard_size > 1
            else (
                not (
                    sender.kv_mgr.enable_all_cp_ranks_for_transfer
                    and not get_parallel().enable_dsa_cache_layer_split
                )
                or (
                    envs.SGLANG_OPT_DSV41_PREFILL_ASYNC_PREP.get()
                    and _cp_filtered_send_takes_host_indices(
                        transfer_backend=(
                            self.disagg_prefill_bootstrap_queue.transfer_backend
                        ),
                        enable_staging=self.enable_staging,
                    )
                )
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
        if last:
            try:
                # No decode reads the row of a request prefill answers by
                # itself. An earlier PP stage can leave aux to the last stage.
                if send_aux and not answered_by_prefill(
                    req,
                    disaggregation_mode=self.disaggregation_mode,
                    transfer_backend=self.transfer_backend,
                ):
                    if first_output_id is not None:
                        self.disagg_metadata_buffers.set_buf(req, first_output_id)
                    else:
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

            def _block_scale_suffix_payload():
                # Block scales follow the KV pages they describe: send only the
                # pages past the decode's cached prefix (decode_prefix_len,
                # page-aligned), positionally matching decode's
                # _block_scale_suffix_payload, as _dsa_pages_payload does. Prefix 0
                # sends the same pages as _full_kv_pages_payload.
                return state_page_indices(
                    self.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, req.disagg_decode_prefix_len : seq_len
                    ]
                )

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
                return state_page_indices(
                    self.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, req.disagg_decode_prefix_len : seq_len
                    ]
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

            def _corrector_ring_payload():
                context = self.disagg_prefill_bootstrap_queue.corrector_context
                if context is None:
                    return None
                return context.transfer_rows(int(req.kv.req_pool_idx), seq_len)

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
                StateType.CORRECTOR_RING: _corrector_ring_payload,
                StateType.DSV4_REQUEST_STATE: _request_state_payload,
                StateType.REQUEST_ROW: _request_row_payload,
                StateType.BLOCK_SCALE: _block_scale_suffix_payload,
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

        if self.enable_staging:
            # One sender.send per grid slot; the sender's cumulative page
            # counter marks only the final sub-send of the request's last send
            # as is_last, routing aux/state correctly.
            segments = compute_grid_segments(
                start_idx,
                end_idx,
                req.disagg_decode_prefix_len,
                staging_grid_tokens(get_schedule().chunked_prefill_size, page_size),
            )
        else:
            segments = [(start_idx, end_idx)]

        if (
            own_forward_event is not None
            and getattr(sender, "_next_send_wait_event", None) is None
        ):
            sender._next_send_wait_event = own_forward_event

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
            segment_is_last = last and is_final_segment
            # The last send goes out even when empty: it carries the metadata
            # and state, and the sender concludes on it.
            if len(page_indices) == 0 and not segment_is_last:
                continue
            send_state_indices = state_indices if segment_is_last else None
            aux_kwargs = {} if send_aux else {"send_aux": False}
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
                    **aux_kwargs,
                )
            else:
                sender.send(
                    page_indices,
                    send_state_indices,
                    num_kv_tokens=seg_end - seg_start,
                    **aux_kwargs,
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
        req.end_send_idx = -1
        req.disagg_decode_prefix_len = 0
        req.early_send_prefix_end = None
        req._pd_last_forward_event = None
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
