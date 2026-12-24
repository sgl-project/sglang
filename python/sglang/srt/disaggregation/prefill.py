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
from functools import partial
from http import HTTPStatus
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, List, Mapping, NamedTuple, Optional

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    is_health_check_req,
    page_indices_for_request,
)
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVSender,
    KVTransferError,
)
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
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
    answered_by_prefill,
    build_kv_layer_ids,
    build_staging_slot_metadata,
    defers_decode_allocation,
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
    pp_local_result_key,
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
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.scheduler_components.inflight_steps import InflightStep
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
    has_unprotected_window_branch,
    holds_kv_resources,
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
from sglang.srt.sampling.watermarking.runtime import pd_watermark_policy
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
# A failed or aborted request's release that waits this long for its KV
# transfer to drain is logged.
PREFILL_SEND_DRAIN_REPORT_S = 1.0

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


def _send_takes_host_indices(sender) -> bool:
    """Whether a send takes host-tensor indices: the sender waits on their copy's
    event itself (the schedule stream may wait on the in-flight forward). CP and
    shard filtering read the indices on the scheduler before that wait, so those
    paths need a completed host copy even with CP-TP group sharing, unless the
    sender filters a shard's indices itself once they land."""
    return getattr(sender, "supports_host_tensor_indices", False) and (
        getattr(sender, "filters_shard_indices_after_copy", False)
        if sender.kv_mgr.kv_shard_size > 1
        else not (
            sender.kv_mgr.enable_all_cp_ranks_for_transfer
            and not get_parallel().enable_dsa_cache_layer_split
        )
    )


class _SendPrefetch(NamedTuple):
    """A last send's indices, host copies queued before its forward launched."""

    start: int
    end: int
    decode_prefix_len: int
    pages: torch.Tensor
    ledger_pages: torch.Tensor
    state: tuple  # (state_types, state_indices, ledger_state_indices)
    event: torch.cuda.Event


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


def _transfer_start_layer(*, pool, hf_text_config, split_layer_ids=None) -> int:
    # A pool wrapping one token KV view (its other layers hold state) counts all
    # layers in start_layer, but peer KV lists contain only full-attention
    # layers, so translate to a full-attention-relative offset.
    if pool.layer_router.wrapped_view() is not None:
        split_layer_ids = hf_text_config.full_attention_layer_ids
    # An SWA hybrid lists its full-attention and its sliding-window layers apart:
    # split_layer_ids is the model's list of the kind this offset is for.
    if split_layer_ids is None:
        return pool.start_layer
    return sum(1 for lid in split_layer_ids if lid < pool.start_layer)


def _set_stage_list_offsets(kv_args, *, pool, model_config, layer_shard_enabled):
    # Where this PP stage's entries sit in the lists of a peer holding the model.
    if layer_shard_enabled:
        kv_args.prefill_start_layer = kv_args.prefill_swa_start_layer = (
            pool.layer_shard_start
        )
        return
    full_layer_ids = model_config.full_attention_layer_ids
    swa_layer_ids = model_config.swa_attention_layer_ids
    kv_args.prefill_start_layer = _transfer_start_layer(
        pool=pool,
        hf_text_config=model_config.hf_text_config,
        split_layer_ids=full_layer_ids,
    )
    kv_args.prefill_swa_start_layer = kv_args.prefill_start_layer
    if swa_layer_ids is not None:
        kv_args.prefill_swa_start_layer = _transfer_start_layer(
            pool=pool,
            hf_text_config=model_config.hf_text_config,
            split_layer_ids=swa_layer_ids,
        )
        kv_args.hidden_full_kv_layers = len(full_layer_ids)
        kv_args.hidden_swa_kv_layers = len(swa_layer_ids)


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


def _send_state_indices(scheduler: Scheduler, req: Req, host_indices: bool):
    """The state types, state indices and their page-move-ledger device ids
    of the request's last send."""
    page_size = scheduler.token_to_kv_pool_allocator.page_size

    def state_page_indices(kv_indices: torch.Tensor):
        if not host_indices:
            return kv_to_page_indices(kv_indices, page_size)
        # Copied to the host for the send below, behind the device ids.
        return _DeviceRows(kv_indices[::page_size] // page_size)

    # Most state payloads read token-pool rows and should match the KV
    # range actually materialized on prefill. C128 state is request
    # scoped, so its transfer index must use the logical input length
    # that decode used to register the destination row.
    seq_len = min(req.extend_end, len(req.origin_input_ids))
    c128_seq_len = len(req.origin_input_ids)

    def _mamba_payload():
        state_ids = scheduler.token_to_kv_pool_allocator.state_ids(
            scheduler.req_to_token_pool.state_sub_pool
        )
        req_pool_idx = req.kv.req_pool_idx
        mamba_ids = state_ids.ids(
            scheduler.req_to_token_pool.req_index_to_mamba_index_mapping[
                req_pool_idx : req_pool_idx + 1
            ]
        )
        return _DeviceRows(mamba_ids) if host_indices else mamba_ids.cpu().numpy()

    def _swa_payload(sub_pool=None):
        storage = kv_storage_of(
            scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
        )
        if sub_pool is None:
            sub_pool = window_sub_pool_of(scheduler.token_to_kv_pool_allocator)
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
        kv_indices_full = scheduler.req_to_token_pool.req_to_token[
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
            scheduler.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, req.disagg_decode_prefix_len : seq_len
            ]
        )

    def _minimax_payload():
        return minimax_index_transfer_pages(
            scheduler.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :seq_len],
            page_size=page_size,
            prefix_len=req.disagg_decode_prefix_len,
        )

    def _dsa_pages_payload():
        # Decode already holds the indexer rows of the prefix it cached
        # (decode_prefix_len, page-aligned), and its rows for a prefix
        # still being restored point at no page yet: send only the
        # suffix, positionally matching decode's _dsa_pages_payload.
        return state_page_indices(
            scheduler.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, req.disagg_decode_prefix_len : seq_len
            ]
        )

    def _dsa_tail_payload():
        return get_dsa_tail_state_indices(
            scheduler.token_to_kv_pool_allocator.get_kvcache(),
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
        _pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
        ring_stride = _pool.unified_swa_ring_size
        window_size = _pool.unified_swa_window
        window_start = max(0, seq_len - window_size)
        positions = np.arange(window_start, seq_len, dtype=np.int64)
        state_slot = int(req.kv.req_pool_idx)
        ring_rows = state_slot * ring_stride + (positions % ring_stride)
        return ring_rows.astype(np.int32)

    def _request_state_payload():
        kvcache = scheduler.token_to_kv_pool_allocator.get_kvcache()
        return kvcache.request_state_transfer_indices(
            int(req.kv.req_pool_idx), c128_seq_len
        )

    def _draft_ring_payload():
        ring = scheduler.disagg_prefill_bootstrap_queue.draft_kv_ring
        if ring is None:
            return None
        return ring.transfer_rows(int(req.kv.req_pool_idx), seq_len)

    def _corrector_ring_payload():
        context = scheduler.disagg_prefill_bootstrap_queue.corrector_context
        if context is None:
            return None
        return context.transfer_rows(int(req.kv.req_pool_idx), seq_len)

    def _request_row_payload():
        return np.array([req.kv.req_pool_idx], dtype=np.int32)

    state_types = (
        scheduler.disagg_prefill_bootstrap_queue.kv_manager.kv_args.state_types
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
        scheduler.token_to_kv_pool_allocator.get_kvcache(),
        DeepSeekV4TokenToKVPool,
    ):
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
            dsv4_state_payloads,
        )

        payloads.update(
            dsv4_state_payloads(
                scheduler.req_to_token_pool,
                req.kv.req_pool_idx,
                seq_len,
                page_size,
                prefix_len=req.disagg_decode_prefix_len,
            )
        )
    state_indices = state_indices_per_entry(
        scheduler.disagg_prefill_bootstrap_queue.kv_manager.kv_args,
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
    return state_types, state_indices, ledger_state_indices


def _send_page_indices(
    scheduler: Scheduler, req: Req, start: int, end: int, host_indices: bool
):
    """The pages a send of KV [start, end) takes, and the same pages for the
    page-move ledger (the device pages, while a host copy is in flight)."""
    page_size = scheduler.token_to_kv_pool_allocator.page_size
    raw_kv_indices = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, start:end
    ]
    # Unified memory: req_to_token holds VIRTUAL ids; the transfer needs
    # physical ones. Per segment, since each is its own gather.
    if is_cp_sharded_padded():
        raw_kv_indices = get_cp_sharded_padded_cache_transfer_indices(raw_kv_indices)
    kv_indices = scheduler.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
        raw_kv_indices
    )
    if not host_indices:
        pages = kv_to_page_indices(kv_indices, page_size)
        return pages, pages
    pages = kv_indices[::page_size] // page_size
    return async_d2h(pages), pages


def _prefetch_last_send_indices(scheduler: Scheduler, batch: ScheduleBatch) -> None:
    """Queue the host copies of the indices each request's last send takes
    before the forward that ends its input launches. Queued at the send, after
    the next forward's launch, they wait behind that forward's work on the
    shared hardware queues, and the send waits for them. Unified memory may
    remap ids before the send: not there."""
    if scheduler.enable_staging:
        return
    for req in batch.reqs:
        sender = getattr(req, "disagg_kv_sender", None)
        if sender is None or not _send_takes_host_indices(sender):
            continue
        end = len(req.origin_input_ids)
        if (
            req.extend_end is None
            or req.extend_end < end
            or get_memory().enable_unified_memory
        ):
            continue
        start = req.start_send_idx
        pages, ledger = _send_page_indices(scheduler, req, start, end, True)
        state = _send_state_indices(scheduler, req, True)
        sender.prefetch_send_indices(end)
        event = scheduler.device_module.Event()
        event.record(scheduler.device_module.current_stream())
        req.disagg_send_prefetch = _SendPrefetch(
            start, end, req.disagg_decode_prefix_len, pages, ledger, state, event
        )


def _drop_send_prefetch(req: Req) -> None:
    """Forget a request's queued last-send indices: the send copies them."""
    if getattr(req, "disagg_send_prefetch", None) is None:
        return
    req.disagg_send_prefetch = None
    req.disagg_kv_sender.drop_prefetched_send_indices()


def max_bootstrap_input_len(*, capacity: int, page_size: int, shard_size: int) -> int:
    """Bootstrap prompt limit: the longest prompt admission can ever fit on an
    empty pool. Nothing downstream drops a longer one; it would wait at the
    head of the queue forever."""
    # Strictest check, an ignore_eos request's decode projection: page-rounded
    # prompt, one page per shard, 1 new token and 1 spare token must stay
    # below capacity.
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
        # Requests decode reserved KV for that wait on a metadata buffer.
        self.num_reserved_reqs = 0
        # D-side advertised page size from the PD contract (16 for
        # qwen3); the P server native page size may differ (default 1).
        # _num_pages_to_send must count pages over the contract grid.
        self._contract_page_size: Optional[int] = None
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
        # Heterogeneous PD codec: lazily create the conversion service after
        # the KV pool exists. No-op unless --pd-config is set and the wire
        # dtype is bfloat16; the native send path is unchanged otherwise.
        self.codec_service = None
        self._maybe_init_codec_service()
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
            if (
                self.is_mla_backend
                and get_disagg().pd_data_plane != "codec-staging"
            ):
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
        if self.codec_service is not None:
            # The Mooncake manager owns the bootstrap registration hook; the
            # codec service owns conversion/export. Wire them together after
            # both exist (codec init intentionally runs before kv_manager).
            self.kv_manager.codec_service = self.codec_service
            self.codec_service.set_completion_callback(
                self._on_codec_transfer_done
            )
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
        kv_args.watermark_policy = pd_watermark_policy(
            self.scheduler.tp_worker.model_runner.watermark
        )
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
        _set_stage_list_offsets(
            kv_args,
            pool=self.token_to_kv_pool,
            model_config=self.scheduler.model_config,
            layer_shard_enabled=layer_shard_enabled,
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
        kv_manager = kv_manager_class(
            kv_args,
            DisaggregationMode.PREFILL,
            self.scheduler.server_args,
            self.is_mla_backend,
        )
        # Codec data plane: hand the serving pool views to a backend that
        # reads pages itself; stock managers ignore this.
        kv_manager.bind_kv_source(
            kv_pool=self.scheduler.token_to_kv_pool_allocator.get_kvcache(),
            req_to_token_pool=self.scheduler.req_to_token_pool,
            hf_text_config=(
                self.scheduler.tp_worker.model_runner.model_config.hf_config
            ),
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
        req.disagg_pp_local_result = False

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
        # Count over the PD-contract page grid (D side advertises e.g. 16),
        # not the P server native page size (--page-size default 1). Mixing
        # the two makes staging requests claim 16x the pages and blow the
        # decode staging pool.
        page_size = (
            self._contract_page_size
            or self.scheduler.token_to_kv_pool_allocator.page_size
        )
        return kv_to_page_num(
            len(req.origin_input_ids) - decode_prefix_len,
            page_size,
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
            return True
        return False

    def can_prefill_before_bootstrap(self, req: Req) -> bool:
        """Check eligibility; pause and metadata admission stay in the shared queue."""
        disagg = get_disagg()
        return (
            req.prefill_attempt_count < disagg.optimistic_prefill_attempts
            or defers_decode_allocation(disagg.disaggregation_decode_allocation_policy)
        ) and not (
            _uses_write_through_cache(self.scheduler.tree_cache)
            and has_unprotected_window_branch(req)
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
        num_reserved = 0

        if len(self.queue) == 0:
            self.num_reserved_reqs = 0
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
                        num_reserved += 1
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                elif not self.finalize_bootstrap(req):
                    num_reserved += 1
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
        self.num_reserved_reqs = num_reserved

        return bootstrapped_reqs

    def release_memory_occupation(self):
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()

    def _maybe_init_codec_service(self) -> None:
        """Create the codec conversion service if configured (bf16 wire)."""
        try:
            from sglang.srt.disaggregation.codec.service_init import init_codec_service
            from sglang.srt.disaggregation.codec.startup import session_config_from_fields
            from sglang.srt.disaggregation.utils import resolve_kv_transfer_dtype
            from sglang.srt.runtime_context import get_disagg
            cfg = get_disagg()
            if cfg.pd_data_plane in ("codec", "codec-staging"):
                # The plugin manager/sender own the codec service now.
                return
            if getattr(cfg, "disaggregation_kv_transfer_dtype", "auto") != "bfloat16":
                return
            contract = getattr(cfg, "pd_contract", None)
            fields = getattr(contract, "fields", None)
            if fields is None:
                logger.warning(
                    "--disaggregation-kv-transfer-dtype=bfloat16 without "
                    "--pd-config: codec service not created"
                )
                return
            integrity = fields.integrity
            self._contract_page_size = int(fields.service.page_size)
            native_page_size = (
                self.scheduler.token_to_kv_pool_allocator.page_size
            )
            if fields.service.page_size != native_page_size:
                logger.warning(
                    "codec native page: contract=%s effective=%s; using "
                    "effective page for source addressing (wire pool page is "
                    "chunk-sized separately)",
                    fields.service.page_size,
                    native_page_size,
                )
            session_config = session_config_from_fields(
                fields,
                contract_hash=bytes.fromhex(contract.contract_hash())[:16],
                payload_crc32c=(
                    integrity.payload_crc32c if integrity is not None else False
                ),
                page_size=native_page_size,
            )
            text_config = self.scheduler.tp_worker.model_runner.model_config.hf_config
            self.codec_service = init_codec_service(
                scheduler=self.scheduler,
                session_config=session_config,
                text_config=text_config,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("codec service init failed: %s", exc)

    def _on_codec_transfer_done(self, job) -> None:
        """Tell decode the request is complete once the final chunk is sent."""
        room = getattr(job, "bootstrap_room", -1)
        if room is None or room < 0:
            return
        try:
            kv_mgr = self.kv_manager
            targets = kv_mgr._room_notify_targets(room)
            kv_mgr.send_kv_status_message(
                targets=targets,
                bootstrap_room=room,
                status=KVPoll.Success,
            )
            kv_mgr.update_status(room, KVPoll.Success)
            logger.info(
                "codec transfer complete room=%s rid=%s", room, job.request_id
            )
        except Exception:  # noqa: BLE001
            logger.exception("codec completion notify failed room=%s", room)

    def _maybe_attach_real_codec_grant(self, req: Req) -> None:
        """Attach D's staging slots for one real request to the codec sink.

        Native bootstrap metadata carries D's page ids. One codec pack
        consumes one granted destination page.
        """
        if os.environ.get("SGLANG_PD_CODEC_FAKE_D"):
            return
        room = getattr(req, "bootstrap_room", None)
        sink = getattr(self.kv_manager, "_codec_sink", None)
        if room is None or sink is None:
            return
        attached = getattr(self, "_codec_grant_rids", None)
        if attached is None:
            attached = set()
            self._codec_grant_rids = attached
        if req.rid in attached:
            return
        infos = getattr(self.kv_manager, "transfer_infos", {}).get(room)
        if not infos:
            return
        peer = next(iter(infos))
        info = infos[peer]
        if not peer.keys.kv:
            return
        base = int(peer.remote.bases[peer.keys.kv[0]])
        item_len = (
            int(peer.layout.kv_item_lens[0])
            if peer.layout.kv_item_lens
            else int(peer.layout.kv_item_len)
        )
        slots = [int(i) for i in info.dst_kv_indices]
        if base <= 0 or item_len <= 0 or not slots:
            logger.warning(
                "codec grant skipped: room=%s base=%s item_len=%s slots=%d",
                room,
                base,
                item_len,
                len(slots),
            )
            return
        addrs = [base + slot * item_len for slot in slots]
        lengths = [item_len] * len(addrs)
        sink.attach_grant(req.rid, addrs, lengths)
        attached.add(req.rid)
        logger.info(
            "codec grant attached: rid=%s room=%s pages=%d item_len=%d",
            req.rid,
            room,
            len(addrs),
            item_len,
        )

    def _maybe_attach_fake_codec_sink(self, req: Req) -> None:
        """Debug hook: attach a Mooncake sink backed by fake_codec_d.py.

        No-op unless SGLANG_PD_CODEC_FAKE_D is set. Value:
        "<session_id>,<base_addr>,<stride_bytes>,<slots_per_rank>".
        """
        dump_dir = os.environ.get("SGLANG_PD_CODEC_DUMP_DIR")
        if dump_dir:
            if self.codec_service is None:
                return
            attached = getattr(self, "_codec_fake_grant_rids", None)
            if attached is None:
                attached = set()
                self._codec_fake_grant_rids = attached
            if req.rid in attached:
                return
            from sglang.srt.disaggregation.codec.service_init import (
                attach_dump_sink,
            )
            attach_dump_sink(dump_dir)
            attached.add(req.rid)
            logger.info("codec dump sink attached for rid=%s dir=%s",
                        req.rid, dump_dir)
            return
        spec = os.environ.get("SGLANG_PD_CODEC_FAKE_D")
        if not spec or self.codec_service is None:
            return
        attached = getattr(self, "_codec_fake_grant_rids", None)
        if attached is None:
            attached = set()
            self._codec_fake_grant_rids = attached
        if req.rid in attached:
            return
        session_id, base, stride, slots = spec.split(",")
        base, stride, slots = int(base, 0), int(stride), int(slots)
        from sglang.srt.disaggregation.codec.service_init import attach_sink

        sink = attach_sink(
            session_id=session_id,
            dst_addrs=[0],
            dst_lengths=[0],
            hostname=session_id.split(":", 1)[0],
        )
        rank = self.tp_rank
        addrs = [base + (rank * slots + i) * stride for i in range(slots)]
        sink.attach_grant(req.rid, addrs, [stride] * slots)
        attached.add(req.rid)
        logger.info(
            "codec fake-D sink attached: session=%s rank=%d slots=%d",
            session_id,
            rank,
            slots,
        )

    def _submit_codec_chunk(self, req: Req, last_chunk: bool) -> None:
        """Submit the chunk to the codec conversion worker (bf16 wire path)."""
        try:
            self._maybe_attach_fake_codec_sink(req)
            self._maybe_attach_real_codec_grant(req)
            room = getattr(req, "bootstrap_room", None)
            ok = self.codec_service.submit_chunk(
                request_id=req.rid,
                chunk_start=req.disagg_decode_prefix_len,
                chunk_end=req.extend_end,
                last_chunk=last_chunk,
                req_pool_idx=int(req.kv.req_pool_idx),
                epoch=1,
                src_rank=self.tp_rank,
                # The wire header's request identity is the bootstrap room
                # (numeric, what the D receiver keys its ScatterPlan on).
                room=int(req.bootstrap_room or 0),
                first_token=(int(req.output_ids[-1])
                             if getattr(req, "output_ids", None) else -1),
                prompt_ids=(list(req.origin_input_ids)
                            if getattr(req, "origin_input_ids", None)
                            else []),
            )
            if not ok:
                logger.error("codec chunk submit queue full: rid=%s", req.rid)
        except Exception as exc:  # noqa: BLE001
            logger.error("codec chunk submit failed rid=%s: %s", req.rid, exc)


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
    # Set when --disaggregation-enable-kv-checksum is on.
    kv_checksum_computer: Optional[KvChecksumComputer] = None
    # Results' checkpoint device frees held until their transfer ends, by request.
    disagg_prefill_deferred_frees: Mapping[Req, list] = MappingProxyType({})
    # Event of the newest forward launched before the current iteration of the PP
    # prefill loop, which sets it.
    disagg_prefill_result_wait_event: Optional[object] = None
    # Seconds the release waits (_wait_sends_drained) took since the last poll of
    # the transfer queue; they share one timeout, so transfers that never drain
    # stall a pass once.
    disagg_prefill_release_waited: float = 0.0
    disagg_metadata_buffers: Optional[MetadataBuffers] = None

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
            _drop_send_prefetch(req)
            return

        req.kv.row_rebound = None
        checkpoint_kv_cache(req, cache)
        if req.kv.row_rebound is not False:
            # The queued last-send indices may name slots the tree freed.
            _drop_send_prefetch(req)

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
        if req.disagg_kv_sender is not None:
            # The caller frees the KV next, and a last chunk reads the metadata row.
            self._wait_sends_drained(req.disagg_kv_sender)
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        req.pending_bootstrap = False

    def _wait_sends_drained(self: Scheduler, sender) -> None:
        """Before freeing failed or aborted rows, wait for this rank's transfer
        worker to drop the room's chunks, within the pass's shared timeout.
        A send the backend could not settle is not waited for."""
        # A fake sender queues nothing, also when it is paired with a real manager.
        if not isinstance(sender, CommonKVSender):
            return
        manager, room = sender.kv_mgr, sender.bootstrap_room
        if not manager.awaits_dequeued_chunk(room):
            return
        start = time.monotonic()
        deadline = start + (
            envs.SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT.get()
            - self.disagg_prefill_release_waited
        )
        drained = True
        while manager.awaits_dequeued_chunk(room):
            if time.monotonic() >= deadline:
                drained = False
                break
            self.feed_watchdog()
            time.sleep(PREFILL_INPUT_POLL_INTERVAL_S)
        waited = time.monotonic() - start
        self.disagg_prefill_release_waited += waited
        if not drained or waited >= PREFILL_SEND_DRAIN_REPORT_S:
            logger.warning(
                "The KV release of room %s waited %.3f s for its transfer%s.",
                room,
                waited,
                "" if drained else "; freeing its rows with a chunk still in flight",
            )
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.observe_prefill_release_drain(
                waited, "drained" if drained else "timeout"
            )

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
            or defers_decode_allocation()
        ):
            return
        queued = [*self.waiting_queue, *self.disagg_prefill_bootstrap_queue.queue]
        bootstrapped = [req for req in queued if not req.pending_bootstrap]
        unreserved = [req for req in queued if req.pending_bootstrap]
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

    def signal_prefill_start_decode_readiness(
        self: Scheduler, batch: Optional[ScheduleBatch]
    ) -> None:
        """Signal decode readiness when prefill first schedules a request."""
        if (
            batch is None
            or get_disagg().disaggregation_decode_allocation_policy != "prefill_start"
        ):
            return
        for req in batch.reqs:
            if (
                req.pending_bootstrap
                and not is_aborted(req)
                and req.disagg_kv_sender is not None
            ):
                req.disagg_kv_sender.signal_decode_readiness()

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
        self.signal_prefill_start_decode_readiness(batch)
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

    def _should_retry_disagg_prefill_batch(self: Scheduler) -> bool:
        """Return True to clear skip_batch_creation when a time-deferred batch becomes eligible."""
        return False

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
        poll_transfers_while_waiting = self._is_transfer_wait_polling_enabled()
        poll_hicache_while_waiting = self._is_hicache_wait_polling_enabled()
        batch_result_completion_status = torch.empty(1, dtype=torch.int32, device="cpu")
        # True when intake repeats while the oldest batch result is unfinished.
        waiting_for_batch_result = False
        # Avoid retrying failed batch preparation after every copy poll.
        skip_batch_creation = False
        # Keep the newer forward's batch across unfinished-result passes.
        batch = None
        war_barrier_pending = False

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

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
            # Resume batch creation on completion, new/ready requests, a
            # deferred batch becoming eligible, or an idle step.
            if (
                not waiting_for_batch_result
                or received_inputs
                or bootstrapped_reqs
                or self._should_retry_disagg_prefill_batch()
            ):
                skip_batch_creation = False

            # Keep at most two batches in flight. On shutdown, launch nothing new
            # except the one selection whose MLP-sync gather carries this rank's
            # ShutdownReq to the other attention-DP ranks.
            if (
                should_ingest_requests
                and len(self.inflight_steps) < 2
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
                    _prefetch_last_send_indices(self, batch)
                    batch_result = self.run_batch(batch)
                    if self._war_barrier_is_coarse():
                        # Defer a whole-forward barrier past result processing: it and
                        # the transfer queue mutate no request in this forward (a
                        # continuing chunked one is only read).
                        war_barrier_pending = True
                    else:
                        self._apply_war_barrier()
                    self.inflight_steps.push(InflightStep(batch.copy(), batch_result))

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
                    or (
                        poll_transfers_while_waiting
                        and self.disagg_prefill_transfer_queue
                    )
                ):
                    oldest_batch_result = self.inflight_steps.oldest().result
                    if (
                        not self.gracefully_exit
                        and not self.is_disagg_prefill_batch_result_ready(
                            oldest_batch_result, batch_result_completion_status
                        )
                    ):
                        waiting_for_batch_result = True
                        if poll_transfers_while_waiting:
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
                # Process the oldest batch result.
                oldest = self.inflight_steps.popleft()
                self.process_batch_result(oldest.batch, oldest.result)
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            self.process_disagg_prefill_transfer_queue()

            if war_barrier_pending:
                self._apply_war_barrier()
                war_barrier_pending = False

            # Update last_batch and scheduler status
            self._sched_idled = batch is None
            self.last_batch = batch
            waiting_for_batch_result = False
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def is_disagg_prefill_batch_result_ready(
        self: Scheduler,
        batch_result: GenerationBatchResult,
        batch_result_completion_status: torch.Tensor,
    ) -> bool:
        # 0: the copy has not been submitted, so polling cannot make progress.
        state = 0
        if batch_result.copy_done is not None:
            # 1: copy unfinished; 2: copy finished locally.
            state = 2 if batch_result.copy_done.query() else 1
        if self.dp_tp_group.world_size > 1:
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
        # A final send writes the request's customized_info into the metadata
        # row decode reads. The consumer of the step's auxiliary output may add
        # to it, so with such an output these sends wait until it is consumed.
        held_final_sends: List[Req] = []
        assert batch.spec_info is result.next_draft_input
        draft_topk_p = None
        draft_topk_index = None
        draft_hidden_states = None
        draft_dsa_topk_indices = None
        if self.spec_algorithm.is_eagle() and result.next_draft_input is not None:
            buffers = self.disagg_metadata_buffers
            metadata_on_device = (
                isinstance(buffers, MetadataBuffers) and buffers.on_device
            )
            draft_host = None if metadata_on_device else result.prefill_draft_host
            if draft_host is not None:
                draft_topk_p = draft_host.topk_p
                draft_topk_index = draft_host.topk_index
                draft_hidden_states = draft_host.hidden_states
                draft_dsa_topk_indices = draft_host.dsa_topk_indices
            elif any(req is not batch.chunked_req for req in batch.reqs):
                draft_input = result.next_draft_input
                if metadata_on_device:
                    draft_topk_p = draft_input.topk_p
                    draft_topk_index = draft_input.topk_index
                    draft_hidden_states = draft_input.hidden_states
                    draft_dsa_topk_indices = draft_input.dsa_topk_indices
                    if draft_hidden_states.device.type not in ("cpu", "meta"):
                        stream = torch.get_device_module(
                            draft_hidden_states.device
                        ).current_stream()
                        for tensor in (
                            draft_topk_p,
                            draft_topk_index,
                            draft_hidden_states,
                            draft_dsa_topk_indices,
                        ):
                            if tensor is not None:
                                tensor.record_stream(stream)
                else:
                    draft_topk_p = draft_input.topk_p.to("cpu", non_blocking=False)
                    draft_topk_index = draft_input.topk_index.to(
                        "cpu", non_blocking=False
                    )
                    draft_hidden_states = draft_input.hidden_states.to(
                        "cpu", non_blocking=False
                    )
                    if draft_input.dsa_topk_indices is not None:
                        draft_dsa_topk_indices = draft_input.dsa_topk_indices.to(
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
                if draft_hidden_states is not None:
                    req.output_topk_p = draft_topk_p[i].clone()
                    req.output_topk_index = draft_topk_index[i].clone()
                    req.hidden_states_tensor = draft_hidden_states[i].clone()
                    if draft_dsa_topk_indices is not None:
                        req.output_dsa_topk_indices = draft_dsa_topk_indices[i].clone()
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
                if defers_decode_allocation():
                    if req.pending_bootstrap and self._can_send_kv_on_transfer_info():
                        if auxiliary_output is None or answered_by_prefill(
                            req,
                            disaggregation_mode=self.disaggregation_mode,
                            transfer_backend=self.transfer_backend,
                        ):
                            self.send_kv_on_transfer_info(req)
                            req.disagg_kv_sender.signal_decode_readiness()
                        else:
                            held_final_sends.append(req)
                    else:
                        req.disagg_kv_sender.signal_decode_readiness()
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
                        if not result.skipped_output_comm:
                            self.send_kv(req)
                        else:
                            # Off the PP output ring the token is a placeholder.
                            self.send_kv(req, send_aux=False)
                    else:
                        held_final_sends.append(req)
                    # Heterogeneous PD codec: submit the completed chunk to the
                    # conversion worker when the service is active.
                    queue = self.disagg_prefill_bootstrap_queue
                    if queue.codec_service is not None:
                        queue._submit_codec_chunk(req, last_chunk=True)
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
                if req.pending_bootstrap:
                    self.send_kv_on_transfer_info(req)
                    req.disagg_kv_sender.signal_decode_readiness()
                else:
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
        # A new pass for the release waits' shared timeout.
        self.disagg_prefill_release_waited = 0.0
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
        # Source holds are rank-local. Include them in the poll consensus so
        # peers retire the same requests and keep matching collective inputs.
        success_blocked = [
            not req.pending_bootstrap and self._codec_src_still_read(req)
            for req in transfer_queue
        ]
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
                success_blocked=success_blocked,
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
                success_blocked=success_blocked,
            )

        # Check .poll() for the reqs in disagg_prefill_transfer_queue. If Success, respond to the client and remove it from the queue
        for i, (req, poll) in enumerate(zip(transfer_queue, polls)):
            if (
                req.pending_bootstrap
                and req.kv_sent_on_transfer_info
                and poll != KVPoll.Bootstrapping
            ):
                if (
                    poll == KVPoll.WaitingForInput
                    and req.disagg_kv_sender.consume_dropped_for_decode_prefix()
                ):
                    req.kv_sent_on_transfer_info = False
                    req.disagg_kv_sender.reset_for_resend()
                else:
                    # The event queued its send: the request is handled below as
                    # one in transfer, a failure included.
                    self.finish_bootstrap_after_send(req)
            if req.pending_bootstrap:
                # Parked: prefill finished before bootstrap completed.
                if self.handle_pending_bootstrap(req, poll):
                    self.send_kv(req)
                    queue = self.disagg_prefill_bootstrap_queue
                    if queue.codec_service is not None:
                        queue._submit_codec_chunk(req, last_chunk=True)
                elif (
                    poll == KVPoll.Bootstrapping
                    and not defers_decode_allocation()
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
                    and not defers_decode_allocation()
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
                self.handle_inflight_transfer_failure(
                    req, requested_abort=i in requested_aborts
                )
                release_ops.append(partial(self._release_failed_transfer_req, req))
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

    def _release_failed_transfer_req(self: Scheduler, req: Req) -> None:
        # Recording the failure cleared the room. Hold deferred frees until the
        # early-sent last chunk no longer reads those pages, or the wait expires.
        self._wait_sends_drained(req.disagg_kv_sender)
        self._apply_deferred_frees(req)
        self.request_retirer.release(req, checkpoint=False)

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
        owns_resources = holds_kv_resources(req) or req.metadata_buffer_index >= 0
        if not owns_resources:
            # A bootstrap failure or earlier abort already retired it.
            return False

        if req.to_finish is not None and not req.finished():
            req.update_finish_state()
        self.release_prefill_sender(req, abort_sender=True)
        self.request_retirer.release(req, checkpoint=False)
        return True

    def _codec_src_still_read(self: Scheduler, req: Req) -> bool:
        """True while the codec conversion may still read this request's
        source KV; the release path must keep the slot parked until clear,
        or a reused slot would feed another request's data to the wire."""
        svc = self.disagg_prefill_bootstrap_queue.codec_service
        if svc is None or not req.kv.holds_kv:
            return False
        return svc.src_held(int(req.kv.req_pool_idx))

    def _codec_cancel_src(self: Scheduler, req: Req) -> bool:
        """Abort/failure paths: drop the request's queued codec conversions
        and wait (bounded) for the running one to stop reading the source.
        True when the source is confirmed free (or codec is not active)."""
        svc = self.disagg_prefill_bootstrap_queue.codec_service
        if svc is None or not req.kv.holds_kv:
            return True
        report = svc.cancel_request(int(req.kv.req_pool_idx))
        if not report["cleared"]:
            logger.warning("codec source cancel incomplete rid=%s: %s",
                           req.rid, report)
            return False
        return True

    def _release_codec_source(self: Scheduler, req: Req) -> bool:
        """Release the request's source slot whichever codec path is active:
        the queue-owned service (``pd_data_plane=codec``) or the plugin sender
        (``codec-staging``, bound source slot)."""
        queue = getattr(self, "disagg_prefill_bootstrap_queue", None)
        if queue is not None and queue.codec_service is not None:
            return self._codec_cancel_src(req)
        sender = req.disagg_kv_sender
        if sender is None:
            return True
        return sender.release_source()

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
        If decode reports a non-zero cached prefix, the speculative zero-prefix
        send is dropped and rebuilt on the scheduler thread with that prefix."""
        self.disagg_prefill_bootstrap_queue.init_sender(req, decode_prefix_len=0)
        req.disagg_kv_sender.set_speculative_zero_prefix(True)
        try:
            self.send_kv(req)
        finally:
            req.disagg_kv_sender.set_speculative_zero_prefix(False)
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
        queued = list(bootstrap_queue.queue)
        local_result = None
        if self._pp_pd_local_result_on:
            local_result = []
            if bootstrap_queue.pp_rank == 0:
                local_result = [
                    all(
                        bootstrap_queue.kv_manager.request_status.collect(
                            pp_local_result_key(req.bootstrap_room)
                        )
                    )
                    for req in queued
                ]
        queued_polls, waiting_polls, parked_polls = (
            poll_and_all_reduce_prefill_pp_sections(
                [
                    [req.disagg_kv_sender for req in reqs]
                    for reqs in (queued, waiting, parked)
                ],
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
                self.pp_group,
                bootstrap_queue.pp_rank,
                bootstrap_queue.pp_size,
                bootstrap_queue.pp_poll_send_window,
                P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
                local_result=local_result,
            )
        )
        self._drop_failed_waiting_bootstrap(waiting=waiting, polls=waiting_polls)
        bootstrapped = bootstrap_queue.move_bootstrapped(dst, polls=queued_polls)
        if local_result is not None:
            for req, eligible in zip(queued, local_result, strict=True):
                req.disagg_pp_local_result = eligible and not req.pending_bootstrap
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
                # A chunk that waited or was skipped leaves extend_end at
                # prefix_len: it computed no new KV to checkpoint or send.
                computed = req.extend_end > req.prefix_len
                if computed:
                    self.checkpoint_disagg_prefill(req)

                if not self.check_bootstrap(req):
                    # A failed bootstrap released the request, emptying the slot.
                    if (
                        not is_aborted(req)
                        and not defers_decode_allocation()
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

    def send_kv(
        self, req: Req, end_idx: Optional[int] = None, send_aux: bool = True
    ) -> None:
        """Send the request's KV computed so far, or up to end_idx. The send that
        reaches the end of the input is the request's last."""
        if end_idx is None:
            end_idx = min(req.extend_end, len(req.origin_input_ids))
        if end_idx == len(req.origin_input_ids) and self._forget_early_sent_last_chunk(
            req
        ):
            return  # Sent when this stage's forward of it ended.
        self._send_kv(req, end_idx, send_aux=send_aux)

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
        host_indices = _send_takes_host_indices(sender)
        # Indices queued before this request's last forward launched (only for
        # the last send, from start_send_idx then; a later page-aligned start
        # takes their tail).
        prefetched = getattr(req, "disagg_send_prefetch", None) if last else None
        if prefetched is not None:
            req.disagg_send_prefetch = None
        if not (
            prefetched is not None
            and last
            and host_indices
            and not self.enable_staging
            and prefetched.end == end_idx
            and prefetched.decode_prefix_len == req.disagg_decode_prefix_len
            and start_idx >= prefetched.start
            and (start_idx - prefetched.start) % page_size == 0
        ):
            prefetched = None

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

            state_types, state_indices, ledger_state_indices = (
                prefetched.state
                if prefetched is not None
                else _send_state_indices(self, req, host_indices)
            )
            computer: Optional[KvChecksumComputer] = self.kv_checksum_computer
            if computer is not None:
                if is_health_check_req(req):
                    digest = signature = 0
                else:
                    # The pages past the prefix decode promised at bootstrap, and
                    # the state rows this send ships; decode digests its own.
                    page_indices_gpu = page_indices_for_request(
                        self, req, end_idx, start_idx=req.disagg_decode_prefix_len
                    )
                    digest = computer.compute(page_indices_gpu, ledger_state_indices)
                    signature = (
                        self.disagg_prefill_bootstrap_queue.kv_checksum_signature
                    )
                # The last segment's send below carries the metadata row.
                self.disagg_metadata_buffers.set_kv_checksum(req, digest, signature)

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

        sender = req.disagg_kv_sender
        sender.bind_source_slot(int(req.kv.req_pool_idx))
        # Native-bootstrap codec mode: the stock handshake still runs, but the
        # codec worker carries this chunk's KV as PDW2 frames. A native send
        # would write raw KV into the same staging addresses and corrupt them.
        # The FAKE backend is excluded: its send only marks has_sent, which
        # the fake sender's poll needs.
        codec_carries_kv = (
            self.disagg_prefill_bootstrap_queue.codec_service is not None
            and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
        )

        for seg_start, seg_end in segments:
            is_final_segment = seg_end == end_idx
            indices_event = None
            if prefetched is not None:
                skip = (seg_start - prefetched.start) // page_size
                page_indices = prefetched.pages[skip:]
                ledger_page_indices = prefetched.ledger_pages[skip:]
                indices_event = prefetched.event
            else:
                page_indices, ledger_page_indices = _send_page_indices(
                    self, req, seg_start, seg_end, host_indices
                )
                if host_indices:
                    indices_event = self.device_module.Event()
                    indices_event.record(self.device_module.current_stream())
            segment_is_last = last and is_final_segment
            if codec_carries_kv:
                if last and is_final_segment:
                    self._enqueue_codec_aux_only(sender, req)
                logger.debug(
                    "codec carries KV: skip native send rid=%s room=%s "
                    "segment=[%d,%d)", req.rid, req.bootstrap_room,
                    seg_start, seg_end,
                )
                continue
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

    def _enqueue_codec_aux_only(self, sender, req: Req) -> None:
        """Send the first-token/aux metadata through the stock transfer path
        while the codec carries the KV bytes.

        The stock worker sends aux in the last chunk; codec mode skips the
        native KV send entirely, so enqueue an aux-only request with no KV
        indices. send_kvcache sees an empty index list, the aux write still
        runs, and conclude_transfer marks the room done.
        """
        room = getattr(req, "bootstrap_room", None)
        aux_index = getattr(sender, "aux_index", None)
        if room is None or aux_index is None:
            return
        try:
            self.disagg_prefill_bootstrap_queue.kv_manager.add_transfer_request(
                bootstrap_room=room,
                kv_indices=np.empty(0, dtype=np.int32),
                index_slice=slice(0, 0),
                is_last_chunk=True,
                aux_index=aux_index,
                state_indices=None,
                num_kv_tokens=0,
            )
            logger.info(
                "codec aux-only enqueued: rid=%s room=%s aux_index=%s",
                req.rid, room, aux_index,
            )
        except Exception:  # noqa: BLE001 - aux is best effort here
            logger.exception("codec aux-only enqueue failed rid=%s", req.rid)

    def optimistic_release_and_requeue(self: Scheduler, req: Req) -> None:
        """Release KV cache and requeue an optimistic prefill request."""
        if not req.try_restore_grammar():
            reason = FINISH_ABORT(
                "Cannot restore grammar for optimistic prefill retry.",
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
            self.release_prefill_sender(req, abort_sender=True)
            self.request_retirer.abort(
                req, reason=reason, finished_reason=reason.to_json()
            )
            return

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
        self._release_codec_source(req)
        release_kv_cache(req, self.tree_cache, checkpoint=False)
        req.discard_unsent_output()
        req.reset_for_retract()
        req.start_send_idx = 0
        req.end_send_idx = -1
        req.disagg_decode_prefix_len = 0
        req.early_send_prefix_end = None
        req.pending_bootstrap = True
        req.time_stats.reset_prefill_retry_time()
        req.advance_cache_request_handle()
        # A fresh lookup budget for the new attempt, as after a retraction.
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = yielded_prefix_len or None
        if req.prefill_attempt_count >= max_attempts and not defers_decode_allocation():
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
