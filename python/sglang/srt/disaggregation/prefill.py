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
from http import HTTPStatus
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import msgspec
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
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.utils import (
    KV_POLL_VETOED,
    KV_POLL_VOID,
    RELEASE_VOID,
    CustomizedInfoError,
    KVClassType,
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    all_reduce_flags,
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
    poll_and_all_reduce_prefill_pp_sections_void,
    prepare_abort,
    setup_state_kv_args,
)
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
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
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
)
from sglang.srt.utils import is_npu, rank_consensus_checker
from sglang.srt.utils.device import async_d2h

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import KVCache

logger = logging.getLogger(__name__)

# H389: a host-index sender's DSA state pages take the same async copy as its KV pages;
# the transfer worker waits on the send's indices_event before reading either.
_DSA_STATE_ASYNC = os.environ.get("SGLANG_PD_DSA_STATE_ASYNC_INDICES", "0") == "1"
# Validation: [sends left, checked, mismatches]; compares the first N sends per rank
# with the blocking copy, then stops so later sends add no sync.
_DSA_STATE_ASYNC_VALIDATE = [
    int(os.environ.get("SGLANG_PD_DSA_STATE_ASYNC_VALIDATE_SENDS", "0")), 0, 0
]


def _validate_dsa_state_pages(pages: np.ndarray, kv_indices: torch.Tensor, page_size: int) -> None:
    # The blocking copy syncs the stream, so the earlier async copy behind `pages` has landed.
    expected = kv_to_page_indices(kv_indices, page_size)
    state = _DSA_STATE_ASYNC_VALIDATE
    state[0] -= 1
    state[1] += 1
    state[2] += int(not np.array_equal(pages, expected))
    if state[1] % 100 == 0 or state[0] == 0:
        logger.info(
            "DSA_STATE_ASYNC_VALIDATE pp_rank=%d checked=%d mismatches=%d%s",
            get_parallel().pp_rank, state[1], state[2], " done" if state[0] == 0 else "",
        )

# The default window of a window payload: the scheduler's sliding window.
_SCHEDULER_WINDOW = object()

# TP=1 yield between polls of a pending result. An initial heuristic rather
# than a tuned value: long enough that the bootstrap, transfer and cache
# threads reliably win the GIL even when the input socket is empty, and far
# below the duration of any prefill forward, so it adds no visible latency.
PREFILL_INPUT_POLL_INTERVAL_S = 0.0001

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


def kv_addressed_by_token_pages(state_types: Sequence[StateType]) -> bool:
    """A hit prefix moves as token page ids, valid for every KV buffer only when
    no window, ring or state layer group has indices of its own (DSA is paged)."""
    return set(state_types) <= {StateType.DSA}


def _hit_prefix_release_enabled(
    tree_cache: object, *, state_types: Sequence[StateType]
) -> bool:
    if not envs.SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE.get():
        return False
    eligible = (
        get_disagg().disaggregation_decode_allocation_policy == "prefill_complete"
        and not envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        and not _uses_write_through_cache(tree_cache)
        and kv_addressed_by_token_pages(state_types)
    )
    if not eligible:
        logger.warning(
            "SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE is off on prefill: it needs the "
            "prefill_complete policy, no staging buffer, no write-through cache "
            "and one full-attention KV layer group"
        )
    return eligible


def _pp_own_send_enabled() -> bool:
    if os.environ.get("SGLANG_DISAGG_PP_PREFILL_OWN_SEND", "0") != "1":
        return False
    parallel = get_parallel()
    # The ranks of a stage must agree on whether it sent (get_rids takes the
    # lowest of their polls), and an own send adds no reduce for that.
    eligible = parallel.attn_tp_size == 1 and parallel.attn_cp_size == 1
    if eligible:
        logger.info(
            "PP prefill stages send a parked request's last KV chunk on their own "
            "metadata (SGLANG_DISAGG_PP_PREFILL_OWN_SEND)"
        )
    else:
        logger.warning(
            "SGLANG_DISAGG_PP_PREFILL_OWN_SEND is off: it needs attention TP 1 and CP 1"
        )
    return eligible


def _transfer_start_layer(*, pool, hf_text_config) -> int:
    # A pool wrapping one token KV view (its other layers hold state) counts all
    # layers in start_layer, but peer KV lists contain only full-attention
    # layers, so translate to a full-attention-relative offset.
    if pool.layer_router.wrapped_view() is None:
        return pool.start_layer
    return sum(
        1 for lid in hf_text_config.full_attention_layer_ids if lid < pool.start_layer
    )


def max_bootstrap_input_len(*, capacity: int, page_size: int, shard_size: int) -> int:
    """Bootstrap prompt limit; sharded admission never fits a longer prompt."""
    if shard_size == 1:
        return capacity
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


class HitPrefixReleaseStats(msgspec.Struct):
    """Cumulative, this stage: loaded hit prefixes given back at prefill complete."""

    released_reqs: int = 0
    released_tokens: int = 0
    # Eligible, but a landing retry keeps its prefix for the full send.
    kept_reqs: int = 0
    # Decode asked for less than the released prefix; the send failed.
    send_refused: int = 0
    # Released below the loaded hit: its pages past the landable length were
    # the request's only copy, so the send carries them.
    landable_capped_reqs: int = 0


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
    ):
        parallel = get_parallel()
        self.token_to_kv_pool = token_to_kv_pool
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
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
        self.pp_poll_sync_work_list: List = []
        # Retraction recomputes whose room's previous request has not been
        # released yet; see add().
        self.room_waiters = IndexedReqList(
            ListKind.PD_ROOM_WAITERS,
            abort=self._abort_room_waiters,
            req_of=lambda waiter: waiter[0],
        )
        self.hit_prefix_stats = HitPrefixReleaseStats()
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
        # Give back a request's loaded hit prefix after its forward; decode
        # lands it from its source (DecodePreallocQueue.attach_hit_prefix_lander).
        self.release_hit_prefix = _hit_prefix_release_enabled(
            scheduler.tree_cache, state_types=self.kv_manager.kv_args.state_types
        )
        if _pp_own_send_enabled():
            self.scheduler._configure_own_send()
        self.kv_checksum_signature = 0
        if get_disagg().disaggregation_enable_kv_checksum:
            kv_args = self.kv_manager.kv_args
            self.kv_checksum_signature = kv_layout_signature(kv_args)
            self.scheduler.kv_checksum_computer = KvChecksumComputer(
                device=torch.device(f"cuda:{get_device().gpu_id}"),
                kv_data_ptrs=kv_args.kv_data_ptrs,
                kv_item_lens=kv_args.kv_item_lens,
                state_data_ptrs=kv_args.state_data_ptrs,
                state_item_lens=kv_args.state_item_lens,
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
        kv_args.prefill_end_layer = (
            kv_args.prefill_start_layer + len(kv_data_ptrs)
            if layer_shard_enabled
            else getattr(self.token_to_kv_pool, "end_layer", None)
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

    def create_sender(self, req: Req, num_kv_heads: int) -> bool:
        """Create a KV sender for the request without enqueuing it.
        Returns False if the request exceeds KV capacity."""
        if self._check_if_req_exceed_kv_capacity(req):
            return False

        backend = (
            TransferBackend.FAKE
            if req.bootstrap_host == FAKE_BOOTSTRAP_HOST
            else self.transfer_backend
        )
        kv_sender_class = get_kv_class(backend, KVClassType.SENDER)

        req.disagg_kv_sender = kv_sender_class(
            mgr=self.kv_manager,
            bootstrap_addr=f"{req.bootstrap_host}:{self.bootstrap_port}",
            bootstrap_room=req.bootstrap_room,
            req_has_disagg_prefill_dp_rank=req.disagg_prefill_dp_rank is not None,
        )
        self._process_req(req)
        req.pending_bootstrap = True
        return True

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

        self.init_sender(req)
        req.pending_bootstrap = False
        return True

    def init_sender(self, req: Req) -> None:
        req.time_stats.set_bootstrap_done_time()
        decode_prefix_len = req.disagg_kv_sender.pop_decode_prefix_len()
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
        # Rejected at intake: `set_finish_with_abort` left the verdict in
        # `to_finish`, which `finished()` does not read, and swapped the prompt
        # for a one-token stub. Bootstrapping it costs a handshake, a metadata
        # buffer and a forward pass before anything unwinds it.
        if is_unadmitted_reject(req):
            self.scheduler.retire_unadmitted_request(req)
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
            self.room_waiters.join([(req, num_kv_heads)])
            return
        if not self.create_sender(req, num_kv_heads):
            return
        self.queue.join([req])

    def admit_room_waiters(self) -> None:
        """Enqueue the waiting recomputes whose rooms have been released."""
        if not self.room_waiters:
            return
        deferred = self.kv_manager.deferred_bootstrap
        waiters = list(self.room_waiters.items())
        self.room_waiters.clear()
        for req, num_kv_heads in waiters:
            if deferred.awaits_release(req.bootstrap_room):
                self.room_waiters.join([(req, num_kv_heads)])
            elif self.create_sender(req, num_kv_heads):
                self.queue.join([req])

    def _abort_room_waiters(self, recv_req: AbortReq) -> None:
        # Waiters have no sender yet and hold no KV.
        for req in self.room_waiters.take(lambda req: recv_req.matches(req.rid)):
            logger.debug(f"Abort room-waiting request. {req.rid=}")
            self.scheduler.request_retirer.abort(
                req, finished_reason=recv_req.finished_reason
            )

    def extend(self, reqs: List[Req], num_kv_heads: int) -> None:
        for req in reqs:
            self.add(req, num_kv_heads)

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
            req.time_stats.trace_ctx.abort(abort_info={"reason": message})
            prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
            self.scheduler.output_streamer.stream_output([req], req.return_logprob)
            return True
        return False

    def _process_req(self, req: Req) -> None:
        """
        Set max_new_tokens = 1, so PrefillAdder memory estimation is accurate
        """
        req.sampling_params.max_new_tokens = 1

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
    def pop_bootstrapped(self, polls: Optional[List[int]] = None) -> List[Req]:
        """Pop the reqs which have finished bootstrapping.

        ``polls`` is a PP consensus poll of ``self.queue`` the caller already synced.
        """

        if polls is None:
            self.admit_room_waiters()
        bootstrapped_reqs = []
        indices_to_remove = set()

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
                self.pp_poll_sync_work_list,
            )
        else:
            polls = poll_and_all_reduce_attn_cp_tp_group(
                [req.disagg_kv_sender for req in queue],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
            )

        for i, (req, poll) in enumerate(zip(queue, polls)):
            if poll == KVPoll.Failed:
                self.scheduler.handle_bootstrap_failure(req)
                indices_to_remove.add(i)
            elif poll == KVPoll.Bootstrapping:
                if not req.is_retracted and self.can_prefill_before_bootstrap(req):
                    if not self.ensure_metadata_buffer(req):
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                    bootstrapped_reqs.append(req)
                    indices_to_remove.add(i)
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
                indices_to_remove.add(i)
                req.time_stats.set_wait_queue_entry_time()
                req.arrival_processed_tokens = self.scheduler.processed_tokens_counter
            else:
                raise RuntimeError(
                    f"Unexpected poll state {poll} for req {req.rid} in pop_bootstrapped"
                )

        self.queue.leave([queue[i] for i in indices_to_remove])

        return bootstrapped_reqs

    def release_memory_occupation(self):
        self.queue.clear()
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()


class SchedulerDisaggregationPrefillMixin:
    """
    Mixin for Scheduler to handle disaggregation prefill
    """

    disagg_void_recompute = False
    # Requeues after a failed KV load so far; every PP stage counts the same ones.
    disagg_void_retries = 0
    # Free a request's loaded hit prefix at prefill complete (_release_hit_prefix).
    disagg_release_hit_prefix = False
    # PP own send (_resolve_parked_own_send), None when off: rid -> whether this
    # stage sent, from the first consensus poll that left the request parked.
    disagg_own_sends: Optional[Dict[str, bool]] = None

    def _configure_void_recompute(self: Scheduler, enabled: bool) -> None:
        """Select void handlers when the linker attaches, before serving requests.

        Atrium attaches its linker after Scheduler.__init__. The cache invokes
        this callback at attachment; disabled handlers retain the base loops.
        """
        self.disagg_void_recompute = enabled
        for name in (
            'process_disagg_prefill_transfer_queue',
            'handle_inflight_transfer_failure',
            '_retire_aborted_prefill_result',
            'handle_bootstrap_failure',
            'pop_bootstrapped_and_resolve_parked_pp',
            '_resolve_parked_bootstrap',
            '_pp_pd_get_prefill_transferred_ids',
        ):
            if enabled:
                setattr(self, name, getattr(self, name + "_void"))
            else:
                self.__dict__.pop(name, None)
        mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        mgr.void_recompute = enabled
        mgr._void_rooms = set() if enabled else None
        if enabled:
            from collections import deque

            mgr._rebind_queue = deque()
            mgr._rebind_gens = {}
            mgr._rebind_early = {}
            self.disagg_void_rids = set()
        else:
            mgr._rebind_queue = None
            mgr._rebind_gens = None
            mgr._rebind_early = None
            self.__dict__.pop("disagg_void_rids", None)
        if self.disagg_own_sends is not None:
            self._configure_own_send()

    def _configure_own_send(self: Scheduler) -> None:
        # One handler with and without void recompute, so also set after that choice.
        self.disagg_own_sends = {}
        self._resolve_parked_bootstrap = self._resolve_parked_own_send

    def maybe_prefetch_staging_for_batch(self: Scheduler, batch: ScheduleBatch) -> None:
        """Pre-send STAGING_REQ so decode allocates staging during GPU forward."""
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        prefetch = getattr(kv_mgr, "_prefetch_staging_reqs", None)
        if prefetch is None:
            return
        lazy = envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
        for req in batch.reqs:
            room = getattr(req, "bootstrap_room", None)
            if room is not None and room in kv_mgr.transfer_infos:
                if lazy and req.extend_end is not None:
                    prefetch(room, upto_tokens=req.extend_end)
                else:
                    prefetch(room)

    def _mark_prefill_complete(self: Scheduler, req: Req) -> None:
        released = (
            self._release_hit_prefix(req) if self.disagg_release_hit_prefix else 0
        )
        if released:
            req.disagg_kv_sender.mark_prefill_complete(released_prefix_len=released)
        else:
            req.disagg_kv_sender.mark_prefill_complete()

    def _release_hit_prefix(self: Scheduler, req: Req) -> int:
        """Free the hit prefix this stage loaded for the request, right after its
        forward; decode lands it from its source. Returns the freed length."""
        queue = self.disagg_prefill_bootstrap_queue
        kv = req.kv
        page_size = self.token_to_kv_pool_allocator.page_size
        hit = req.materialized_host_hit_len() // page_size * page_size
        landable = req.disagg_hit_prefix_landable_len
        loaded = hit
        if landable is not None:
            loaded = min(hit, landable // page_size * page_size)
        if (
            loaded == 0
            or kv.cache_protected_len
            # A released prefix must never reach the tree (checkpoint_kv_cache).
            or not req.skip_radix_cache_insert
            # Decode's retry, should the prefix not land, is a rebootstrap.
            or not req.resumable_by_rebootstrap
        ):
            return 0
        if req.disagg_keep_hit_prefix:
            queue.hit_prefix_stats.kept_reqs += 1
            return 0
        self.tree_cache.free_kv_row(kv, [(0, loaded)])
        kv.release_prefix(loaded)
        stats = queue.hit_prefix_stats
        stats.released_reqs += 1
        stats.released_tokens += loaded
        stats.landable_capped_reqs += loaded < hit
        if stats.released_reqs % 256 == 0:
            logger.info("Hit prefix release: %s", stats)
        return loaded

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
        """Release a retiring request's KV send: its pending chunk entry and
        metadata buffer. ``abort_sender`` aborts a live sender and clears its
        room; a failed one already concluded through ``failure_exception``."""
        self.clear_pending_chunk_send(req)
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
        failed = set()
        for req, poll in zip(candidates, polls):
            if poll == KVPoll.Failed:
                self.handle_bootstrap_failure(req)
                failed.add(req)
            elif (
                poll == KVPoll.WaitingForInput
                and req.pending_bootstrap
                and not should_force_retry(req)
            ):
                # Optimistic requests reserved a metadata buffer when popped, so
                # finalize cannot fail here; if it ever does, the request stays
                # pending and the post-forward check resolves it.
                self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)
        self.waiting_queue.leave(failed)

    def has_bootstrapped_waiting_req(self: Scheduler) -> bool:
        return any(
            not req.pending_bootstrap and not is_aborted(req)
            for req in self.waiting_queue
        )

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

            # Receive requests
            self.ingest_requests()
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                continue
            self.waiting_queue.join(
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
            )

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
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                self._yield_gil_if_needed()
                continue
            bootstrapped_reqs = (
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
                if should_ingest_requests
                else []
            )
            self.waiting_queue.join(bootstrapped_reqs)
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
                and not self._deferred_input_requests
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
                    batch_result = self.run_batch(batch)
                    if self._war_barrier_is_coarse():
                        # Defer a whole-forward barrier past result processing: it and
                        # the transfer queue mutate no request in this forward (a
                        # continuing chunked one is only read).
                        war_barrier_pending = True
                    else:
                        self._apply_war_barrier()
                    self.result_queue.append((batch.copy(), batch_result))
                else:
                    batch_result = None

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
                    oldest_batch_result = self.result_queue[0][1]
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
                oldest_batch, oldest_batch_result = self.result_queue.popleft()
                self.process_batch_result(oldest_batch, oldest_batch_result)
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
        if self.dp_tp_group.world_size > 1:
            batch_result_completion_status.fill_(state)
            torch.distributed.all_reduce(
                batch_result_completion_status,
                op=torch.distributed.ReduceOp.MIN,
                group=self.dp_tp_cpu_group,
            )
            state = batch_result_completion_status.item()
        if state == 0:
            # Every rank must submit delayed sampling before entering this wait.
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
        # Keep this hook target on the class: Atrium's AFTER hook must still run.
        if self.disagg_void_recompute:
            return self.process_batch_result_disagg_prefill_void(batch, result)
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
        if (
            self.enable_unified_cache_external_linker
            and self.tree_cache.external_linker_finishes_itself
        ):
            # The forward is past its layer waits (PP synchronized on its event
            # before this call): a failed load is known now, before any of the
            # batch's KV goes to decode.
            failed = self.tree_cache.drop_failed_external_loads(batch.reqs)
            if self.chunked_req in failed:
                self._pending_chunked_abort_req = self.chunked_req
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
        assert batch.spec_info is result.next_draft_input
        draft_input = result.next_draft_input
        draft_hidden_states_cpu = None
        draft_dsa_topk_indices_cpu = None
        if self.spec_algorithm.is_eagle() and draft_input is not None:
            draft_topk_p = draft_input.topk_p
            draft_topk_index = draft_input.topk_index
            if result.prefill_host_draft is not None:
                (
                    draft_topk_p,
                    draft_topk_index,
                    draft_hidden_states_cpu,
                    draft_dsa_topk_indices_cpu,
                ) = result.prefill_host_draft
            else:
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
                    self.optimistic_release_and_requeue(req, self.prefill_launched_reqs)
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
                    self.prefill_launched_reqs,
                    self.disagg_prefill_transfer_queue,
                )
                if self.spec_algorithm.is_eagle() and draft_input is not None:
                    req.output_topk_p = draft_topk_p[i]
                    req.output_topk_index = draft_topk_index[i]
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
                    self._mark_prefill_complete(req)
                if not req.pending_bootstrap:
                    self.send_kv_chunk(req, last_chunk=True)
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
                    self.optimistic_release_and_requeue(req, self.prefill_launched_reqs)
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

        can_run_cuda_graph = result.can_run_cuda_graph
        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )
        self.maybe_send_health_check_signal()

    def process_batch_result_disagg_prefill_void(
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
        if (
            self.enable_unified_cache_external_linker
            and self.tree_cache.external_linker_finishes_itself
        ):
            # The forward is past its layer waits (PP synchronized on its event
            # before this call): a failed load is known now, before any of the
            # batch's KV goes to decode.
            if self.tree_cache.external_linker_recomputes_failed_loads:
                failed = self._void_failed_loads(batch.reqs)
            else:
                failed = self.tree_cache.drop_failed_external_loads(batch.reqs)
            if self.chunked_req in failed:
                self._pending_chunked_abort_req = self.chunked_req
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
        assert batch.spec_info is result.next_draft_input
        draft_input = result.next_draft_input
        draft_hidden_states_cpu = None
        draft_dsa_topk_indices_cpu = None
        if self.spec_algorithm.is_eagle() and draft_input is not None:
            draft_topk_p = draft_input.topk_p
            draft_topk_index = draft_input.topk_index
            if result.prefill_host_draft is not None:
                (
                    draft_topk_p,
                    draft_topk_index,
                    draft_hidden_states_cpu,
                    draft_dsa_topk_indices_cpu,
                ) = result.prefill_host_draft
            else:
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
                    self.optimistic_release_and_requeue(req, self.prefill_launched_reqs)
                    advance_logprob_pt(i, req)
                    continue
                if (
                    self.disagg_void_rids
                    and req.rid in self.disagg_void_rids
                    and get_parallel().pp_size == 1
                ):
                    # Before readiness: decode was told nothing.
                    self._requeue_voided(req, self.prefill_launched_reqs)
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
                    self.prefill_launched_reqs,
                    self.disagg_prefill_transfer_queue,
                )
                if self.spec_algorithm.is_eagle() and draft_input is not None:
                    req.output_topk_p = draft_topk_p[i]
                    req.output_topk_index = draft_topk_index[i]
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
                    self._mark_prefill_complete(req)
                if not req.pending_bootstrap:
                    self.send_kv_chunk(req, last_chunk=True)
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
                    if self.disagg_void_rids and req.rid in self.disagg_void_rids:
                        req.disagg_kv_sender.clear_void()
                        self._requeue_voided(req, self.prefill_launched_reqs, rebind=False)
                    else:
                        self.optimistic_release_and_requeue(req, self.prefill_launched_reqs)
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
    def process_disagg_prefill_transfer_queue(
        self: Scheduler, rids_to_check: Optional[Dict[str, bool]] = None
    ) -> List[Req]:
        """
        Poll the requests in the middle of transfer. If done, return the request.
        rids_to_check: For PP, the PP consensus of concluded transfers as {rid: failed}.
        Only these rids are concluded, and a rid failed on any stage is concluded as
        failed on every stage, whatever this stage's own sender reports.
        """
        if len(self.disagg_prefill_transfer_queue) == 0:
            return []

        done_reqs = []

        # The polls are reduced across ranks in this order.
        transfer_queue = list(self.disagg_prefill_transfer_queue)
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in transfer_queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )

        undone_reqs: List[Req] = []
        # Check .poll() for the reqs in disagg_prefill_transfer_queue. If Success, respond to the client and remove it from the queue
        for req, poll in zip(transfer_queue, polls):
            if rids_to_check is not None:
                if req.rid not in rids_to_check:
                    undone_reqs.append(req)
                    continue

                # Only pop_bootstrapped_and_resolve_parked_pp may finalize or
                # fail a parked request under PP; this poll is stage-local.
                if req.pending_bootstrap:
                    undone_reqs.append(req)
                    continue

                # In PP mode, the previous rank may have reached a terminal
                # state (Success/Failed) while this rank's local poll is still
                # in a transient state due to clock skew or propagation delay.
                # Treat non-terminal states as undone instead of crashing.
                if poll not in (
                    KVPoll.Success,
                    KVPoll.Failed,
                ):
                    logger.warning_once(
                        f"PP rank {get_parallel().pp_rank}: unexpected poll state {poll} for rid {req.rid} "
                        f"from consensus; treating as undone",
                    )
                    undone_reqs.append(req)
                    continue
                # Conclude with the stage-consensus outcome: another stage may have
                # failed this transfer (e.g. aborted after this stage finished).
                if rids_to_check[req.rid]:
                    poll = KVPoll.Failed
                rank_consensus_checker.assert_same(
                    "pp disagg prefill transfer concluded rid=%s failed=%s",
                    req.rid,
                    poll == KVPoll.Failed,
                )

            if req.pending_bootstrap:
                # Parked: prefill finished before bootstrap completed.
                if self.handle_pending_bootstrap(req, poll):
                    self.send_kv_chunk(req, last_chunk=True)
                    undone_reqs.append(req)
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
                    self.optimistic_release_and_requeue(
                        req, self.disagg_prefill_transfer_queue
                    )
                elif poll != KVPoll.Failed:
                    undone_reqs.append(req)
                continue

            if poll in [KVPoll.WaitingForInput, KVPoll.Transferring]:
                # todo: set Transferring correctly in backend
                undone_reqs.append(req)
            elif poll == KVPoll.Success:  # transfer done
                if req.return_routed_experts:
                    self.batch_result_processor._maybe_collect_routed_experts(req)
                if not isinstance(req.finished_reason, FINISH_ABORT):
                    req.finish_outside_step(FINISH_LENGTH(length=0))
                self.request_retirer.release(req, checkpoint=True)
                # FIXME: clean up req's data in transfer engine
                req.disagg_kv_sender.clear()
                done_reqs.append(req)
                req.time_stats.set_prefill_kv_transfer_finish_time()
            elif poll == KVPoll.Failed:
                self.handle_inflight_transfer_failure(req)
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
        self.output_streamer.stream_output(
            done_reqs,
            any(req.return_logprob for req in done_reqs),
            None,
        )
        for req in done_reqs:
            req: Req

            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )

        self.disagg_prefill_transfer_queue.leave(set(transfer_queue) - set(undone_reqs))

        return done_reqs

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def process_disagg_prefill_transfer_queue_void(
        self: Scheduler, rids_to_check: Optional[Dict[str, bool]] = None
    ) -> List[Req]:
        """
        Poll the requests in the middle of transfer. If done, return the request.
        rids_to_check: For PP, the PP consensus of concluded transfers as {rid: failed}.
        Only these rids are concluded, and a rid failed on any stage is concluded as
        failed on every stage, whatever this stage's own sender reports.
        """
        if len(self.disagg_prefill_transfer_queue) == 0:
            return []

        done_reqs = []

        # The polls are reduced across ranks in this order.
        transfer_queue = list(self.disagg_prefill_transfer_queue)
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in transfer_queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )

        undone_reqs: List[Req] = []
        # Check .poll() for the reqs in disagg_prefill_transfer_queue. If Success, respond to the client and remove it from the queue
        for req, poll in zip(transfer_queue, polls):
            if rids_to_check is not None:
                if req.rid not in rids_to_check:
                    undone_reqs.append(req)
                    continue

                # Only pop_bootstrapped_and_resolve_parked_pp may finalize or
                # fail a parked request under PP; this poll is stage-local.
                if req.pending_bootstrap:
                    undone_reqs.append(req)
                    continue

                # In PP mode, the previous rank may have reached a terminal
                # state (Success/Failed) while this rank's local poll is still
                # in a transient state due to clock skew or propagation delay.
                # Treat non-terminal states as undone instead of crashing.
                if poll not in (
                    KVPoll.Success,
                    KVPoll.Failed,
                    KV_POLL_VOID,
                ):
                    logger.warning_once(
                        f"PP rank {get_parallel().pp_rank}: unexpected poll state {poll} for rid {req.rid} "
                        f"from consensus; treating as undone",
                    )
                    undone_reqs.append(req)
                    continue
                # Conclude with the stage-consensus outcome: another stage may have
                # failed this transfer (e.g. aborted after this stage finished).
                if rids_to_check[req.rid]:
                    if rids_to_check[req.rid] == RELEASE_VOID:
                        self._requeue_voided(req, self.disagg_prefill_transfer_queue)
                        continue
                    poll = KVPoll.Failed
                rank_consensus_checker.assert_same(
                    "pp disagg prefill transfer concluded rid=%s failed=%s",
                    req.rid,
                    poll == KVPoll.Failed,
                )

            if req.pending_bootstrap:
                # Parked: prefill finished before bootstrap completed.
                if self.handle_pending_bootstrap(req, poll):
                    self.send_kv_chunk(req, last_chunk=True)
                    undone_reqs.append(req)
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
                    self.optimistic_release_and_requeue(
                        req, self.disagg_prefill_transfer_queue
                    )
                elif poll != KVPoll.Failed:
                    undone_reqs.append(req)
                continue

            if poll in [KVPoll.WaitingForInput, KVPoll.Transferring]:
                # todo: set Transferring correctly in backend
                undone_reqs.append(req)
            elif poll == KVPoll.Success:  # transfer done
                if req.return_routed_experts:
                    self.batch_result_processor._maybe_collect_routed_experts(req)
                if not isinstance(req.finished_reason, FINISH_ABORT):
                    req.finish_outside_step(FINISH_LENGTH(length=0))
                self.request_retirer.release(req, checkpoint=True)
                # FIXME: clean up req's data in transfer engine
                req.disagg_kv_sender.clear()
                done_reqs.append(req)
                req.time_stats.set_prefill_kv_transfer_finish_time()
            elif poll == KVPoll.Failed:
                self.handle_inflight_transfer_failure(req)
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
        self.output_streamer.stream_output(
            done_reqs,
            any(req.return_logprob for req in done_reqs),
            None,
        )
        for req in done_reqs:
            req: Req

            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )

        self.disagg_prefill_transfer_queue.leave(set(transfer_queue) - set(undone_reqs))

        return done_reqs

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def stream_pp_transferred_finish(self: Scheduler) -> None:
        """PP first stage: stream the finish of each request every stage has sent.

        Reads the stages' replicated transfer status, so the client's request
        ends without waiting for the PP release consensus, which still frees the
        KV later and skips the stream as finished_output is set.
        """
        reqs = [
            req
            for req in self.disagg_prefill_transfer_queue
            if not req.pending_bootstrap
            and not req.finished()
            # Routed experts are collected at release, before the stream.
            and not req.return_routed_experts
            and isinstance(req.disagg_kv_sender, CommonKVSender)
        ]
        if not reqs:
            return
        polls = [int(req.disagg_kv_sender.peek_pp_consensus()) for req in reqs]
        polls = all_reduce_flags(
            flags=polls, group=self.attn_tp_cpu_group, op=torch.distributed.ReduceOp.MIN
        )
        polls = all_reduce_flags(
            flags=polls, group=self.attn_cp_cpu_group, op=torch.distributed.ReduceOp.MIN
        )
        done_reqs = [req for req, poll in zip(reqs, polls) if poll == KVPoll.Success]
        if not done_reqs:
            return
        for req in done_reqs:
            req.finish_outside_step(FINISH_LENGTH(length=0))
        self.output_streamer.stream_output(
            done_reqs, any(req.return_logprob for req in done_reqs)
        )
        logger.info_once(
            "PP prefill streamed a request's finish once every stage sent its KV, "
            "ahead of the PP release consensus"
        )

    def handle_inflight_transfer_failure(
        self: Scheduler, req: Req
    ) -> Optional[Exception]:
        """Conclude an inflight request whose KV transfer failed."""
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
        self.request_retirer.release(req, checkpoint=False)
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_transfer_failed_reqs()
        return exc

    def handle_inflight_transfer_failure_void(
        self: Scheduler, req: Req
    ) -> Optional[Exception]:
        """Conclude an inflight request whose KV transfer failed."""
        if self.disagg_void_rids:
            self.disagg_void_rids.discard(req.rid)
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
        self.request_retirer.release(req, checkpoint=False)
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_transfer_failed_reqs()
        return exc

    def clear_pending_chunk_send(self: Scheduler, req: Req) -> None:
        """Drop `req` from the sent-but-unconcluded chunk set.

        Every path that retires a request without a `last_chunk=True` send must
        call this: a stale entry holds the unified-memory compaction gate closed
        for the process lifetime.
        """
        self.disagg_prefill_pending_chunk_rids.discard(req.rid)

    def _retire_aborted_prefill_result(self: Scheduler, req: Req) -> bool:
        """Release an aborted request when its last prefill result is safe."""
        self.prefill_launched_reqs.leave([req])
        owns_resources = (
            req.kv.holds_kv or req.kv.holds_mamba or req.metadata_buffer_index >= 0
        )
        if not owns_resources:
            # A bootstrap failure or earlier abort already retired it.
            self.clear_pending_chunk_send(req)
            return False

        if req.to_finish is not None and not req.finished():
            req.update_finish_state()
        self.release_prefill_sender(req, abort_sender=True)
        self.request_retirer.release(req, checkpoint=False)
        return True

    def _retire_aborted_prefill_result_void(self: Scheduler, req: Req) -> bool:
        """Release an aborted request when its last prefill result is safe."""
        if self.disagg_void_rids:
            self.disagg_void_rids.discard(req.rid)
        self.prefill_launched_reqs.leave([req])
        owns_resources = (
            req.kv.holds_kv or req.kv.holds_mamba or req.metadata_buffer_index >= 0
        )
        if not owns_resources:
            # A bootstrap failure or earlier abort already retired it.
            self.clear_pending_chunk_send(req)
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

    def handle_bootstrap_failure_void(self: Scheduler, req: Req) -> None:
        if self.disagg_void_rids:
            self.disagg_void_rids.discard(req.rid)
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
            # Metadata buffer was allocated in pop_bootstrapped before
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
            # it resolves after prefill in pop_bootstrapped_and_resolve_parked_pp.
            return False
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        return self.handle_pending_bootstrap(req, polls[0])

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def pop_bootstrapped_and_resolve_parked_pp(self: Scheduler) -> List[Req]:
        """Pop bootstrapped requests and resolve pending ones on one PP consensus poll.

        A stage's send of this poll completes only once the next stage receives
        it in the same loop iteration, so a second poll sync per iteration
        deadlocks the pipeline.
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
                bootstrap_queue.pp_poll_sync_work_list,
            )
        )
        self._drop_failed_waiting_bootstrap(waiting=waiting, polls=waiting_polls)
        bootstrapped = bootstrap_queue.pop_bootstrapped(polls=queued_polls)
        self._resolve_parked_bootstrap(parked=parked, polls=parked_polls)
        return bootstrapped

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def pop_bootstrapped_and_resolve_parked_pp_void(self: Scheduler) -> List[Req]:
        """Pop bootstrapped requests and resolve pending ones on one PP consensus poll.

        A stage's send of this poll completes only once the next stage receives
        it in the same loop iteration, so a second poll sync per iteration
        deadlocks the pipeline.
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
        veto = None
        if self.disagg_void_rids:
            veto = (
                2,
                [i for i, r in enumerate(parked) if r.rid in self.disagg_void_rids],
            )
        queued_polls, waiting_polls, parked_polls = (
            poll_and_all_reduce_prefill_pp_sections_void(
                [
                    [req.disagg_kv_sender for req in reqs]
                    for reqs in (bootstrap_queue.queue, waiting, parked)
                ],
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
                self.pp_group,
                bootstrap_queue.pp_rank,
                bootstrap_queue.pp_size,
                bootstrap_queue.pp_poll_sync_work_list,
                veto=veto,
            )
        )
        self._drop_failed_waiting_bootstrap(waiting=waiting, polls=waiting_polls)
        bootstrapped = bootstrap_queue.pop_bootstrapped(polls=queued_polls)
        self._resolve_parked_bootstrap(parked=parked, polls=parked_polls)
        return bootstrapped

    def _drop_failed_waiting_bootstrap(
        self: Scheduler, *, waiting: List[Req], polls: List[int]
    ) -> None:
        failed_rids = set()
        for req, poll in zip(waiting, polls, strict=True):
            if poll == KVPoll.Failed:
                self.handle_bootstrap_failure(req)
                failed_rids.add(req.rid)
        if failed_rids:
            self.waiting_queue.leave(
                [req for req in self.waiting_queue if req.rid in failed_rids]
            )

    def _resolve_parked_bootstrap(
        self: Scheduler, *, parked: List[Req], polls: List[int]
    ) -> None:
        """Finalize or fail parked requests on a PP consensus poll.

        Finalizing re-checkpoints the request into the radix cache, so every PP
        stage must act on the same poll in the same loop iteration.
        """
        failed_rids = set()
        for req, poll in zip(parked, polls, strict=True):
            if self.handle_pending_bootstrap(req, poll):
                self.send_kv_chunk(req, last_chunk=True)
            elif poll == KVPoll.Failed:
                failed_rids.add(req.rid)
        if failed_rids:
            self.disagg_prefill_transfer_queue.leave(
                [
                    req
                    for req in self.disagg_prefill_transfer_queue
                    if req.rid in failed_rids
                ]
            )

    def _resolve_parked_bootstrap_void(
        self: Scheduler, *, parked: List[Req], polls: List[int]
    ) -> None:
        """Finalize or fail parked requests on a PP consensus poll.

        Finalizing re-checkpoints the request into the radix cache, so every PP
        stage must act on the same poll in the same loop iteration.
        """
        failed_rids = set()
        for req, poll in zip(parked, polls, strict=True):
            if poll == KV_POLL_VOID:
                self._requeue_voided(req, self.disagg_prefill_transfer_queue)
            elif poll == KV_POLL_VETOED:
                # Resolved as every stage resolves it; this stage's KV and the
                # later stages' are void, so they send nothing (the release
                # ring then computes it again on every stage).
                if self.handle_pending_bootstrap(req, KVPoll.WaitingForInput):
                    self.disagg_void_rids.add(req.rid)
                    req.disagg_kv_sender.mark_load_void()
            elif self.handle_pending_bootstrap(req, poll):
                self.send_kv_chunk(req, last_chunk=True)
            elif poll == KVPoll.Failed:
                failed_rids.add(req.rid)
        if failed_rids:
            self.disagg_prefill_transfer_queue.leave(
                [
                    req
                    for req in self.disagg_prefill_transfer_queue
                    if req.rid in failed_rids
                ]
            )

    def _resolve_parked_own_send(
        self: Scheduler, *, parked: List[Req], polls: List[int]
    ) -> None:
        """_resolve_parked_bootstrap[_void] when each stage sends a parked
        request's last chunk on its own metadata: the consensus poll only ends
        the parking, at the same iteration on every stage.

        Before the first poll that leaves a request parked no stage has sent it,
        so a failure or a void acts at once, as without own sends. After it some
        stage may be writing to decode, so both go through the release ring,
        which acts once every stage's send ended.
        """
        own_sends = self.disagg_own_sends
        failed = []
        for req, poll in zip(parked, polls, strict=True):
            sender = req.disagg_kv_sender
            sent = own_sends.get(req.rid)
            if poll == KVPoll.Bootstrapping:
                own_sends[req.rid] = bool(sent) or self._own_send(req)
            elif sent is None and poll == KV_POLL_VOID:
                self._requeue_voided(req, self.disagg_prefill_transfer_queue)
            elif sent is None and poll == KVPoll.Failed:
                self.handle_bootstrap_failure(req)
                failed.append(req)
            elif sent:
                req.pending_bootstrap = False
            elif poll == KVPoll.Failed:
                if sender.poll() != KVPoll.Failed:
                    # Another stage failed it; the ring waits for this one too.
                    sender.abort()
                req.pending_bootstrap = False
            elif self.handle_pending_bootstrap(req, KVPoll.WaitingForInput):
                if poll in (KV_POLL_VOID, KV_POLL_VETOED):
                    self.disagg_void_rids.add(req.rid)
                    sender.mark_load_void()
                else:
                    self.send_kv_chunk(req, last_chunk=True)
            if not req.pending_bootstrap:
                own_sends.pop(req.rid, None)
        self.disagg_prefill_transfer_queue.leave(failed)

    def _own_send(self: Scheduler, req: Req) -> bool:
        """Send a parked request's last chunk if decode's metadata has reached
        this stage. Returns whether it was sent."""
        sender = req.disagg_kv_sender
        if (
            # Pages in the tree can be rebound or freed by a checkpoint; these are
            # the request's own until its release.
            not req.skip_radix_cache_insert
            # The sender's poll, not the raw status: it hides an older round's.
            or sender.poll() != KVPoll.WaitingForInput
            # A send refused for these aborts the request, which only the
            # consensus may do on every stage alike.
            or req.customized_info is not None
            or sender.kv_mgr.req_to_decode_prefix_len.get(req.bootstrap_room, 0)
            < req.kv.released_prefix_len
        ):
            return False
        self.disagg_prefill_bootstrap_queue.init_sender(req)
        self.send_kv_chunk(req, last_chunk=True)
        return True

    def process_prefill_chunk(
        self: Scheduler,
        last_batch: Optional[ScheduleBatch],
        running_batch: ScheduleBatch,
    ) -> None:
        reqs_to_exclude = set()
        if (req := self.chunked_req) is not None:
            reqs_to_exclude.add(req)
            self.checkpoint_disagg_prefill(req)

            if not self.check_bootstrap(req):
                if is_aborted(req):
                    # bootstrap failed
                    self.chunked_req = None
                elif (
                    get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.has_bootstrapped_waiting_req()
                ):
                    # optimistic request yields to waiting requests; with a step
                    # in flight, it is requeued once its last step is processed.
                    self.chunked_req = None
                    self.prefill_launched_reqs.join([req])
                    if req.inflight_steps == 0:
                        self.optimistic_release_and_requeue(
                            req, self.prefill_launched_reqs
                        )
                # else: still bootstrapping, keep computing without sending
            elif self.enable_overlap:
                # Delay KV transfer to process_batch_result_disagg_prefill when overlap is enabled to ensure results are resolved
                req.tmp_end_idx = min(
                    req.extend_end,
                    len(req.origin_input_ids),
                )
            else:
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
        if req.discard_output_reason is not None:
            # An external load of its KV failed: nothing goes to decode.
            return
        if (
            self.disagg_release_hit_prefix
            and req.disagg_decode_prefix_len < req.kv.released_prefix_len
        ):
            # Those pages are freed; decode must land them from their source.
            self.disagg_prefill_bootstrap_queue.hit_prefix_stats.send_refused += 1
            prepare_abort(
                req,
                "hit prefix released: decode asked for less",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            req.disagg_kv_sender.abort()
            self.clear_pending_chunk_send(req)
            return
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
        # host-tensor indices waits on their copy's event itself, so the scheduler
        # never blocks on these device reads.
        host_indices = getattr(sender, "supports_host_tensor_indices", False) and not (
            sender.kv_mgr.enable_all_cp_ranks_for_transfer
            and not get_parallel().enable_dsa_cache_layer_split
        )

        def page_indices_of(kv_indices: torch.Tensor):
            if not host_indices:
                return kv_to_page_indices(kv_indices, page_size)
            return async_d2h(kv_indices[::page_size] // page_size)

        def state_page_indices(kv_indices: torch.Tensor) -> np.ndarray:
            # State rides the last segment's send, whose indices_event is
            # recorded behind this copy on the same stream.
            page_indices = page_indices_of(kv_indices)
            return page_indices.numpy() if host_indices else page_indices

        state_indices: Optional[List] = None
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
                self.clear_pending_chunk_send(req)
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

            def _swa_payload(sub_pool="swa", window=_SCHEDULER_WINDOW):
                if window is _SCHEDULER_WINDOW:
                    # Read only when a window entry is sent.
                    window = self.sliding_window_size
                storage = kv_storage_of(
                    self.req_to_token_pool, self.token_to_kv_pool_allocator
                )
                resume = storage.resume_units(
                    sub_pool,
                    req,
                    token_start=req.disagg_decode_prefix_len,
                    token_boundary=seq_len,
                    window=window,
                )
                # The window rides the last segment's send, whose indices_event
                # is recorded behind this copy on the same stream.
                units = resume.unit_ids
                return async_d2h(units).numpy() if host_indices else units.cpu().numpy()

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
                if (
                    _DSA_STATE_ASYNC
                    and host_indices
                    and not get_parallel().enable_kv_cache_sharding
                ):
                    # Same pages as suffix_page_indices without a blocking copy; sharding
                    # is excluded because its sender reads DSA page values on this thread.
                    kv_indices = self.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, req.disagg_decode_prefix_len : seq_len
                    ]
                    pages = state_page_indices(kv_indices)
                    if _DSA_STATE_ASYNC_VALIDATE[0] > 0:
                        _validate_dsa_state_pages(pages, kv_indices, page_size)
                    return pages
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
                StateType.AUXILIARY_SWA: lambda: _swa_payload("draft_swa", None),
                StateType.DSA: _dsa_pages_payload,
                StateType.DSA_TAIL: _dsa_tail_payload,
                StateType.MINIMAX_INDEX_K: _minimax_payload,
                StateType.MINIMAX_DENSE_KV: _full_kv_pages_payload,
                StateType.SWA_RING: _swa_ring_payload,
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
            state_indices = [
                payloads[st]() if st in payloads else None for st in state_types
            ]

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
            page_indices = page_indices_of(kv_indices)
            indices_event = None
            if host_indices:
                indices_event = self.device_module.Event()
                indices_event.record(self.device_module.current_stream())
            segment_is_last = last_chunk and is_final_segment
            if not sender.should_send_kv_chunk(len(page_indices), segment_is_last):
                continue
            send_state_indices = state_indices if segment_is_last else None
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
        # A last chunk needs no entry: every `last_chunk=True` call site has
        # already put the request on `disagg_prefill_transfer_queue`.
        if last_chunk:
            self.disagg_prefill_pending_chunk_rids.discard(req.rid)
        else:
            self.disagg_prefill_pending_chunk_rids.add(req.rid)

    def _void_failed_loads(self: Scheduler, reqs: List[Req]) -> List[Req]:
        """At a batch's result: a request whose external load failed computes
        again instead of aborting. Its KV is void on this stage; under PP
        every stage learns it on the polls that already run (KV_POLL_VOID,
        KV_POLL_VETOED, RELEASE_VOID). Returns the ones aborted instead: a
        sender that cannot rebind (a fake transfer)."""
        failed = self.tree_cache.failed_external_loads(reqs)
        aborted = []
        for req in failed:
            sender = req.disagg_kv_sender
            if isinstance(sender, CommonKVSender) and sender.supports_void(
                sender.kv_mgr
            ):
                self.tree_cache.void_failed_external_load(req)
                self.disagg_void_rids.add(req.rid)
                sender.mark_load_void()
            else:
                aborted.append(req)
        self.tree_cache.discard_failed_loads(aborted)
        return aborted

    def _requeue_voided(
        self: Scheduler, req: Req, src: ReqList, rebind: bool = True
    ) -> None:
        """Every stage at the same iteration (PP: on the poll that resolved
        it): the request computes again from the waiting queue head. Decode
        frees what it allocated for it and waits for the new round's readiness
        (rebind_for_recompute); P keeps nothing for it meanwhile, and the
        failed load is forgotten so the new round looks the prefix up again.
        rebind=False: a yield, before any readiness."""
        self.disagg_void_rids.discard(req.rid)
        if rebind and get_parallel().pp_size > 1:
            req.disagg_kv_sender.rebind_for_recompute()
        insert = self.tree_cache.forget_failed_external_load(req)
        self.disagg_void_retries += 1
        req.void_retry_order = self.disagg_void_retries
        self.optimistic_release_and_requeue(req, src)
        if insert:  # (off for the release: the void KV stays out of the tree)
            req.skip_radix_cache_insert = False

    def optimistic_release_and_requeue(self: Scheduler, req: Req, src: ReqList) -> None:
        """Release KV cache and requeue an optimistic prefill request out of `src`."""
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
        req.reset_for_retract()
        req.output_ids = array("q")
        req.customized_info = None
        req.start_send_idx = 0
        self.clear_pending_chunk_send(req)  # re-sends from scratch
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
            move([req], src, self.disagg_prefill_bootstrap_queue.queue)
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
            src.leave([req])
            self.waiting_queue.prepend([req])
