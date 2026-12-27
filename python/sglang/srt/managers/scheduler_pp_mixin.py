from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed

from sglang.srt.configs.model_config import dsa_kv_source_layers, is_deepseek_dsa
from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.prefill import _may_send_last_chunk_early
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    all_reduce_flags,
    defers_decode_allocation,
    is_aborted,
    poll_and_all_reduce_attn_cp_tp_group,
)
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.distributed.parallel_state import P2PWork
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.distributed.utils import get_last_pp_stage_layers, get_pp_indices
from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.io_struct import (
    CheckpointReqInput,
    CheckpointReqType,
    FlushCacheReqInput,
)
from sglang.srt.managers.mm_utils import strip_mm_features_for_pp_relay
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    allocate_distinct_stream,
    copy_pp_prefill_result_to_host,
    get_logprob_dict_from_result,
    get_logprob_from_pp_outputs,
    pp_output_rows_to_host,
    pp_output_rows_to_lists,
)
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.mem_cache.kv.alloc.invariants import STAGE_CAPACITY_AGREEMENT
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel, get_spec
from sglang.srt.sampling.sampling_observer_pp import (
    add_auxiliary_output_to_pp_tensors,
    pop_auxiliary_output_from_pp_tensors,
)
from sglang.srt.state_capturer.routed_experts import (
    PP_ROUTED_EXPERTS_KEY,
    returned_routed_experts_output,
)
from sglang.srt.utils import DynamicGradMode, point_to_point_pyobj
from sglang.srt.utils.device import async_d2h, is_npu
from sglang.srt.utils.invariants import expect_host, resolve_level

_is_npu = is_npu()
logger = logging.getLogger(__name__)

# Keeps verdicts apart from the untagged objects the stages exchange.
_VERDICT_TAG = 1

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import (
        ReleaseMemoryOccupationReqInput,
        ReleaseMemoryOccupationReqOutput,
        RpcReqInput,
        RpcReqOutput,
    )
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.kv.alloc.forward_steps import ForwardLaunch
    from sglang.srt.observability.forward_pass_metrics import FpmTiming


_PP_BATCH_LAYOUT_KEY = "pp_batch_layout"
_PP_FAILED_LOAD_KEY = "pp_failed_load_rids"

# Safe for early send: Mamba's send reads the request's own slot, freed only on release.
_PP_PD_EARLY_SEND_STATE_TYPES: frozenset = frozenset({StateType.MAMBA})


def _pp_batch_layout(batch: ScheduleBatch, launch_seq: int) -> tuple:
    # Snapshot prepared lengths: Req fields may change during result processing.
    return (
        launch_seq,
        tuple(
            (req.rid, int(prefix), int(extend))
            for req, prefix, extend in zip(
                batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True
            )
        ),
    )


def _pp_validate_batch_layout(
    proxy: PPProxyTensors, expected: tuple, batch: ScheduleBatch
) -> None:
    received = proxy.tensors.pop(_PP_BATCH_LAYOUT_KEY, None)
    if received == expected:
        return
    boundaries = [
        (req.rid, req.external_cache_hit_length, req.pp_external_boundary_frozen)
        for req in batch.reqs
    ]
    raise RuntimeError(
        f"PP batch layout mismatch: received={received!r}, expected={expected!r}, "
        f"boundaries(rid,hit_len,frozen)={boundaries!r}"
    )


def _pp_can_skip_output_comm(batch: ScheduleBatch) -> bool:
    return (
        envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.get()
        # The output message carries every chunk's routed experts to stage 0.
        and not get_exec().features.enable_return_routed_experts
        and batch is not None
        and batch.forward_mode == ForwardMode.EXTEND
        and len(batch.reqs) == 1
        # The output trip carries the linker load verdict back to every stage.
        and not batch.pp_linker_load
        and not batch.contains_last_prefill_chunk
        and not batch.return_logprob
    )


def _pp_routed_experts_slots(result: GenerationBatchResult) -> Optional[torch.Tensor]:
    output = result.routed_experts_output
    if output is None or output.host_cache is None:
        return None
    return output.out_cache_loc


def _pp_snapshot_forward_batch(batch: ScheduleBatch) -> Optional[ScheduleBatch]:
    if batch.spec_algorithm.is_none():
        return None
    fwd_batch = batch.copy()
    fwd_batch.req_pool_indices = batch.req_pool_indices.clone()
    return fwd_batch


def _pp_exchange_outputs_before_forward(
    cur_batch: Optional[ScheduleBatch],
    spec_relay: bool,
    is_last_rank: bool,
    async_batch_depth: int,
) -> bool:
    if async_batch_depth > 0:
        return True
    if not spec_relay or is_last_rank or cur_batch is None:
        return False
    # Verify rounds must exchange first to avoid tree-rebuild deadlock; extend launches first to avoid bubbles.
    return not (cur_batch.forward_mode.is_extend() or cur_batch.is_extend_in_batch)


@dataclass
class PPBatchMetadata:
    can_run_cuda_graph: bool
    linker_load_reqs: Optional[Tuple[Req, ...]] = None
    # Forward-time snapshot; live mb may be merged/filtered before relayed results arrive.
    fwd_batch: Optional[ScheduleBatch] = None
    verify_out_cache_loc: Optional[torch.Tensor] = None
    fpm_timing: Optional[FpmTiming] = None
    routed_experts_slots: Optional[torch.Tensor] = None
    forward_launch: Optional[ForwardLaunch] = None
    unified_forward_done: Optional[torch.cuda.Event] = None
    forward_done: Optional[torch.cuda.Event] = None
    # Frozen at launch; output exchange must not re-evaluate.
    pd_local_result: bool = False


class SchedulerPPMixin:
    # Defaults for schedulers and test doubles that skip init_pp_loop_state.
    _pp_flush_probe = False
    _pp_checkpoint_step: Optional[CheckpointReqType] = None
    _pp_spec_relay: bool = False
    _pp_layout_launch_seq: int = 0
    _pp_prefill_result_async_d2h: bool = False
    _pp_prefill_draft_async_d2h: bool = False
    disagg_metadata_buffers: Optional[MetadataBuffers] = None
    _pp_skip_output_stream = None
    _pp_checked_allocator: Optional[ChainAllocator] = None
    _pp_capacity_digest: Optional[bytes] = None
    _pp_reqs_awaiting_verdict: Tuple[
        Union[ReleaseMemoryOccupationReqInput, RpcReqInput], ...
    ] = ()
    _pp_pd_local_result_on: bool = False
    _pp_kv_source_layers: Optional[List[int]] = None
    pp_comm_stream = None
    pp_comm_stream_ctx = nullcontext()
    _pp_stage_capacity_initialized: bool = False
    gracefully_exit: bool = False

    def _pp_may_launch(self: Scheduler) -> bool:
        if not self.pause_state.may_launch():
            return False
        if not self.gracefully_exit:
            return True
        # Under attention DP, a rank that honored ShutdownReq still runs one
        # batch selection so its MLP-sync gather carries the vote to peers.
        return self.dp_attn_adapter.shutdown_vote_pending()

    def _pp_should_exit(self: Scheduler) -> bool:
        return (
            self.gracefully_exit
            and all(mb is None for mb in self.mbs)
            and self.pp_outputs is None
            and not self.last_rank_comm_queue
            and not self._pp_local_outputs
        )

    def _pp_finish_shutdown(
        self: Scheduler,
        extra_send_windows: Tuple[Optional[PPSyncSendWindow], ...] = (),
    ) -> None:
        # Peer receive order: prior iteration's output before this iteration's
        # requests and capacity digest.
        self._pp_commit_comm_work(self.send_output_work)
        self._pp_commit_comm_work(self.send_req_work)
        self._pp_commit_comm_work(self._pp_capacity_send_work)
        for window in (
            self.pp_transfer_poll_send_window,
            self.grammar_manager.pp_sync_send_window,
            *extra_send_windows,
        ):
            if window is not None:
                window.drain()
        if isinstance(self.tree_cache, UnifiedRadixCache):
            self.tree_cache.drain_pp_sync_work()
        self.device_module.synchronize()
        # Fence all ranks sharing the store so none tears down communicators early.
        if (
            self.world_group.cpu_group is not None
            and torch.distributed.is_initialized()
        ):
            torch.distributed.barrier(group=self.world_group.cpu_group)

    @DynamicGradMode()
    def event_loop_pp(self: Scheduler):
        """Scheduler event loop for pipeline parallelism."""
        self.init_pp_loop_state()
        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.increment_scheduler_iterations()
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size
                self._pp_mark_capacity_digest()
                with torch.profiler.record_function("recv_requests"):
                    recv_reqs = self._pp_ingest_requests()
                self._pp_check_capacity_digest()
                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)
                    with torch.profiler.record_function("send_reqs_to_next_stage"):
                        self.send_req_work = self._pp_send_reqs_to_next_stage(recv_reqs)
                    self._pp_send_capacity_digest()
                with torch.profiler.record_function("get_next_batch_to_run"):
                    batch = None
                    if self._pp_may_launch():
                        plan = self.get_next_batch_to_run(
                            running_batch=self.running_batch,
                            last_batch=self.last_batch,
                        )
                        self.running_batch = plan.running_batch
                        batch = plan.batch_to_run
                    self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch
                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                if cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = self._pp_recv_proxy_tensors()
                next_pp_outputs = None
                next_batch_result = None
                d2h_event = None
                exchange_outputs_before_forward = (
                    self._pp_should_exchange_outputs_before_forward(cur_batch)
                )
                if exchange_outputs_before_forward:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()
                if cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                if not exchange_outputs_before_forward:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                if self.mbs[next_mb_id] is not None:
                    d2h_event.synchronize()
                    process_target = self.mbs[next_mb_id]
                    next_md = self.mb_metadata[next_mb_id]
                    if next_md is not None and next_md.fwd_batch is not None:
                        process_target = next_md.fwd_batch
                    with torch.profiler.record_function("process_batch_result"):
                        self._pp_process_batch_result(
                            process_target,
                            next_batch_result,
                        )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]
                if not self.pp_group.is_last_rank:
                    if cur_batch:
                        self._pp_send_proxy_to_next_stage(result)
                self._pp_answer_verdict_requests()
                self._pp_finish_flush()
                self._pp_finish_checkpoint()

                self.pp_outputs = next_pp_outputs
                if cur_batch:
                    self._pp_apply_war_barrier()

                # Pass cur_batch; self.last_batch holds the previous micro-batch.
                self.invariant_checker.run(CheckPhase.BUSY, cur_batch)

                if self._pp_should_exit():
                    self._pp_finish_shutdown()
                    return

            if server_is_idle:
                self._sched_idled = True
                self.on_idle()

    def _pp_pd_early_send_enabled(self: Scheduler) -> bool:
        if not (
            envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.get()
            and get_parallel().pp_size > 1
        ):
            return False
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        return (
            # Only the Mooncake sender supports send_aux=False.
            get_disagg().disaggregation_transfer_backend == "mooncake"
            and isinstance(self.tree_cache, UnifiedRadixCache)
            and not kv_mgr.is_hybrid_mla_backend
            and set(kv_mgr.kv_args.state_types) <= _PP_PD_EARLY_SEND_STATE_TYPES
            and not defers_decode_allocation()
            and self.kv_checksum_computer is None
            and not self.enable_staging
            and not self.enable_unified_cache_external_linker
            and not self.spec_algorithm.is_eagle()
            and not _is_npu
        )

    def _pp_pd_early_send_eligible(self: Scheduler, batch: ScheduleBatch, req: Req):
        return (
            req is not batch.chunked_req
            and req.extend_end >= len(req.origin_input_ids)
            and not req.pending_bootstrap
            and req.metadata_buffer_index >= 0
            and req.discard_output_reason is None
            and not is_aborted(req)
            and _may_send_last_chunk_early(req)
        )

    def _pp_pd_early_send_last_chunks(
        self: Scheduler, batch: ScheduleBatch, result, launch_event
    ) -> None:
        reqs = [
            (i, req)
            for i, req in enumerate(batch.reqs)
            if self._pp_pd_early_send_eligible(batch, req)
        ]
        if not reqs:
            return
        if not self.pp_group.is_last_rank:
            last_stage_layers = get_last_pp_stage_layers(
                self.model_config.num_hidden_layers,
                get_parallel().pp_size,
                self._pp_kv_source_layers,
            )
            for _, req in reqs:
                # A decode rank that never pulls the last stage (decode runs PP)
                # reads its aux from this stage, so it keeps the result path.
                sender = req.disagg_kv_sender
                if sender.kv_mgr.decode_pulls_last_pp_stage(
                    sender.bootstrap_room, last_stage_layers
                ):
                    self._pp_pd_send_last_chunk_early(req, launch_event, None)
            return
        logits_output = result.logits_output
        # Auxiliary output populates customized_info at result consumption, so
        # keep the last stage's aux write on the result path.
        if (
            result.forward_auxiliary_output is not None
            or result.auxiliary_host_output is not None
            or (
                logits_output is not None
                and (
                    logits_output.customized_info is not None
                    or logits_output.auxiliary_device_output is not None
                )
            )
        ):
            return
        with self.forward_stream_ctx:
            first_tokens = async_d2h(result.next_token_ids)
            ready = self.device_module.Event()
            ready.record(self.device_module.current_stream())
        self.disagg_prefill_early_send_pending.append(
            (batch.forward_iter, ready, first_tokens, reqs)
        )

    def _pp_pd_flush_early_sends(
        self: Scheduler, block_upto_forward_iter: Optional[int] = None
    ) -> None:
        pending = self.disagg_prefill_early_send_pending
        while pending:
            forward_iter, ready, first_tokens, reqs = pending[0]
            if (
                block_upto_forward_iter is not None
                and forward_iter <= block_upto_forward_iter
            ):
                ready.synchronize()
            elif not ready.query():
                return
            pending.popleft()
            for i, req in reqs:
                # Aborted since launch: its result retires it instead.
                if not is_aborted(req):
                    self._pp_pd_send_last_chunk_early(req, None, int(first_tokens[i]))

    def _pp_pd_send_last_chunk_early(
        self: Scheduler, req: Req, wait_event, first_output_id: Optional[int]
    ) -> None:
        if wait_event is not None:
            # Consumed by the first transfer chunk; the worker waits before reading.
            req.disagg_kv_sender._next_send_wait_event = wait_event
        self._send_kv(
            req,
            end_idx=len(req.origin_input_ids),
            first_output_id=first_output_id,
            send_aux=first_output_id is not None,
        )
        self.disagg_prefill_early_sent_rids.add(req.rid)
        stats = self.disagg_prefill_early_send_stats
        stats["early"] += 1
        (logger.info if stats["early"] == 1 else logger.debug)(
            "PP PD prefill early send: %d last chunks sent at forward end; "
            "%d results held their checkpoint frees until the transfer's end.",
            stats["early"],
            stats["deferred"],
        )

    def _pp_pd_local_result_enabled(self: Scheduler) -> bool:
        parallel = get_parallel()
        if not (envs.SGLANG_ENABLE_PP_PD_LOCAL_RESULT.get() and parallel.pp_size > 1):
            return False
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        stage_layers = range(
            *get_pp_indices(
                self.model_config.num_hidden_layers,
                parallel.pp_rank,
                parallel.pp_size,
                self._pp_kv_source_layers,
            )
        )
        return (
            # Only the Mooncake sender supports send_aux=False.
            get_disagg().disaggregation_transfer_backend == "mooncake"
            # Each stage's checksum travels in its own aux.
            and self.kv_checksum_computer is None
            and not self._pp_spec_relay
            # Layout must expose pulled layers so we can verify decode pulls the last stage.
            and kv_mgr.kv_layout_shows_pulled_layers(stage_layers)
            # Both reach the first stage only over the ring.
            and not get_exec().features.enable_return_routed_experts
            and self.tp_worker.model_runner.sampling_observer is None
            and not _is_npu
        )

    def _pp_pd_local_result(self: Scheduler, batch: ScheduleBatch) -> bool:
        return (
            self._pp_pd_local_result_on
            and batch.forward_mode == ForwardMode.EXTEND
            and not _pp_can_skip_output_comm(batch)
            and not batch.pp_linker_load
            and not batch.return_logprob
            and not any(
                req.grammar is not None
                or req.return_sampling_mask
                or not req.disagg_pp_local_result
                # Without a real decode peer, stage 0 needs the token and fake sender has no send_aux.
                or req.bootstrap_host in (None, FAKE_BOOTSTRAP_HOST)
                for req in batch.reqs
            )
        )

    def _pp_make_local_result(
        self: Scheduler, batch: ScheduleBatch, mb_metadata: PPBatchMetadata, mb_id: int
    ) -> Tuple[None, GenerationBatchResult, torch.Event]:
        if not self.pp_group.is_last_rank:
            # The last stage owns the draft state decode needs.
            batch.spec_info = None
            return self._pp_make_skip_output_result(batch, mb_metadata)
        ready_event, local_outputs = self._pp_local_outputs.pop(mb_id)
        with self.copy_stream_ctx:
            self.copy_stream.wait_stream(self.schedule_stream)
            self.copy_stream.wait_event(ready_event)
            batch_result = self._pp_prep_batch_result(batch, mb_metadata, local_outputs)
            batch_result.next_token_ids = async_d2h(batch_result.next_token_ids)
            d2h_event = self._pp_result_done_event(mb_metadata)
        return None, batch_result, d2h_event

    @DynamicGradMode()
    def event_loop_pp_disagg_prefill(self: Scheduler):
        """Scheduler event loop for disaggregated prefill with pipeline parallelism."""
        self.init_pp_loop_state()
        # Match deepseek_v2.py stage split: KV-sharing DSA keeps providers with consumers.
        hf_config = self.model_config.hf_config
        self._pp_kv_source_layers = (
            dsa_kv_source_layers(hf_config) if is_deepseek_dsa(hf_config) else None
        )

        # All stages must agree so checkpoint frees and ring waits stay matched.
        votes = [None] * get_parallel().pp_size
        torch.distributed.all_gather_object(
            votes,
            (self._pp_pd_early_send_enabled(), self._pp_pd_local_result_enabled()),
            group=self.pp_group.cpu_group,
        )
        early_send = all(vote[0] for vote in votes)
        if all(vote[1] for vote in votes):
            self._pp_pd_local_result_on = True
            self.disagg_prefill_bootstrap_queue.kv_manager.pp_local_result_last_stage_layers = get_last_pp_stage_layers(
                self.model_config.num_hidden_layers,
                get_parallel().pp_size,
                self._pp_kv_source_layers,
            )
            logger.info(
                "PP PD prefill: a micro-batch's result stays on each stage, and "
                "only the last stage sends decode's aux "
                "(SGLANG_ENABLE_PP_PD_LOCAL_RESULT)."
            )
        if early_send:
            self.disagg_prefill_early_send_on = True
            self.disagg_prefill_early_sent_rids = set()
            self.disagg_prefill_early_send_pending = deque()
            self.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
            self.disagg_prefill_deferred_frees = {}
            logger.info(
                "PP PD prefill: each stage sends a request's last KV chunk when its "
                "own forward ends (SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND)."
            )

        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.increment_scheduler_iterations()
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                d2h_event = None
                next_batch_result = None
                # A forward launched from here on has no KV slot in the tree yet
                # for a checkpoint of this iteration to find.
                self.disagg_prefill_result_wait_event = self.launch_event

                self._pp_mark_capacity_digest()
                recv_reqs = self._pp_ingest_requests()
                self._pp_check_capacity_digest()

                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)

                self.process_bootstrapped_queue()

                self.process_pending_chunked_abort()
                self.process_prefill_chunk(
                    last_batch=self.last_batch,
                    running_batch=self.running_batch,
                    hold_chunk=(
                        self.enable_unified_cache_external_linker
                        and self.chunked_req is not None
                        and self.chunked_req.pp_linker_verdict_pending
                    ),
                )
                self._process_hicache_events()
                batch = None
                if self._pp_may_launch():
                    prefill_plan = self.get_new_batch_prefill(self.running_batch)
                    batch = prefill_plan.batch_to_run
                    self.running_batch = prefill_plan.running_batch
                    self.signal_prefill_start_decode_readiness(batch)
                    batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch

                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                if cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = self._pp_recv_proxy_tensors()

                if get_parallel().pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()
                if cur_batch:
                    if self.enable_staging:
                        self.maybe_prefetch_staging_for_batch(cur_batch)
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                    if early_send:
                        self._pp_pd_early_send_last_chunks(
                            cur_batch, result, self.launch_event
                        )
                if early_send:
                    self._pp_pd_flush_early_sends()
                if get_parallel().pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )

                if self.mbs[next_mb_id] is not None:
                    d2h_event.synchronize()
                    if early_send:
                        # Flush this batch's early sends before processing its result; queue is in launch order.
                        self._pp_pd_flush_early_sends(self.mbs[next_mb_id].forward_iter)
                    self._pp_process_batch_result(
                        self.mbs[next_mb_id],
                        next_batch_result,
                    )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                self.process_disagg_prefill_transfer_queue()
                if not self.pp_group.is_last_rank:
                    self.send_req_work = self._pp_send_reqs_to_next_stage(recv_reqs)
                    self._pp_send_capacity_digest()
                    if cur_batch:
                        self._pp_send_proxy_to_next_stage(result)
                self._pp_answer_verdict_requests()
                self._pp_finish_flush()
                self._pp_finish_checkpoint()

                self.pp_outputs = next_pp_outputs
                if cur_batch:
                    self._pp_apply_war_barrier()

                self.running_batch.batch_is_full = False

                self.invariant_checker.run(CheckPhase.BUSY, cur_batch)

                if self._pp_should_exit():
                    self._pp_finish_shutdown(
                        extra_send_windows=(
                            self.disagg_prefill_bootstrap_queue.pp_poll_send_window,
                        )
                    )
                    return

            if server_is_idle:
                self._sched_idled = True
                if len(self.disagg_prefill_transfer_queue) == 0:
                    self.on_idle()

    @DynamicGradMode()
    def event_loop_pp_disagg_decode(self: Scheduler):
        self.init_pp_loop_state()

        rmbs = [None] * self.pp_loop_size
        pmbs = [None] * self.pp_loop_size
        tmbs = [None] * self.pp_loop_size
        consensus_retract_rids: Optional[List[str]] = None
        consensus_prealloc_rids: Optional[List[str]] = None
        release_rids: Optional[Dict[str, bool]] = None  # consensus {rid: failed}
        send_retract_work = []
        send_prealloc_work = []
        send_transfer_work = []
        send_consensus_retract_work = []
        send_consensus_prealloc_work = []
        send_release_work = []

        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.increment_scheduler_iterations()
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                next_consensus_retract_rids = None
                next_consensus_prealloc_rids = None
                next_release_rids = None
                d2h_event = None
                next_batch_result = None

                self._pp_mark_capacity_digest()
                recv_reqs = self._pp_ingest_requests()
                self._pp_check_capacity_digest()

                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)

                # Paused or shutting down: open no new queue consensus; every stage skips together.
                may_launch = self._pp_may_launch()
                retract_rids = prealloc_rids = transferred_rids = None
                if may_launch:
                    retract_rids = self._pp_pd_get_retract_ids(mb_id)
                    prealloc_rids = self._pp_pd_get_prealloc_ids()
                    transferred_rids = self._pp_pd_get_decode_transferred_ids()
                rmbs[mb_id] = retract_rids
                self._pp_commit_comm_work(send_retract_work)
                pmbs[mb_id] = prealloc_rids
                self._pp_commit_comm_work(send_prealloc_work)
                tmbs[mb_id] = transferred_rids
                self._pp_commit_comm_work(send_transfer_work)

                batch = None
                if may_launch:
                    plan = self.get_next_disagg_decode_batch_to_run(
                        running_batch=self.running_batch
                    )
                    self.running_batch = plan.running_batch
                    batch = plan.batch_to_run
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch

                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                self._flush_staging_scatters()
                if cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = None
                    if not cur_batch.forward_mode.is_prebuilt():
                        pp_proxy_tensors = self._pp_recv_proxy_tensors()

                if get_parallel().pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()

                if cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )

                if get_parallel().pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )

                send_consensus_retract_work, consensus_retract_rids = (
                    self._pp_pd_send_consensus_bootstrapped_ids(
                        rmbs,
                        next_first_rank_mb_id,
                        consensus_retract_rids,
                        retract_rids,
                    )
                )

                send_consensus_prealloc_work, consensus_prealloc_rids = (
                    self._pp_pd_send_consensus_bootstrapped_ids(
                        pmbs,
                        next_first_rank_mb_id,
                        consensus_prealloc_rids,
                        prealloc_rids,
                    )
                )

                send_release_work, release_rids = (
                    self._pp_pd_send_consensus_release_ids(
                        tmbs, next_first_rank_mb_id, release_rids, transferred_rids
                    )
                )

                if get_disagg().disaggregation_decode_enable_offload_kvcache:
                    self.decode_offload_manager.check_offload_progress()

                if rmbs[next_mb_id] is not None:
                    next_consensus_retract_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_consensus_retract_rids = self.process_retract_queue(
                        next_consensus_retract_rids
                    )
                self._pp_commit_comm_work(send_consensus_retract_work)

                if pmbs[next_mb_id] is not None:
                    next_consensus_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_consensus_prealloc_rids = self.process_prealloc_queue(
                        next_consensus_prealloc_rids
                    )
                self._pp_commit_comm_work(send_consensus_prealloc_work)

                if tmbs[next_mb_id] is not None:
                    next_release_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_release_rids = self.process_decode_transfer_queue(
                        next_release_rids
                    )
                self._pp_commit_comm_work(send_release_work)

                if self.mbs[next_mb_id] is not None:
                    if not self.mbs[next_mb_id].forward_mode.is_prebuilt():
                        d2h_event.synchronize()
                        self._pp_process_batch_result(
                            self.mbs[next_mb_id],
                            next_batch_result,
                        )
                    else:
                        # No result to process; it launched no forward.
                        self._on_step_processed(self.mbs[next_mb_id], None)
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                if not self.pp_group.is_last_rank:
                    self.send_req_work = self._pp_send_reqs_to_next_stage(recv_reqs)
                    self._pp_send_capacity_digest()
                    if may_launch:
                        send_retract_work = self._pp_send_pyobj_to_next_stage(
                            retract_rids, async_send=True
                        )
                        send_prealloc_work = self._pp_send_pyobj_to_next_stage(
                            prealloc_rids, async_send=True
                        )
                        send_transfer_work = self._pp_send_pyobj_to_next_stage(
                            transferred_rids, async_send=True
                        )
                    else:
                        send_retract_work = send_prealloc_work = []
                        send_transfer_work = []
                    if cur_batch and not cur_batch.forward_mode.is_prebuilt():
                        self._pp_send_proxy_to_next_stage(result)
                self._pp_answer_verdict_requests()
                self._pp_finish_flush()
                self._pp_finish_checkpoint()

                self.pp_outputs = next_pp_outputs
                release_rids = next_release_rids
                consensus_retract_rids = next_consensus_retract_rids
                consensus_prealloc_rids = next_consensus_prealloc_rids
                if cur_batch:
                    self._pp_apply_war_barrier()

                self.running_batch.batch_is_full = False

                self.invariant_checker.run(CheckPhase.BUSY, cur_batch)

                if (
                    self._pp_should_exit()
                    and all(x is None for x in rmbs)
                    and all(x is None for x in pmbs)
                    and all(x is None for x in tmbs)
                    and consensus_retract_rids is None
                    and consensus_prealloc_rids is None
                    and release_rids is None
                ):
                    self._pp_finish_shutdown()
                    return

            queue_size = (
                len(self.waiting_queue)
                + len(self.disagg_decode_transfer_queue.queue)
                + len(self.disagg_decode_prealloc_queue.queue)
            )
            if get_disagg().disaggregation_decode_enable_offload_kvcache:
                queue_size += len(self.decode_offload_manager.ongoing_offload)

            if server_is_idle:
                self._sched_idled = True
                if queue_size == 0:
                    self.on_idle()

    def _pp_ingest_requests(self: Scheduler) -> List:
        has_unprocessed_mb = any(mb is not None for mb in self.mbs)
        received = self.ingest_requests(stop_at_pause=has_unprocessed_mb)
        if self.pp_group.is_first_rank:
            self._pp_flush_probe = self.flush_wrapper.prepare_pp_probe(
                self._pp_vote_on_flush_probe
            )
            if self._pp_flush_probe:
                received = [*received, FlushCacheReqInput(pp_probe=True)]
            self._pp_checkpoint_step = self.checkpoint_manager.pp_step(
                all_ranks=lambda ok: bool(self._pp_flush_vote([ok])[0])
            )
            if self._pp_checkpoint_step is not None:
                received = [
                    *received,
                    CheckpointReqInput(
                        req_type=self._pp_checkpoint_step, pp_probe=True
                    ),
                ]
        else:
            # The raw relay includes requests held behind a pause. Every stage
            # must vote on the same iteration, even if its dispatcher is held.
            self._pp_flush_probe = any(
                isinstance(req, FlushCacheReqInput) and req.pp_probe for req in received
            )
            self._pp_checkpoint_step = next(
                (
                    req.req_type
                    for req in received
                    if isinstance(req, CheckpointReqInput) and req.pp_probe
                ),
                None,
            )
        return received

    def _pp_flush_idle(self: Scheduler) -> bool:
        return self.is_fully_idle(ignore_waiting=self.pause_state.paused)

    def _pp_flush_vote(self: Scheduler, values, *, across_stages=False):
        # A DP replica receives its own probe on the work channel. Only the
        # ranks that share its queue may enter these conditional collectives.
        groups = (
            [self.attn_tp_group, self.attn_cp_group]
            if get_parallel().attn_dp_enabled
            else [self.tp_group]
        )
        if across_stages:
            groups.append(self.pp_group)
        for group in groups:
            if group.world_size > 1:
                values = all_reduce_flags(
                    values, group.cpu_group, torch.distributed.ReduceOp.MIN
                )
        return values

    def _pp_vote_on_flush_probe(self: Scheduler, deadline: float):
        parallel = get_parallel()
        leader = parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0
        return self._pp_flush_vote(
            [self._pp_flush_idle(), not leader or time.monotonic() < deadline]
        )

    def _pp_finish_flush(self: Scheduler) -> None:
        if not self._pp_flush_probe:
            return
        self._pp_flush_probe = False
        # All request, tensor and PD sends for this turn have been issued. A
        # busy PP0 never waits here while later stages still need its sends.
        (idle,) = self._pp_flush_vote([self._pp_flush_idle()], across_stages=True)
        if idle:
            # Fence every reset before PP0 can enqueue another storage ticket.
            success = self.flush_cache(pp_all_idle=True)
            (idle,) = self._pp_flush_vote([success], across_stages=True)
        if self.pp_group.is_first_rank:
            self.flush_wrapper.finish_pp_probe(bool(idle))

    def _pp_finish_checkpoint(self: Scheduler) -> None:
        step, self._pp_checkpoint_step = self._pp_checkpoint_step, None
        if step is not None:
            # Like a flush, after every send of this turn.
            self.checkpoint_manager.run_pp_step(
                step,
                all_stages=lambda ok: bool(
                    self._pp_flush_vote([ok], across_stages=True)[0]
                ),
            )

    def _pp_apply_war_barrier(self: Scheduler) -> None:
        # Runs after result processing: processed results are from another
        # micro-batch and released slots are only reused at the next schedule.
        self._apply_war_barrier()

    def _pp_retract_microbatches(self: Scheduler) -> None:
        self._retract_batches(list(zip(self.running_mbs, self.last_mbs)))
        for mb_id in range(self.pp_loop_size):
            self.last_mbs[mb_id] = None
        self.last_batch = None
        self.cur_batch_for_debug = None

    def init_pp_loop_state(self: Scheduler):
        self.pp_loop_size: int = (
            get_parallel().pp_size + get_parallel().pp_async_batch_depth
        )
        self.mbs = [None] * self.pp_loop_size
        self.last_mbs = [None] * self.pp_loop_size
        self.running_mbs = [
            ScheduleBatch(reqs=[], batch_is_full=False)
            for _ in range(self.pp_loop_size)
        ]
        self.mb_metadata: List[Optional[PPBatchMetadata]] = [None] * self.pp_loop_size
        self.pp_outputs: Optional[PPProxyTensors] = None
        self.last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]] = deque()
        # Last stage: local outputs keyed by mb_id until that slot is processed.
        self._pp_local_outputs: Dict[int, Tuple[torch.Event, PPProxyTensors]] = {}
        self._pp_spec_relay = (
            pp_spec_stable_rows_enabled()
            and get_parallel().pp_size > 1
            and not self.spec_algorithm.is_none()
        )
        self._pp_prefill_result_async_d2h = (
            envs.SGLANG_ENABLE_PP_PREFILL_RESULT_ASYNC_D2H.get()
            and get_disagg().disaggregation_mode == "prefill"
            and get_parallel().pp_size > 1
            and str(self.device).startswith("cuda")
        )
        self._pp_prefill_draft_async_d2h = (
            self._pp_prefill_result_async_d2h
            and self.spec_algorithm.is_eagle()
            and not (
                isinstance(self.disagg_metadata_buffers, MetadataBuffers)
                and self.disagg_metadata_buffers.on_device
            )
        )

        self.send_req_work = []
        self.send_proxy_work = []
        self.send_output_work = []
        self.send_proxy_requires_forward_fence = False
        self.launch_event = None
        self.pp_proxy_recv_event = None
        self.pp_send_done_event = None
        # Dedicated stream avoids fencing the next forward through schedule_stream.
        if (
            self.pp_comm_stream is None
            and envs.SGLANG_PP_COMM_OVERLAP.get()
            and torch.cuda.is_available()
            and str(self.device).startswith("cuda")
        ):
            self.pp_comm_stream = allocate_distinct_stream(
                self.device_module,
                (self.schedule_stream, self.forward_stream, self.copy_stream),
            )
            self.pp_comm_stream_ctx = self.device_module.stream(self.pp_comm_stream)
            logger.info(
                "PP tensor communication overlap enabled on a dedicated CUDA stream"
            )

        self._pp_tensor_dict_inbox: Dict[
            str, deque[Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]]
        ] = defaultdict(deque)
        self._pp_capacity_send_work: List[P2PWork] = []
        self._pp_verdict_send_work: List[P2PWork] = []
        self.pp_transfer_poll_send_window = PPSyncSendWindow(self.pp_loop_size)
        if not self._pp_stage_capacity_initialized:
            self._pp_init_stage_capacity()
            self._pp_stage_capacity_initialized = True

    def _pp_init_stage_capacity(self: Scheduler) -> None:
        allocator = self.token_to_kv_pool_allocator
        if get_parallel().pp_size == 1 or not isinstance(allocator, ChainAllocator):
            return
        checks = resolve_level() >= InvariantCheckLevel.WARN
        geometries = [None] * get_parallel().pp_size
        torch.distributed.all_gather_object(
            geometries, allocator.stage_geometry(), group=self.pp_group.cpu_group
        )
        allocator.install_stage_capacity(
            get_parallel().pp_rank, geometries, checks=checks
        )
        if checks:
            self._pp_checked_allocator = allocator
        logger.info(
            "Unified memory capacity asked of every pipeline stage, with stage "
            "arenas of %s bytes",
            [geometry.total_bytes for geometry in geometries],
        )

    def _pp_mark_capacity_digest(self: Scheduler) -> None:
        allocator = self._pp_checked_allocator
        if allocator is not None:
            self._pp_capacity_digest = allocator.stage_capacity.take_digest(
                allocator.stage_counts()
            )

    def _pp_check_capacity_digest(self: Scheduler) -> None:
        # Wire order: previous stage sends capacity digest immediately after requests.
        if self._pp_capacity_digest is None or self.pp_group.is_first_rank:
            return
        (received,) = self._pp_recv_pyobj_from_prev_stage()
        expect_host(
            STAGE_CAPACITY_AGREEMENT,
            received == self._pp_capacity_digest,
            msg=(
                f"pipeline stage {get_parallel().pp_rank} made capacity "
                "decisions, or holds units, unlike the previous stage's by "
                f"iteration {self.forward_ct}"
            ),
        )

    def _pp_send_capacity_digest(self: Scheduler) -> None:
        if self._pp_capacity_digest is None:
            return
        self._pp_commit_comm_work(self._pp_capacity_send_work)
        self._pp_capacity_send_work = self._pp_send_pyobj_to_next_stage(
            [self._pp_capacity_digest], async_send=True
        )

    def process_bootstrapped_queue(self: Scheduler):
        # Local-result eligibility shares the bootstrap poll with parked requests.
        if self._pp_pd_local_result_on or defers_decode_allocation(
            get_disagg().disaggregation_decode_allocation_policy
        ):
            self.move_bootstrapped_and_resolve_parked_pp(self.waiting_queue)
        else:
            self.disagg_prefill_bootstrap_queue.move_bootstrapped(self.waiting_queue)

    def _pp_pd_send_consensus_bootstrapped_ids(
        self: Scheduler,
        bmbs: List[List[str]],
        next_first_rank_mb_id: int,
        consensus_bootstrapped_rids: List[str],
        bootstrapped_rids: List[str],
    ):
        send_consensus_bootstrapped_work = []
        if self.pp_group.is_last_rank:
            if bmbs[next_first_rank_mb_id] is not None:
                consensus_bootstrapped_rids = bootstrapped_rids
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        else:
            if consensus_bootstrapped_rids is not None:
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        return send_consensus_bootstrapped_work, consensus_bootstrapped_rids

    def _pp_pd_send_consensus_release_ids(
        self: Scheduler,
        tmbs: List[List[str]],
        next_first_rank_mb_id: int,
        release_rids: List[str],
        transferred_rids: List[str],
    ):
        send_release_work = []
        if self.pp_group.is_last_rank:
            if tmbs[next_first_rank_mb_id] is not None:
                release_rids = transferred_rids
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        else:
            if release_rids is not None:
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        return send_release_work, release_rids

    def _pp_record_comm_event(self: Scheduler) -> Optional[torch.Event]:
        if self.pp_comm_stream is None:
            return None
        event = self.device_module.Event()
        event.record(self.pp_comm_stream)
        return event

    def _pp_commit_comm_work(
        self: Scheduler,
        work: List[P2PWork],
        fence_next_forward: bool = False,
    ) -> None:
        with self.pp_comm_stream_ctx:
            for p2p_work in work:
                p2p_work.work.wait()
        if fence_next_forward and work:
            # CUDA graph outputs alias static buffers; wait for NCCL to finish
            # reading prior proxy tensors before the next forward (eager stays overlapped).
            self.pp_send_done_event = self._pp_record_comm_event()
        work.clear()

    def _pp_commit_proxy_send_work(self: Scheduler) -> None:
        self._pp_commit_comm_work(
            self.send_proxy_work,
            fence_next_forward=self.send_proxy_requires_forward_fence,
        )
        self.send_proxy_requires_forward_fence = False

    def _pp_wait_forward_dependencies(self: Scheduler) -> None:
        self.forward_stream.wait_stream(self.schedule_stream)
        if self.pp_send_done_event is not None:
            self.forward_stream.wait_event(self.pp_send_done_event)
            self.pp_send_done_event = None
        if self.pp_proxy_recv_event is not None:
            self.forward_stream.wait_event(self.pp_proxy_recv_event)
            self.pp_proxy_recv_event = None

    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
    ]:
        self._pp_commit_comm_work(work=self.send_output_work)
        (
            next_pp_outputs,
            next_batch_result,
            d2h_event,
            self.send_output_work,
        ) = self._pp_send_recv_and_preprocess_output_tensors(
            next_first_rank_mb_id,
            next_mb_id,
            self.mbs,
            self.mb_metadata,
            self.last_rank_comm_queue,
            self.pp_outputs,
        )
        return next_pp_outputs, next_batch_result, d2h_event

    def _pp_send_reqs_to_next_stage(self: Scheduler, recv_reqs: List) -> List[P2PWork]:
        work = self.request_receiver.send_pp_reqs(
            strip_mm_features_for_pp_relay(recv_reqs)
        )
        # The next stage receives a verdict only once it has these requests.
        work += self._pp_verdict_send_work
        self._pp_verdict_send_work = []
        return work

    def _pp_send_pyobj_to_next_stage(
        self: Scheduler,
        data,
        async_send: bool = False,
        tag: int = 0,
    ):
        p2p_work = []
        if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
            dp_offset = (
                get_parallel().attn_dp_rank
                * get_parallel().attn_cp_size
                * get_parallel().attn_tp_size
            )
            p2p_work = point_to_point_pyobj(
                data,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                self.world_group.cpu_group,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                ((get_parallel().pp_rank + 1) % get_parallel().pp_size)
                * get_parallel().tp_size
                + dp_offset,
                async_send=async_send,
                tag=tag,
            )
        return p2p_work

    def _pp_pass_verdict(
        self: Scheduler,
        output: Union[ReleaseMemoryOccupationReqOutput, RpcReqOutput],
        recv_req: Union[ReleaseMemoryOccupationReqInput, RpcReqInput],
    ) -> None:
        if self.pp_group.is_first_rank:
            first_stage_ok = output.success
            if first_stage_ok:
                self._pp_reqs_awaiting_verdict += (recv_req,)
            else:
                # Answer a failure at once: a release fails on a busy pipeline,
                # which stalls if this stage waits on a later one.
                self.send_control_output(output, recv_req)
        else:
            first_stage_ok, earlier = self._pp_recv_pyobj_from_prev_stage(
                tag=_VERDICT_TAG
            )
            if not earlier.success:
                output = earlier
        if not self.pp_group.is_last_rank:
            self._pp_verdict_send_work += self._pp_send_pyobj_to_next_stage(
                [first_stage_ok, output],
                async_send=True,
                tag=_VERDICT_TAG,
            )
        elif first_stage_ok:
            # Blocking send is safe: verdicts are only awaited on an idle
            # pipeline, and stage 0 receives them at iteration end.
            self._pp_send_pyobj_to_next_stage([output], tag=_VERDICT_TAG)

    def _pp_answer_verdict_requests(self: Scheduler) -> None:
        # Must run after iteration sends because recv blocks on the last stage.
        for recv_req in self._pp_reqs_awaiting_verdict:
            (verdict,) = self._pp_recv_pyobj_from_prev_stage(tag=_VERDICT_TAG)
            self.send_control_output(verdict, recv_req)
        self._pp_reqs_awaiting_verdict = ()

    def _pp_recv_pyobj_from_prev_stage(self: Scheduler, tag: int = 0):
        if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
            dp_offset = (
                get_parallel().attn_dp_rank
                * get_parallel().attn_cp_size
                * get_parallel().attn_tp_size
            )
            data = point_to_point_pyobj(
                [],
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                self.world_group.cpu_group,
                ((get_parallel().pp_rank - 1) % get_parallel().pp_size)
                * get_parallel().tp_size
                + dp_offset,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                tag=tag,
            )
        else:
            data = None

        data = attn_cp_tp_broadcast_pyobj(data)
        return data

    def _pp_prepare_tensor_dict(
        self: Scheduler, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> Dict[str, torch.Tensor]:
        tensor_dict = {
            "next_token_ids": result.next_token_ids,
        }
        if result.pp_failed_load_rids:
            tensor_dict[_PP_FAILED_LOAD_KEY] = result.pp_failed_load_rids

        if self._pp_spec_relay and result.accept_lens is not None:
            tensor_dict["spec_accept_lens"] = result.accept_lens
            tensor_dict["spec_new_seq_lens"] = result.new_seq_lens
            tensor_dict["spec_bonus_tokens"] = result.next_draft_input.bonus_tokens
            if result.accept_index is not None:
                tensor_dict["spec_accept_index"] = result.accept_index
            if result.next_verify_chain is not None:
                tensor_dict["spec_next_chain"] = result.next_verify_chain
                tensor_dict["spec_next_parents"] = result.next_verify_parent_list
                tensor_dict["spec_next_top_scores"] = (
                    result.next_verify_top_scores_index
                )

        # Draft extend runs only on the last stage; relay outputs for PD aux buffers.
        draft_input = result.next_draft_input
        if (
            draft_input is not None
            and not batch.spec_algorithm.is_dspark()
            and draft_input.topk_p is not None
        ):
            tensor_dict["draft_topk_p"] = draft_input.topk_p.contiguous()
            tensor_dict["draft_topk_index"] = draft_input.topk_index.contiguous()
            tensor_dict["draft_hidden_states"] = draft_input.hidden_states.contiguous()
            if draft_input.dsa_topk_indices is not None:
                tensor_dict["draft_dsa_topk_indices"] = (
                    draft_input.dsa_topk_indices.contiguous()
                )

        has_sampling_mask_output = (
            result.logits_output is not None
            and result.logits_output.sampling_mask_output is not None
        )
        if batch.return_logprob or has_sampling_mask_output:
            logits_output_dict = get_logprob_dict_from_result(result)
            tensor_dict = {
                **tensor_dict,
                **logits_output_dict,
            }
        auxiliary_output = (
            result.logits_output.auxiliary_device_output
            if result.logits_output is not None
            else None
        )
        add_auxiliary_output_to_pp_tensors(tensor_dict, auxiliary_output)
        if result.routed_experts_output is not None:
            tensor_dict[PP_ROUTED_EXPERTS_KEY] = result.routed_experts_output.topk
        return tensor_dict

    def _pp_send_dict_to_next_stage(
        self: Scheduler,
        tensor_dict: Dict[str, torch.Tensor],
        async_send: bool = True,
        msg_type: str = "default",
        ready_event: Optional[torch.Event] = None,
    ):
        if msg_type == "default":
            logger.warning_once(
                "PP send: using default untyped message. "
                "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
            )
        tensor_dict["__msg_type__"] = msg_type
        p2p_work = []
        with self.pp_comm_stream_ctx:
            if ready_event is not None:
                self.device_module.current_stream().wait_event(ready_event)
            p2p_work.extend(
                self.pp_group.send_tensor_dict(
                    tensor_dict=tensor_dict,
                    # On NPU PP=2, send last-stage outputs unsharded to avoid an
                    # AllGather during graph execution; proxy stays sharded.
                    all_gather_group=(
                        None
                        if _is_npu
                        and get_parallel().pp_size == 2
                        and self.pp_group.is_last_rank
                        and msg_type == "output"
                        else self.attn_tp_group
                    ),
                    async_send=async_send,
                )
            )
        return p2p_work

    def _pp_send_proxy_to_next_stage(
        self: Scheduler, result: GenerationBatchResult
    ) -> None:
        with torch.profiler.record_function("send_proxy_dict_to_next_stage"):
            self.send_proxy_work = self._pp_send_dict_to_next_stage(
                result.pp_hidden_states_proxy_tensors.tensors,
                async_send=True,
                msg_type="proxy",
                ready_event=self.launch_event,
            )
        self.send_proxy_requires_forward_fence = result.can_run_cuda_graph

    def _pp_recv_typed_dict(
        self: Scheduler,
        expected_kind: str = "default",
        all_gather_group: Optional = None,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]:
        if expected_kind in self._pp_tensor_dict_inbox:
            inbox_queue = self._pp_tensor_dict_inbox[expected_kind]
            if inbox_queue:
                return inbox_queue.popleft()

        while True:
            with self.pp_comm_stream_ctx:
                tensor_dict = self.pp_group.recv_tensor_dict(
                    all_gather_group=all_gather_group
                )
                recv_event = self._pp_record_comm_event()
            received_kind = tensor_dict.get("__msg_type__", "default")
            if received_kind == expected_kind:
                if received_kind == "default":
                    logger.warning_once(
                        f"PP recv: got default untyped message. Content keys: {tensor_dict.keys()}"
                        "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
                    )
                return tensor_dict, recv_event
            else:
                logger.debug(
                    f"PP recv: expected {expected_kind}, got {received_kind}, stashing"
                )
                self._pp_tensor_dict_inbox[received_kind].append(
                    (tensor_dict, recv_event)
                )

    def _pp_recv_proxy_tensors(self: Scheduler) -> Optional[PPProxyTensors]:
        pp_proxy_tensors = None
        if not self.pp_group.is_first_rank:
            tensor_dict, self.pp_proxy_recv_event = self._pp_recv_typed_dict(
                expected_kind="proxy",
                all_gather_group=(self.attn_tp_group),
            )
            pp_proxy_tensors = PPProxyTensors(tensor_dict)
        return pp_proxy_tensors

    def _pp_recv_dict_from_prev_stage(
        self: Scheduler,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]:
        return self._pp_recv_typed_dict(
            expected_kind="output",
            all_gather_group=(
                None
                if _is_npu
                and get_parallel().pp_size == 2
                and self.pp_group.is_first_rank
                else self.attn_tp_group
            ),
        )

    def _pp_make_skip_output_result(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: Optional[PPBatchMetadata],
    ):
        # Host tensor avoids synchronizing on schedule_stream during readback.
        placeholder = torch.zeros(len(batch.reqs), dtype=torch.int64)
        # Return next_pp_outputs=None so non-last ranks skip forwarding.
        batch_result = GenerationBatchResult(
            logits_output=None,
            pp_hidden_states_proxy_tensors=None,
            next_token_ids=placeholder,
            can_run_cuda_graph=(
                mb_metadata.can_run_cuda_graph if mb_metadata else False
            ),
            skipped_output_comm=True,
            fpm_timing=mb_metadata.fpm_timing if mb_metadata else None,
            forward_launch=mb_metadata.forward_launch if mb_metadata else None,
            unified_forward_done=(
                mb_metadata.unified_forward_done if mb_metadata else None
            ),
        )
        d2h_event = self._pp_result_done_event(mb_metadata, side_stream=True)
        return None, batch_result, d2h_event

    def _pp_should_exchange_outputs_before_forward(
        self: Scheduler,
        cur_batch: Optional[ScheduleBatch],
    ) -> bool:
        return _pp_exchange_outputs_before_forward(
            cur_batch=cur_batch,
            spec_relay=self._pp_spec_relay,
            is_last_rank=self.pp_group.is_last_rank,
            async_batch_depth=get_parallel().pp_async_batch_depth,
        )

    def _pp_output_copy_waits_schedule_stream(self: Scheduler) -> bool:
        return True

    def _pp_result_done_event(
        self: Scheduler,
        mb_metadata: Optional[PPBatchMetadata],
        *,
        side_stream: bool = False,
    ) -> torch.Event:
        stream = self.device_module.current_stream()
        forward_done = mb_metadata.forward_done if mb_metadata else None
        if forward_done is not None:
            if side_stream:
                # Record on a side stream so the current stream does not wait on forward_done.
                if self._pp_skip_output_stream is None:
                    self._pp_skip_output_stream = self.device_module.Stream()
                stream = self._pp_skip_output_stream
            stream.wait_event(forward_done)
        event = self.device_module.Event()
        event.record(stream)
        return event

    def _pp_apply_linker_verdict(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: PPBatchMetadata,
        failed_rids: Tuple[str, ...],
    ) -> None:
        linker_load_reqs = mb_metadata.linker_load_reqs
        if failed_rids:
            rows = linker_load_reqs or tuple(batch.reqs)
            failed = self.tree_cache.mark_failed_linker_loads(rows, failed_rids)
            if self.chunked_req in failed:
                # Stop the next chunk before it can cache or transfer failed KV.
                self._pending_chunked_abort_req = self.chunked_req
        for req in linker_load_reqs or ():
            req.pp_linker_verdict_pending = False

    def _pp_prep_batch_result(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: PPBatchMetadata,
        pp_outputs: PPProxyTensors,
    ):
        logits_output = None
        extend_input_len_per_req = None
        extend_logprob_start_len_per_req = None
        routed_experts_rows = pp_outputs.tensors.pop(PP_ROUTED_EXPERTS_KEY, None)
        # Not popped: the outputs travel on to the next stage, which applies it too.
        failed_load_rids = pp_outputs.tensors.get(_PP_FAILED_LOAD_KEY, ())
        if failed_load_rids or mb_metadata.linker_load_reqs is not None:
            self._pp_apply_linker_verdict(batch, mb_metadata, failed_load_rids)

        if (
            batch.return_logprob
            or pp_outputs.tensors.get("sampling_mask_token_ids") is not None
        ):
            (
                logits_output,
                extend_input_len_per_req,
                extend_logprob_start_len_per_req,
            ) = get_logprob_from_pp_outputs(pp_outputs)
        if self.pp_group.is_first_rank:
            observer = self.tp_worker.model_runner.sampling_observer
            auxiliary_output = pop_auxiliary_output_from_pp_tensors(
                pp_outputs.tensors,
                observer,
            )
            if auxiliary_output is not None:
                if logits_output is None:
                    logits_output = LogitsProcessorOutput(next_token_logits=None)
                logits_output.auxiliary_device_output = auxiliary_output

        if self._pp_spec_relay and "spec_accept_lens" in pp_outputs.tensors:
            fwd_batch = (
                mb_metadata.fwd_batch if mb_metadata.fwd_batch is not None else batch
            )
            new_seq_lens = pp_outputs["spec_new_seq_lens"]
            fwd_rids = [req.rid for req in fwd_batch.reqs]
            live_rids = [req.rid for req in batch.reqs]
            self._pp_spec_commit_relayed_accept(
                batch,
                fwd_batch,
                fwd_rids,
                live_rids,
                mb_metadata.verify_out_cache_loc,
                pp_outputs,
            )
            if live_rids == fwd_rids:
                batch.seq_lens = new_seq_lens
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu = new_seq_lens.to("cpu")
                    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                row_by_rid = {rid: i for i, rid in enumerate(fwd_rids)}
                new_cpu = new_seq_lens.tolist()
                cur_cpu = batch.seq_lens.tolist()
                merged = [
                    new_cpu[row_by_rid[rid]] if rid in row_by_rid else cur_cpu[j]
                    for j, rid in enumerate(live_rids)
                ]
                batch.seq_lens = torch.tensor(
                    merged, dtype=batch.seq_lens.dtype, device=batch.seq_lens.device
                )
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu = torch.tensor(
                        merged, dtype=batch.seq_lens_cpu.dtype
                    )
                    batch.seq_lens_sum = int(sum(merged))
            self._pp_spec_adopt_relayed_tree(batch, fwd_rids, pp_outputs)
            output_result = GenerationBatchResult(
                logits_output=logits_output,
                pp_hidden_states_proxy_tensors=None,
                next_token_ids=pp_outputs["next_token_ids"].cpu(),
                accept_lens=pp_outputs["spec_accept_lens"].cpu(),
                new_seq_lens=new_seq_lens,
                speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
                extend_input_len_per_req=extend_input_len_per_req,
                extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
                can_run_cuda_graph=mb_metadata.can_run_cuda_graph,
                fpm_timing=mb_metadata.fpm_timing,
                forward_launch=mb_metadata.forward_launch,
                unified_forward_done=mb_metadata.unified_forward_done,
            )
            return output_result

        next_token_ids = pp_outputs["next_token_ids"].to(torch.int64)

        # Rebind relayed draft output as batch.spec_info for PD result processing.
        next_draft_input = None
        if "draft_topk_p" in pp_outputs.tensors:
            from sglang.srt.speculative.eagle_info import EagleDraftInput

            next_draft_input = EagleDraftInput(
                topk_p=pp_outputs["draft_topk_p"],
                topk_index=pp_outputs["draft_topk_index"],
                hidden_states=pp_outputs["draft_hidden_states"],
                bonus_tokens=next_token_ids,
                num_tokens_per_req=1,
                num_tokens_for_logprob_per_req=1,
                dsa_topk_indices=pp_outputs.tensors.get("draft_dsa_topk_indices"),
            )
            batch.spec_info = next_draft_input
        elif batch.spec_algorithm.is_dspark():
            from sglang.srt.speculative.dspark_components.dspark_draft import (
                make_next_draft_input,
            )

            next_draft_input = make_next_draft_input(
                bonus_tokens=next_token_ids,
                new_seq_lens=batch.seq_lens,
            )
            batch.spec_info = next_draft_input
        elif batch.spec_algorithm.is_dflash():
            from sglang.srt.speculative.draft_worker_common import (
                make_draft_input_v2,
            )

            next_draft_input = make_draft_input_v2(
                bonus_tokens=next_token_ids,
                new_seq_lens=batch.seq_lens,
            )
            batch.spec_info = next_draft_input

        if self._pp_spec_relay:
            # Only the final prefill chunk samples a real token; middle chunks carry
            # placeholders that must not seed round 1's verify tree.
            if batch.contains_last_prefill_chunk:
                from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

                fwd_batch = (
                    mb_metadata.fwd_batch
                    if mb_metadata.fwd_batch is not None
                    else batch
                )
                self._pp_spec_set_relay(
                    batch,
                    PPSpecRelayInput.degenerate(
                        rids=[req.rid for req in fwd_batch.reqs],
                        bonus_tokens=next_token_ids,
                        num_draft_tokens=get_spec().speculative_num_draft_tokens,
                    ),
                )
        else:
            # Relay into future_map so mixed-chunk decode rows resolve tokens via
            # mix_running_indices on the next iteration.
            self.future_map.stash(
                batch.req_pool_indices,
                RelayPayload(
                    bonus_tokens=next_token_ids,
                    topk_p=(
                        None if next_draft_input is None else next_draft_input.topk_p
                    ),
                    topk_index=(
                        None
                        if next_draft_input is None
                        else next_draft_input.topk_index
                    ),
                    hidden_states=(
                        None
                        if next_draft_input is None
                        else next_draft_input.hidden_states
                    ),
                ),
            )
        batch.input_ids = None
        output_result = GenerationBatchResult(
            logits_output=logits_output,
            pp_hidden_states_proxy_tensors=None,
            next_token_ids=pp_outputs["next_token_ids"],
            next_draft_input=next_draft_input,
            extend_input_len_per_req=extend_input_len_per_req,
            extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
            can_run_cuda_graph=mb_metadata.can_run_cuda_graph,
            fpm_timing=mb_metadata.fpm_timing,
            routed_experts_output=returned_routed_experts_output(
                rows=routed_experts_rows, slots=mb_metadata.routed_experts_slots
            ),
            forward_launch=mb_metadata.forward_launch,
            unified_forward_done=mb_metadata.unified_forward_done,
        )
        output_result.copy_auxiliary_output_to_cpu()
        return output_result

    def _pp_process_batch_result(
        self: Scheduler, batch: ScheduleBatch, output_result: GenerationBatchResult
    ):
        self.process_batch_result(batch, output_result)

    def _pp_spec_commit_relayed_accept(
        self: Scheduler,
        batch: ScheduleBatch,
        fwd_batch: ScheduleBatch,
        fwd_rids: List[str],
        live_rids: List[str],
        verify_out_cache_loc: Optional[torch.Tensor],
        pp_outputs,
    ) -> None:
        # Must run before the live batch advances seq_lens.
        accept_index = pp_outputs.tensors.get("spec_accept_index")
        if accept_index is None or fwd_batch.forward_mode.is_idle():
            return
        from sglang.srt.speculative.spec_utils import (
            commit_mamba_states_after_verify,
            move_accept_tokens_to_target_kvcache,
            relayed_commit_state_slots,
        )

        device = (
            verify_out_cache_loc.device
            if verify_out_cache_loc is not None
            else batch.seq_lens.device
        )
        if fwd_batch.seq_lens_cpu is not None:
            seq_lens = fwd_batch.seq_lens_cpu.to(device=device, dtype=torch.int64)
        elif live_rids == fwd_rids:
            seq_lens = batch.seq_lens
        else:
            raise RuntimeError(
                "PP-spec delayed relay cannot commit a recomposed micro-batch "
                "without its forward-time seq_lens_cpu snapshot"
            )
        fwd_batch.seq_lens = seq_lens
        # copy() drops tree_cache, which the tracking-grid commit needs.
        fwd_batch.tree_cache = batch.tree_cache
        accept_index = accept_index.to(device)
        accept_lens = pp_outputs["spec_accept_lens"].to(device)

        # The last stage already commits inside run_eagle_verify.
        if not self.pp_group.is_last_rank:
            commit_mamba_states_after_verify(
                self.tp_worker,
                fwd_batch,
                accept_lens,
                accept_index,
                get_spec().speculative_num_draft_tokens,
                state_slots=relayed_commit_state_slots(self.tp_worker, fwd_batch),
            )

        if verify_out_cache_loc is None:
            return
        fwd_batch.out_cache_loc = verify_out_cache_loc

        if get_spec().speculative_eagle_topk > 1:
            move_accept_tokens_to_target_kvcache(
                fwd_batch,
                accept_index,
                accept_lens - 1,
                self.token_to_kv_pool_allocator,
            )

    def _pp_spec_adopt_relayed_tree(
        self: Scheduler,
        batch: ScheduleBatch,
        fwd_rids: List[str],
        pp_outputs: PPProxyTensors,
    ) -> None:
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        num_draft_tokens = get_spec().speculative_num_draft_tokens
        chain = pp_outputs.tensors.get("spec_next_chain")
        if chain is None:
            # Verified without drafting (num_steps == 0): advance the root to the
            # sampled bonus token to avoid re-verifying the prior one.
            relayed = PPSpecRelayInput.degenerate(
                rids=fwd_rids,
                bonus_tokens=pp_outputs["spec_bonus_tokens"],
                num_draft_tokens=num_draft_tokens,
            )
        else:
            relayed = PPSpecRelayInput(
                rids=fwd_rids,
                tokens=chain.to(torch.int64).reshape(len(fwd_rids), num_draft_tokens),
                parents=pp_outputs.tensors.get("spec_next_parents"),
                top_scores=pp_outputs.tensors.get("spec_next_top_scores"),
            )
        self._pp_spec_set_relay(batch, relayed)

    def _pp_spec_set_relay(self: Scheduler, batch: ScheduleBatch, relayed) -> None:
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        if isinstance(batch.spec_info, PPSpecRelayInput):
            batch.spec_info.adopt(relayed)
            return
        live_rids = [req.rid for req in batch.reqs]
        batch.spec_info = (
            relayed if live_rids == relayed.rids else relayed.reindex(live_rids)
        )

    def _pp_spec_chain_topology(
        self: Scheduler, bs: int, device: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Fallback acyclic topology matching build_tree_kernel_efficient's row strides.
        spec = get_spec()
        num_steps = spec.speculative_num_steps
        parent_width = (
            spec.speculative_eagle_topk * (num_steps - 1) + 1 if num_steps > 1 else 0
        )
        parent_list = torch.arange(
            -1, parent_width - 1, dtype=torch.long, device=device
        ).repeat(bs, 1)
        top_scores_index = torch.arange(
            spec.speculative_num_draft_tokens - 1, dtype=torch.long, device=device
        ).repeat(bs, 1)
        return parent_list, top_scores_index

    def _pp_spec_rebuild_verify_input(self: Scheduler, batch: ScheduleBatch) -> None:
        from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
        from sglang.srt.speculative.eagle_info import EagleVerifyInput
        from sglang.srt.speculative.eagle_utils import (
            build_tree_kernel_efficient,
            default_tree_mask_mode,
        )
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        spec = get_spec()
        steps = spec.speculative_num_steps
        num_draft_tokens = spec.speculative_num_draft_tokens
        bs = batch.batch_size()
        device = self.device

        if batch.forward_mode.is_idle() or bs == 0:
            batch.spec_info = EagleVerifyInput.create_idle_input(
                topk=spec.speculative_eagle_topk,
                spec_steps=steps,
                num_verify_tokens=num_draft_tokens,
                device=device,
            )
            return

        relay: PPSpecRelayInput = batch.spec_info
        # Reindex if a recomposition bypassed filter/merge; kernel reads rows positionally.
        live_rids = [req.rid for req in batch.reqs]
        if relay.rids != live_rids:
            relay = relay.reindex(live_rids)
            batch.spec_info = relay
        tree_rows = relay.tokens.to(device=device, dtype=torch.int64)
        bonus_tokens = tree_rows[:, 0].contiguous()
        draft_tokens = tree_rows[:, 1:].contiguous()
        # Topology is data-dependent for topk > 1; undrafted rows fall back to a chain.
        parent_list, top_scores_index = relay.topology(
            fallback=lambda: self._pp_spec_chain_topology(bs, device)
        )
        parent_list = parent_list.to(device=device, dtype=torch.long)
        top_scores_index = top_scores_index.to(device=device, dtype=torch.long)

        # Mirror build_eagle_verify_input's mask selection across all stages.
        verify_mask = self.tp_worker.model_runner.attn_backend.verify_mask
        if verify_mask is None:
            tree_mask_buf, mask_mode, fill_mask = None, default_tree_mask_mode(), True
        else:
            mask_mode, fill_mask = verify_mask.mode, verify_mask.is_read
            tree_mask_buf = verify_mask.buffer if verify_mask.fits(bs) else None

        seq_lens_sum = batch.seq_lens_sum
        if seq_lens_sum is None:
            if tree_mask_buf is not None or mask_mode == TreeMaskMode.QLEN_ONLY:
                seq_lens_sum = 0  # preallocated / bs-sized -> kernel ignores it
            else:
                # Conservative upper bound: no request outgrows its row.
                req_to_token_pool = self.tp_worker.model_runner.req_to_token_pool
                seq_lens_sum = bs * req_to_token_pool.row_width

        (
            tree_mask,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            flat_draft_tokens,
        ) = build_tree_kernel_efficient(
            bonus_tokens,
            parent_list,
            top_scores_index,
            draft_tokens,
            batch.seq_lens,
            seq_lens_sum,
            spec.speculative_eagle_topk,
            steps,
            num_draft_tokens,
            mask_mode,
            tree_mask_buf,
            fill_prefix_mask=fill_mask,
        )
        batch.spec_info = EagleVerifyInput(
            draft_token=flat_draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=steps,
            topk=spec.speculative_eagle_topk,
            draft_token_num=num_draft_tokens,
            capture_hidden_mode=None,
            seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=batch.seq_lens_cpu,
        )

    def _pp_send_output_to_next_stage(
        self: Scheduler,
        next_first_rank_mb_id: int,
        mbs: List[ScheduleBatch],
        last_rank_comm_queue: deque,
        pp_outputs: PPProxyTensors | None,
    ) -> List[P2PWork]:
        send_output_work = []
        if self.pp_group.is_last_rank:
            target = mbs[next_first_rank_mb_id]
            if target is not None:
                q_event, pp_outputs_to_send = last_rank_comm_queue.popleft()
                if self.mb_metadata[next_first_rank_mb_id].pd_local_result:
                    # Keep the comm-stream wait so the next proxy recv's TP all-gather
                    # does not overlap this forward's TP all-reduces (hangs on ROCm).
                    with self.pp_comm_stream_ctx:
                        self.device_module.current_stream().wait_event(q_event)
                    self._pp_local_outputs[next_first_rank_mb_id] = (
                        q_event,
                        pp_outputs_to_send,
                    )
                elif (
                    not target.forward_mode.is_prebuilt()
                    and not _pp_can_skip_output_comm(target)
                ):
                    pp_output_rows_to_lists(pp_outputs_to_send.tensors, q_event)
                    with torch.profiler.record_function("send_res_dict_to_next_stage"):
                        send_output_work = self._pp_send_dict_to_next_stage(
                            pp_outputs_to_send.tensors,
                            async_send=True,
                            msg_type="output",
                            ready_event=q_event,
                        )
        if not self.pp_group.is_last_rank:
            if pp_outputs:
                with torch.profiler.record_function("send_res_dict_to_next_stage"):
                    send_output_work = self._pp_send_dict_to_next_stage(
                        pp_outputs.tensors,
                        async_send=True,
                        msg_type="output",
                    )
        return send_output_work

    def _pp_send_recv_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        mbs: List[ScheduleBatch],
        mb_metadata: List[PPBatchMetadata],
        last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]],
        pp_outputs: PPProxyTensors | None,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
        List[P2PWork],
    ]:
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        # HCCL isend/irecv may block without a posted peer; pair them via batch_isend_irecv.
        if _is_npu and get_parallel().pp_size == 2:
            return self._pp2_only_send_recv_output_tensors_npu(
                next_first_rank_mb_id,
                next_mb_id,
                mbs,
                mb_metadata,
                last_rank_comm_queue,
                pp_outputs,
            )

        # Even ranks send first, odd ranks recv first to avoid P2P ring deadlock
        # when in-flight sends exceed per-connection buffer slots (especially over IB/NET).
        send_first = (get_parallel().pp_rank % 2) == 0

        def _do_send():
            return self._pp_send_output_to_next_stage(
                next_first_rank_mb_id,
                mbs,
                last_rank_comm_queue,
                pp_outputs,
            )

        def _do_recv():
            nonlocal next_pp_outputs, batch_result, d2h_event
            target = mbs[next_mb_id]
            if target is None or target.forward_mode.is_prebuilt():
                return
            if _pp_can_skip_output_comm(target):
                next_pp_outputs, batch_result, d2h_event = (
                    self._pp_make_skip_output_result(target, mb_metadata[next_mb_id])
                )
                return
            if mb_metadata[next_mb_id].pd_local_result:
                next_pp_outputs, batch_result, d2h_event = self._pp_make_local_result(
                    target, mb_metadata[next_mb_id], next_mb_id
                )
                return
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                # An early recv spins on an SM and can stall or hang kernels that need every SM
                # (e.g. flashinfer MLA); set SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD=1 then.
                if (
                    envs.SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD.get()
                    and get_parallel().pp_async_batch_depth == 0
                    and self.pp_group.is_first_rank
                    and not self._pp_spec_relay
                    and self.launch_event is not None
                ):
                    with self.pp_comm_stream_ctx:
                        self.device_module.current_stream().wait_event(
                            self.launch_event
                        )
                tensor_dict, output_recv_event = self._pp_recv_dict_from_prev_stage()
                next_pp_outputs = PPProxyTensors(tensor_dict)
            with self.copy_stream_ctx:
                if self._pp_output_copy_waits_schedule_stream():
                    self.copy_stream.wait_stream(self.schedule_stream)
                if output_recv_event is not None:
                    self.copy_stream.wait_event(output_recv_event)
                batch_result = self._pp_prep_batch_result(
                    target, mb_metadata[next_mb_id], next_pp_outputs
                )
                if self._pp_prefill_result_async_d2h:
                    # Before the result event, so its synchronize covers the copies.
                    copy_pp_prefill_result_to_host(
                        batch_result,
                        copy_draft=self._pp_prefill_draft_async_d2h
                        and any(req is not target.chunked_req for req in target.reqs),
                    )
                d2h_event = self._pp_result_done_event(mb_metadata[next_mb_id])
                if (
                    batch_result.logits_output is not None
                    and batch_result.logits_output.sampling_mask_output is not None
                ):
                    # `copy_to_cpu` records it again behind its copies.
                    batch_result.copy_done = d2h_event
                    batch_result.copy_to_cpu(
                        return_logprob=target.return_logprob,
                        return_hidden_states=False,
                    )

        if send_first:
            send_output_work = _do_send()
            _do_recv()
        else:
            _do_recv()
            send_output_work = _do_send()

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    def _pp2_only_send_recv_output_tensors_npu(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        mbs: List[ScheduleBatch],
        mb_metadata: List[PPBatchMetadata],
        last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]],
        pp_outputs: PPProxyTensors | None,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
        List[P2PWork],
    ]:
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        all_gather_group = self.attn_tp_group

        # Always send a payload or __skip__ marker so the peer's batch_isend_irecv
        # recv always has a matching send across asymmetric micro-batch skips.
        send_dict: Optional[Dict[str, torch.Tensor]] = None
        if self.pp_group.is_last_rank:
            target_send = mbs[next_first_rank_mb_id]
            if target_send is not None:
                q_event, pp_outputs_to_send = last_rank_comm_queue.popleft()
                if not target_send.forward_mode.is_prebuilt():
                    if _pp_can_skip_output_comm(target_send):
                        send_dict = {"__msg_type__": "output", "__skip__": True}
                    else:
                        self.device_module.current_stream().wait_event(q_event)
                        send_dict = dict(pp_outputs_to_send.tensors)
                        pp_output_rows_to_lists(send_dict, q_event)
                        send_dict["__msg_type__"] = "output"
        elif pp_outputs:
            if pp_outputs.tensors.get("__skip__"):
                send_dict = {"__msg_type__": "output", "__skip__": True}
            else:
                send_dict = dict(pp_outputs.tensors)
                send_dict["__msg_type__"] = "output"

        # Receiver always enters batch_isend_irecv and inspects __skip__ after recv.
        target_recv = mbs[next_mb_id]
        should_recv = (
            target_recv is not None and not target_recv.forward_mode.is_prebuilt()
        )

        def _handle_recv_dict(recv_dict):
            nonlocal next_pp_outputs, batch_result, d2h_event
            if recv_dict.get("__skip__"):
                # Keep __skip__ in next_pp_outputs to propagate the marker around the NPU ring.
                _, batch_result, d2h_event = self._pp_make_skip_output_result(
                    target_recv, mb_metadata[next_mb_id]
                )
                next_pp_outputs = PPProxyTensors(recv_dict)
            else:
                next_pp_outputs = PPProxyTensors(recv_dict)
                with self.copy_stream_ctx:
                    self.copy_stream.wait_stream(self.schedule_stream)
                    batch_result = self._pp_prep_batch_result(
                        target_recv, mb_metadata[next_mb_id], next_pp_outputs
                    )
                    d2h_event = self._pp_result_done_event(mb_metadata[next_mb_id])

        if send_dict is not None and should_recv:
            with torch.profiler.record_function("send_recv_res_dict"):
                recv_dict = self.pp_group.send_recv_tensor_dict(
                    send_tensor_dict=send_dict,
                    send_all_gather_group=(
                        None if self.pp_group.is_last_rank else all_gather_group
                    ),
                    recv_all_gather_group=(
                        None if self.pp_group.is_first_rank else all_gather_group
                    ),
                )
            _handle_recv_dict(recv_dict)
        elif send_dict is not None:
            send_output_work = self._pp_send_dict_to_next_stage(
                send_dict, async_send=True, msg_type="output"
            )
        elif should_recv:
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                recv_dict, _ = self._pp_recv_dict_from_prev_stage()
            _handle_recv_dict(recv_dict)

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    def _pp_launch_batch(
        self: Scheduler,
        mb_id: int,
        cur_batch: ScheduleBatch,
        pp_proxy_tensors: PPProxyTensors,
        mb_metadata: List[Optional[PPBatchMetadata]],
        last_rank_comm_queue: deque,
    ):
        layout = self._pp_check_batch_layout(cur_batch, pp_proxy_tensors)
        verdict_chunked_req = self._pp_mark_linker_verdict_batch(cur_batch)
        pd_local_result = self._pp_pd_local_result(cur_batch)
        earlier_failures = ()
        if pp_proxy_tensors is not None:
            earlier_failures = pp_proxy_tensors.tensors.pop(_PP_FAILED_LOAD_KEY, ())
        with torch.profiler.record_function("run_batch"):
            with self.forward_stream_ctx:
                self._pp_wait_forward_dependencies()
                set_time_batch(
                    cur_batch.reqs,
                    "set_run_batch_cpu_start_time",
                    trace_only=True,
                )
                if pp_proxy_tensors is not None:
                    # Keep received tensors alive until forward_stream finishes reading them.
                    for tensor in pp_proxy_tensors.tensors.values():
                        if isinstance(tensor, torch.Tensor) and not tensor.is_cpu:
                            tensor.record_stream(self.forward_stream)
                result = self.run_batch(cur_batch, pp_proxy_tensors)
                if verdict_chunked_req is not None:
                    # After run_batch, so this forward's own early send still runs.
                    verdict_chunked_req.pp_linker_verdict_pending = True
                if earlier_failures:
                    result.pp_failed_load_rids = tuple(
                        dict.fromkeys((*earlier_failures, *result.pp_failed_load_rids))
                    )
                self._pp_attach_proxy_metadata(result, layout)
                set_time_batch(
                    cur_batch.reqs,
                    "set_run_batch_cpu_end_time",
                    trace_only=True,
                    attrs={"pp_mb_id": mb_id},
                )
                event = self.device_module.Event()
                event.record(self.device_module.current_stream())
                mb_metadata[mb_id] = PPBatchMetadata(
                    can_run_cuda_graph=result.can_run_cuda_graph,
                    linker_load_reqs=(
                        tuple(cur_batch.reqs) if cur_batch.pp_linker_load else None
                    ),
                    fwd_batch=_pp_snapshot_forward_batch(cur_batch),
                    verify_out_cache_loc=result.spec_verify_out_cache_loc,
                    fpm_timing=result.fpm_timing,
                    routed_experts_slots=_pp_routed_experts_slots(result),
                    forward_launch=result.forward_launch,
                    unified_forward_done=result.unified_forward_done,
                    forward_done=event,
                    pd_local_result=pd_local_result,
                )
                if self.pp_group.is_last_rank:
                    tensor_dict = self._pp_prepare_tensor_dict(result, cur_batch)
                    ready_event = event
                    if mb_metadata[mb_id].pd_local_result:
                        # Clone out of reusable forward buffers before later iterations overwrite them.
                        tensor_dict = {
                            key: value.clone() if torch.is_tensor(value) else value
                            for key, value in tensor_dict.items()
                        }
                        ready_event = self.device_module.Event()
                        ready_event.record(self.device_module.current_stream())
                    elif pp_output_rows_to_host(tensor_dict):
                        # The send waits for these copies, which follow the forward.
                        ready_event = self.device_module.Event()
                        ready_event.record(self.device_module.current_stream())
                    last_rank_comm_queue.append(
                        (ready_event, PPProxyTensors(tensor_dict))
                    )
        return result, event

    def _pp_check_batch_layout(
        self: Scheduler,
        cur_batch: ScheduleBatch,
        pp_proxy_tensors: Optional[PPProxyTensors],
    ) -> Optional[tuple]:
        if not self.enable_unified_cache_external_linker or (
            cur_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
        ):
            return None
        self._pp_layout_launch_seq += 1
        layout = _pp_batch_layout(cur_batch, self._pp_layout_launch_seq)
        if not self.pp_group.is_first_rank:
            _pp_validate_batch_layout(pp_proxy_tensors, layout, cur_batch)
        return layout

    def _pp_mark_linker_verdict_batch(
        self: Scheduler, cur_batch: ScheduleBatch
    ) -> Optional[Req]:
        # First forward covering a published boundary carries its load verdict on every stage.
        cur_batch.pp_linker_load = False
        if not (
            self.enable_unified_cache_external_linker
            and cur_batch.forward_mode.is_extend()
        ):
            return None
        verdict_chunked_req = None
        for req in cur_batch.reqs:
            end = req.pp_linker_verdict_end
            if end and req.extend_end >= end:
                cur_batch.pp_linker_load = True
                req.pp_linker_verdict_end = 0
                if req is cur_batch.chunked_req:
                    verdict_chunked_req = req
        return verdict_chunked_req

    def _pp_attach_proxy_metadata(
        self: Scheduler, result: GenerationBatchResult, layout: Optional[tuple]
    ) -> None:
        if self.pp_group.is_last_rank:
            return
        metadata = {}
        if layout is not None:
            metadata[_PP_BATCH_LAYOUT_KEY] = layout
        if result.pp_failed_load_rids:
            metadata[_PP_FAILED_LOAD_KEY] = result.pp_failed_load_rids
        if metadata:
            # Attach to a private wrapper, never the graph's cached output.
            proxy = result.pp_hidden_states_proxy_tensors
            result.pp_hidden_states_proxy_tensors = PPProxyTensors(
                {**proxy.tensors, **metadata}
            )

    def get_rids(
        self: Scheduler, req_queue: List[Req], is_send: bool, *poll_statuses_group
    ):
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender if is_send else req.kv_receiver for req in req_queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        rids: List = []
        for poll_statuses in poll_statuses_group:
            rids.append(
                [
                    req.rid if is_send else req.req.rid
                    for req, poll in zip(req_queue, polls)
                    if poll in poll_statuses
                ]
            )
        return tuple(rids) if len(rids) > 1 else rids[0]

    def _pp_pd_get_retract_ids(self: Scheduler, mb_id: int):
        for req in self.disagg_decode_prealloc_queue.retracted_queue:
            if req.retraction_mb_id is None:
                req.retraction_mb_id = mb_id
        curr_retract_rids = [
            req.rid
            for req in self.disagg_decode_prealloc_queue.retracted_queue
            if req.retraction_mb_id == mb_id
        ]
        if self.pp_group.is_first_rank:
            return curr_retract_rids
        else:
            prev_retract_rids = self._pp_recv_pyobj_from_prev_stage()
            return list(set(prev_retract_rids) & set(curr_retract_rids))

    def _pp_pd_get_prealloc_ids(self: Scheduler):
        if self.pp_group.is_first_rank:
            good_prealloc_rids, bad_prealloc_rids = self.get_rids(
                list(self.disagg_decode_prealloc_queue.queue.items()),
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
        else:
            prev_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
            prev_good_prealloc_rids, prev_bad_prealloc_rids = prev_prealloc_rids
            curr_good_prealloc_rids, curr_bad_prealloc_rids = self.get_rids(
                list(self.disagg_decode_prealloc_queue.queue.items()),
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
            good_prealloc_rids = list(
                set(prev_good_prealloc_rids) & set(curr_good_prealloc_rids)
            )
            bad_prealloc_rids = list(
                set(prev_bad_prealloc_rids) | set(curr_bad_prealloc_rids)
            )
        aborted_rids = {
            req.rid
            for req in self.disagg_decode_prealloc_queue.queue
            if isinstance(req.finished_reason, FINISH_ABORT)
        }
        good_prealloc_rids, bad_prealloc_rids = self._route_aborts_to_bad(
            good_prealloc_rids, bad_prealloc_rids, aborted_rids
        )
        return [good_prealloc_rids, bad_prealloc_rids]

    @staticmethod
    def _route_aborts_to_bad(good_rids, bad_rids, aborted_rids):
        # Move aborts to the union (bad) set so stuck requests still reach PP consensus.
        if not aborted_rids:
            return good_rids, bad_rids
        good_rids = [rid for rid in good_rids if rid not in aborted_rids]
        bad_rids = list(set(bad_rids) | set(aborted_rids))
        return good_rids, bad_rids

    def _pp_pd_get_decode_transferred_ids(self: Scheduler) -> Dict[str, bool]:
        succeeded, failed = self.get_rids(
            list(self.disagg_decode_transfer_queue.queue.items()),
            False,
            [KVPoll.Success],
            [KVPoll.Failed],
        )
        curr_transferred = dict.fromkeys(succeeded, False)
        curr_transferred.update(dict.fromkeys(failed, True))
        if self.pp_group.is_first_rank:
            return curr_transferred
        # Intersect across stages; failure on any stage wins so all stages retire identically.
        prev_transferred = self._pp_recv_pyobj_from_prev_stage()
        return {
            rid: prev_transferred[rid] or rid_failed
            for rid, rid_failed in curr_transferred.items()
            if rid in prev_transferred
        }

    def process_retract_queue(self: Scheduler, retract_rids: Optional[List[str]]):
        if retract_rids is not None:
            resumed_reqs = self.disagg_decode_prealloc_queue.move_resumed(
                self.waiting_queue, retract_rids
            )
            return [req.rid for req in resumed_reqs]
        return None

    def process_prealloc_queue(self: Scheduler, prealloc_rids: Optional[List[str]]):
        if len(self.disagg_decode_prealloc_queue.retracted_queue) > 0:
            return [[], []]

        if prealloc_rids is not None:
            (
                good_consensus_prealloc_rids,
                bad_consensus_prealloc_rids,
            ) = prealloc_rids
            good_reqs, failed_reqs = (
                self.disagg_decode_prealloc_queue.move_preallocated(
                    self.disagg_decode_transfer_queue.queue,
                    pp_good_rids=good_consensus_prealloc_rids,
                    pp_bad_rids=bad_consensus_prealloc_rids,
                )
            )
            return [
                [req.req.rid for req in good_reqs],
                [req.req.rid for req in failed_reqs],
            ]
        return None

    def process_decode_transfer_queue(
        self: Scheduler, release_rids: Optional[Dict[str, bool]]
    ) -> Optional[Dict[str, bool]]:
        # Resolve deferred releases even when release_rids is None (ack/timeout driven).
        self.disagg_decode_transfer_queue.resolve_deferred_releases()
        if release_rids is not None:
            released_reqs, outcomes = (
                self.disagg_decode_transfer_queue.move_transferred_with_outcomes(
                    self.waiting_queue, release_rids
                )
            )
            if self.enable_hisparse:
                for req in released_reqs:
                    self.hisparse_coordinator.admit_request_direct(req)
            return outcomes
        return None
