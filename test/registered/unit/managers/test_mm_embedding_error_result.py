import inspect
import sys
from array import array
from http import HTTPStatus
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.environ import envs
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.scheduler_pp_mixin import (
    SchedulerPPMixin,
    _pp_can_skip_output_comm,
    _pp_filter_failed_rows,
)
from sglang.srt.managers.utils import (
    complete_mm_embedding_validations,
    decode_mm_embedding_errors,
    merge_mm_embedding_error_tensors,
    synchronize_mm_embedding_errors,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def runtime_config():
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        yield
    finally:
        override.restore()


class _PrefillScheduler(SimpleNamespace):
    chunked_req = Scheduler.chunked_req
    release_prefill_sender = SchedulerDisaggregationPrefillMixin.release_prefill_sender
    _wait_sends_drained = SchedulerDisaggregationPrefillMixin._wait_sends_drained


def _make_beam_failure():
    req = Mock(owner_list=None, exit_via=None)
    req.request_finish = MethodType(Req.request_finish, req)
    req.clear_requested_finish = MethodType(Req.clear_requested_finish, req)
    req.finish_outside_step = MethodType(Req.finish_outside_step, req)
    req.finished_reason = None
    req.finished.side_effect = lambda: req.finished_reason is not None
    req.to_finish = FINISH_ABORT("mm failure", HTTPStatus.INTERNAL_SERVER_ERROR)
    req.mm_embedding_abort_pending = True
    req.multimodal_inputs = Mock()
    req.session = None
    req.req_pool_idx = 0
    req.mamba_pool_idx = None
    req.kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=4, kv_committed_len=4)
    req.kv_committed_len = 4
    req.time_stats = Mock()

    req_to_token_pool = Mock()
    req_to_token_pool.req_to_token = torch.arange(12).reshape(3, 4)
    allocator = Mock(storage=None)
    coordinator = BeamCoordinator(
        model_config=Mock(
            hf_config=SimpleNamespace(),
            model_path="",
            vocab_size=0,
            revision=None,
            is_draft_model=False,
        ),
        spec_algorithm=None,
        dllm_enabled=False,
        max_req_len=0,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        tree_cache=None,
        future_map=None,
    )
    group = BeamGroup(beam_width=2, max_new_tokens=2)
    group.leader = req
    group.prompt_len = 2
    group.member_rows = torch.tensor([1])
    group.member_rows_cpu = torch.tensor([1])
    group.all_rows = torch.tensor([0, 1])
    req.beam_group = group
    coordinator._num_live_groups = 1
    return req, group, coordinator, req_to_token_pool, allocator


def _make_result_processor(tree_cache, beam_coordinator):
    return SchedulerBatchResultProcessor(
        is_generation=True,
        model_config=Mock(),
        token_to_kv_pool_allocator=Mock(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        req_to_token_pool=Mock(),
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=Mock(),
        metrics_reporter=Mock(),
        draft_worker=None,
        model_worker=None,
        logprob_result_processor=Mock(),
        output_streamer=Mock(),
        beam_coordinator=beam_coordinator,
        abort_request=Mock(),
        still_in_batch=Mock(),
        prefill_launched_reqs=Mock(),
        request_retirer=RequestRetirer(
            tree_cache=tree_cache,
            beam_coordinator=beam_coordinator,
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=Mock(),
            send_abort_output=Mock(),
            stream_output=Mock(),
        ),
    )


def test_short_mm_embedding_aborts_with_http_500_and_cleans_up():
    processor = _make_result_processor(Mock(), Mock())
    failed = Mock(owner_list=None, exit_via=None)
    failed.kv = ReqKvInfo(req_pool_idx=0)
    media = failed.multimodal_inputs
    failed.release_mm_inputs_on_abort.side_effect = MethodType(
        Req.release_mm_inputs_on_abort, failed
    )
    failed.finished_reason = None
    failed.finished.side_effect = lambda: failed.finished_reason is not None
    failed.session = None
    failed.mm_embedding_abort_pending = True
    failed.to_finish = FINISH_ABORT(
        "Insufficient multimodal embedding length: expected 6 tokens, got 2.",
        HTTPStatus.INTERNAL_SERVER_ERROR,
    )

    def update_finish_state():
        failed.finished_reason = failed.to_finish
        failed.to_finish = None

    failed.update_finish_state.side_effect = update_finish_state

    with patch(
        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
    ) as release_kv_cache:
        processor._finish_deferred_mm_embedding_abort(failed)
        processor._finish_deferred_mm_embedding_abort(failed)

    assert isinstance(failed.finished_reason, FINISH_ABORT)
    assert failed.finished_reason.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert "expected 6 tokens, got 2" in failed.finished_reason.message
    failed.update_finish_state.assert_called_once_with()
    media.release_features.assert_called_once_with()
    release_kv_cache.assert_called_once_with(
        failed, processor.tree_cache, checkpoint=False
    )
    assert not failed.mm_embedding_abort_pending
    processor.tree_cache.finish.assert_called_once_with(
        failed.cache_request_handle, CacheRequestOutcome.ABORT
    )


def test_normal_mm_beam_failure_retires_group_and_releases_resources_once():
    req, group, coordinator, req_to_token_pool, allocator = _make_beam_failure()
    existing_reason = req.to_finish
    tree_cache = Mock()
    processor = _make_result_processor(tree_cache, coordinator)

    with patch(
        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
    ) as release_kv_cache:
        processor._finish_deferred_mm_embedding_abort(req)
        processor._finish_deferred_mm_embedding_abort(req)

    assert req.finished_reason is existing_reason
    assert group.retired
    assert coordinator._num_live_groups == 0
    allocator.free.assert_called_once()
    req_to_token_pool.free_rows.assert_called_once_with([1])
    tree_cache.finish.assert_called_once_with(
        req.cache_request_handle, CacheRequestOutcome.ABORT
    )
    release_kv_cache.assert_called_once_with(req, tree_cache, checkpoint=False)


def test_scheduler_marks_failed_request_before_deferred_drain():
    req = Mock()
    req.finished.return_value = False
    req.mm_embedding_abort_pending = False
    req.to_finish = None
    req.inflight_steps = 1
    scheduler = SimpleNamespace(
        chunked_req=req,
        _pending_chunked_abort_req=None,
        disaggregation_mode=DisaggregationMode.NULL,
    )

    req.request_finish = MethodType(Req.request_finish, req)
    Scheduler.defer_mm_embedding_abort(scheduler, req, 6, 2)

    assert req.skip_radix_cache_insert
    assert req.mm_embedding_abort_pending
    assert req.to_finish.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert scheduler._pending_chunked_abort_req is req


def test_mm_failure_preserves_existing_finish_reason_while_fencing_cache():
    existing_reason = FINISH_ABORT("cancelled", 499)
    req = Mock()
    req.finished.return_value = True
    req.finished_reason = existing_reason
    req.to_finish = None
    req.mm_embedding_abort_pending = False
    req.inflight_steps = 0
    scheduler = SimpleNamespace(
        chunked_req=None,
        _pending_chunked_abort_req=None,
        disaggregation_mode=DisaggregationMode.NULL,
    )

    Scheduler.defer_mm_embedding_abort(scheduler, req, 6, 2)

    assert req.finished_reason is existing_reason
    assert req.to_finish is None
    assert req.skip_radix_cache_insert
    assert req.mm_embedding_abort_pending


def test_short_mm_embedding_failure_cannot_enter_unfinished_radix_or_hicache():
    req = Mock(
        skip_radix_cache_insert=False,
        mm_embedding_validation_count=1,
        mm_embedding_abort_pending=False,
        inflight_steps=1,
        extend_end=6,
        origin_input_ids=list(range(6)),
        to_finish=None,
    )
    req.finished.return_value = False
    scheduler = SimpleNamespace(
        chunked_req=req,
        _pending_chunked_abort_req=None,
        disaggregation_mode=DisaggregationMode.NULL,
    )
    tree_cache = Mock()

    req.request_finish = MethodType(Req.request_finish, req)
    Scheduler.defer_mm_embedding_abort(scheduler, req, 6, 2)
    checkpoint_kv_cache(req, tree_cache)

    assert req.skip_radix_cache_insert
    assert "expected 6 tokens, got 2" in req.to_finish.message
    tree_cache.checkpoint.assert_not_called()


def test_failed_validation_while_parked_restores_pool_without_kv_send():
    req = Mock(owner_list=None, pp_linker_verdict_pending=False)
    req.mm_embedding_validation_count = 1
    req.mm_embedding_abort_pending = False
    req.inflight_steps = 0
    req.finished.return_value = False
    req.to_finish = None
    req.time_stats = Mock()

    req.finished_reason = None
    pool = SimpleNamespace(available=9, baseline=10)
    scheduler = _PrefillScheduler(
        chunked_reqs=IndexedReqList(ListKind.CHUNKED),
        prefill_launched_reqs=IndexedReqList(ListKind.PREFILL_LAUNCHED),
        _pending_chunked_abort_req=req,
        disaggregation_mode=DisaggregationMode.NULL,
        enable_hicache_storage=False,
        request_retirer=Mock(spec=RequestRetirer),
        tree_cache=Mock(),
        send_abort_output=Mock(),
        check_bootstrap=Mock(),
        send_kv=Mock(),
    )
    move([req], scheduler.chunked_reqs)
    req.request_finish = MethodType(Req.request_finish, req)
    Scheduler.defer_mm_embedding_abort(scheduler, req, 6, 2)

    def free_once(*_args, **_kwargs):
        pool.available += 1

    scheduler.batch_result_processor = SimpleNamespace(
        _finish_deferred_mm_embedding_abort=Mock(side_effect=free_once)
    )

    with (
        patch("sglang.srt.managers.scheduler.prepare_abort"),
        patch("sglang.srt.managers.scheduler.make_abort_req", return_value=Mock()),
    ):
        Scheduler.process_pending_chunked_abort(scheduler)
        assert scheduler.chunked_req is None
        assert req.owner_list is scheduler.prefill_launched_reqs
        assert pool.available == 9

        complete_mm_embedding_validations([req], torch.tensor([[1, 0, 0, 0]]))
        Scheduler.process_pending_chunked_abort(scheduler)
        Scheduler.process_pending_chunked_abort(scheduler)
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            scheduler, None, SimpleNamespace(batch_is_full=True)
        )

    assert pool.available == pool.baseline
    scheduler.batch_result_processor._finish_deferred_mm_embedding_abort.assert_called_once_with(
        req
    )
    scheduler.request_retirer.abort.assert_not_called()
    scheduler.send_abort_output.assert_called_once()
    scheduler.check_bootstrap.assert_not_called()
    scheduler.send_kv.assert_not_called()


def test_disagg_prefill_gates_kv_send_but_not_bootstrap_on_validation():
    req = Mock()
    req.mm_embedding_validation_count = 1
    req.prefix_len = 2
    req.extend_end = 8
    req.origin_input_ids = list(range(16))
    req.end_send_idx = 2
    scheduler = SimpleNamespace(
        chunked_req=req,
        tree_cache=Mock(),
        check_bootstrap=Mock(return_value=True),
        checkpoint_disagg_prefill=Mock(),
        send_kv=Mock(),
    )
    running_batch = SimpleNamespace(batch_is_full=True)
    last_batch = Mock()
    last_batch.forward_mode.is_extend.return_value = True
    last_batch.chunked_req = req
    last_batch.batch_size.side_effect = [2, 1]

    with get_context().override_server_args(disable_overlap_schedule=True, pp_size=1):
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            scheduler, last_batch, running_batch
        )
        for _ in range(2):
            SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
                scheduler, None, running_batch
            )

        assert scheduler.chunked_req is req
        assert not running_batch.batch_is_full
        assert req.end_send_idx == 2
        assert scheduler.check_bootstrap.call_count == 3
        scheduler.send_kv.assert_not_called()
        assert scheduler.checkpoint_disagg_prefill.call_count == 3
        scheduler.checkpoint_disagg_prefill.assert_called_with(req)
        last_batch.filter_batch.assert_called_once_with(reqs_to_exclude=[req])

        complete_mm_embedding_validations([req], torch.tensor([[1, 0, 0, 0]]))
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            scheduler, None, running_batch
        )

    assert scheduler.check_bootstrap.call_count == 4
    scheduler.check_bootstrap.assert_called_with(req)
    scheduler.send_kv.assert_called_once_with(req)


def test_overlap_pending_validation_keeps_boundary_and_yield_bookkeeping():
    req = Mock(owner_list=None, inflight_steps=1)
    req.mm_embedding_validation_count = 1
    req.prefix_len = 2
    req.extend_end = 8
    req.origin_input_ids = list(range(16))
    req.end_send_idx = 2
    req.to_finish = None
    req.finished_reason = None
    scheduler = _PrefillScheduler(
        chunked_reqs=IndexedReqList(ListKind.CHUNKED),
        prefill_launched_reqs=IndexedReqList(ListKind.PREFILL_LAUNCHED),
        tree_cache=Mock(),
        check_bootstrap=Mock(return_value=True),
        checkpoint_disagg_prefill=Mock(),
        has_bootstrapped_waiting_req=Mock(return_value=False),
        optimistic_release_and_requeue=Mock(),
        send_kv=Mock(),
    )
    move([req], scheduler.chunked_reqs)
    running_batch = SimpleNamespace(batch_is_full=True)

    with get_context().override_server_args(
        disable_overlap_schedule=False,
        pp_size=1,
        disaggregation_decode_allocation_policy="early",
    ):
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            scheduler, None, running_batch
        )

        assert req.end_send_idx == 8
        assert scheduler.chunked_req is req
        assert not running_batch.batch_is_full
        scheduler.check_bootstrap.assert_called_once_with(req)
        scheduler.send_kv.assert_not_called()

        scheduler.check_bootstrap.return_value = False
        scheduler.has_bootstrapped_waiting_req.return_value = True
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            scheduler, None, running_batch
        )

    assert scheduler.chunked_req is None
    assert req.owner_list is scheduler.prefill_launched_reqs
    scheduler.has_bootstrapped_waiting_req.assert_called_once_with()
    scheduler.optimistic_release_and_requeue.assert_not_called()
    scheduler.send_kv.assert_not_called()


def test_run_batch_registers_validation_before_optional_early_send():
    validation_req = Mock(
        owner_list=None, pending_bootstrap=False, pp_linker_verdict_pending=False
    )
    validation_req.mm_embedding_validation_count = 0
    validation_req.prefix_len = 4
    validation_req.host_hit_length = 0
    validation_req.start_send_idx = 0
    validation_req.extend_end = 8
    validation_req.origin_input_ids = list(range(16))
    plain_req = SimpleNamespace(
        mm_embedding_validation_count=0,
        pending_bootstrap=False,
        pp_linker_verdict_pending=False,
        prefix_len=4,
        host_hit_length=0,
        start_send_idx=0,
    )
    send_kv = Mock()
    scheduler = _PrefillScheduler(
        _on_step_launch=Mock(),
        _set_sampling_launch_state=Mock(),
        resolve_forward_inputs=Mock(),
        forward_sleep_time=None,
        disaggregation_mode=DisaggregationMode.PREFILL,
        enable_staging=False,
        enable_lora=False,
        token_to_kv_pool_allocator=SimpleNamespace(page_size=1),
        send_kv=send_kv,
        chunked_reqs=IndexedReqList(ListKind.CHUNKED),
        checkpoint_disagg_prefill=Mock(),
        check_bootstrap=Mock(return_value=True),
        is_generation=True,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        future_map=Mock(),
    )
    scheduler.maybe_send_cached_prefix = MethodType(
        SchedulerDisaggregationPrefillMixin.maybe_send_cached_prefix, scheduler
    )

    def stop_at_forward(_batch, **_kwargs):
        assert validation_req.mm_embedding_validation_count == 1
        assert plain_req.mm_embedding_validation_count == 0
        send_kv.assert_called_once_with(plain_req, end_idx=4)
        raise RuntimeError("stop at model forward")

    scheduler.model_worker = SimpleNamespace(
        forward_batch_generation=Mock(side_effect=stop_at_forward)
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_prebuilt=lambda: False,
            is_extend=lambda: True,
            is_split_prefill=lambda: False,
        ),
        reqs=[validation_req, plain_req],
        hicache_consumer_index=-1,
        pp_linker_load=False,
        mm_embedding_validation_indices=lambda: [0],
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
    )

    with (
        envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
        get_context().override_server_args(disable_overlap_schedule=True, pp_size=1),
        pytest.raises(RuntimeError, match="stop at model forward"),
    ):
        inspect.unwrap(Scheduler.run_batch)(scheduler, batch)

    assert validation_req.mm_embedding_validation_count == 1
    assert validation_req.start_send_idx == 0
    scheduler.model_worker.forward_batch_generation.assert_called_once()

    complete_mm_embedding_validations([validation_req], torch.tensor([[1, 0, 0, 0]]))
    send_kv.reset_mock()
    move([validation_req], scheduler.chunked_reqs)
    running_batch = SimpleNamespace(batch_is_full=True)
    with get_context().override_server_args(disable_overlap_schedule=True, pp_size=1):
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            scheduler, None, running_batch
        )

    send_kv.assert_called_once_with(validation_req)


def test_pp_disagg_prefill_drains_pending_abort_before_chunk_processing():
    order = []

    def stop_after_chunk(**_kwargs):
        order.append("chunk")
        raise RuntimeError("stop loop")

    scheduler = SimpleNamespace(
        init_pp_loop_state=Mock(),
        launch_event=None,
        pp_loop_size=1,
        running_mbs=[SimpleNamespace()],
        last_mbs=[None],
        increment_scheduler_iterations=Mock(),
        _pp_mark_capacity_digest=Mock(),
        _pp_ingest_requests=Mock(return_value=[]),
        _pp_check_capacity_digest=Mock(),
        enable_unified_cache_external_linker=False,
        pp_group=SimpleNamespace(is_last_rank=True, cpu_group=None),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[])),
        _pp_pd_early_send_enabled=lambda: False,
        _pp_pd_local_result_enabled=lambda: False,
        process_bootstrapped_queue=Mock(),
        process_pending_chunked_abort=Mock(side_effect=lambda: order.append("abort")),
        process_prefill_chunk=Mock(side_effect=stop_after_chunk),
    )

    with (
        get_context().override_server_args(pp_size=1),
        patch.object(
            torch.distributed,
            "all_gather_object",
            side_effect=lambda votes, local, group: votes.__setitem__(0, local),
        ),
        pytest.raises(RuntimeError, match="stop loop"),
    ):
        inspect.unwrap(SchedulerPPMixin.event_loop_pp_disagg_prefill)(scheduler)

    assert order == ["abort", "chunk"]


def test_two_overlapped_mm_chunks_keep_cache_fenced_until_both_complete():
    req = SimpleNamespace(
        skip_radix_cache_insert=False,
        mm_embedding_validation_count=2,
        finished=Mock(return_value=False),
        extend_end=8,
        origin_input_ids=list(range(8)),
    )
    tree_cache = Mock()
    success = torch.tensor([[1, 0, 0, 0]])

    complete_mm_embedding_validations([req], success)
    checkpoint_kv_cache(req, tree_cache)

    assert req.mm_embedding_validation_count == 1
    tree_cache.checkpoint.assert_not_called()

    complete_mm_embedding_validations([req], success)
    checkpoint_kv_cache(req, tree_cache)

    assert req.mm_embedding_validation_count == 0
    tree_cache.checkpoint.assert_called_once_with(req, up_to=8)


def test_pp_embedding_error_metadata_remains_forwardable():
    error_tensor = torch.tensor([[1, 1, 6, 2]], dtype=torch.int64)

    assert decode_mm_embedding_errors(error_tensor) == [(0, 6, 2)]


def test_pp_future_map_filter_excludes_failed_rows():
    indices = torch.tensor([10, 11])
    payload = RelayPayload(
        bonus_tokens=torch.tensor([100, 101]),
        hidden_states=torch.tensor([[1.0], [2.0]]),
        topk_p=torch.tensor([[0.8], [0.9]]),
        topk_index=torch.tensor([[42], [43]]),
    )
    errors = torch.tensor([[1, 0, 0, 0], [1, 1, 6, 2]])

    filtered_indices, filtered_payload = _pp_filter_failed_rows(
        indices, payload, errors
    )

    assert filtered_indices.tolist() == [10]
    assert filtered_payload.bonus_tokens.tolist() == [100]
    assert filtered_payload.hidden_states.tolist() == [[1.0]]
    torch.testing.assert_close(filtered_payload.topk_p, torch.tensor([[0.8]]))
    assert filtered_payload.topk_index.tolist() == [[42]]


def test_pp_multistage_merge_preserves_incoming_failure_details():
    incoming = torch.tensor([[1, 1, 6, 2], [1, 0, 0, 0]])
    downstream = torch.tensor([[1, 0, 0, 0], [1, 1, 8, 3]])

    merged = merge_mm_embedding_error_tensors(incoming, downstream)
    merged_again = merge_mm_embedding_error_tensors(merged, None)

    assert merged_again.tolist() == [[1, 1, 6, 2], [1, 1, 8, 3]]


def test_speculative_relay_selects_only_unaffected_rows():
    payload = RelayPayload(
        bonus_tokens=torch.tensor([10, 20]),
        hidden_states=torch.tensor([[1.0], [2.0]]),
    )
    keep = torch.tensor([True, False])

    selected = payload.select_rows(keep)

    assert selected.bonus_tokens.tolist() == [10]
    assert selected.hidden_states.tolist() == [[1.0]]


def test_all_zero_mm_validation_still_runs_beam_coordination():
    scheduler = SimpleNamespace(
        spec_algorithm=SimpleNamespace(is_ngram=lambda: False),
        future_map=Mock(),
        uocr_runtime=None,
        beam_coordinator=Mock(),
        chunked_req=None,
    )
    req = SimpleNamespace(beam_group=object())
    batch = SimpleNamespace(
        reqs=[req],
        beam_tail=None,
        forward_mode=SimpleNamespace(is_extend=lambda: False),
    )
    result = SimpleNamespace(
        mm_embedding_errors=torch.tensor([[1, 0, 0, 0]]),
        next_draft_input=None,
        accept_lens=None,
        has_sampled_token_ids=True,
        next_token_ids=torch.tensor([10]),
    )

    Scheduler._relay_forward_payload(scheduler, batch, torch.tensor([4]), result)

    scheduler.future_map.relay.assert_called_once()
    assert scheduler.future_map.relay.call_args.kwargs["allow_defer"] is False
    scheduler.beam_coordinator.maybe_select_and_relay.assert_called_once_with(
        batch,
        result,
        chunked_req=None,
        skip_rows=set(),
    )


def test_pp_does_not_skip_output_for_chunk_overlapping_mm_placeholder():
    mm_input = SimpleNamespace(mm_items=[SimpleNamespace(offsets=[(6, 9)])])
    batch = SimpleNamespace(
        reqs=[SimpleNamespace()],
        multimodal_inputs=[mm_input],
        prefix_lens=[4],
        extend_lens=[4],
        forward_mode=ForwardMode.EXTEND,
        contains_last_prefill_chunk=False,
        pp_linker_load=False,
        return_logprob=False,
        mm_embedding_validation_indices=lambda: [0],
    )

    with envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True):
        assert not _pp_can_skip_output_comm(batch)
        batch.mm_embedding_validation_indices = lambda: []
        assert _pp_can_skip_output_comm(batch)


def test_mm_embedding_errors_are_synchronized_as_batch_aligned_details(monkeypatch):
    group = SimpleNamespace(world_size=2, device_group=object())
    parallel = SimpleNamespace(attn_tp_group=group, attn_cp_group=group)
    gathered_groups = []

    def all_gather(peers, values, group):
        gathered_groups.append(group)
        peers[0].copy_(values)
        peers[1].copy_(values)
        peers[1][1] = torch.tensor([1, 1, 6, 2])

    monkeypatch.setattr("sglang.srt.managers.utils.get_parallel", lambda: parallel)
    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)

    synchronized = synchronize_mm_embedding_errors(None, 2, torch.device("cpu"), [1])

    assert synchronized.tolist() == [[0, 0, 0, 0], [1, 1, 6, 2]]
    assert decode_mm_embedding_errors(synchronized) == [(1, 6, 2)]
    assert gathered_groups == [group.device_group]


def test_disagg_beam_failure_retires_group_and_releases_resources_once():
    req, group, coordinator, req_to_token_pool, allocator = _make_beam_failure()
    req.mm_embedding_abort_pending = False
    req.finished.return_value = False
    req.inflight_steps = 0
    req.pending_bootstrap = True
    other_req = Mock(owner_list=None)
    tree_cache = Mock()
    processor = _make_result_processor(tree_cache, coordinator)
    scheduler = _PrefillScheduler(
        chunked_reqs=IndexedReqList(ListKind.CHUNKED),
        req_to_metadata_buffer_idx_allocator=Mock(),
        prefill_launched_reqs=IndexedReqList(ListKind.PREFILL_LAUNCHED),
        batch_result_processor=processor,
        disaggregation_mode=DisaggregationMode.PREFILL,
        _pending_chunked_abort_req=None,
    )

    move([req, other_req], scheduler.prefill_launched_reqs)

    with (
        patch(
            "sglang.srt.disaggregation.prefill.maybe_release_metadata_buffer"
        ) as release_metadata,
        patch(
            "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
        ) as release_kv_cache,
    ):
        Scheduler.defer_mm_embedding_abort(scheduler, req, 6, 2)
        SchedulerDisaggregationPrefillMixin.finish_disagg_mm_embedding_abort(
            scheduler, req
        )

    req.disagg_kv_sender.abort.assert_called_once_with()
    req.disagg_kv_sender.clear.assert_called_once_with()
    release_metadata.assert_called_once_with(
        req, scheduler.req_to_metadata_buffer_idx_allocator
    )
    assert not req.pending_bootstrap
    assert req.owner_list is None
    assert list(scheduler.prefill_launched_reqs) == [other_req]
    assert group.retired
    assert coordinator._num_live_groups == 0
    allocator.free.assert_called_once()
    req_to_token_pool.free_rows.assert_called_once_with([1])
    tree_cache.finish.assert_called_once_with(
        req.cache_request_handle, CacheRequestOutcome.ABORT
    )
    release_kv_cache.assert_called_once_with(req, tree_cache, checkpoint=False)


@pytest.mark.parametrize("path", ["normal", "disagg", "parked", "parked-disagg"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                torch.version.hip is not None or not torch.cuda.is_available(),
                reason="requires an NVIDIA GPU",
            ),
        ),
    ],
)
def test_mm_abort_restores_real_kv_and_mamba_pools(path, device):
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=32,
        n_groups=1,
        num_heads=2,
        head_dim=16,
        state_size=8,
        conv_kernel=4,
    )
    pool = HybridReqToTokenPool(
        size=4,
        mamba_size=16,
        mamba_spec_state_size=0,
        row_width=32,
        device=device,
        enable_memory_saver=False,
        cache_params=Mamba2CacheParams(shape=shape, layers=[0]),
        mamba_layer_ids=[0],
        enable_mamba_extra_buffer=True,
        enable_overlap_schedule=True,
    )
    allocator = TokenToKVPoolAllocator(
        size=64,
        dtype=torch.float32,
        device=device,
        kvcache=None,
        need_sort=False,
    )
    allocator.state = pool.state
    storage = kv_storage_of(pool, allocator)
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=True,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_slots=tree_slots_of(
                (ComponentType.FULL, ComponentType.MAMBA), checkpoint_interval=8
            ),
        )
    )
    processor = _make_result_processor(cache, Mock())
    disagg = "disagg" in path
    for index in range(20):
        req = Req(
            rid=f"bad-image-{index}",
            origin_input_text="",
            origin_input_ids=array("q", range(8)),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        storage.acquire([req])
        pool.req_to_token[req.kv.req_pool_idx, :8] = allocator.alloc(8).to(torch.int32)
        req.kv.kv_allocated_len = req.kv.kv_committed_len = 8
        media = req.multimodal_inputs = Mock()
        media.compute_mm_token_counts.return_value = (8, 0, 0)
        req.disagg_kv_sender = Mock()
        req.disagg_kv_sender.abort.side_effect = RuntimeError("sender failed")
        req.disagg_kv_sender.clear.side_effect = RuntimeError("sender clear failed")
        assert (allocator.available_size(), pool.mamba_allocator.available_size()) == (
            56,
            13,
        )
        scheduler = _PrefillScheduler(
            chunked_reqs=IndexedReqList(ListKind.CHUNKED),
            _pending_chunked_abort_req=None,
            disaggregation_mode=DisaggregationMode.PREFILL
            if disagg
            else DisaggregationMode.NULL,
            req_to_metadata_buffer_idx_allocator=Mock(),
            prefill_launched_reqs=IndexedReqList(ListKind.PREFILL_LAUNCHED),
            batch_result_processor=processor,
            send_abort_output=Mock(),
        )
        scheduler.finish_disagg_mm_embedding_abort = MethodType(
            SchedulerDisaggregationPrefillMixin.finish_disagg_mm_embedding_abort,
            scheduler,
        )
        owner = (
            scheduler.chunked_reqs
            if "parked" in path
            else scheduler.prefill_launched_reqs
        )
        move([req], owner)
        Scheduler.defer_mm_embedding_abort(scheduler, req, 8, 3)
        if "parked" in path:
            with patch(
                "sglang.srt.managers.scheduler.make_abort_req", return_value=Mock()
            ):
                Scheduler.process_pending_chunked_abort(scheduler)
                Scheduler.process_pending_chunked_abort(scheduler)
        elif disagg:
            scheduler.finish_disagg_mm_embedding_abort(req)
            scheduler.finish_disagg_mm_embedding_abort(req)
        else:
            processor._finish_deferred_mm_embedding_abort(req)
            processor._finish_deferred_mm_embedding_abort(req)

        assert req.finished_reason.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
        assert not req.mm_embedding_abort_pending
        assert not req.kv.holds_kv and not req.kv.holds_mamba
        assert pool.available_size() == 4
        assert allocator.available_size() == 64
        assert pool.mamba_allocator.available_size() == 16
        media.release_features.assert_called_once_with()
        assert req.owner_list is None
        assert not list(owner)
        if disagg:
            req.disagg_kv_sender.abort.assert_called_once_with()
            req.disagg_kv_sender.clear.assert_called_once_with()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize(
    "indices,mask,expected",
    [([3], [False, True], [0, 0, 0, 22]), ([1, 3], None, [0, 11, 0, 22])],
)
def test_uocr_relay_keeps_sampled_tokens_aligned(indices, mask, expected):
    from sglang.srt.models.unlimited_ocr_v2_support.decode_graph_io import (
        UOCRDecodeGraphIO,
    )
    from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
        UocrSchedulerRuntime,
    )

    graph_io = UOCRDecodeGraphIO(
        num_rows=4, device="cpu", captured_ids=torch.empty(0, dtype=torch.long)
    )
    runtime = SimpleNamespace(_decode_graph_io=lambda: graph_io)
    result = SimpleNamespace(
        has_sampled_token_ids=True,
        can_run_cuda_graph=False,
        next_token_ids=torch.tensor([11, 22]),
    )
    UocrSchedulerRuntime.relay_result(
        runtime,
        SimpleNamespace(),
        result,
        torch.tensor(indices),
        row_mask=torch.tensor(mask) if mask is not None else None,
    )
    assert graph_io.relay.tolist() == expected
