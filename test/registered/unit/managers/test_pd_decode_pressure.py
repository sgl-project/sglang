"""A PD snapshot must include the last result for the state being saved."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.runtime_context import get_disagg, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _offload_manager():
    allocator = Mock(hands_out_virtual_ids=True)
    with (
        patch("torch.distributed.get_world_size", return_value=1),
        patch(
            "sglang.srt.disaggregation.decode_kvcache_offload_manager.build_unified_host_stack"
        ),
    ):
        manager = DecodeKVCacheOffloadManager(
            req_to_token_pool=Mock(),
            token_to_kv_pool_allocator=allocator,
            tp_group=Mock(),
            tree_cache=Mock(),
            request_retirer=Mock(),
        )
    manager.offload_kv_cache = Mock()
    manager.check_offload_progress = Mock()
    manager.require_no_pending_offload = Mock()
    return manager


class _DecodeLoop(SchedulerDisaggregationDecodeMixin):
    """Exercise PD selection with the scheduler's real capacity and retraction logic."""

    chunked_req = None
    _reqs_finishing_inflight = Scheduler._reqs_finishing_inflight
    _try_update_running_batch = Scheduler._try_update_running_batch
    _resolve_decode_pressure = Scheduler._resolve_decode_pressure
    _finish_running_batch = Scheduler._finish_running_batch


class TestPDDecodePressure(CustomTestCase):
    def setUp(self):
        super().setUp()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def run_step(
        self,
        capacity,
        *,
        early=False,
        forced=False,
        finish=0,
        backend="cpu_tensor",
        offload=None,
        rebootstrap=False,
        idle=False,
        prebuilt=False,
    ):
        # Launch once, then select under pressure. Stop before
        # the next intake so an accidental pop of the new step is observable.
        s = _DecodeLoop()
        s.gracefully_exit = False
        s.forward_ct = 1
        s.scheduler_stage_metrics = s.uocr_runtime = None
        s.enable_skip_finishing_decode = False
        s.decode_offload_manager = offload
        s.pause_state = SimpleNamespace(paused=False)
        s._nonblocking_admit_enabled = Mock(return_value=False)
        s.disagg_decode_prealloc_queue = Mock()
        s.ingest_requests = Mock()
        s.increment_scheduler_iterations = Mock()
        s.process_decode_queue = Mock(return_value=False)
        s.get_new_prebuilt_batch = Mock(return_value=None)
        s.dp_attn_adapter = Mock()
        idle_batch = Mock(forward_iter=3) if idle else None
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda b: (
            b if b is not None else idle_batch
        )
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **kw: b
        s._apply_war_barrier = s._flush_staging_scatters = Mock()
        s.should_process_last_batch_early = lambda last: early and last is not None
        s.metrics_reporter = Mock(enable_metrics=False)
        s.new_token_ratio_tracker = Mock(current=0.5)
        s.token_to_kv_pool_allocator = Mock(state=None, state_slots=None)
        s.token_to_kv_pool_allocator.available_size.return_value = 0
        s.tree_cache = SimpleNamespace(
            token_to_kv_pool_allocator=s.token_to_kv_pool_allocator
        )
        s.request_retirer = Mock()
        s.invariant_checker = Mock()

        def end_iteration(*_):
            s.gracefully_exit = s.ingest_requests.call_count == 2

        s.invariant_checker.run.side_effect = end_iteration
        b = s.running_batch = Mock(forward_iter=2)
        b.reqs = [SimpleNamespace(rid=i, output_ids=[1], done=False) for i in range(2)]
        b.batch_size.side_effect = lambda: len(b.reqs)
        b.is_empty.side_effect = lambda: not b.reqs
        b.check_decode_mem.side_effect = [True, *capacity]

        def filter_rows(**kwargs):
            b.reqs = [r for r in b.reqs if not r.done]

        b.filter_batch.side_effect = filter_rows
        if prebuilt:
            new = Mock()
            new.is_empty.return_value = False
            new.reqs = [SimpleNamespace(output_ids=[9], done=False)]
            s.get_new_prebuilt_batch.side_effect = [None, new]
            s.req_to_token_pool = SimpleNamespace(resident_row_lifecycle=None)
            s.batch_result_processor = Mock()
            b.merge_batch.side_effect = lambda other: b.reqs.extend(other.reqs)
        s.inflight_steps = InflightSteps()
        b.copy.side_effect = lambda: SimpleNamespace(
            forward_iter=s.forward_ct, reqs=list(b.reqs)
        )
        events = []
        if offload is not None:
            offload.check_offload_progress.side_effect = lambda: events.append("poll")
            offload.require_no_pending_offload.side_effect = lambda: events.append(
                "guard"
            )
            offload.offload_kv_cache.side_effect = lambda req: events.append("write")

        s.running_reqs = list(b.reqs)

        def process(batch, result):
            events.append("process")
            for i, req in enumerate(batch.reqs):
                req.output_ids.extend(result)
                req.done = i < finish
                if offload is not None and not req.done:
                    offload.offload_incremental(req)

        def retract(*, batch, request_retirer):
            events.append("retract")
            if backend != "none" and not rebootstrap:
                self.assertEqual(batch.reqs[-1].output_ids, [1, 2, 3])
            if offload is not None:
                victim = batch.reqs.pop()
                s.running_reqs.remove(victim)
            return [], 0.2, []

        s.process_batch_result = process

        def launch(batch):
            s.forward_ct += 1
            if s.forward_ct == 2:
                return [2, 3]
            events.append("idle" if batch is idle_batch else "launch")
            return "new"

        s.run_batch = launch
        with (
            get_disagg().override(
                disaggregation_mode="decode",
                disaggregation_decode_retraction_backup=backend,
            ),
            patch("sglang.srt.managers.scheduler.TEST_RETRACT", forced),
            patch("sglang.srt.managers.scheduler.TEST_RETRACT_INTERVAL", 2),
            patch("sglang.srt.managers.scheduler.retract_decode", retract),
            patch(
                "sglang.srt.mem_cache.common.retraction_needs_rebootstrap",
                return_value=rebootstrap,
            ),
        ):
            s.event_loop_overlap_disagg_decode()
        self.assertEqual(
            [step.result for step in s.inflight_steps],
            ["new"] if b.reqs or idle else [],
        )
        self.assertEqual(s.get_new_prebuilt_batch.call_count, 2)
        self.assertEqual(s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.call_count, 2)
        self.assertEqual(b.prepare_for_decode.call_count, 1 + int(bool(b.reqs)))
        return events, s

    def test_commit_before_snapshot(self):
        for backend in ("cpu_tensor", "host_pool"):
            with self.subTest(backend=backend):
                events, _ = self.run_step([False, False], backend=backend)
                self.assertEqual(events, ["process", "retract", "launch"])

    def test_completion_cancels_pressure(self):
        events, s = self.run_step([False, True], finish=1)
        self.assertEqual(events, ["process", "launch"])
        self.assertEqual(len(s.running_batch.reqs), 1)
        self.assertEqual(s.new_token_ratio_tracker.decay_step.call_count, 2)
        events, s = self.run_step([False], finish=2)
        self.assertEqual(events, ["process"])
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.assert_called_with(None)

    def test_prebuilt_survives_completion_of_the_previous_batch(self):
        events, s = self.run_step([False, True], finish=2, prebuilt=True)
        self.assertEqual(events, ["process", "launch"])
        self.assertEqual([r.output_ids for r in s.running_batch.reqs], [[9]])
        s.running_batch.merge_batch.assert_called_once()
        s.batch_result_processor.process_batch_result_prebuilt.assert_called_once()

    def test_idle_participation_after_all_rows_finish(self):
        events, _ = self.run_step([False], finish=2, idle=True)
        self.assertEqual(events, ["process", "idle"])

    def test_forced_and_already_processed(self):
        events, _ = self.run_step([True, True], forced=True)
        self.assertEqual(events, ["process", "retract", "launch"])
        events, _ = self.run_step([False], early=True)
        self.assertEqual(events, ["process", "retract", "launch"])

    def test_overlap_without_snapshot(self):
        events, _ = self.run_step([True])
        self.assertEqual(events, ["launch", "process"])
        events, _ = self.run_step([False], backend="none")
        self.assertEqual(events, ["retract", "launch", "process"])

        events, _ = self.run_step([False], rebootstrap=True)
        self.assertEqual(events, ["retract", "launch", "process"])

    def test_serial_and_pp_selection_leave_other_steps_alone(self):
        # Only the overlap loop may pop a result during selection.
        _, s = self.run_step([True])
        pending = s.inflight_steps.oldest()
        batch = Mock()
        batch.is_empty.return_value = False
        batch.batch_size.return_value = 2
        batch.check_decode_mem.return_value = False
        with (
            get_disagg().override(disaggregation_decode_retraction_backup="cpu_tensor"),
            patch(
                "sglang.srt.managers.scheduler.retract_decode",
                return_value=([], 0.2, []),
            ),
        ):
            plan = s.get_next_disagg_decode_batch_to_run(batch)
        self.assertIs(plan.batch_to_run, batch)
        self.assertIs(s.inflight_steps.oldest(), pending)
        batch.prepare_for_decode.assert_called_once()

    def test_failed_selection_discards_pending_writes(self):
        manager = _offload_manager()
        req = SimpleNamespace(output_ids=[1])
        with self.assertRaisesRegex(RuntimeError, "selection failed"):
            with manager.defer_incremental_offloads([req]):
                manager.offload_incremental(req)
                raise RuntimeError("selection failed")
        manager.offload_kv_cache.assert_not_called()
        manager.offload_incremental(req)
        manager.offload_kv_cache.assert_called_once_with(req)

    def test_offload_guard_before_retract(self):
        manager = _offload_manager()
        events, s = self.run_step([False, False], offload=manager)
        self.assertEqual(
            events, ["process", "poll", "guard", "retract", "write", "launch"]
        )
        manager.offload_kv_cache.assert_called_once_with(s.running_batch.reqs[0])

    def test_no_incremental_writes_when_every_request_finishes(self):
        for idle in (False, True):
            with self.subTest(idle=idle):
                manager = _offload_manager()
                self.run_step([False], offload=manager, finish=2, idle=idle)
                manager.offload_kv_cache.assert_not_called()
                manager.require_no_pending_offload.assert_not_called()

    def test_offload_release_can_cancel_retraction(self):
        manager = _offload_manager()
        events, s = self.run_step(
            [False, True], offload=manager, finish=1, prebuilt=True
        )
        self.assertEqual(events, ["process", "poll", "write", "launch"])
        manager.offload_kv_cache.assert_called_once_with(s.running_batch.reqs[0])
        manager.check_offload_progress.assert_called_once()
        manager.require_no_pending_offload.assert_not_called()


if __name__ == "__main__":
    unittest.main()
