"""Feature cases extracted from core suites; still test the inline runtime."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import sglang
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components import invariant_checker
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _fixture(name, relative_path):
    root = Path(sglang.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, root / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_prefill = _fixture(
    "_role_switch_prefill_fixture",
    "test/registered/unit/disaggregation/test_prefill_abort_result_cleanup.py",
)
_invariant = _fixture(
    "_role_switch_invariant_fixture",
    "test/registered/unit/managers/scheduler_components/test_invariant_checker.py",
)
_flush = _fixture(
    "_role_switch_flush_fixture",
    "test/registered/unit/managers/test_scheduler_flush_cache_after_retract.py",
)


@pytest.fixture
def overlap_config():
    with get_context().override_server_args(disable_overlap_schedule=False):
        yield


def test_local_chunked_overlap_result_has_no_transfer_metadata(overlap_config):
    scheduler = _prefill._Scheduler()
    req = _prefill._Req()
    req.to_finish = None
    req.finished_reason = None
    req.inflight_steps = 1
    req.pending_bootstrap = False
    req.disagg_kv_sender = None
    req.metadata_buffer_index = -1
    req.bootstrap_host = None
    scheduler.chunked_req = req
    batch = _prefill._batch(req)
    batch.chunked_req = req
    scheduler.can_send_prefill_chunk = lambda req: False
    enabled = patch(
        "sglang.srt.disaggregation.role_switch.local.role_switch_config.local_role_switch_enabled",
        return_value=True,
    )
    with enabled:
        scheduler.process_batch_result_disagg_prefill(batch, _prefill._result())
    scheduler.send_kv.assert_not_called()
    req.time_stats.set_last_chunked_prefill_finish_time.assert_called_once()


def _carry_scheduler():
    """Scheduler with a carry queue; the class method is left untouched.

    Other test modules install the local layout, which dispatches through the
    class seam instead of replacing it. Tests that need the local completion
    call complete() directly with a no-op original.
    """
    scheduler = _prefill._Scheduler()
    scheduler.disagg_carry_queue = IndexedReqList(LocalListKind.CARRY)
    scheduler.release_prefill_sender = MagicMock()
    return scheduler


def test_local_final_chunk_parks_carry():
    # Final chunk: complete() consumes the request (truthy result), parking it
    # exactly once on the carry queue. Uses a no-op original so the test is
    # independent of global hook state from other modules.
    from sglang.srt.disaggregation.role_switch.local.prefill_hooks import complete

    scheduler = _carry_scheduler()
    req = _prefill._Req()
    req.pending_bootstrap = False
    req.bootstrap_host = "10.0.0.1"  # real (non-fake) request
    req.skip_radix_cache_insert = True
    req.extend_end = None
    req.time_stats.set_prefill_transfer_queue_entry_time = MagicMock()
    scheduler.chunked_req = None
    assert complete(lambda s, r: None, scheduler, req) is True
    assert req.owner_list is scheduler.disagg_carry_queue
    assert list(scheduler.disagg_carry_queue) == [req]
    scheduler.release_prefill_sender.assert_called_once_with(req, abort_sender=True)


def test_local_nonfinal_chunk_does_not_park():
    # Non-final chunk in process_prefill_chunk: req is scheduler.chunked_req, so
    # complete must not park it and the carry queue stays empty.
    from sglang.srt.disaggregation.role_switch.local.prefill_hooks import complete

    scheduler = _carry_scheduler()
    req = _prefill._Req()
    req.pending_bootstrap = False
    req.bootstrap_host = "10.0.0.1"
    req.skip_radix_cache_insert = True
    req.extend_end = 50
    req.prefix_len = 10
    scheduler.chunked_req = req
    assert complete(lambda s, r: None, scheduler, req) is None
    assert len(scheduler.disagg_carry_queue) == 0
    scheduler.release_prefill_sender.assert_not_called()


def test_local_stash_chunk_does_not_park():
    # Stashed/pending chunk: pending_bootstrap still set, so complete must not
    # re-park it.
    from sglang.srt.disaggregation.role_switch.local.prefill_hooks import complete

    scheduler = _carry_scheduler()
    req = _prefill._Req()
    req.pending_bootstrap = True
    req.bootstrap_host = "10.0.0.1"
    req.skip_radix_cache_insert = True
    req.extend_end = None
    scheduler.chunked_req = None
    assert complete(lambda s, r: None, scheduler, req) is None
    assert len(scheduler.disagg_carry_queue) == 0
    scheduler.release_prefill_sender.assert_not_called()


def _local_result_req(scheduler, rid=None):
    from sglang.srt.disaggregation.role_switch.local.prefill_hooks import (
        complete,
        needs_result_metadata,
    )

    req = _prefill._Req()
    if rid is not None:
        req.rid = rid
    req.to_finish = req.finished_reason = None
    req.pending_bootstrap = False
    req.bootstrap_host = None
    req.skip_radix_cache_insert = True
    req.inflight_steps = 1
    req.time_stats.set_prefill_transfer_queue_entry_time = MagicMock()
    scheduler.checkpoint_disagg_prefill = lambda r: complete(
        lambda s, r: None, scheduler, r
    )
    scheduler.prefill_checkpoint_needs_result_metadata = lambda r: (
        needs_result_metadata(lambda s, r: False, scheduler, r)
    )
    move([req], scheduler.prefill_launched_reqs)
    return req


def test_final_chunk_real_result_handler_consumes_once():
    scheduler = _carry_scheduler()
    req = _local_result_req(scheduler)
    scheduler.process_batch_result_disagg_prefill(
        _prefill._batch(req), _prefill._result()
    )
    assert list(scheduler.disagg_carry_queue) == [req]
    assert not scheduler.disagg_prefill_transfer_queue
    scheduler.send_kv.assert_not_called()
    scheduler.release_prefill_sender.assert_called_once()


def _eagle_failure_rank(rank, endpoint, commands):
    """CPU rank with the real result handler and production snapshot IPC."""
    import torch
    import zmq

    from sglang.srt.disaggregation.role_switch.local import (
        role_switch_control as control,
    )
    from sglang.srt.managers.req import Req
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    scheduler = _carry_scheduler()
    scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
    scheduler.draft_worker = SimpleNamespace(
        speculative_num_steps=1,
        topk=1,
        speculative_num_draft_tokens=2,
        draft_worker=SimpleNamespace(
            draft_runner=SimpleNamespace(
                model_config=SimpleNamespace(spec_hidden_size=8, vocab_size=128)
            )
        ),
    )
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.pending_prefill_queue = []
    scheduler.waiting_queue = []
    scheduler.chunked_reqs = []
    scheduler.page_size = 256
    scheduler.max_queued_requests = None
    scheduler.request_lists = lambda: {
        LocalListKind.CARRY: scheduler.disagg_carry_queue,
        ListKind.PREFILL_LAUNCHED: scheduler.prefill_launched_reqs,
        ListKind.PD_SENDING: scheduler.disagg_prefill_transfer_queue,
    }
    scheduler.is_fully_idle = lambda **kwargs: not scheduler.prefill_launched_reqs
    scheduler._pd_snapshot_seq = 0
    scheduler._pd_outgoing_aborts = []
    context = zmq.Context()
    socket = context.socket(zmq.PUSH)
    socket.connect(endpoint)
    scheduler._pd_snapshot_socket = socket

    def finish(rid, *, fail=False):
        req = _local_result_req(scheduler, rid)
        req.sampling_params = SimpleNamespace(max_new_tokens=128)
        req.finish_outside_step = Req.finish_outside_step.__get__(req)
        batch, result = _prefill._batch(req), _prefill._result()
        batch.spec_info = result.next_draft_input = SimpleNamespace(
            hidden_states=torch.ones((1, 8)),
            topk_p=torch.tensor([[0.7]]),
            topk_index=torch.tensor([[42]]),
            dsa_topk_indices=None,
        )
        from contextlib import nullcontext

        fault = (
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_eagle.own_prefill_metadata",
                side_effect=KeyError("rank sidecar fault"),
            )
            if fail
            else nullcontext()
        )
        with (
            fault,
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                side_effect=_prefill._free_req,
            ),
        ):
            scheduler.process_batch_result_disagg_prefill(batch, result)
        return req

    try:
        with (
            get_context().override_server_args(),
            patch.object(control, "local_role_switch_enabled", return_value=True),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_rank=rank),
            ),
        ):
            finish(f"healthy-{rank}")
            control.publish_local_snapshot(scheduler, force=True)
            commands.send("ready")
            if commands.recv() != "update":
                raise AssertionError("missing update barrier")
            failed = finish(f"failed-{rank}", fail=True) if rank == 3 else None
            control.publish_local_snapshot(scheduler, force=True)
            commands.send(
                {
                    "rank": rank,
                    "role": scheduler.disaggregation_mode.value,
                    "unhealthy": getattr(scheduler, "_pd_role_switch_unhealthy", False),
                    "carry": [req.rid for req in scheduler.disagg_carry_queue],
                    "transfer_count": len(scheduler.disagg_prefill_transfer_queue),
                    "failed_released": failed is not None
                    and not failed.kv.holds_kv
                    and failed.owner_list is None,
                    "failed_status": failed.finished_reason.status_code
                    if failed is not None
                    else None,
                }
            )
            if commands.recv() != "stop":
                raise AssertionError("missing stop barrier")
    finally:
        socket.close(linger=0)
        context.term()
        commands.close()


class EagleCompletionFailureTests(CustomTestCase):
    def test_four_rank_failure_snapshot_prevents_peer_decode_dispatch(self):
        """One rejected sidecar must fence D despite three healthy carry owners."""
        import asyncio
        import multiprocessing
        import uuid

        import zmq

        from sglang.srt.disaggregation.role_switch.local.io import LocalRoleSwitchReq
        from sglang.srt.disaggregation.role_switch.local.role_switch_controller import (
            fence_local_dispatch,
        )
        from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
            RoleSwitchControllerConfig,
            RoleSwitchCoordinator,
        )
        from sglang.srt.managers.io_struct import sock_recv

        endpoint = (
            f"ipc://{tempfile.gettempdir()}/eagle-failure-{uuid.uuid4().hex}.sock"
        )
        context = zmq.Context()
        receiver = context.socket(zmq.PULL)
        receiver.bind(endpoint)
        spawn = multiprocessing.get_context("spawn")
        processes, pipes = [], []
        sent, invoked = [], []
        manager = SimpleNamespace(_dispatch_to_scheduler=lambda obj: sent.append(obj))
        coordinator = RoleSwitchCoordinator(
            manager,
            RoleSwitchControllerConfig(0, policy="manual", snapshot_max_age_s=120),
            capabilities=SimpleNamespace(snapshot_ranks=(0, 1, 2, 3)),
        )
        manager.role_switch_controller = coordinator

        def receive_snapshots():
            ranks = set()
            for _ in range(4):
                self.assertTrue(receiver.poll(10000), "rank snapshot missing")
                frame = sock_recv(receiver)
                ranks.add(frame.state["rank"])
                coordinator.handle_snapshot(frame)
            self.assertEqual(ranks, {0, 1, 2, 3})

        try:
            for rank in range(4):
                parent, child = spawn.Pipe()
                process = spawn.Process(
                    target=_eagle_failure_rank, args=(rank, endpoint, child)
                )
                process.start()
                child.close()
                processes.append(process)
                pipes.append(parent)
            for pipe in pipes:
                self.assertTrue(pipe.poll(120), "CPU rank startup timeout")
                self.assertEqual(pipe.recv(), "ready")
            receive_snapshots()
            self.assertFalse(coordinator.cached_status()["unhealthy"])
            self.assertEqual(coordinator.cached_status()["ready_carry_count"], 1)
            for pipe in pipes:
                pipe.send("update")
            reports = []
            for pipe in pipes:
                self.assertTrue(pipe.poll(30), "CPU rank completion timeout")
                reports.append(pipe.recv())
            receive_snapshots()
            self.assertTrue(coordinator.cached_status()["unhealthy"])
            self.assertEqual(
                [r["unhealthy"] for r in reports], [False, False, False, True]
            )
            for report in reports:
                self.assertEqual(report["role"], "prefill")
                self.assertEqual(report["carry"], [f"healthy-{report['rank']}"])
                self.assertEqual(report["transfer_count"], 0)
            self.assertTrue(reports[3]["failed_released"])
            self.assertEqual(reports[3]["failed_status"], 500)

            async def check_fence():
                async def invoke(*args):
                    invoked.append(args)
                    raise AssertionError("peers entered decode")

                with self.assertRaisesRegex(RuntimeError, "unhealthy"):
                    await coordinator.switch(
                        invoke, LocalRoleSwitchReq(new_role="decode"), None
                    )
                self.assertTrue(coordinator.unhealthy)
                self.assertEqual(coordinator.state, "unhealthy")
                self.assertEqual(coordinator.role, "prefill")
                self.assertEqual(coordinator.switch_count, 0)
                self.assertFalse(sent)
                self.assertFalse(invoked)
                dispatch = fence_local_dispatch(invoke)
                with self.assertRaisesRegex(RuntimeError, "unhealthy"):
                    await dispatch(manager)

            asyncio.run(check_fence())
            for pipe in pipes:
                pipe.send("stop")
            for process in processes:
                process.join(timeout=30)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()  # Own CPU test children only, never GPU workers.
                process.join(timeout=10)
            for pipe in pipes:
                pipe.close()
            receiver.close(linger=0)
            context.term()
            Path(endpoint[6:]).unlink(missing_ok=True)

    def test_unlisted_sidecar_exceptions_use_native_retirement(self):
        """Key/index/other ownership errors cannot unwind the final result handler."""
        from sglang.srt.managers.req import Req
        from sglang.srt.managers.req_types import FINISH_ABORT

        for error in (KeyError, IndexError, OSError):
            with self.subTest(error=error.__name__):
                scheduler = _carry_scheduler()
                req = _local_result_req(scheduler)
                req.finish_outside_step = Req.finish_outside_step.__get__(req)
                with (
                    get_context().override_server_args(),
                    patch(
                        "sglang.srt.disaggregation.role_switch.local.role_switch_eagle.own_prefill_metadata",
                        side_effect=error("sidecar ownership fault"),
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                        side_effect=_prefill._free_req,
                    ),
                ):
                    scheduler.process_batch_result_disagg_prefill(
                        _prefill._batch(req), _prefill._result()
                    )
                self.assertIsInstance(req.finished_reason, FINISH_ABORT)
                self.assertEqual(req.finished_reason.status_code, 500)
                self.assertFalse(req.kv.holds_kv)
                self.assertIsNone(req.owner_list)
                self.assertTrue(scheduler._pd_role_switch_unhealthy)
                self.assertFalse(scheduler.disagg_carry_queue)
                self.assertFalse(scheduler.disagg_prefill_transfer_queue)
                scheduler.send_kv.assert_not_called()
                scheduler.output_streamer.stream_output.assert_called_once_with(
                    [req], False
                )

    def test_process_interrupts_are_not_disguised_as_request_failures(self):
        """The request exception boundary must not swallow process termination."""
        from sglang.srt.disaggregation.role_switch.local.prefill_hooks import complete

        for error in (KeyboardInterrupt, SystemExit):
            with self.subTest(error=error.__name__):
                scheduler = _carry_scheduler()
                req = _local_result_req(scheduler)
                with patch(
                    "sglang.srt.disaggregation.role_switch.local.role_switch_eagle.own_prefill_metadata",
                    side_effect=error(),
                ):
                    with self.assertRaises(error):
                        complete(lambda s, r: None, scheduler, req)
                self.assertIs(req.owner_list, scheduler.prefill_launched_reqs)
                self.assertFalse(scheduler.disagg_carry_queue)
                scheduler.output_streamer.stream_output.assert_not_called()

    def test_invalid_metadata_is_retired_not_parked_by_real_result_handler(self):
        """A final result with bad EAGLE sidecars must not escape or enter either queue."""
        import torch

        from sglang.srt.managers.req import Req
        from sglang.srt.managers.req_types import FINISH_ABORT
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        for failure in ("missing", "nan", "index", "width"):
            with self.subTest(failure=failure):
                scheduler = _carry_scheduler()
                scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
                scheduler.draft_worker = SimpleNamespace(
                    draft_worker=SimpleNamespace(
                        draft_runner=SimpleNamespace(
                            model_config=SimpleNamespace(
                                spec_hidden_size=8, vocab_size=128
                            )
                        )
                    )
                )
                req = _local_result_req(scheduler)
                req.finish_outside_step = Req.finish_outside_step.__get__(req)
                batch, result = _prefill._batch(req), _prefill._result()
                if failure != "missing":
                    draft = SimpleNamespace(
                        hidden_states=torch.ones((1, 4 if failure == "width" else 8)),
                        topk_p=torch.tensor(
                            [[float("nan") if failure == "nan" else 0.7]]
                        ),
                        topk_index=torch.tensor([[128 if failure == "index" else 42]]),
                        dsa_topk_indices=None,
                    )
                    batch.spec_info = result.next_draft_input = draft
                with (
                    get_context().override_server_args(),
                    patch(
                        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                        side_effect=_prefill._free_req,
                    ),
                ):
                    scheduler.process_batch_result_disagg_prefill(batch, result)
                self.assertIsInstance(req.finished_reason, FINISH_ABORT)
                self.assertEqual(req.finished_reason.status_code, 500)
                self.assertFalse(req.kv.holds_kv)
                self.assertIsNone(req.owner_list)
                self.assertFalse(scheduler.disagg_carry_queue)
                self.assertFalse(scheduler.disagg_prefill_transfer_queue)
                self.assertTrue(scheduler._pd_role_switch_unhealthy)
                scheduler.send_kv.assert_not_called()
                scheduler.output_streamer.stream_output.assert_called_once_with(
                    [req], False
                )

    def test_retirement_fault_keeps_unhealthy_fence_without_sending_kv(self):
        """A KV-release fault cannot turn a rejected carry into a reusable request."""
        from sglang.srt.managers.req import Req
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        scheduler = _carry_scheduler()
        scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
        scheduler.draft_worker = SimpleNamespace(draft_worker=object())
        req = _local_result_req(scheduler)
        req.finish_outside_step = Req.finish_outside_step.__get__(req)
        with (
            get_context().override_server_args(),
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                side_effect=RuntimeError("KV retirement fault"),
            ),
        ):
            scheduler.process_batch_result_disagg_prefill(
                _prefill._batch(req), _prefill._result()
            )
        self.assertTrue(scheduler._pd_role_switch_unhealthy)
        self.assertTrue(req.kv.holds_kv)  # failed cleanup is not disguised as success
        self.assertFalse(scheduler.disagg_carry_queue)
        self.assertFalse(scheduler.disagg_prefill_transfer_queue)
        scheduler.send_kv.assert_not_called()


@pytest.mark.parametrize("logprob,mask", [(True, False), (False, True), (True, True)])
def test_carried_completion_preserves_sample_metadata(logprob, mask):
    """Consuming a local completion must not drop the first token's metadata."""
    import numpy as np

    from sglang.srt.managers.req import ReqLogprob
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )
    from sglang.srt.managers.scheduler_components.logprob_result_processor import (
        SchedulerLogprobResultProcessor,
    )

    scheduler = _carry_scheduler()
    req = _local_result_req(scheduler)
    req.return_logprob, req.return_sampling_mask = logprob, mask
    req.logprob = ReqLogprob(top_logprobs_num=0, token_ids_logprob=None)
    req.logprob.output_token_logprobs_val = []
    req.logprob.output_token_logprobs_idx = []
    rows = []
    req.sampling_mask_rows = SimpleNamespace(
        append=lambda ids, probs: rows.append((ids, probs))
    )
    processor = scheduler.batch_result_processor
    processor.logprob_result_processor = SchedulerLogprobResultProcessor(
        model_config=None
    )
    processor.materialize_sampling_mask_output = lambda reqs, output: None
    processor.get_sampling_mask_finish_reason = lambda **kwargs: None
    processor.add_sampling_mask_return_values = lambda i, r, output: (
        SchedulerBatchResultProcessor.add_sampling_mask_return_values(
            processor, i, r, output
        )
    )
    result = _prefill._result()
    result.extend_input_len_per_req = [0]
    result.extend_logprob_start_len_per_req = [0]
    support = np.array([11, 12])
    probs = np.array([-0.25, -1.5])
    result.logits_output = SimpleNamespace(
        sampling_mask_output=None,
        next_token_sampling_mask_status=None,
        next_token_sampling_mask_idx=[support],
        next_token_sampling_logprobs=[probs],
        next_token_logprobs=[-0.25],
        next_token_top_logprobs_val=None,
        next_token_top_logprobs_idx=None,
        next_token_token_ids_logprobs_val=None,
        next_token_token_ids_logprobs_idx=None,
    )
    with get_context().override_server_args(
        disaggregation_decode_allocation_policy="prefill_complete"
    ):
        scheduler.process_batch_result_disagg_prefill(_prefill._batch(req), result)
    assert req.output_ids == [11]
    assert req.logprob.output_token_logprobs_val == ([-0.25] if logprob else [])
    assert req.logprob.output_token_logprobs_idx == ([11] if logprob else [])
    assert len(rows) == int(mask)
    if mask:
        assert rows[0][0].tolist() == [11, 12]
        assert rows[0][1].tolist() == [-0.25, -1.5]
    assert list(scheduler.disagg_carry_queue) == [req]
    assert not scheduler.disagg_prefill_transfer_queue
    scheduler.send_kv.assert_not_called()
    req.disagg_kv_sender.mark_prefill_complete.assert_not_called()


def test_nonfinal_chunk_real_result_handler_keeps_owner(overlap_config):
    scheduler = _carry_scheduler()
    req = _local_result_req(scheduler)
    scheduler.chunked_req = req
    batch = _prefill._batch(req)
    batch.chunked_req = req
    scheduler.can_send_prefill_chunk = lambda r: False
    scheduler.process_batch_result_disagg_prefill(batch, _prefill._result())
    assert not scheduler.disagg_carry_queue
    assert req.owner_list is scheduler.prefill_launched_reqs
    scheduler.send_kv.assert_not_called()
    scheduler.release_prefill_sender.assert_not_called()


def test_carried_completion_advances_mixed_batch_logprob_cursor():
    """A consumed row must not make the next request read the first row's scores."""
    import torch

    scheduler = _carry_scheduler()
    first, second = [_local_result_req(scheduler, rid) for rid in ("first", "second")]
    for req in (first, second):
        req.return_logprob = True
    scores = [-0.1, -0.2, -0.3, -0.4, -0.5]

    def attach(i, req, pt, tokens, count, output):
        req.input_scores = output.input_token_logprobs[pt : pt + count]

    scheduler.batch_result_processor.logprob_result_processor = SimpleNamespace(
        add_logprob_return_values=attach
    )
    batch = _prefill._batch(first)
    batch.reqs = [first, second]
    result = _prefill._result()
    result.next_token_ids = torch.tensor([11, 12])
    result.extend_input_len_per_req = [2, 3]
    result.extend_logprob_start_len_per_req = [0, 0]
    result.logits_output = SimpleNamespace(
        input_token_logprobs=scores, sampling_mask_output=None
    )
    scheduler.process_batch_result_disagg_prefill(batch, result)
    assert first.input_scores == scores[:2]
    assert second.input_scores == scores[2:]
    assert list(scheduler.disagg_carry_queue) == [first, second]
    assert not scheduler.disagg_prefill_transfer_queue


def test_stash_real_scheduler_path_keeps_carry_empty():
    from sglang.srt.managers.scheduler import Scheduler

    scheduler = _carry_scheduler()
    req = _local_result_req(scheduler)
    req.extend_end = 50
    req.prefix_len = 10
    req.pending_bootstrap = True
    scheduler.chunked_req = req
    scheduler.tree_cache = MagicMock()
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    Scheduler.stash_chunked_request(scheduler, req)
    assert not scheduler.disagg_carry_queue
    scheduler.release_prefill_sender.assert_not_called()


class TestLocalInvariantAccounting(unittest.TestCase):
    def test_carry_does_not_bypass_mamba_or_storage_diagnostics(self):
        carry = FakeReq(rid="carry", kv=ReqKvInfo(), beam_group=None)
        checker = _invariant._checker_over({LocalListKind.CARRY: [carry]})
        checker.pool_stats_observer = MagicMock()
        checker.pool_stats_observer.get_pool_stats.return_value = SimpleNamespace(
            windows=[], is_hybrid_ssm=True
        )
        checker.pool_stats_observer.storage.accounting_violations.return_value = [
            "byte leak"
        ]
        checker.tree_cache = MagicMock()
        checker.tree_cache.supports_mamba.return_value = True
        checker.reporter = MagicMock()
        with (
            patch.object(
                SchedulerInvariantChecker, "idle_pool_owners", return_value=(carry,)
            ),
            patch.object(
                SchedulerInvariantChecker,
                "_get_total_uncached_sizes",
                return_value=(0, {}),
            ),
            patch.object(
                SchedulerInvariantChecker, "_check_full_pool", return_value=(False, "")
            ),
            patch.object(
                SchedulerInvariantChecker,
                "_check_mamba_pool",
                return_value=(True, "mamba leak"),
            ) as mamba,
            patch.object(SchedulerInvariantChecker, "_check_req_pool"),
        ):
            checker._check_idle_pools()
        mamba.assert_called_once()
        messages = [call.args[1] for call in checker.reporter.report.call_args_list]
        assert any("mamba leak" in msg for msg in messages)
        assert any("byte leak" in msg for msg in messages)

    def test_idle_uncached_accounting_only_covers_carry(self):
        carry = FakeReq(rid="carry", kv=ReqKvInfo(), beam_group=None)
        held = FakeReq(rid="held", kv=ReqKvInfo(), beam_group=None)
        checker = _invariant._checker_over(
            {LocalListKind.CARRY: [carry], ListKind.PD_HELD: [held]}
        )
        with (
            patch.object(
                invariant_checker, "kv_private_tokens", return_value=4
            ) as count,
            patch.object(
                SchedulerInvariantChecker,
                "_requests_owning_rows",
                side_effect=AssertionError("idle must not exempt all owners"),
            ),
        ):
            from sglang.srt.disaggregation.role_switch.local.component_hooks import (
                idle_owners,
            )

            checker.pool_stats_observer = MagicMock()
            checker.pool_stats_observer.get_pool_stats.return_value = SimpleNamespace(
                windows=[], is_hybrid_ssm=False
            )
            checker.pool_stats_observer.storage.accounting_violations.return_value = []
            checker.pool_stats_observer.session_held_req_count.return_value = 0
            checker.req_to_token_pool = SimpleNamespace(
                size=1, pre_alloc_size=0, free_slots=[]
            )
            with patch.object(
                SchedulerInvariantChecker, "_check_full_pool", return_value=(False, "")
            ) as full:
                with patch.object(
                    SchedulerInvariantChecker,
                    "idle_pool_owners",
                    lambda obj: idle_owners(lambda obj: (), obj),
                ):
                    checker._check_idle_pools()
                self.assertEqual(full.call_args.kwargs["uncached"], 4)
        count.assert_called_once_with(carry.kv, 1)

    def test_idle_pool_check_requests_carry_only_accounting(self):
        observer = MagicMock()
        observer.get_pool_stats.return_value = SimpleNamespace(windows=[])
        observer.storage.accounting_violations.return_value = []
        checker = SchedulerInvariantChecker(
            page_size=1,
            tree_cache=None,
            token_to_kv_pool_allocator=None,
            req_to_token_pool=None,
            pool_stats_observer=observer,
            scheduler_stage_metrics=None,
            get_request_lists=lambda: {},
        )
        with (
            patch.object(
                SchedulerInvariantChecker,
                "_get_total_uncached_sizes",
                return_value=(0, {}),
            ) as count,
            patch.object(
                SchedulerInvariantChecker, "_check_all_pools", return_value=(False, [])
            ),
            patch.object(SchedulerInvariantChecker, "_check_req_pool"),
        ):
            checker._check_idle_pools()
        count.assert_not_called()


def _make_req():
    req = MagicMock(owner_list=None, owner_index=-1)
    req.is_retracted = False
    req.kv.holds_kv = True
    return req


class TestLocalFlushAndWeights(unittest.TestCase):
    def _new_scheduler(self):
        scheduler = _flush.TestSchedulerFlushCacheAfterRetract._new_scheduler(self)
        scheduler.disagg_carry_queue = IndexedReqList(LocalListKind.CARRY)
        scheduler.pending_prefill_queue = IndexedReqList(LocalListKind.PENDING_PREFILL)
        return scheduler

    def test_carry_blocks_idle_flush_and_weight_update_flush(self):
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        for paused in (False, True):
            with self.subTest(paused=paused):
                scheduler = self._new_scheduler()
                if not paused:
                    scheduler.pause_state = PauseState()
                move([_make_req()], scheduler.disagg_carry_queue)
                self.assertFalse(scheduler.is_fully_idle())
                self.assertFalse(scheduler.is_fully_idle(ignore_waiting=True))
                self.assertTrue(
                    scheduler.is_fully_idle(
                        exclude_busy_kinds={
                            LocalListKind.CARRY,
                            LocalListKind.PAUSED_DECODE,
                        }
                    )
                )
                self.assertFalse(scheduler.flush_cache())
                updater = SimpleNamespace(flush_cache=scheduler.flush_cache)
                success, _ = (
                    SchedulerWeightUpdaterManager.flush_cache_after_weight_update(
                        updater,
                        SimpleNamespace(flush_cache=True, torch_empty_cache=False),
                        True,
                        "ok",
                    )
                )
                self.assertFalse(success)
                scheduler.tree_cache.reset.assert_not_called()
                scheduler.req_to_token_pool.clear.assert_not_called()
                scheduler.token_to_kv_pool_allocator.clear.assert_not_called()

    def test_page_interleave_carry_rejected_even_with_radix_disabled(self):
        from sglang.srt.disaggregation.role_switch import (
            _release_prefix_cache_for_role_switch,
        )
        from sglang.srt.mem_cache.allocator.page_interleave import (
            PageInterleavePoolAllocator,
        )

        for disabled in (False, True):
            scheduler = self._new_scheduler()
            scheduler.disable_radix_cache = disabled
            move([_make_req()], scheduler.disagg_carry_queue)
            allocator = MagicMock(spec=PageInterleavePoolAllocator)
            scheduler.token_to_kv_pool_allocator = allocator
            with self.assertRaisesRegex(RuntimeError, "non-page-interleave"):
                _release_prefix_cache_for_role_switch(scheduler)
            scheduler.tree_cache.reset.assert_not_called()
            scheduler.req_to_token_pool.clear.assert_not_called()
            allocator.clear.assert_not_called()

    def test_local_weight_mutations_rejected_before_touching_runner(self):
        from sglang.srt.disaggregation.role_switch.local import role_switch_config
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        scheduler = self._new_scheduler()
        move([_make_req()], scheduler.disagg_carry_queue)
        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
            return_value=SimpleNamespace(tp_group=SimpleNamespace(cpu_group=object())),
        ):
            updater = SchedulerWeightUpdaterManager(
                tp_worker=MagicMock(),
                draft_worker=None,
                memory_saver_adapter=None,
                flush_cache=scheduler.flush_cache,
                is_fully_idle=scheduler.is_fully_idle,
                scheduler=scheduler,
            )
        with (
            patch.object(
                role_switch_config, "local_role_switch_enabled", return_value=True
            ),
            patch(
                "sglang.srt.distributed.communication_op."
                "control_request_all_gather_object",
                side_effect=lambda idle: [idle] * 4,
            ),
        ):
            for method in (
                "update_weights_from_disk",
                "update_weights_from_ipc",
                "update_weights_from_tensor",
                "update_weights_from_distributed",
                "plugin_weight_update",
                "begin_weight_update",
                "end_weight_update",
            ):
                self.assertFalse(getattr(updater, method)(object()).success)
        updater.tp_worker.weight_update_runners.assert_not_called()
        scheduler.tree_cache.reset.assert_not_called()

    def test_ordinary_fixture_needs_no_local_queues(self):
        scheduler = _flush.TestSchedulerFlushCacheAfterRetract._new_scheduler(self)
        self.assertFalse(hasattr(scheduler, "disagg_carry_queue"))
        self.assertFalse(hasattr(scheduler, "pending_prefill_queue"))
        self.assertTrue(scheduler.is_fully_idle())


class CoordinatorObservationStallTests(CustomTestCase):
    """A scheduler pause must not permanently disable role switching."""

    @staticmethod
    def _frame(sequence, *, unhealthy=False):
        import time

        from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
            ROLE_SWITCH_WIRE_VERSION,
        )

        return SimpleNamespace(
            state={
                "wire_version": ROLE_SWITCH_WIRE_VERSION,
                "rank": 0,
                "role": "prefill",
                "epoch": 0,
                "sequence": sequence,
                "published_at": time.monotonic(),
                "safe_to_switch": False,
                "unhealthy": unhealthy,
                "ready_carry_count": 0,
                "oldest_ready_age_s": 0.0,
                "prefill_capacity_blocked": False,
            }
        )

    def _coordinator(self, manager=None):
        from sglang.srt.disaggregation.role_switch.local.role_switch_controller import (
            RoleSwitchControllerConfig,
        )
        from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
            RoleSwitchCoordinator,
        )

        return RoleSwitchCoordinator(
            manager if manager is not None else SimpleNamespace(),
            RoleSwitchControllerConfig(
                0,
                policy="prefill_first",
                observe_timeout_s=0.1,
                poll_interval_s=0.01,
                snapshot_max_age_s=0.1,
                startup_timeout_s=0.1,
                min_role_dwell_s=0.0,
                decode_idle_grace_s=0.0,
            ),
            capabilities=SimpleNamespace(snapshot_ranks=(0,)),
        )

    def test_snapshot_stall_keeps_the_controller_healthy(self):
        """No frame for several observe windows must not stop the controller."""
        import asyncio

        async def scenario():
            coordinator = self._coordinator()
            coordinator.handle_snapshot(self._frame(1))
            task = asyncio.create_task(coordinator.run())
            try:
                await asyncio.sleep(0.5)
                self.assertTrue(coordinator.stall_logged)
                self.assertFalse(coordinator.unhealthy)
                self.assertEqual(coordinator.state, "running")
                coordinator.handle_snapshot(self._frame(2))
                await asyncio.sleep(0.05)
                self.assertFalse(coordinator.stall_logged)
                self.assertFalse(coordinator.unhealthy)
                self.assertEqual(coordinator.state, "running")
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        asyncio.run(scenario())

    def test_scheduler_reported_unhealthy_still_disables_switching(self):
        """Tolerating stalls must not mask a scheduler that reports unhealthy."""
        import asyncio
        import contextlib

        async def scenario():
            coordinator = self._coordinator()
            coordinator.handle_snapshot(self._frame(1))
            task = asyncio.create_task(coordinator.run())
            try:
                coordinator.handle_snapshot(self._frame(2, unhealthy=True))
                await asyncio.wait_for(asyncio.shield(task), 2.0)
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            self.assertTrue(coordinator.unhealthy)
            self.assertEqual(coordinator.state, "unhealthy")

        asyncio.run(scenario())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
