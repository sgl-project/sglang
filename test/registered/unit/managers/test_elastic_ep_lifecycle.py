import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPState,
    ElasticEPStateManager,
    get_scale_cohort,
    register_scale_cohort,
    register_scale_operation,
)
from sglang.srt.managers.communicator import FanOutCommunicator
from sglang.srt.managers.data_parallel_controller import DataParallelController
from sglang.srt.managers.io_struct import (
    ElasticScaleUpdateReq,
    ScaleElasticEPReqInput,
    ScaleElasticEPReqOutput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_manager import TokenizerManager

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Store:
    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = value

    def check(self, keys):
        return all(key in self.values for key in keys)

    def get(self, key):
        return self.values[key]


def _manager(*, replica_size: int = 1) -> TokenizerManager:
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.elastic_worker_count = 4 // replica_size
    manager.attn_replica_size = replica_size
    manager.elastic_instance_id = "runtime-1"
    manager.elastic_initial_ep_size = 4
    manager.elastic_allocation_width = 4
    manager.elastic_max_committed_ep_size = 4
    manager.elastic_operation_id = None
    manager.elastic_operation_target = None
    manager.elastic_operation_base_token = None
    manager.elastic_topology_revision = 0
    manager.elastic_operation_succeeded = None
    manager.elastic_expected_joining_allocation_ids = []
    manager.elastic_pending_ep_size = None
    manager.elastic_scale_phase = "idle"
    manager.elastic_last_error = None
    manager.elastic_runtime_health = "healthy"
    manager.elastic_runtime_error = None
    manager.elastic_scheduler_response_timeout = 30
    manager.elastic_joining_rank_offset = None
    manager.elastic_joining_rank_count = 0
    manager.elastic_ready_rank_count = 0
    manager.elastic_joining_allocation_ids = []
    manager.elastic_retired_ranks = []
    manager.elastic_pending_stages = []
    manager.elastic_staged_from = None
    manager.elastic_stage_target = None
    manager.elastic_stage_operation_id = None
    manager._elastic_stage_tasks = set()
    manager._elastic_shrink_retiring = set()
    manager._elastic_shrink_pause_event = asyncio.Event()
    manager._elastic_shrink_pause_event.set()
    manager._elastic_scale_lock = asyncio.Lock()
    manager.auto_create_handle_loop = MagicMock()
    manager.scale_elastic_ep_communicator = AsyncMock(
        return_value=[
            ScaleElasticEPReqOutput(
                success=True,
                message="accepted",
                old_ep_size=4,
                new_ep_size=8,
                pending_ep_size=8,
                scale_phase="waiting_for_cohort",
            )
        ]
    )
    manager.update_control_communicator_fan_out = MagicMock()
    manager._dispatch_to_scheduler = MagicMock()
    return manager


class TestElasticEPLifecycle(unittest.IsolatedAsyncioTestCase):
    def test_progress_does_not_change_routing_or_release_draining_slots(self):
        controller = SimpleNamespace(
            _draining_slots={2, 3},
            add_elastic_workers=MagicMock(),
            remove_elastic_workers=MagicMock(),
        )
        DataParallelController._dispatch_elastic_scale_update(
            controller,
            ElasticScaleUpdateReq(
                success=True,
                terminal=False,
                scale_phase="cohort_ready",
                effective_ep_size=4,
                slot_offset=4,
                slot_count=4,
            ),
        )
        self.assertEqual(controller._draining_slots, {2, 3})
        controller.add_elastic_workers.assert_not_called()
        controller.remove_elastic_workers.assert_not_called()
        DataParallelController._dispatch_elastic_scale_update(
            controller,
            ElasticScaleUpdateReq(
                success=True,
                direction="shrink",
                scale_phase="serving_shrunk",
                effective_ep_size=2,
                slot_offset=2,
                slot_count=2,
            ),
        )
        self.assertEqual(controller._draining_slots, set())
        controller.remove_elastic_workers.assert_called_once_with(2, 2)

    async def test_staged_retry_preserves_current_identity_and_parent_target(self):
        manager = _manager()
        manager.elastic_worker_count = 2
        request = ScaleElasticEPReqInput(
            new_ep_size=6,
            operation_id="regrow",
            expected_joining_allocation_ids=["append-pod"],
        )
        manager.scale_elastic_ep_communicator.side_effect = [
            asyncio.TimeoutError(),
            [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="accepted",
                    new_ep_size=4,
                    pending_ep_size=4,
                    scale_phase="waiting_for_cohort",
                )
            ],
            asyncio.TimeoutError(),
            [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="completed",
                    terminal=True,
                    new_ep_size=6,
                    effective_ep_size=6,
                    scale_phase="serving_expanded",
                )
            ],
        ]
        with self.assertRaises(asyncio.TimeoutError):
            await manager.scale_elastic_ep(request)
        first = manager.scale_elastic_ep_communicator.call_args.args[0]
        result = await manager.scale_elastic_ep(request)
        retry = manager.scale_elastic_ep_communicator.call_args.args[0]
        self.assertEqual(retry.operation_id, first.operation_id)
        self.assertIsNone(retry.expected_joining_allocation_ids)
        self.assertFalse(result.terminal)
        self.assertEqual(result.new_ep_size, 6)
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_exec",
            return_value=SimpleNamespace(
                moe=SimpleNamespace(elastic_ep_scale_timeout=30),
            ),
        ):
            manager.forward_elastic_scale_update(
                ElasticScaleUpdateReq(
                    success=True,
                    effective_ep_size=4,
                    operation_id=first.operation_id,
                    scale_phase="serving_expanded",
                )
            )
            await asyncio.gather(*list(manager._elastic_stage_tasks))
        second = manager.scale_elastic_ep_communicator.call_args.args[0]
        self.assertEqual(manager.elastic_scale_phase, "submission_unknown")
        result = await manager.scale_elastic_ep(request)
        retry = manager.scale_elastic_ep_communicator.call_args.args[0]
        self.assertEqual(retry.operation_id, second.operation_id)
        self.assertEqual(retry.expected_joining_allocation_ids, ["append-pod"])
        self.assertTrue(result.terminal)
        self.assertEqual(result.operation_id, "regrow")
        self.assertEqual(result.effective_ep_size, 6)

    async def test_staged_completion_wins_over_late_ack_or_timeout(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                manager = _manager()
                manager.elastic_operation_id = "resize"
                manager.elastic_operation_target = 2
                manager.elastic_pending_ep_size = 2

                async def submit(request):
                    manager.forward_elastic_scale_update(
                        ElasticScaleUpdateReq(
                            success=True,
                            operation_id=request.operation_id,
                            effective_ep_size=2,
                            direction="shrink",
                            slot_offset=2,
                            slot_count=2,
                            scale_phase="serving_shrunk",
                        )
                    )
                    if timeout:
                        raise asyncio.TimeoutError()
                    return [
                        ScaleElasticEPReqOutput(
                            success=True,
                            message="completed",
                            terminal=True,
                            effective_ep_size=2,
                            new_ep_size=2,
                        )
                    ]

                manager.scale_elastic_ep_communicator.side_effect = submit
                with patch(
                    "sglang.srt.managers.tokenizer_manager.get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(elastic_ep_scale_timeout=30),
                    ),
                ):
                    await manager._drive_next_elastic_stage(2)
                self.assertTrue(manager.elastic_operation_succeeded)
                self.assertEqual(manager.elastic_scale_phase, "serving_shrunk")
                self.assertEqual(
                    manager.get_elastic_ep_state()["safe_to_terminate_ranks"], [2, 3]
                )
                manager._dispatch_to_scheduler.assert_called_once()

    async def test_late_first_stage_ack_cannot_commit_the_second_stage(self):
        manager = _manager()
        manager.elastic_worker_count = 2

        async def accept(request):
            first_stage = request.new_ep_size == 4
            if first_stage:
                manager.forward_elastic_scale_update(
                    ElasticScaleUpdateReq(
                        success=True,
                        operation_id=request.operation_id,
                        effective_ep_size=4,
                        scale_phase="serving_expanded",
                    )
                )
                await asyncio.sleep(0)
            return [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="accepted",
                    operation_id=request.operation_id,
                    new_ep_size=request.new_ep_size,
                    pending_ep_size=None if first_stage else request.new_ep_size,
                    terminal=first_stage,
                    effective_ep_size=4,
                    scale_phase="serving_expanded"
                    if first_stage
                    else "waiting_for_cohort",
                )
            ]

        manager.scale_elastic_ep_communicator.side_effect = accept
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_exec",
            return_value=SimpleNamespace(
                moe=SimpleNamespace(elastic_ep_scale_timeout=30),
            ),
        ):
            result = await manager.scale_elastic_ep(
                ScaleElasticEPReqInput(
                    new_ep_size=6,
                    operation_id="regrow",
                )
            )
            await asyncio.gather(*list(manager._elastic_stage_tasks))
        self.assertFalse(result.terminal)
        self.assertIsNone(manager.elastic_operation_succeeded)
        self.assertEqual(manager.elastic_effective_ep_size, 4)
        self.assertEqual(manager.elastic_pending_ep_size, 6)
        self.assertEqual(manager.elastic_stage_target, 6)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 2)

    async def test_regrow_stages_keep_one_public_operation_and_distinct_wire_ids(self):
        manager = _manager()
        manager.elastic_worker_count = 2
        manager.elastic_allocation_width = 2

        async def accept(request):
            return [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="accepted",
                    operation_id=request.operation_id,
                    new_ep_size=request.new_ep_size,
                    pending_ep_size=request.new_ep_size,
                    scale_phase="waiting_for_cohort",
                )
            ]

        manager.scale_elastic_ep_communicator.side_effect = accept
        request = ScaleElasticEPReqInput(
            new_ep_size=6,
            operation_id="regrow",
            expected_joining_allocation_ids=["append-pod"],
            expected_topology_token=manager.elastic_topology_token,
        )
        accepted = await manager.scale_elastic_ep(request)
        first = manager.scale_elastic_ep_communicator.call_args.args[0]
        self.assertEqual(first.new_ep_size, 4)
        self.assertEqual(first.runtime_instance_id, "runtime-1")
        self.assertIsNone(first.expected_joining_allocation_ids)
        self.assertEqual(accepted.new_ep_size, 6)
        self.assertEqual(accepted.operation_id, "regrow")
        self.assertEqual(accepted.pending_ep_size, 6)
        self.assertFalse(accepted.terminal)

        first_completion = ElasticScaleUpdateReq(
            success=True,
            operation_id=first.operation_id,
            effective_ep_size=4,
            scale_phase="serving_expanded",
            slot_offset=2,
            slot_count=2,
        )
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_exec",
            return_value=SimpleNamespace(
                moe=SimpleNamespace(elastic_ep_scale_timeout=30),
            ),
        ):
            manager.forward_elastic_scale_update(first_completion)
            await asyncio.gather(*list(manager._elastic_stage_tasks))
        second = manager.scale_elastic_ep_communicator.call_args.args[0]
        self.assertEqual(second.new_ep_size, 6)
        self.assertNotEqual(first.operation_id, second.operation_id)
        self.assertNotEqual(first.submission_id, second.submission_id)
        self.assertEqual(second.expected_joining_allocation_ids, ["append-pod"])
        self.assertEqual(manager.elastic_pending_ep_size, 6)
        self.assertIsNone(manager.elastic_operation_succeeded)
        self.assertFalse((await manager.scale_elastic_ep(request)).terminal)
        # The first stage's late completion cannot finish the overall operation.
        manager.forward_elastic_scale_update(first_completion)
        self.assertIsNone(manager.elastic_operation_succeeded)
        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                operation_id=second.operation_id,
                effective_ep_size=6,
                scale_phase="serving_expanded",
                slot_offset=4,
                slot_count=2,
            )
        )
        final = await manager.scale_elastic_ep(request)
        self.assertTrue(final.terminal)
        self.assertTrue(final.success)
        self.assertEqual(final.operation_id, "regrow")
        self.assertEqual(final.effective_ep_size, 6)
        self.assertEqual(manager.get_elastic_ep_state()["safe_to_terminate_ranks"], [])
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 2)

    async def test_grow_then_shrink_preserves_identity_warmup_and_retirement(self):
        manager = _manager()
        state = ElasticEPState(
            active_ranks=None,
            last_active_ranks=None,
            active_ranks_cpu=None,
            effective_ep_size=4,
        )
        scheduler = SimpleNamespace(
            server_args=SimpleNamespace(
                elastic_ep_backend="mooncake",
                elastic_ep_initial_size=4,
                tp_size=4,
            ),
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(eplb_manager=None)),
        )
        parallel = SimpleNamespace(
            max_world_size=16,
            elastic_ep_allocation_width=4,
            attn_tp_size=1,
            attn_cp_size=1,
        )

        async def submit(request):
            return [Scheduler.handle_scale_elastic_ep(scheduler, request)]

        manager.scale_elastic_ep_communicator.side_effect = submit
        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch("sglang.srt.managers.scheduler.get_parallel", return_value=parallel),
            patch("sglang.srt.elastic_ep.topology.get_parallel", return_value=parallel),
            patch(
                "sglang.srt.elastic_ep.elastic_ep.get_global_tcp_store",
                return_value=_Store(),
            ),
            patch("sglang.srt.elastic_ep.elastic_ep.assert_shrink_supported"),
            patch(
                "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
                return_value=None,
            ),
        ):
            grow = ScaleElasticEPReqInput(
                new_ep_size=8,
                operation_id="grow",
                expected_instance_id="runtime-1",
                expected_topology_token=manager.elastic_topology_token,
            )
            accepted = await manager.scale_elastic_ep(grow)
            self.assertTrue(accepted.success)
            self.assertFalse(accepted.terminal)
            self.assertEqual(
                manager.get_elastic_ep_state()["safe_to_terminate_ranks"], []
            )
            ElasticEPStateManager.commit_scale()
            self.assertEqual(state.scale_phase, "warming_up")
            self.assertIsNone(state.operation_succeeded)
            replay = Scheduler.handle_scale_elastic_ep(
                scheduler, manager.scale_elastic_ep_communicator.call_args.args[0]
            )
            self.assertFalse(replay.terminal)
            ElasticEPStateManager.settle_warmup(served=True)
            manager.forward_elastic_scale_update(
                ElasticScaleUpdateReq(
                    success=True,
                    effective_ep_size=8,
                    operation_id="grow",
                    scale_phase="serving_expanded",
                    slot_offset=4,
                    slot_count=4,
                )
            )
            self.assertTrue((await manager.scale_elastic_ep(grow)).terminal)
            grow_token = manager.elastic_topology_token

            shrink = ScaleElasticEPReqInput(
                new_ep_size=4,
                operation_id="shrink",
                expected_instance_id="runtime-1",
                expected_topology_token=grow_token,
            )
            accepted = await manager.scale_elastic_ep(shrink)
            self.assertTrue(accepted.success, accepted.message)
            self.assertFalse(accepted.terminal)
            self.assertEqual(manager._elastic_shrink_retiring, {4, 5, 6, 7})
            self.assertEqual(manager.elastic_joining_rank_count, 0)
            self.assertEqual(
                manager.get_elastic_ep_state()["safe_to_terminate_ranks"], []
            )
            pending_token = manager.elastic_topology_token
            ElasticEPStateManager.commit_scale()
            self.assertEqual(state.scale_phase, "serving_shrunk")
            self.assertTrue(state.operation_succeeded)
            completion = ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=4,
                operation_id="shrink",
                scale_phase="serving_shrunk",
                slot_offset=4,
                slot_count=4,
                direction="shrink",
            )
            manager.forward_elastic_scale_update(completion)
            status = manager.get_elastic_ep_state()
            self.assertEqual(status["effective_ep_size"], 4)
            self.assertEqual(status["max_committed_ep_size"], 8)
            self.assertEqual(status["safe_to_terminate_ranks"], [4, 5, 6, 7])
            self.assertNotEqual(status["topology_token"], pending_token)
            self.assertTrue(manager._elastic_shrink_pause_event.is_set())
            self.assertTrue((await manager.scale_elastic_ep(shrink)).terminal)
            manager.forward_elastic_scale_update(completion)
            self.assertEqual(manager.get_elastic_ep_state(), status)
            self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 2)
            # A delayed grow update must not replace the completed shrink receipt.
            manager.forward_elastic_scale_update(
                ElasticScaleUpdateReq(
                    success=True,
                    effective_ep_size=8,
                    operation_id="grow",
                    scale_phase="serving_expanded",
                )
            )
            self.assertEqual(manager.get_elastic_ep_state(), status)

    async def test_ambiguous_shrink_reconciles_terminal_receipt(self):
        manager = _manager()
        request = ScaleElasticEPReqInput(new_ep_size=2, operation_id="shrink")
        manager.scale_elastic_ep_communicator.side_effect = [
            asyncio.TimeoutError(),
            [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="completed",
                    operation_id="shrink",
                    terminal=True,
                    effective_ep_size=2,
                    new_ep_size=2,
                    scale_phase="serving_shrunk",
                )
            ],
        ]
        with self.assertRaises(asyncio.TimeoutError):
            await manager.scale_elastic_ep(request)
        self.assertEqual(manager.get_elastic_ep_state()["safe_to_terminate_ranks"], [])
        self.assertFalse(manager._elastic_shrink_pause_event.is_set())
        result = await manager.scale_elastic_ep(request)
        self.assertTrue(result.terminal)
        self.assertEqual(result.scale_phase, "serving_shrunk")
        self.assertEqual(
            manager.get_elastic_ep_state()["safe_to_terminate_ranks"], [2, 3]
        )
        self.assertTrue(manager._elastic_shrink_pause_event.is_set())
        update = manager._dispatch_to_scheduler.call_args.args[0]
        self.assertEqual(
            (update.direction, update.slot_offset, update.slot_count), ("shrink", 2, 2)
        )

    async def test_failed_shrink_with_departed_ranks_narrows_control_without_receipt(
        self,
    ):
        manager = _manager()
        await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(
                new_ep_size=2,
                operation_id="shrink",
            )
        )
        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=False,
                effective_ep_size=3,
                operation_id="shrink",
                scale_phase="failed",
                direction="shrink",
                error="barrier failed",
            )
        )
        self.assertEqual(manager.elastic_worker_count, 3)
        self.assertFalse(manager.elastic_operation_succeeded)
        self.assertEqual(manager.get_elastic_ep_state()["safe_to_terminate_ranks"], [])
        update = manager._dispatch_to_scheduler.call_args.args[0]
        self.assertEqual(
            (update.direction, update.slot_offset, update.slot_count), ("shrink", 3, 1)
        )
        self.assertTrue(manager._elastic_shrink_pause_event.is_set())

    async def test_commit_fences_pending_token_without_invalidating_replay(self):
        manager = _manager()
        request = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow",
            expected_topology_token=manager.elastic_topology_token,
        )
        await manager.scale_elastic_ep(request)
        pending_token = manager.elastic_topology_token
        committed = ElasticScaleUpdateReq(
            success=True,
            effective_ep_size=8,
            operation_id="grow",
            scale_phase="serving_expanded",
        )
        manager.forward_elastic_scale_update(committed)
        committed_token = manager.elastic_topology_token
        self.assertNotEqual(committed_token, pending_token)

        manager.forward_elastic_scale_update(committed)
        self.assertEqual(manager.elastic_topology_token, committed_token)
        self.assertTrue((await manager.scale_elastic_ep(request)).terminal)
        self.assertEqual(manager.elastic_topology_token, committed_token)
        stale = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(
                new_ep_size=12,
                operation_id="next",
                expected_topology_token=pending_token,
            )
        )
        self.assertTrue(stale.conflict)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 1)

    async def test_reconciled_commit_advances_fence_only_once(self):
        manager = _manager()
        manager.scale_elastic_ep_communicator.side_effect = [
            TimeoutError("response lost"),
            [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="completed",
                    terminal=True,
                    effective_ep_size=8,
                    new_ep_size=8,
                )
            ],
        ]
        request = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow",
            expected_topology_token=manager.elastic_topology_token,
        )
        with self.assertRaises(TimeoutError):
            await manager.scale_elastic_ep(request)
        pending_token = manager.elastic_topology_token
        self.assertTrue((await manager.scale_elastic_ep(request)).terminal)
        committed_token = manager.elastic_topology_token
        self.assertNotEqual(committed_token, pending_token)

        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=8,
                operation_id="grow",
                scale_phase="serving_expanded",
            )
        )
        self.assertTrue((await manager.scale_elastic_ep(request)).terminal)
        self.assertEqual(manager.elastic_topology_token, committed_token)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 2)

    async def test_reused_operation_id_cannot_recreate_an_older_fence(self):
        manager = _manager()
        await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(new_ep_size=8, operation_id="resize")
        )
        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=8,
                operation_id="resize",
                scale_phase="serving_expanded",
            )
        )
        original_token = manager.elastic_topology_token
        manager.scale_elastic_ep_communicator.return_value = [
            ScaleElasticEPReqOutput(
                success=True,
                message="accepted",
                new_ep_size=12,
                pending_ep_size=12,
            )
        ]
        for operation_id in ("successor", "resize"):
            accepted = await manager.scale_elastic_ep(
                ScaleElasticEPReqInput(
                    new_ep_size=12,
                    operation_id=operation_id,
                    expected_topology_token=manager.elastic_topology_token,
                )
            )
            self.assertTrue(accepted.success)
            manager.forward_elastic_scale_update(
                ElasticScaleUpdateReq(
                    success=False,
                    effective_ep_size=8,
                    operation_id=operation_id,
                    scale_phase="failed",
                    error="failed before topology change",
                )
            )
        self.assertNotEqual(manager.elastic_topology_token, original_token)
        stale = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(
                new_ep_size=12,
                operation_id="delayed",
                expected_topology_token=original_token,
            )
        )
        self.assertTrue(stale.conflict)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 3)

    async def test_base_token_fences_delayed_requests_but_not_identical_replay(self):
        manager = _manager()
        token = manager.get_elastic_ep_state()["topology_token"]
        request = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow",
            expected_instance_id="runtime-1",
            expected_topology_token=token,
        )
        accepted = await manager.scale_elastic_ep(request)
        self.assertTrue(accepted.success)
        self.assertNotEqual(token, manager.get_elastic_ep_state()["topology_token"])
        self.assertTrue((await manager.scale_elastic_ep(request)).success)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 1)

        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=8,
                operation_id="grow",
                scale_phase="serving_expanded",
            )
        )
        # A later accepted request replaces the retained result. Even if that
        # request fails back at its base, the original request cannot start anew.
        successor = ScaleElasticEPReqInput(
            new_ep_size=12,
            operation_id="grow-next",
            expected_topology_token=manager.elastic_topology_token,
        )
        manager.scale_elastic_ep_communicator.return_value = [
            ScaleElasticEPReqOutput(
                success=True, message="accepted", pending_ep_size=12
            )
        ]
        self.assertTrue((await manager.scale_elastic_ep(successor)).success)
        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=False,
                effective_ep_size=8,
                operation_id="grow-next",
                scale_phase="failed",
                error="rejected before mutation",
            )
        )
        self.assertTrue((await manager.scale_elastic_ep(request)).conflict)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 2)

    async def test_replay_cannot_change_the_original_base_token(self):
        manager = _manager()
        original_token = manager.elastic_topology_token
        request = ScaleElasticEPReqInput(
            new_ep_size=8, operation_id="grow", expected_topology_token=original_token
        )
        self.assertTrue((await manager.scale_elastic_ep(request)).success)
        changed = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow",
            expected_topology_token=manager.elastic_topology_token,
        )
        self.assertTrue((await manager.scale_elastic_ep(changed)).conflict)
        self.assertEqual(manager.elastic_operation_base_token, original_token)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 1)

    async def test_completed_submission_retry_preserves_ep_and_dp_units(self):
        manager = _manager(replica_size=2)
        control = FanOutCommunicator(send=MagicMock(), fan_out=2)
        manager.update_control_communicator_fan_out.side_effect = control.set_fan_out
        manager.scale_elastic_ep_communicator.side_effect = [
            TimeoutError("response lost"),
            [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="already completed",
                    old_ep_size=4,
                    new_ep_size=6,
                    effective_ep_size=6,
                    terminal=True,
                    scale_phase="serving_expanded",
                )
            ],
        ]
        request = ScaleElasticEPReqInput(new_ep_size=6, operation_id="grow-1")

        with self.assertRaisesRegex(TimeoutError, "response lost"):
            await manager.scale_elastic_ep(request)

        completed = await manager.scale_elastic_ep(request)
        retry = await manager.scale_elastic_ep(request)

        self.assertTrue(completed.success)
        self.assertTrue(completed.terminal)
        self.assertEqual(completed.old_ep_size, 4)
        self.assertEqual(completed.effective_ep_size, 6)
        self.assertEqual(retry.old_ep_size, 6)
        self.assertEqual(retry.effective_ep_size, 6)
        self.assertEqual(manager.elastic_worker_count, 3)
        self.assertEqual(manager.elastic_joining_rank_offset, 4)
        self.assertEqual(manager.elastic_joining_rank_count, 2)
        self.assertEqual(manager.get_elastic_ep_state()["max_committed_ep_size"], 6)
        self.assertEqual(manager.get_elastic_ep_state()["effective_ep_size"], 6)
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 2)
        manager.update_control_communicator_fan_out.assert_called_once_with(3)

        control_request = asyncio.create_task(control("health"))
        await asyncio.sleep(0)
        for worker in range(3):
            control.handle_recv(f"worker-{worker}")
        self.assertEqual(
            await asyncio.wait_for(control_request, timeout=1),
            ["worker-0", "worker-1", "worker-2"],
        )

    async def test_attention_tp_completion_and_conflicts_report_physical_ranks(self):
        manager = _manager(replica_size=2)
        manager.scale_elastic_ep_communicator.return_value = [
            ScaleElasticEPReqOutput(
                success=True,
                message="accepted",
                old_ep_size=4,
                new_ep_size=6,
                pending_ep_size=6,
                scale_phase="waiting_for_cohort",
            )
        ]
        request = ScaleElasticEPReqInput(new_ep_size=6, operation_id="grow-1")
        accepted = await manager.scale_elastic_ep(request)
        pending = await manager.scale_elastic_ep(request)
        competing = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-2")
        )
        changed_target = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-1")
        )
        changed_allocation = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(
                new_ep_size=6,
                operation_id="grow-1",
                expected_joining_allocation_ids=["different-pod"],
            )
        )

        for response in (
            accepted,
            pending,
            competing,
            changed_target,
            changed_allocation,
        ):
            self.assertEqual(response.old_ep_size, 4)
        self.assertEqual(accepted.effective_ep_size, 4)
        self.assertEqual(pending.effective_ep_size, 4)
        self.assertEqual(manager.elastic_joining_rank_offset, 4)
        self.assertEqual(manager.elastic_joining_rank_count, 2)
        self.assertTrue(competing.conflict)
        self.assertTrue(changed_target.conflict)
        self.assertTrue(changed_allocation.conflict)

        update = ElasticScaleUpdateReq(
            success=True,
            effective_ep_size=6,
            operation_id="grow-1",
            scale_phase="serving_expanded",
            joining_rank_offset=4,
            joining_rank_count=2,
            ready_rank_count=2,
            slot_offset=2,
            slot_count=1,
        )
        manager.forward_elastic_scale_update(update)
        completed = await manager.scale_elastic_ep(request)
        status = manager.get_elastic_ep_state()

        self.assertEqual(manager.elastic_worker_count, 3)
        self.assertEqual(completed.effective_ep_size, 6)
        self.assertEqual(status["initial_ep_size"], 4)
        self.assertEqual(status["effective_ep_size"], 6)
        self.assertEqual(status["max_committed_ep_size"], 6)
        self.assertEqual(status["joining_rank_offset"], 4)
        self.assertEqual(status["joining_rank_count"], 2)
        self.assertEqual(status["ready_rank_count"], 2)
        manager._dispatch_to_scheduler.assert_called_once_with(update)
        manager.update_control_communicator_fan_out.assert_called_once_with(3)
        manager.scale_elastic_ep_communicator.assert_awaited_once()

    async def test_retry_returns_existing_operation_without_resubmitting(self):
        manager = _manager()
        request = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow-1",
            expected_instance_id="runtime-1",
            expected_joining_allocation_ids=["pod-uid-5"],
        )

        first = await manager.scale_elastic_ep(request)
        second = await manager.scale_elastic_ep(request)

        self.assertTrue(first.success)
        self.assertTrue(second.success)
        self.assertEqual(second.operation_id, "grow-1")
        self.assertEqual(second.instance_id, "runtime-1")
        manager.scale_elastic_ep_communicator.assert_awaited_once()

    async def test_retry_reconciles_unknown_scheduler_submission(self):
        manager = _manager()
        manager.scale_elastic_ep_communicator.side_effect = [
            TimeoutError("response lost"),
            [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="existing operation",
                    old_ep_size=4,
                    new_ep_size=8,
                    pending_ep_size=8,
                    scale_phase="waiting_for_cohort",
                )
            ],
        ]
        request = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow-1",
            expected_instance_id="runtime-1",
            expected_joining_allocation_ids=["pod-uid-5"],
        )

        with self.assertRaisesRegex(TimeoutError, "response lost"):
            await manager.scale_elastic_ep(request)
        self.assertEqual(manager.elastic_scale_phase, "submission_unknown")

        result = await manager.scale_elastic_ep(request)

        self.assertTrue(result.success)
        self.assertEqual(result.scale_phase, "waiting_for_cohort")
        self.assertEqual(manager.scale_elastic_ep_communicator.await_count, 2)

    async def test_submission_timeout_releases_lock_for_retry(self):
        manager = _manager()
        submission_ids = []

        async def submit(request):
            submission_ids.append(request.submission_id)
            if len(submission_ids) == 1:
                await asyncio.Event().wait()
            return [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="existing operation",
                    old_ep_size=4,
                    new_ep_size=8,
                    pending_ep_size=8,
                    scale_phase="waiting_for_cohort",
                    submission_id=request.submission_id,
                )
            ]

        manager.scale_elastic_ep_communicator.side_effect = submit
        manager.elastic_scheduler_response_timeout = 0.01
        request = ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-1")

        with self.assertRaises(asyncio.TimeoutError):
            await manager.scale_elastic_ep(request)

        self.assertFalse(manager._elastic_scale_lock.locked())
        self.assertEqual(manager.elastic_scale_phase, "submission_unknown")

        result = await manager.scale_elastic_ep(request)

        self.assertTrue(result.success)
        self.assertFalse(result.terminal)
        self.assertEqual(result.scale_phase, "waiting_for_cohort")
        self.assertEqual(len(submission_ids), 2)
        self.assertNotEqual(submission_ids[0], submission_ids[1])

    async def test_terminal_update_wins_over_late_acceptance_response(self):
        manager = _manager()

        async def complete_then_accept(request):
            manager.forward_elastic_scale_update(
                ElasticScaleUpdateReq(
                    success=True,
                    effective_ep_size=8,
                    operation_id="grow-1",
                    scale_phase="serving_expanded",
                )
            )
            return [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="accepted",
                    old_ep_size=4,
                    new_ep_size=8,
                    pending_ep_size=8,
                    scale_phase="waiting_for_cohort",
                    submission_id=request.submission_id,
                )
            ]

        manager.scale_elastic_ep_communicator.side_effect = complete_then_accept

        result = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-1")
        )

        self.assertTrue(result.success)
        self.assertTrue(result.terminal)
        self.assertEqual(result.scale_phase, "serving_expanded")
        self.assertEqual(result.effective_ep_size, 8)
        self.assertTrue(manager.elastic_operation_succeeded)
        self.assertIsNone(manager.elastic_pending_ep_size)

    async def test_retry_observes_operation_completed_after_unknown_submission(self):
        manager = _manager()
        manager.scale_elastic_ep_communicator.side_effect = [
            TimeoutError("response lost"),
            [
                ScaleElasticEPReqOutput(
                    success=True,
                    message="existing operation completed",
                    old_ep_size=8,
                    new_ep_size=8,
                    pending_ep_size=None,
                    scale_phase="serving_expanded",
                    terminal=True,
                    effective_ep_size=8,
                )
            ],
        ]
        request = ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-1")

        with self.assertRaisesRegex(TimeoutError, "response lost"):
            await manager.scale_elastic_ep(request)
        result = await manager.scale_elastic_ep(request)

        self.assertTrue(result.success)
        self.assertTrue(result.terminal)
        self.assertEqual(result.effective_ep_size, 8)
        self.assertEqual(manager.elastic_worker_count, 8)
        self.assertTrue(manager.elastic_operation_succeeded)
        manager.update_control_communicator_fan_out.assert_called_once_with(8)

    async def test_same_operation_with_different_target_conflicts(self):
        manager = _manager()
        await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-1")
        )

        result = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(new_ep_size=9, operation_id="grow-1")
        )

        self.assertFalse(result.success)
        self.assertTrue(result.conflict)
        self.assertIn("already targets EP size 8", result.message)

    async def test_stale_runtime_instance_conflicts_before_submission(self):
        manager = _manager()

        result = await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(
                new_ep_size=8,
                operation_id="grow-1",
                expected_instance_id="runtime-old",
            )
        )

        self.assertFalse(result.success)
        self.assertTrue(result.conflict)
        self.assertEqual(result.instance_id, "runtime-1")
        manager.scale_elastic_ep_communicator.assert_not_awaited()

    async def test_progress_exposes_joining_identity_and_readiness(self):
        manager = _manager()
        await manager.scale_elastic_ep(
            ScaleElasticEPReqInput(
                new_ep_size=8,
                operation_id="grow-1",
                expected_joining_allocation_ids=["pod-uid-5"],
            )
        )

        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                terminal=False,
                effective_ep_size=4,
                operation_id="grow-1",
                scale_phase="cohort_ready",
                joining_rank_offset=4,
                joining_rank_count=4,
                ready_rank_count=4,
                joining_allocation_ids=["pod-uid-5"],
            )
        )

        status = manager.get_elastic_ep_state()
        self.assertEqual(status["instance_id"], "runtime-1")
        self.assertEqual(status["initial_ep_size"], 4)
        self.assertEqual(status["allocation_width"], 4)
        self.assertEqual(status["max_committed_ep_size"], 4)
        self.assertEqual(status["operation_id"], "grow-1")
        self.assertEqual(status["scale_phase"], "cohort_ready")
        self.assertEqual(status["joining_rank_offset"], 4)
        self.assertEqual(status["joining_rank_count"], 4)
        self.assertEqual(status["ready_rank_count"], 4)
        self.assertEqual(status["joining_allocation_ids"], ["pod-uid-5"])

    async def test_completed_operation_remains_retryable(self):
        manager = _manager()
        request = ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-1")
        await manager.scale_elastic_ep(request)
        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=8,
                operation_id="grow-1",
                scale_phase="serving_expanded",
                joining_rank_offset=4,
                joining_rank_count=4,
                ready_rank_count=4,
            )
        )

        retry = await manager.scale_elastic_ep(request)

        self.assertTrue(retry.success)
        self.assertEqual(retry.pending_ep_size, None)
        status = manager.get_elastic_ep_state()
        self.assertTrue(status["operation_succeeded"])
        self.assertEqual(status["target_ep_size"], 8)
        self.assertEqual(status["max_committed_ep_size"], 8)
        manager.scale_elastic_ep_communicator.assert_awaited_once()

    async def test_recovery_failure_does_not_overwrite_completed_operation(self):
        manager = _manager()
        request = ScaleElasticEPReqInput(new_ep_size=8, operation_id="grow-1")
        await manager.scale_elastic_ep(request)
        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=8,
                operation_id="grow-1",
                scale_phase="serving_expanded",
            )
        )

        manager.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=False,
                terminal=False,
                effective_ep_size=8,
                operation_update=False,
                runtime_health="recovery_unsupported",
                runtime_error="rank recovery requires a restart",
            )
        )

        retry = await manager.scale_elastic_ep(request)
        status = manager.get_elastic_ep_state()
        self.assertTrue(retry.success)
        self.assertTrue(retry.terminal)
        self.assertEqual(status["operation_id"], "grow-1")
        self.assertTrue(status["operation_succeeded"])
        self.assertEqual(status["scale_phase"], "serving_expanded")
        self.assertIsNone(status["last_error"])
        self.assertEqual(status["runtime_health"], "recovery_unsupported")
        self.assertEqual(status["runtime_error"], "rank recovery requires a restart")


class TestElasticEPCohortBinding(unittest.TestCase):
    def setUp(self):
        parallel_patch = patch(
            "sglang.srt.elastic_ep.elastic_ep.get_parallel",
            return_value=MagicMock(attn_tp_size=1, attn_cp_size=1),
        )
        parallel_patch.start()
        self.addCleanup(parallel_patch.stop)

    def test_explicit_cohort_rejects_a_mismatched_operation_target(self):
        store = _Store()
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.get_global_tcp_store",
            return_value=store,
        ):
            register_scale_operation(4, 5, "runtime-1", "grow-1")
            # An explicit two-rank joiner at offset 4 targets EP6, not EP5.
            with self.assertRaisesRegex(
                RuntimeError,
                "Joining cohort target 6 does not match operation target 5",
            ):
                register_scale_cohort(4, 6, 1, "pod-uid-5")

            self.assertIsNone(get_scale_cohort(4, "runtime-1", "grow-1"))

    def test_cohort_inherits_operation_and_runtime_identity(self):
        store = _Store()
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.get_global_tcp_store",
            return_value=store,
        ):
            register_scale_operation(
                4,
                8,
                "runtime-1",
                "grow-1",
                ["pod-uid-5"],
            )
            cohort = register_scale_cohort(4, 8, 1, "pod-uid-5")
            stored_cohort = get_scale_cohort(4, "runtime-1", "grow-1")

        self.assertEqual(cohort.runtime_instance_id, "runtime-1")
        self.assertEqual(cohort.operation_id, "grow-1")
        self.assertEqual(cohort.rank_offset, 4)
        self.assertEqual(cohort.ready_rank_count, 4)
        self.assertEqual(cohort.allocation_id, "pod-uid-5")
        self.assertEqual(stored_cohort, cohort)

    def test_stale_cohort_does_not_poison_next_operation(self):
        store = _Store()
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.get_global_tcp_store",
            return_value=store,
        ):
            register_scale_operation(4, 8, "runtime-1", "grow-1")
            stale_cohort = register_scale_cohort(4, 8, 1, "old-pod")

            register_scale_operation(4, 8, "runtime-1", "grow-2")
            self.assertIsNone(get_scale_cohort(4, "runtime-1", "grow-2"))
            current_cohort = register_scale_cohort(4, 8, 1, "new-pod")

            self.assertEqual(get_scale_cohort(4, "runtime-1", "grow-1"), stale_cohort)
            self.assertEqual(get_scale_cohort(4, "runtime-1", "grow-2"), current_cohort)

    def test_cohort_is_scoped_to_runtime_instance(self):
        store = _Store()
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.get_global_tcp_store",
            return_value=store,
        ):
            register_scale_operation(4, 8, "runtime-1", "grow-1")
            old_runtime_cohort = register_scale_cohort(4, 8, 1, "old-pod")

            register_scale_operation(4, 8, "runtime-2", "grow-1")
            self.assertIsNone(get_scale_cohort(4, "runtime-2", "grow-1"))
            new_runtime_cohort = register_scale_cohort(4, 8, 1, "new-pod")

            self.assertEqual(
                get_scale_cohort(4, "runtime-1", "grow-1"), old_runtime_cohort
            )
            self.assertEqual(
                get_scale_cohort(4, "runtime-2", "grow-1"), new_runtime_cohort
            )

    def test_unexpected_allocation_is_rejected(self):
        store = _Store()
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.get_global_tcp_store",
            return_value=store,
        ):
            register_scale_operation(
                4,
                8,
                "runtime-1",
                "grow-1",
                ["pod-uid-5"],
            )
            with self.assertRaisesRegex(RuntimeError, "is not authorized"):
                register_scale_cohort(4, 8, 1, "stale-pod-uid")


class TestElasticEPSchedulerIdempotency(unittest.TestCase):
    def setUp(self):
        parallel_patch = patch(
            "sglang.srt.elastic_ep.topology.get_parallel",
            return_value=MagicMock(attn_tp_size=1, attn_cp_size=1),
        )
        self.attention_parallel = parallel_patch.start().return_value
        self.addCleanup(parallel_patch.stop)
        server_args_patch = patch.object(
            Scheduler,
            "server_args",
            MagicMock(elastic_ep_initial_size=4, tp_size=4),
            create=True,
        )
        server_args_patch.start()
        self.addCleanup(server_args_patch.stop)

    def test_explicit_mode_accepts_a_different_joining_allocation_width(self):
        # Keep the TP4 primary geometry to catch a primary-width fallback.
        for replica_size, new_ep_size in ((1, 5), (1, 6), (2, 6)):
            with self.subTest(replica_size=replica_size, new_ep_size=new_ep_size):
                self.attention_parallel.attn_tp_size = replica_size
                state = ElasticEPState(
                    active_ranks=None,
                    last_active_ranks=None,
                    active_ranks_cpu=None,
                    effective_ep_size=4,
                )
                scheduler = Scheduler.__new__(Scheduler)
                scheduler.tp_worker = MagicMock(
                    model_runner=MagicMock(eplb_manager=None)
                )
                request = ScaleElasticEPReqInput(
                    new_ep_size=new_ep_size,
                    operation_id="grow-1",
                    runtime_instance_id="runtime-1",
                )

                with (
                    patch.object(ElasticEPStateManager, "_instance", state),
                    patch.object(
                        ElasticEPStateManager, "request_scale", return_value=True
                    ) as request_scale,
                    patch.object(
                        ElasticEPStateManager,
                        "get_pending_ep_size",
                        return_value=new_ep_size,
                    ),
                    patch.object(
                        ElasticEPStateManager,
                        "get_scale_phase",
                        return_value="waiting_for_cohort",
                    ),
                    patch(
                        "sglang.srt.managers.scheduler.get_parallel",
                        return_value=MagicMock(
                            max_world_size=16,
                            tp_size=4,
                            nnodes=1,
                            elastic_ep_allocation_width=None,
                        ),
                    ),
                ):
                    result = scheduler.handle_scale_elastic_ep(request)

                self.assertTrue(result.success)
                self.assertEqual(result.old_ep_size, 4)
                self.assertEqual(result.new_ep_size, new_ep_size)
                self.assertEqual(result.pending_ep_size, new_ep_size)
                request_scale.assert_called_once_with(
                    new_ep_size, "runtime-1", "grow-1", None, recover_ranks=[]
                )

    def test_same_operation_is_reconciled_while_pending(self):
        state = ElasticEPState(
            active_ranks=None,
            last_active_ranks=None,
            active_ranks_cpu=None,
            effective_ep_size=4,
            pending_ep_size=8,
            scale_phase="waiting_for_cohort",
            runtime_instance_id="runtime-1",
            operation_id="grow-1",
            operation_target_ep_size=8,
            operation_expected_joining_allocation_ids=["pod-uid-5"],
        )
        scheduler = Scheduler.__new__(Scheduler)
        request = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow-1",
            runtime_instance_id="runtime-1",
            expected_joining_allocation_ids=["pod-uid-5"],
            submission_id="submission-2",
        )

        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=MagicMock(max_ep_size=16),
            ),
        ):
            result = scheduler.handle_scale_elastic_ep(request)

        self.assertTrue(result.success)
        self.assertFalse(result.terminal)
        self.assertEqual(result.pending_ep_size, 8)
        self.assertEqual(result.scale_phase, "waiting_for_cohort")
        self.assertEqual(result.submission_id, "submission-2")

    def test_same_operation_with_different_target_conflicts_in_scheduler(self):
        state = ElasticEPState(
            active_ranks=None,
            last_active_ranks=None,
            active_ranks_cpu=None,
            effective_ep_size=4,
            pending_ep_size=8,
            scale_phase="waiting_for_cohort",
            runtime_instance_id="runtime-1",
            operation_id="grow-1",
            operation_target_ep_size=8,
            operation_expected_joining_allocation_ids=[],
        )
        scheduler = Scheduler.__new__(Scheduler)
        request = ScaleElasticEPReqInput(
            new_ep_size=9,
            operation_id="grow-1",
            runtime_instance_id="runtime-1",
        )

        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=MagicMock(max_ep_size=16),
            ),
        ):
            result = scheduler.handle_scale_elastic_ep(request)

        self.assertFalse(result.success)
        self.assertTrue(result.conflict)
        self.assertIn("already targets EP size 8", result.message)

    def test_multi_allocation_world_accepts_one_allocation_growth(self):
        state = ElasticEPState(
            active_ranks=None,
            last_active_ranks=None,
            active_ranks_cpu=None,
            effective_ep_size=8,
        )
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.tp_worker = MagicMock(model_runner=MagicMock(eplb_manager=None))
        request = ScaleElasticEPReqInput(
            new_ep_size=12,
            operation_id="grow-1",
            runtime_instance_id="runtime-1",
            expected_joining_allocation_ids=["pod-uid-2"],
        )

        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch.object(
                ElasticEPStateManager,
                "request_scale",
                return_value=True,
            ) as request_scale,
            patch.object(
                ElasticEPStateManager,
                "get_pending_ep_size",
                return_value=12,
            ),
            patch.object(
                ElasticEPStateManager,
                "get_scale_phase",
                return_value="waiting_for_cohort",
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=MagicMock(
                    max_world_size=16,
                    tp_size=8,
                    nnodes=2,
                    elastic_ep_allocation_width=4,
                ),
            ),
        ):
            result = scheduler.handle_scale_elastic_ep(request)

        self.assertTrue(result.success)
        self.assertEqual(result.pending_ep_size, 12)
        request_scale.assert_called_once_with(
            12,
            "runtime-1",
            "grow-1",
            ["pod-uid-2"],
            recover_ranks=[],
        )

    def test_multi_allocation_world_rejects_two_allocation_growth(self):
        state = ElasticEPState(
            active_ranks=None,
            last_active_ranks=None,
            active_ranks_cpu=None,
            effective_ep_size=8,
        )
        scheduler = Scheduler.__new__(Scheduler)
        request = ScaleElasticEPReqInput(
            new_ep_size=16,
            operation_id="grow-1",
            runtime_instance_id="runtime-1",
            expected_joining_allocation_ids=["pod-uid-2"],
        )

        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=MagicMock(
                    max_world_size=16,
                    tp_size=8,
                    nnodes=2,
                    elastic_ep_allocation_width=4,
                ),
            ),
        ):
            result = scheduler.handle_scale_elastic_ep(request)

        self.assertFalse(result.success)
        self.assertTrue(result.terminal)
        self.assertIn("exactly one joining allocation", result.message)
        self.assertIn("local rank width (4), got 8", result.message)
        self.assertIsNone(state.operation_id)

    def test_initial_participant_rejects_inconsistent_allocation_width(self):
        state = ElasticEPState(
            active_ranks=None,
            last_active_ranks=None,
            active_ranks_cpu=None,
            effective_ep_size=8,
            original_ep_size=8,
        )

        with (
            patch(
                "sglang.srt.elastic_ep.elastic_ep.get_parallel",
                return_value=MagicMock(
                    elastic_ep_runtime_instance_id=None,
                    elastic_ep_allocation_width=4,
                    tp_size=8,
                    nnodes=4,
                ),
            ),
            self.assertRaisesRegex(RuntimeError, "inconsistent local allocation width"),
        ):
            ElasticEPStateManager._publish_initial_runtime_topology(state)

    def test_recovery_failure_preserves_completed_operation_result(self):
        state = ElasticEPState(
            active_ranks=None,
            last_active_ranks=None,
            active_ranks_cpu=None,
            effective_ep_size=4,
            pending_ep_size=8,
            scale_phase="syncing_new_world",
            runtime_instance_id="runtime-1",
            operation_id="grow-1",
            operation_target_ep_size=8,
            operation_expected_joining_allocation_ids=[],
        )
        scheduler = Scheduler.__new__(Scheduler)
        request = ScaleElasticEPReqInput(
            new_ep_size=8,
            operation_id="grow-1",
            runtime_instance_id="runtime-1",
        )

        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=MagicMock(max_ep_size=16),
            ),
        ):
            ElasticEPStateManager.commit_scale()
            ElasticEPStateManager.settle_warmup(served=True)
            ElasticEPStateManager.fail_recovery("rank recovery requires a restart")
            result = scheduler.handle_scale_elastic_ep(request)

        self.assertTrue(result.success)
        self.assertTrue(result.terminal)
        self.assertEqual(result.scale_phase, "serving_expanded")
        self.assertEqual(state.runtime_health, "recovery_unsupported")
        self.assertEqual(state.runtime_error, "rank recovery requires a restart")
        self.assertTrue(state.operation_succeeded)
        self.assertIsNone(state.last_error)


if __name__ == "__main__":
    unittest.main()
