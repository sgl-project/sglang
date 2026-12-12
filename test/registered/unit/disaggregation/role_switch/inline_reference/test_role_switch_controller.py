"""Transitional inline parity suite; not evidence of runtime support."""

import argparse
import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sglang.srt.disaggregation.role_switch.local.io import (
    PdRoleSwitchReqInput,
    PdRoleSwitchReqOutput,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_control import (
    scheduler_status,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_controller import (
    RoleSwitchController,
    RoleSwitchControllerConfig,
    choose_target,
    fence_local_dispatch,
    parse_controller_config,
)
from sglang.srt.runtime_context import (
    reset_context,
    restore_context,
    snapshot_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def status(**changes):
    values = dict(
        role="prefill",
        ready_carry_count=0,
        oldest_ready_age_s=0,
        prefill_capacity_blocked=False,
        safe_to_switch=True,
        unhealthy=False,
        role_dwell_s=10,
        decode_idle_for_s=10,
    )
    values.update(changes)
    return values


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = RoleSwitchControllerConfig(decode_cuda_graph_memory_gb=2)

    def test_default_off(self):
        sa = ServerArgs(model_path="dummy")
        self.assertFalse(sa.pd_role_switch_local)
        self.assertIsNone(sa.pd_role_switch_controller_config)

    def test_single_request_wait_limit(self):
        self.assertIsNone(choose_target(status(ready_carry_count=1), self.cfg))
        self.assertEqual(
            choose_target(
                status(ready_carry_count=1, oldest_ready_age_s=1.0), self.cfg
            ),
            "decode",
        )

    def test_full_batch_and_capacity(self):
        for changes in (
            dict(ready_carry_count=4, queues={}),
            dict(ready_carry_count=1, prefill_capacity_blocked=True),
        ):
            self.assertEqual(choose_target(status(**changes), self.cfg), "decode")

    def test_never_empty_flip_or_preempt_decode(self):
        self.assertIsNone(
            choose_target(status(prefill_capacity_blocked=True), self.cfg)
        )
        self.assertIsNone(
            choose_target(status(role="decode", safe_to_switch=False), self.cfg)
        )
        self.assertEqual(choose_target(status(role="decode"), self.cfg), "prefill")
        self.assertIsNone(
            choose_target(status(role="decode", unhealthy=True), self.cfg)
        )

    def test_config_validation(self):
        for raw in (
            {},
            [],
            {"decode_cuda_graph_memory_gb": -1},
            {"decode_cuda_graph_memory_gb": True},
            {"decode_cuda_graph_memory_gb": float("nan")},
            {"decode_cuda_graph_memory_gb": 2, "poll_interval_s": 0},
            {"decode_cuda_graph_memory_gb": 2, "target_carry_count": True},
            {"decode_cuda_graph_memory_gb": 2, "unknown": 1},
        ):
            with self.subTest(raw=raw), self.assertRaises(argparse.ArgumentTypeError):
                parse_controller_config(raw)
        self.assertEqual(
            parse_controller_config('{"decode_cuda_graph_memory_gb":2}'), self.cfg
        )

    def test_flag_publication_snapshot_reset(self):
        from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
            local_role_switch_enabled,
        )
        from sglang.srt.runtime_context import get_context

        saved = snapshot_context()
        try:
            get_context().set_server_args(
                ServerArgs(model_path="dummy", pd_role_switch_local=True)
            )
            self.assertTrue(local_role_switch_enabled())
            local = snapshot_context()
            reset_context()
            self.assertFalse(local_role_switch_enabled())
            restore_context(local)
            self.assertTrue(local_role_switch_enabled())
        finally:
            restore_context(saved)

    def test_import_does_not_patch_receiver_or_ipc(self):
        import importlib

        from sglang.srt.disaggregation.role_switch.local import (
            role_switch_dp_distribute,
        )
        from sglang.srt.managers.scheduler_components.ipc_channels import (
            SchedulerIpcChannels,
        )
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )

        create, pull = (
            SchedulerIpcChannels.create.__func__,
            SchedulerRequestReceiver._pull_raw_reqs,
        )
        importlib.reload(role_switch_dp_distribute)
        self.assertIs(create, SchedulerIpcChannels.create.__func__)
        self.assertIs(pull, SchedulerRequestReceiver._pull_raw_reqs)

    def test_status_is_local_read_only_without_collectives(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        scheduler = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.DECODE,
            disagg_carry_queue=[],
            pending_prefill_queue=[],
            page_size=256,
            is_fully_idle=lambda **kwargs: False,
            request_lists=lambda: {},
        )
        group = SimpleNamespace(world_size=4, cpu_group=object())

        with (
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_rank=0, tp_group=group),
            ),
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_pending.can_suspend",
                return_value=True,
            ),
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_pending.snapshot",
                return_value={},
            ),
            patch(
                "torch.distributed.all_gather_object",
                side_effect=AssertionError("collective"),
            ),
            patch(
                "torch.distributed.all_reduce", side_effect=AssertionError("collective")
            ),
        ):
            observed = scheduler_status(scheduler)
        self.assertFalse(hasattr(scheduler, "_pd_prefill_quiesced"))
        self.assertEqual(observed["rank"], 0)
        self.assertIsNone(choose_target(observed, self.cfg))

    def test_dwell_and_idle_hysteresis(self):
        self.assertIsNone(
            choose_target(status(ready_carry_count=4, role_dwell_s=0), self.cfg)
        )
        self.assertEqual(
            choose_target(
                status(
                    ready_carry_count=1, role_dwell_s=0, prefill_capacity_blocked=True
                ),
                self.cfg,
            ),
            "decode",
        )
        self.assertIsNone(
            choose_target(status(role="decode", role_dwell_s=0), self.cfg)
        )
        self.assertIsNone(
            choose_target(status(role="decode", decode_idle_for_s=0.1), self.cfg)
        )


class OrchestrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.controller = RoleSwitchController(
            SimpleNamespace(),
            RoleSwitchControllerConfig(
                2,
                poll_interval_s=0.001,
                quiesce_timeout_s=0.05,
                observe_timeout_s=0.02,
                control_timeout_s=0.02,
            ),
        )
        self.controller.observe = AsyncMock(return_value=status(ready_carry_count=4))
        self.controller.control = AsyncMock(side_effect=self.control)
        self.invoke = AsyncMock(
            return_value=PdRoleSwitchReqOutput(
                success=True,
                old_role="prefill",
                new_role="decode",
                safe_to_restore=True,
            )
        )
        self.req = PdRoleSwitchReqInput(new_role="decode")

    async def control(self, operation, lease, expires):
        self.controller.observe.return_value["ranks"] = [
            {
                "quiesce_lease": lease if operation == "prepare" else "",
                "control_id": "id",
            }
            for _ in range(4)
        ]
        return "id"

    async def test_success_quiesces_and_releases(self):
        result = await self.controller.switch(self.invoke, self.req, None)
        self.assertTrue(result.success)
        self.assertEqual(self.controller.switch_count, 1)
        self.assertEqual(
            [call.args[0] for call in self.controller.control.call_args_list],
            ["prepare", "abort"],
        )
        self.assertEqual(self.controller.epoch, 1)
        self.assertFalse(self.controller.dispatch_lock.locked())

    async def test_quiescence_timeout_does_not_cancel_waiting_work(self):
        self.controller.observe.return_value = status(safe_to_switch=False)
        result = await self.controller.switch(self.invoke, self.req, None)
        self.assertFalse(result.success)
        self.assertTrue(result.safe_to_restore)
        self.invoke.assert_not_called()
        self.assertFalse(self.controller.unhealthy)

    async def test_preflight_failure_is_retryable(self):
        self.invoke.return_value = PdRoleSwitchReqOutput(
            message="no graph headroom", safe_to_restore=True
        )
        await self.controller.switch(self.invoke, self.req, None)
        self.assertFalse(self.controller.unhealthy)
        self.assertEqual(self.controller.last_error, "no graph headroom")
        self.assertGreater(self.controller.retry_at, time.monotonic())
        self.req.expected_old_role = "prefill"
        await self.controller.switch(self.invoke, self.req, None)
        self.assertEqual(self.invoke.await_count, 1)

    async def test_destructive_failure_stops_dispatch_and_future_switches(self):
        self.invoke.return_value = PdRoleSwitchReqOutput(
            message="rebuild failed", safe_to_restore=False
        )
        await self.controller.switch(self.invoke, self.req, None)
        self.assertTrue(self.controller.unhealthy)
        self.assertEqual(self.controller.state, "unhealthy")
        await self.controller.switch(self.invoke, self.req, None)
        self.assertEqual(self.invoke.await_count, 1)
        self.assertEqual(self.controller.control.await_count, 1)

    async def test_lost_destructive_rpc_is_unhealthy(self):
        self.invoke.side_effect = RuntimeError("lost reply")
        with self.assertRaisesRegex(RuntimeError, "lost reply"):
            await self.controller.switch(self.invoke, self.req, None)
        self.assertTrue(self.controller.unhealthy)

    async def test_stale_automatic_decision_after_manual_switch(self):
        self.req.expected_old_role = "prefill"
        self.controller.observe.return_value = status(role="decode")
        result = await self.controller.switch(self.invoke, self.req, None)
        self.assertTrue(result.safe_to_restore)
        self.invoke.assert_not_called()

    async def test_manual_and_automatic_switches_serialize(self):
        active = 0

        async def invoke(*args):
            nonlocal active
            active += 1
            self.assertEqual(active, 1)
            await asyncio.sleep(0.002)
            active -= 1
            return PdRoleSwitchReqOutput(success=True, safe_to_restore=True)

        await asyncio.gather(
            *(self.controller.switch(invoke, self.req, None) for _ in range(3))
        )

    async def test_generation_dispatch_fenced_but_not_request_lifetime(self):
        manager = SimpleNamespace(role_switch_controller=self.controller)
        sent = asyncio.Event()

        @fence_local_dispatch
        async def send(self):
            sent.set()

        with patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.get_disagg",
            return_value=SimpleNamespace(pd_role_switch_local=True),
        ):
            async with self.controller.dispatch_lock:
                task = asyncio.create_task(send(manager))
                await asyncio.sleep(0)
                self.assertFalse(sent.is_set())
            await task
            self.assertTrue(sent.is_set())
            self.controller.unhealthy = True
            with self.assertRaises(RuntimeError):
                await send(manager)

    async def test_disabled_dispatch_is_untouched(self):
        @fence_local_dispatch
        async def send(self):
            return 7

        with patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.get_disagg",
            return_value=SimpleNamespace(pd_role_switch_local=False),
        ):
            self.assertEqual(await send(object()), 7)


if __name__ == "__main__":
    unittest.main()
