"""Transitional inline parity suite; not evidence of runtime support."""

import asyncio
import os
import tempfile
import time
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import zmq

from sglang.srt.disaggregation.role_switch.local import role_switch_control as control
from sglang.srt.disaggregation.role_switch.local.io import (
    IPC_TYPES,
    PdRoleSwitchControlOutput,
    PdRoleSwitchControlReq,
    PdRoleSwitchLocalAbortOutput,
    PdRoleSwitchReqInput,
    PdRoleSwitchReqOutput,
    PdRoleSwitchSnapshotOutput,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_controller import (
    RoleSwitchController,
    RoleSwitchControllerConfig,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    hook_custom_types,
    msgpack_decode,
    msgpack_encode,
    sock_recv,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_activation = None


def setUpModule():
    """CI runs this file directly, where pytest's conftest does not load."""
    global _activation
    from unittest.mock import patch

    from sglang.srt.disaggregation.role_switch import bootstrap

    bootstrap.install()
    if _activation is None:
        _activation = patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.local_role_switch_enabled",
            return_value=True,
        )
        _activation.start()


def tearDownModule():
    global _activation
    if _activation is not None:
        _activation.stop()
        _activation = None


setup_module = setUpModule
teardown_module = tearDownModule

hook_custom_types(*IPC_TYPES)


def snapshot(rank, **changes):
    state = dict(
        wire_version="1",
        rank=rank,
        role="prefill",
        epoch=0,
        sequence=1,
        published_at=time.monotonic(),
        safe_to_switch=True,
        ready_carry_count=4,
        oldest_ready_age_s=10,
        prefill_capacity_blocked=False,
        unhealthy=False,
        quiesce_lease="",
        control_id="",
    )
    state.update(changes)
    return PdRoleSwitchSnapshotOutput(state=state)


class LeaseTests(unittest.TestCase):
    def test_prepare_refusal_explicitly_distinguishes_safe_lease_conflict(self):
        self.assertTrue(self.rpc().success)
        self.assertTrue(self.rpc(lease="other").safe_to_restore)
        self.scheduler._pd_role_switch_unhealthy = True
        reply = self.rpc(lease="other")
        self.assertFalse(reply.success)
        self.assertFalse(reply.safe_to_restore)

    def setUp(self):
        self.scheduler = SimpleNamespace(
            _pd_prefill_quiesced=False, _pd_quiesce_lease=""
        )
        self.enabled = patch.object(
            control, "local_role_switch_enabled", return_value=True
        )
        self.publisher = patch.object(control, "publish_local_snapshot")
        self.enabled.start()
        self.publisher.start()
        self.addCleanup(self.enabled.stop)
        self.addCleanup(self.publisher.stop)

    def rpc(self, operation="prepare", lease="a", expires=None):
        return control.handle_local_control(
            self.scheduler,
            PdRoleSwitchControlReq(
                control_id="id",
                operation=operation,
                lease_id=lease,
                expires_at=time.monotonic() + 10 if expires is None else expires,
            ),
        )

    def test_ttl_restores_admission_without_tokenizer(self):
        expiry = time.monotonic() + 10
        self.assertTrue(self.rpc(expires=expiry).success)
        self.assertTrue(control.prefill_quiesced(self.scheduler, expiry - 1))
        self.assertFalse(control.prefill_quiesced(self.scheduler, expiry))
        self.assertEqual(self.scheduler._pd_quiesce_lease, "")

    def test_expired_nonfinite_empty_and_conflicting_prepares(self):
        for expires in (0, float("nan"), float("inf")):
            self.assertFalse(self.rpc(expires=expires).success)
        self.assertFalse(self.rpc(lease="").success)
        self.assertTrue(self.rpc().success)
        self.assertFalse(self.rpc(lease="b").success)
        self.rpc("abort", "b")
        self.assertTrue(control.prefill_quiesced(self.scheduler))
        self.rpc("abort")
        self.assertFalse(control.prefill_quiesced(self.scheduler))

    def test_delayed_prepare_cannot_resurrect_aborted_lease(self):
        expiry = time.monotonic() + 10
        self.rpc("abort", expires=expiry)
        self.assertFalse(self.rpc(expires=expiry).success)
        self.assertFalse(control.prefill_quiesced(self.scheduler))
        self.assertTrue(self.rpc(lease="next").success)

    def test_disabled_control_does_not_mutate(self):
        with patch.object(control, "local_role_switch_enabled", return_value=False):
            self.assertFalse(self.rpc().success)
        self.assertFalse(control.prefill_quiesced(self.scheduler))

    def test_new_messages_round_trip(self):
        for message in (
            snapshot(0),
            PdRoleSwitchControlReq(
                control_id="a", lease_id="b", operation="prepare", expires_at=10
            ),
            PdRoleSwitchControlOutput(control_id="a", success=True),
            PdRoleSwitchLocalAbortOutput(aborts=[AbortReq(rid="a")]),
        ):
            self.assertEqual(msgpack_decode(msgpack_encode(message)), message)


class PublisherTests(unittest.TestCase):
    def test_lost_receiver_ownership_never_silently_drops_abort_or_changes_collective(
        self,
    ):
        from sglang.srt.disaggregation.role_switch.local import scheduler_hooks

        receiver = object()
        original = MagicMock()
        with (
            patch.dict(scheduler_hooks._receivers, {}, clear=True),
            patch.object(
                scheduler_hooks,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=True),
            ),
            self.assertRaisesRegex(RuntimeError, "ownership lost"),
        ):
            scheduler_hooks.broadcast(original, receiver, [], [AbortReq(rid="owned")])
        original.assert_not_called()

    def test_broken_fields_send_unsafe_diagnostic_without_unwinding_inputs(self):
        from sglang.srt.disaggregation.role_switch.local import scheduler_hooks

        s = SimpleNamespace(
            disaggregation_mode=SimpleNamespace(value="prefill"),
            _pd_snapshot_socket=object(),
            _pd_outgoing_aborts=[],
            _pd_snapshot_seq=0,
        )  # request_lists intentionally missing: this must not unwind inputs.
        with (
            patch.object(control, "local_role_switch_enabled", return_value=True),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
            patch("sglang.srt.managers.io_struct.sock_send") as send,
        ):
            self.assertEqual(
                scheduler_hooks.inputs(lambda *args: "processed", s, []), "processed"
            )
            state = send.call_args.args[1].state
            self.assertTrue(state["unhealthy"])
            self.assertFalse(state["safe_to_switch"])
            self.assertTrue(s._pd_role_switch_unhealthy)

    def test_closed_socket_preserves_aborts_and_cleanup_publish_is_noop(self):
        from sglang.srt.disaggregation.role_switch.local import role_switch_resources

        context = zmq.Context()
        socket = context.socket(zmq.PUSH)
        socket.close(linger=0)
        s = SimpleNamespace(
            _pd_snapshot_socket=socket,
            _pd_snapshot_context=context,
            _pd_outgoing_aborts=[AbortReq(rid="owned")],
            disaggregation_mode=SimpleNamespace(value="prefill"),
        )
        with patch.object(control, "local_role_switch_enabled", return_value=True):
            control.publish_local_snapshot(s)
            self.assertEqual(len(s._pd_outgoing_aborts), 1)
            self.assertTrue(s._pd_role_switch_unhealthy)
            role_switch_resources.cleanup_resources(s)
            with patch.object(control, "_publish_local_snapshot") as publish:
                control.publish_local_snapshot(s, force=True)
                publish.assert_not_called()

    def test_queue_edges_and_drain_eligibility_bypass_throttle_and_retry_drop(self):
        queue = []
        s = SimpleNamespace(
            disaggregation_mode=SimpleNamespace(value="prefill"),
            disagg_carry_queue=[],
            request_lists=lambda: {"waiting": queue},
            is_fully_idle=lambda **kwargs: True,
            _pd_snapshot_socket=object(),
            _pd_snapshot_seq=0,
            _pd_outgoing_aborts=[],
        )
        with (
            patch.object(control, "local_role_switch_enabled", return_value=True),
            patch.object(control, "scheduler_status", return_value={}),
            patch("sglang.srt.managers.io_struct.sock_send") as send,
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_pending.can_suspend",
                return_value=False,
            ) as eligible,
        ):
            control.publish_local_snapshot(s)
            control.publish_local_snapshot(s)
            self.assertEqual(send.call_count, 1)
            queue.append(object())
            control.publish_local_snapshot(s)
            self.assertEqual(send.call_count, 2)
            s._pd_prefill_quiesced = True
            s._pd_quiesce_expires_at = time.monotonic() + 30
            s._pd_quiesce_lease = "lease"
            control.publish_local_snapshot(s)
            self.assertEqual(send.call_count, 3)
            eligible.return_value = True
            send.side_effect = zmq.Again
            control.publish_local_snapshot(s)
            send.side_effect = None
            control.publish_local_snapshot(s)
            self.assertEqual(send.call_count, 5)
            control.publish_local_snapshot(s)
            self.assertEqual(send.call_count, 5)

    def test_scheduler_constructs_frozen_receiver_with_abort_callback(self):
        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()
        from sglang.srt.managers.scheduler import Scheduler

        s = SimpleNamespace(
            uocr_runtime=None,
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            model_config=SimpleNamespace(is_multimodal=False),
            max_recv_per_poll=8,
            request_retirer=None,
            last_batch=None,
            scripted_scheduler_hook=None,
            scheduler_stage_metrics=None,
            _pd_outgoing_aborts=[],
        )
        Scheduler.init_request_receiver(s)
        abort = AbortReq(rid="owner")
        from sglang.srt.disaggregation.role_switch.local import scheduler_hooks

        with (
            patch.object(
                scheduler_hooks,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=True),
            ),
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_dp_distribute.broadcast_local_decode",
                return_value=[],
            ),
        ):
            s.request_receiver._broadcast_reqs_across_ranks([], [abort])
        self.assertEqual(s._pd_outgoing_aborts, [abort])

    def test_real_per_rank_snapshot_ipc_routes(self):
        endpoint = (
            f"ipc://{tempfile.gettempdir()}/pd-snapshot-test-{uuid.uuid4().hex}.sock"
        )
        context = zmq.Context()
        receiver = context.socket(zmq.PULL)
        receiver.bind(endpoint)
        schedulers = []
        try:
            with (
                patch.object(control, "local_role_switch_enabled", return_value=True),
                patch(
                    "sglang.srt.runtime_context.get_context",
                    return_value=SimpleNamespace(
                        server_args=SimpleNamespace(tp_size=4, pp_size=1, ep_size=4)
                    ),
                ),
                patch(
                    "sglang.srt.runtime_context.get_disagg",
                    return_value=SimpleNamespace(pd_role_switch_controller_config=None),
                ),
                patch.object(
                    control,
                    "scheduler_status",
                    side_effect=lambda s: (
                        snapshot(
                            s.rank,
                            sequence=s._pd_snapshot_seq,
                            control_id=s._pd_last_control_id,
                            quiesce_lease=s._pd_quiesce_lease,
                        ).state
                    ),
                ),
            ):
                for rank in range(4):
                    s = SimpleNamespace(
                        rank=rank,
                        disagg_carry_queue=[],
                        disaggregation_mode=SimpleNamespace(value="prefill"),
                        request_lists=lambda: {},
                        is_fully_idle=lambda **kwargs: False,
                    )
                    control.initialize_local_control(
                        s, SimpleNamespace(tokenizer_ipc_name=endpoint)
                    )
                    schedulers.append(s)
                    output = control.handle_local_control(
                        s,
                        PdRoleSwitchControlReq(
                            control_id="prepare-id",
                            lease_id="lease",
                            operation="prepare",
                            expires_at=time.monotonic() + 10,
                        ),
                    )
                    self.assertTrue(output.success)
                ranks = set()
                for _ in range(4):
                    self.assertTrue(receiver.poll(2000))
                    message = sock_recv(receiver)
                    ranks.add(message.state["rank"])
                    self.assertEqual(message.state["control_id"], "prepare-id")
                    self.assertEqual(message.state["quiesce_lease"], "lease")
                self.assertEqual(ranks, {0, 1, 2, 3})
        finally:
            for s in schedulers:
                s._pd_snapshot_socket.close(linger=0)
                s._pd_snapshot_context.term()
            receiver.close(linger=0)
            context.term()
            if os.path.exists(endpoint[6:]):
                os.unlink(endpoint[6:])

    def test_backpressure_buffers_aborts_and_drops_only_snapshots(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        s = SimpleNamespace(
            _pd_snapshot_socket=object(),
            _pd_outgoing_aborts=[],
            _pd_snapshot_seq=0,
            disagg_carry_queue=[],
            disaggregation_mode=DisaggregationMode.DECODE,
            request_lists=lambda: {},
        )
        abort = AbortReq(rid="owned")
        control.queue_local_aborts(s, [abort])
        with (
            patch.object(control, "local_role_switch_enabled", return_value=True),
            patch.object(control, "scheduler_status", return_value={}),
            patch(
                "sglang.srt.managers.io_struct.sock_send", side_effect=zmq.Again
            ) as send,
        ):
            control.publish_local_snapshot(s, force=True)
            self.assertEqual(s._pd_outgoing_aborts, [abort])
            self.assertEqual(send.call_args.kwargs["flags"], zmq.NOBLOCK)
            send.side_effect = [None, zmq.Again]
            control.publish_local_snapshot(s, force=True)
            self.assertEqual(s._pd_outgoing_aborts, [])

    def test_local_fanout_stays_one_when_dp_width_changes(self):
        from sglang.srt.managers import tokenizer_control_mixin as mixin

        manager = mixin.TokenizerControlMixin()
        manager._dispatch_to_scheduler = MagicMock()
        manager._result_dispatcher = MagicMock()
        parallel = SimpleNamespace(num_dp_ranks=1)
        with (
            patch.object(
                mixin,
                "get_disagg",
                return_value=SimpleNamespace(pd_role_switch_local=True),
            ),
            patch.object(mixin, "get_parallel", return_value=parallel),
        ):
            manager.init_communicators()
            parallel.num_dp_ranks = 4
            manager.update_control_communicator_fan_out(4)
            self.assertEqual(manager.get_internal_state_communicator._fan_out, 1)
            for name, *_ in mixin._COMMUNICATOR_SPECS:
                self.assertEqual(getattr(manager, f"{name}_communicator")._fan_out, 1)

    def test_owner_abort_forwarding_is_not_generation_fenced(self):
        manager = SimpleNamespace(_dispatch_to_scheduler=MagicMock())
        abort = AbortReq(rid="owned")
        from sglang.srt.disaggregation.role_switch.local.tokenizer_hooks import aborts

        aborts(manager, PdRoleSwitchLocalAbortOutput(aborts=[abort]))
        manager._dispatch_to_scheduler.assert_called_once_with(abort)


class SnapshotControllerTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_waits_beyond_runtime_bound_then_runtime_holds_role(
        self,
    ):
        from dataclasses import replace

        self.c.config = replace(self.c.config, startup_timeout_s=0.4)
        self.c.policy.choose_target = lambda *args: None
        task = asyncio.create_task(self.c.run())
        try:
            await asyncio.sleep(0.05)  # > observe_timeout_s, < startup grace
            self.assertFalse(self.c.unhealthy)
            self.assertEqual(self.c.state, "starting")
            self.assertFalse(self.c.dispatch_lock.locked())
            self.publish(ready_carry_count=0)
            await asyncio.sleep(0.005)
            self.assertEqual(self.c.state, "running")
            self.c.snapshots.clear()
            self.c.snapshot_event.set()
            await asyncio.sleep(0.09)  # several runtime observe windows
            self.assertFalse(self.c.unhealthy)
            self.assertEqual(self.c.state, "running")
            self.assertEqual(self.c.switch_count, 0)
            self.assertFalse(self.sent)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_startup_missing_rank_remains_bounded(self):
        from dataclasses import replace

        self.c.config = replace(self.c.config, startup_timeout_s=0.025)
        for rank in range(3):
            self.c.handle_snapshot(snapshot(rank))
        await asyncio.wait_for(self.c.run(), 0.2)
        self.assertTrue(self.c.unhealthy)
        self.assertFalse(self.sent)

    async def test_invalid_startup_frame_does_not_wait_for_startup_grace(self):
        task = asyncio.create_task(self.c.run())
        await asyncio.sleep(0)
        self.c.handle_snapshot(snapshot(0, sequence=-1))
        await asyncio.wait_for(task, 0.2)
        self.assertTrue(self.c.unhealthy)
        self.assertFalse(self.sent)

    async def test_explicit_prepare_rejection_retries_only_after_all_rank_release(self):
        def dispatch(req):
            if req.operation == "prepare":
                self.sent.append(req)
                self.c.handle_control_reply(
                    SimpleNamespace(
                        control_id=req.control_id,
                        success=False,
                        message="another quiescence lease is active",
                        safe_to_restore=True,
                    )
                )
                # Some ranks could have applied prepare despite rank-zero refusal.
                self.publish(quiesce_lease=req.lease_id, control_id=req.control_id)
            else:
                self.dispatch(req)

        self.c.manager._dispatch_to_scheduler = dispatch
        self.publish()
        invoke = AsyncMock()
        result = await self.c.switch(
            invoke, PdRoleSwitchReqInput(new_role="decode"), None
        )
        self.assertTrue(result.safe_to_restore)
        self.assertFalse(self.c.unhealthy)
        self.assertEqual(self.c.failure_count, 1)
        self.assertGreater(self.c.retry_at, time.monotonic())
        invoke.assert_not_called()
        self.assertEqual([r.operation for r in self.sent], ["prepare", "abort"])
        self.c.manager._dispatch_to_scheduler = self.dispatch
        result = await self.c.switch(
            self.invoke, PdRoleSwitchReqInput(new_role="decode"), None
        )
        self.assertTrue(result.success)

    async def test_prepare_rejection_with_missing_release_or_unsafe_ack_is_fatal(self):
        for safe in (True, False):
            with self.subTest(safe=safe):
                self.c.unhealthy = False
                self.c.last_error = None
                self.publish()

                def dispatch(req):
                    self.sent.append(req)
                    self.c.handle_control_reply(
                        SimpleNamespace(
                            control_id=req.control_id,
                            success=req.operation == "abort",
                            message="refused",
                            safe_to_restore=safe,
                        )
                    )

                self.c.manager._dispatch_to_scheduler = dispatch
                invoke = AsyncMock()
                if safe:
                    result = await self.c.switch(
                        invoke, PdRoleSwitchReqInput(new_role="decode"), None
                    )
                    self.assertFalse(result.safe_to_restore)
                else:
                    with self.assertRaisesRegex(RuntimeError, "refused"):
                        await self.c.switch(
                            invoke, PdRoleSwitchReqInput(new_role="decode"), None
                        )
                self.assertTrue(self.c.unhealthy)
                invoke.assert_not_called()

    async def test_unhealthy_cached_status_never_prepares_or_invokes(self):
        self.publish(unhealthy=True)
        invoke = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "unhealthy"):
            await self.c.switch(invoke, PdRoleSwitchReqInput(new_role="decode"), None)
        self.assertFalse(self.sent)
        invoke.assert_not_called()

    async def test_unhealthy_release_cannot_certify_retryable_prepare_refusal(self):
        def dispatch(req):
            if req.operation == "prepare":
                self.sent.append(req)
                self.c.handle_control_reply(
                    SimpleNamespace(
                        control_id=req.control_id,
                        success=False,
                        message="lease conflict",
                        safe_to_restore=True,
                    )
                )
            else:
                self.dispatch(req)
                self.publish(unhealthy=True)

        self.c.manager._dispatch_to_scheduler = dispatch
        self.publish()
        invoke = AsyncMock()
        result = await self.c.switch(
            invoke, PdRoleSwitchReqInput(new_role="decode"), None
        )
        self.assertFalse(result.safe_to_restore)
        self.assertTrue(self.c.unhealthy)
        invoke.assert_not_called()

    async def asyncSetUp(self):
        self.sent = []
        self.c = RoleSwitchController(
            SimpleNamespace(_dispatch_to_scheduler=self.sent.append),
            RoleSwitchControllerConfig(
                0,
                observe_timeout_s=0.025,
                control_timeout_s=0.025,
                quiesce_timeout_s=0.04,
                poll_interval_s=0.001,
                min_role_dwell_s=0,
                decode_idle_grace_s=0,
            ),
        )

    def publish(self, **changes):
        for rank in range(4):
            old = self.c.snapshots.get(rank, {})
            self.c.handle_snapshot(
                snapshot(
                    rank,
                    sequence=old.get("sequence", 0) + 1,
                    role=self.c.role,
                    epoch=self.c.epoch,
                    **changes,
                )
            )

    async def test_all_rank_fresh_epoch_sequence_required(self):
        for rank in range(3):
            self.c.handle_snapshot(snapshot(rank))
        with self.assertRaises(asyncio.TimeoutError):
            await self.c.observe()
        self.c.handle_snapshot(snapshot(3, safe_to_switch=False))
        self.assertFalse((await self.c.observe())["safe_to_switch"])
        self.c.handle_snapshot(snapshot(3, sequence=0, safe_to_switch=True))
        self.assertFalse(self.c.cached_status()["safe_to_switch"])
        self.c.snapshots[3]["published_at"] -= 100
        self.assertIsNone(self.c.cached_status())
        self.publish()
        self.c.epoch += 1
        self.assertIsNone(self.c.cached_status())

    async def test_missing_snapshot_releases_ingress_and_stops_controller(self):
        invoke = AsyncMock()
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(
                self.c.switch(invoke, PdRoleSwitchReqInput(new_role="decode"), None),
                0.3,
            )
        self.assertTrue(self.c.unhealthy)
        self.assertFalse(self.c.dispatch_lock.locked())
        self.assertFalse(self.c.control_lock.locked())
        invoke.assert_not_called()

    async def test_late_control_reply_cannot_complete_next_rpc(self):
        with self.assertRaises(asyncio.TimeoutError):
            await self.c.control("prepare", "lease", time.monotonic() + 1)
        old_id = self.sent[-1].control_id
        task = asyncio.create_task(
            self.c.control("abort", "lease", time.monotonic() + 1)
        )
        await asyncio.sleep(0.005)
        self.c.handle_control_reply(
            PdRoleSwitchControlOutput(control_id=old_id, success=True)
        )
        self.assertFalse(task.done())
        self.c.handle_control_reply(
            PdRoleSwitchControlOutput(control_id=self.sent[-1].control_id, success=True)
        )
        await task
        self.assertEqual(self.c.control_waiters, {})

    async def test_stalled_prepare_and_abort_are_bounded(self):
        self.publish()
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(
                self.c.switch(
                    AsyncMock(), PdRoleSwitchReqInput(new_role="decode"), None
                ),
                0.3,
            )
        self.assertEqual([req.operation for req in self.sent], ["prepare", "abort"])
        self.assertTrue(self.c.unhealthy)
        self.assertIn("release", self.c.last_error)
        self.assertFalse(self.c.dispatch_lock.locked())

    def dispatch(self, req):
        self.sent.append(req)
        self.c.handle_control_reply(
            PdRoleSwitchControlOutput(control_id=req.control_id, success=True)
        )
        self.publish(
            quiesce_lease=req.lease_id if req.operation == "prepare" else "",
            control_id=req.control_id,
        )

    async def invoke(self, manager, req, request):
        # Model the scheduler's per-rank epoch update; no external controller.
        old = self.c.role
        for rank in range(4):
            self.c.handle_snapshot(
                snapshot(
                    rank,
                    role=req.new_role,
                    epoch=self.c.epoch + 1,
                    quiesce_lease=self.sent[-1].lease_id,
                )
            )
        return PdRoleSwitchReqOutput(success=True, old_role=old, new_role=req.new_role)

    async def test_p_d_p_correlated_rank_zero_reply_and_all_rank_snapshots(self):
        self.c.manager._dispatch_to_scheduler = self.dispatch
        self.publish()
        for role in ("decode", "prefill"):
            result = await self.c.switch(
                self.invoke, PdRoleSwitchReqInput(new_role=role), None
            )
            self.assertTrue(result.success)
            self.assertEqual(self.c.role, role)
        self.assertEqual(self.c.epoch, 2)
        self.assertEqual([req.operation for req in self.sent], ["prepare", "abort"] * 2)
        self.assertFalse(self.c.unhealthy)

    async def test_drain_wakes_on_last_rank_not_poll_interval_or_wrong_lease(self):
        from dataclasses import replace

        self.c.config = replace(
            self.c.config, poll_interval_s=1, observe_timeout_s=1, quiesce_timeout_s=1
        )
        prepared = asyncio.Event()

        def dispatch(req):
            self.dispatch(req)
            if req.operation == "prepare":
                self.publish(safe_to_switch=False)
                prepared.set()

        self.c.manager._dispatch_to_scheduler = dispatch
        self.publish()
        invoke = AsyncMock(side_effect=self.invoke)
        task = asyncio.create_task(
            self.c.switch(invoke, PdRoleSwitchReqInput(new_role="decode"), None)
        )
        await prepared.wait()
        await asyncio.sleep(0)
        lease = self.sent[-1].lease_id
        self.publish(safe_to_switch=True, quiesce_lease="wrong")
        await asyncio.sleep(0)
        invoke.assert_not_called()
        for rank in range(3):
            self.c.handle_snapshot(
                snapshot(
                    rank,
                    sequence=self.c.snapshots[rank]["sequence"] + 1,
                    quiesce_lease=lease,
                )
            )
        await asyncio.sleep(0)
        invoke.assert_not_called()
        self.c.handle_snapshot(
            snapshot(
                3, sequence=self.c.snapshots[3]["sequence"] + 1, quiesce_lease=lease
            )
        )
        result = await asyncio.wait_for(task, 0.2)
        self.assertTrue(result.success)
        self.assertFalse(self.c.unhealthy)

    async def test_busy_drain_deadline_is_retryable_with_valid_snapshots(self):
        def dispatch(req):
            self.dispatch(req)
            if req.operation == "prepare":
                self.publish(safe_to_switch=False)

        self.c.manager._dispatch_to_scheduler = dispatch
        self.publish()
        invoke = AsyncMock()
        result = await self.c.switch(
            invoke, PdRoleSwitchReqInput(new_role="decode"), None
        )
        self.assertTrue(result.safe_to_restore)
        self.assertFalse(self.c.unhealthy)
        invoke.assert_not_called()
        self.assertEqual([req.operation for req in self.sent], ["prepare", "abort"])

    async def test_release_ack_without_released_snapshots_is_unhealthy(self):
        def dispatch(req):
            self.dispatch(req)
            if req.operation == "abort":
                self.publish(quiesce_lease=req.lease_id)

        self.c.manager._dispatch_to_scheduler = dispatch
        self.publish()
        result = await asyncio.wait_for(
            self.c.switch(self.invoke, PdRoleSwitchReqInput(new_role="decode"), None),
            0.3,
        )
        self.assertTrue(result.success)
        self.assertTrue(self.c.unhealthy)
        self.assertFalse(self.c.dispatch_lock.locked())

    async def test_empty_lease_without_abort_id_does_not_confirm_release(self):
        def dispatch(req):
            self.dispatch(req)
            if req.operation == "abort":
                # Empty lease alone could be an observation from before prepare.
                self.publish(quiesce_lease="", control_id="old-id")

        self.c.manager._dispatch_to_scheduler = dispatch
        self.publish()
        await self.c.switch(self.invoke, PdRoleSwitchReqInput(new_role="decode"), None)
        self.assertTrue(self.c.unhealthy)
        self.assertFalse(self.c.dispatch_lock.locked())

    async def test_idle_clock_resets_on_busy_or_missing_snapshot(self):
        self.c.role = "decode"
        self.publish()
        self.c.cached_status()
        self.assertIsNotNone(self.c.decode_idle_since)
        self.publish(safe_to_switch=False)
        self.assertIsNone(self.c.decode_idle_since)
        self.publish()
        self.c.cached_status()
        self.c.snapshots.pop(3)
        self.c.cached_status()
        self.assertIsNone(self.c.decode_idle_since)

    async def test_retry_exponential_capped_and_reset_by_success(self):
        failure = PdRoleSwitchReqOutput(message="headroom", safe_to_restore=True)
        for n in range(10):
            now = time.monotonic()
            self.c.note_result(failure)
            self.assertAlmostEqual(
                self.c.retry_at - now, min(30, 0.5 * 2**n), delta=0.01
            )
        self.c.note_result(PdRoleSwitchReqOutput(success=True))
        self.assertEqual(self.c.retry_at, 0)
        self.assertEqual(self.c.failure_count, 0)


if __name__ == "__main__":
    unittest.main()
