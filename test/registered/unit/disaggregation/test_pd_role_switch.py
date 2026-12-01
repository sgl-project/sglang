import concurrent.futures
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

from sglang.srt import runtime_context as rc  # noqa: E402
from sglang.srt.disaggregation import role_switch  # noqa: E402
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    PdRoleSwitchReqInput,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.prefill_busy_clock import (  # noqa: E402
    PrefillBusyClock,
)
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=13, suite="base-a-test-cpu")

SECOND_NS = 1_000_000_000


class TestHandlePdRoleSwitch(unittest.TestCase):
    """Cover the control-plane contract of Scheduler.handle_pd_role_switch.

    Only the role-flip *decision* logic is exercised here (no GPU): the heavy
    teardown/rebuild is mocked, so this asserts the guard branches and the
    orchestration order without standing up a model.
    """

    def setUp(self):
        rc.reset_context()

    def tearDown(self):
        rc.reset_context()

    def _scheduler(self, mode, *, enable=True, idle=True):
        s = Scheduler.__new__(Scheduler)
        s.disaggregation_mode = mode
        sa = ServerArgs(
            model_path="dummy",
            disaggregation_mode=mode.value,
            enable_pd_role_switch=enable,
        )
        rc.get_context().set_server_args(sa)
        s.server_args = sa
        s.is_fully_idle = MagicMock(return_value=idle)
        s.request_lists = MagicMock(return_value={})
        teardown_patcher = patch.object(role_switch, "teardown_disaggregation")
        s.teardown_disaggregation = teardown_patcher.start()
        self.addCleanup(teardown_patcher.stop)
        s.init_disaggregation = MagicMock()
        s.gc_freezer = MagicMock()
        s._sync_disaggregation_mode_to_subcomponents = MagicMock()
        s._event_loop_should_restart = False
        s._pd_role_switch_in_progress = False
        s._pd_role_switch_unhealthy = False
        s.tp_worker = MagicMock()
        s.metrics_reporter = SimpleNamespace(prefill_busy_clock=PrefillBusyClock())
        s.total_prefill_busy_us = 0
        return s

    def _staging_scheduler(self, mode, captured=True):
        s = self._scheduler(mode)
        s.device = "cuda"
        s.tp_worker.get_decode_cuda_graph_bs.return_value = [1] if captured else []
        manager = SimpleNamespace(
            supports_role_switch=True,
            enable_staging=True,
            engine=SimpleNamespace(supports_session_refresh=True),
            _staging_unsafe_reason=None,
            check_staging_role_switch_ready=MagicMock(return_value=None),
            staging_size_bytes_for_role=MagicMock(
                side_effect=lambda role, mb: (mb if role == "decode" else 8) * 1024**2
            ),
        )
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=manager)
        s.disagg_decode_prealloc_queue = SimpleNamespace(kv_manager=manager)
        return s, manager

    def test_staging_and_graph_budgets_are_checked_before_teardown(self):
        cases = (
            (
                "combined",
                "prefill",
                "decode",
                512,
                False,
                0.5,
                0.75,
                False,
                "insufficient",
            ),
            ("fits", "prefill", "decode", 512, False, 0.5, 1.0, True, "ready"),
            (
                "captured",
                "prefill",
                "decode",
                512,
                True,
                None,
                0.25,
                False,
                "insufficient",
            ),
            (
                "nan graph",
                "prefill",
                "decode",
                512,
                False,
                float("nan"),
                8.0,
                False,
                "finite",
            ),
            (
                "prefill",
                "decode",
                "prefill",
                None,
                True,
                None,
                0.001,
                False,
                "insufficient",
            ),
            (
                "zero",
                "prefill",
                "decode",
                0,
                True,
                None,
                8.0,
                False,
                "positive integer",
            ),
            (
                "negative",
                "prefill",
                "decode",
                -1,
                True,
                None,
                8.0,
                False,
                "positive integer",
            ),
            (
                "boolean",
                "prefill",
                "decode",
                True,
                True,
                None,
                8.0,
                False,
                "positive integer",
            ),
            (
                "wrong role",
                "decode",
                "prefill",
                512,
                True,
                None,
                8.0,
                False,
                "switching to decode",
            ),
            (
                "same role",
                "decode",
                "decode",
                512,
                True,
                None,
                8.0,
                False,
                "transition",
            ),
        )
        for name, old, new, size, captured, graphs, free, success, message in cases:
            with self.subTest(name=name):
                s, _ = self._staging_scheduler(DisaggregationMode(old), captured)
                with patch.object(
                    role_switch, "get_available_gpu_memory", return_value=free
                ):
                    out = Scheduler.handle_pd_role_switch(
                        s,
                        PdRoleSwitchReqInput(
                            new_role=new,
                            prepare_only=True,
                            decode_staging_buffer_size_mb=size,
                            decode_cuda_graph_memory_gb=graphs,
                        ),
                    )
                self.assertEqual(out.success, success)
                self.assertTrue(out.safe_to_restore)
                self.assertIn(message, out.message)
                self.assertFalse(hasattr(s, "_pd_decode_staging_buffer_size_mb"))
                s.teardown_disaggregation.assert_not_called()
                s.init_disaggregation.assert_not_called()

    def test_staging_capacity_changes_only_on_committed_decode_transition(self):
        s, manager = self._staging_scheduler(DisaggregationMode.PREFILL)
        s.init_disaggregation.side_effect = lambda: setattr(
            s,
            "disaggregation_mode",
            DisaggregationMode(rc.get_disagg().disaggregation_mode),
        )
        with patch.object(role_switch, "get_available_gpu_memory", return_value=8.0):
            for role, size, prepare, expected in (
                ("decode", 512, True, None),
                ("decode", 512, False, 512),
                ("prefill", None, False, 512),
                ("decode", 256, True, 512),
                ("decode", None, False, 512),
                ("prefill", None, False, 512),
                ("decode", 256, False, 256),
            ):
                out = Scheduler.handle_pd_role_switch(
                    s,
                    PdRoleSwitchReqInput(
                        new_role=role,
                        prepare_only=prepare,
                        decode_staging_buffer_size_mb=size,
                    ),
                )
                self.assertTrue(out.success, out.message)
                self.assertEqual(
                    getattr(s, "_pd_decode_staging_buffer_size_mb", None), expected
                )
                if role == "decode" and not prepare:
                    manager.staging_size_bytes_for_role.assert_called_with(
                        "decode", expected
                    )

    def test_staging_preflight_rejects_busy_or_unsafe_handoff(self):
        s = self._scheduler(DisaggregationMode.DECODE)
        manager = SimpleNamespace(
            supports_role_switch=True,
            enable_staging=True,
            engine=SimpleNamespace(supports_session_refresh=True),
            check_staging_role_switch_ready=MagicMock(),
            _staging_unsafe_reason=None,
        )
        s.disagg_decode_prealloc_queue = SimpleNamespace(kv_manager=manager)
        for reason, unsafe, safe in (
            ("staging allocations are still active", None, True),
            ("staging drain ACK timed out", "staging drain ACK timed out", False),
        ):
            with self.subTest(reason=reason):
                manager.check_staging_role_switch_ready.return_value = reason
                manager._staging_unsafe_reason = unsafe
                out = Scheduler.handle_pd_role_switch(
                    s, PdRoleSwitchReqInput(new_role="prefill", prepare_only=True)
                )
                self.assertFalse(out.success)
                self.assertEqual(out.safe_to_restore, safe)
                self.assertIn(reason, out.message)
                s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_not_idle(self):
        s = self._scheduler(DisaggregationMode.PREFILL, idle=False)
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("not idle", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_while_a_retract_pause_holds_requests(self):
        s = self._scheduler(DisaggregationMode.DECODE)
        # is_fully_idle skips held requests, so it still reports idle.
        held = IndexedReqList(ListKind.PD_HELD)
        move([MagicMock(owner_list=None)], held)
        s.request_lists.return_value = {ListKind.PD_HELD: held}
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="prefill")
        )
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_missing(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.tp_worker.get_decode_cuda_graph_bs.return_value = []
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("decode_cuda_graph_memory_gb is required", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_insufficient(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.tp_worker.get_decode_cuda_graph_bs.return_value = []
        with patch.object(role_switch, "get_available_gpu_memory", return_value=0.5):
            out = Scheduler.handle_pd_role_switch(
                s,
                PdRoleSwitchReqInput(
                    new_role="decode",
                    decode_cuda_graph_memory_gb=1.0,
                ),
            )

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("insufficient decode CUDA graph headroom", out.message)
        s.teardown_disaggregation.assert_not_called()
        self.assertEqual(rc.get_disagg().disaggregation_mode, "prefill")

    def test_flip_keeps_the_published_prefill_busy_time_continuous(self):
        s = self._scheduler(DisaggregationMode.DECODE)
        # Like the real rebuild, re-read the flipped role from the context.
        s.init_disaggregation = MagicMock(
            side_effect=lambda: setattr(
                s,
                "disaggregation_mode",
                DisaggregationMode(rc.get_disagg().disaggregation_mode),
            )
        )
        s.total_prefill_busy_us = 7
        clock = s.metrics_reporter.prefill_busy_clock
        # An hour of decode work runs the clock, which a decode engine does not publish.
        clock.mark_busy(0)
        published = []

        def at(now_s):
            return patch(
                "sglang.srt.managers.scheduler.time.monotonic_ns",
                return_value=now_s * SECOND_NS,
            )

        def flip(new_role):
            out = Scheduler.handle_pd_role_switch(
                s, PdRoleSwitchReqInput(new_role=new_role)
            )
            self.assertTrue(out.success, out.message)

        with at(3600):
            published.append(s._get_total_prefill_busy_us())
            flip("prefill")
            published.append(s._get_total_prefill_busy_us())
        clock.mark_busy(3601 * SECOND_NS)
        with at(3602):
            published.append(s._get_total_prefill_busy_us())
            flip("decode")
            published.append(s._get_total_prefill_busy_us())
        with at(4000):
            published.append(s._get_total_prefill_busy_us())
            flip("prefill")
            published.append(s._get_total_prefill_busy_us())

        self.assertEqual(published, [7, 7, 1_000_007, 1_000_007, 1_000_007, 1_000_007])

    def test_failed_rebuild_keeps_the_published_prefill_busy_time(self):
        s = self._scheduler(DisaggregationMode.DECODE)

        def assign_role_then_fail():
            s.disaggregation_mode = DisaggregationMode(
                rc.get_disagg().disaggregation_mode
            )
            raise RuntimeError("rebuild failed")

        s.init_disaggregation = MagicMock(side_effect=assign_role_then_fail)
        s.total_prefill_busy_us = 7
        # An hour of decode work runs the clock, which a decode engine does not publish.
        s.metrics_reporter.prefill_busy_clock.mark_busy(0)
        with patch(
            "sglang.srt.managers.scheduler.time.monotonic_ns",
            return_value=3600 * SECOND_NS,
        ):
            out = Scheduler.handle_pd_role_switch(
                s, PdRoleSwitchReqInput(new_role="prefill")
            )
            self.assertFalse(out.success)
            self.assertEqual(s._get_total_prefill_busy_us(), 7)

    def test_rejected_when_switch_in_progress(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_in_progress = True
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("in progress", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_unhealthy(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_unhealthy = True
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rebuild_failure_marks_unhealthy_and_notifies(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        # Rebuild of the new role fails after the old role was torn down.
        s.init_disaggregation = MagicMock(side_effect=RuntimeError("boom"))

        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )

        # Fail loud (notify), mark unhealthy, no in-place rollback attempt.
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        self.assertIn("restart", out.message)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertFalse(s._pd_role_switch_in_progress)
        # Teardown + rebuild attempted exactly once (no rollback).
        self.assertEqual(s.teardown_disaggregation.call_count, 1)
        self.assertEqual(s.init_disaggregation.call_count, 1)
        s._sync_disaggregation_mode_to_subcomponents.assert_not_called()
        # A subsequent switch is rejected because the instance is unhealthy.
        out2 = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="prefill")
        )
        self.assertFalse(out2.success)
        self.assertIn("unhealthy", out2.message)

    def test_teardown_failure_marks_unhealthy(self):
        """Teardown, the role flip and rebuild are one atomic step: a failure
        during teardown (not only rebuild) must also mark the instance unhealthy
        and must not proceed to rebuild."""
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.teardown_disaggregation.side_effect = RuntimeError("boom")

        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )

        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        self.assertIn("restart", out.message)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertFalse(s._pd_role_switch_in_progress)
        # Teardown raised, so rebuild is never attempted.
        self.assertEqual(s.teardown_disaggregation.call_count, 1)
        s.init_disaggregation.assert_not_called()
        s._sync_disaggregation_mode_to_subcomponents.assert_not_called()


class TestPdRoleSwitchStartupValidation(unittest.TestCase):
    """--enable-pd-role-switch only rebuilds the small role-specific disagg
    structures on a flip; the per-role buffers of EP / MoE
    all-to-all / pipeline parallelism are sized at startup and not rebuilt, so
    a flip with those on would silently deadlock. The PD arg hook must reject
    the combination up-front instead of failing at flip time."""

    def setUp(self):
        super().setUp()
        # Rust-server mode does not serve /pd_role_switch, and its PD arg hook
        # imports the transfer backend (mori here, not installed in CI) to
        # check its bootstrap server, so pin the mode against an inherited
        # SGLANG_RUST_SERVER=1.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

    def _sa(self, **kw):
        base = dict(
            disaggregation_transfer_backend="mori",
            disaggregation_mode="prefill",
            disaggregation_decode_host_receive_threshold=1.0,
            enable_pd_role_switch=True,
            attn_dp_size=1,
            ep_join_mode=None,
            ep_size=1,
            moe_a2a_backend="none",
            pp_size=1,
            dp_size=1,
            dcp_size=1,
            speculative_algorithm=None,
        )
        base.update(kw)
        # Keep the production defaults for fields read by the shared PD hook.
        return ServerArgs(model_path="dummy", **base)

    def _run(self, sa):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        handle_pd_disaggregation(sa)

    def test_reject_dp_attention_local_control_broadcast(self):
        with self.assertRaisesRegex(ValueError, "local control broadcast"):
            self._run(
                self._sa(
                    tp_size=2,
                    attn_dp_size=2,
                    enable_dp_attention_local_control_broadcast=True,
                )
            )

    def test_reject_expert_parallelism(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(ep_size=8))
        self.assertIn("expert parallelism", str(ctx.exception))

    def test_reject_moe_a2a(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(moe_a2a_backend="mori"))
        self.assertIn("MoE all-to-all", str(ctx.exception))

    def test_reject_pipeline_parallelism(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(pp_size=2))
        self.assertIn("pipeline parallelism", str(ctx.exception))

    def test_reject_decode_context_parallelism(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(dcp_size=2))
        self.assertIn("decode context parallelism", str(ctx.exception))

    def test_reject_speculative_decoding(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(speculative_algorithm="EAGLE"))
        self.assertIn("speculative decoding", str(ctx.exception))


# --- teardown: transfer-worker thread-leak fix + prefix-cache release (radix ON) ---
import threading  # noqa: E402
import time  # noqa: E402

import zmq  # noqa: E402

try:
    from sglang.srt.disaggregation.common.utils import (  # noqa: E402,F811
        FastQueue as _FQ,
    )
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager  # noqa: E402

    _HAS_MOONCAKE = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_MOONCAKE = False

try:
    _HAS_ROLE_SWITCH = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_ROLE_SWITCH = False


@unittest.skipUnless(_HAS_MOONCAKE, "mooncake not importable in this environment")
class TestMooncakeTeardownNoThreadLeak(unittest.TestCase):
    """teardown() must stop+join the transfer workers it started, so a P->D->P
    flip loop does not leak transfer threads per cycle."""

    def test_direct_transfer_does_not_block_staging_role_switch(self):
        m = MooncakeKVManager.__new__(MooncakeKVManager)
        m.disaggregation_mode = DisaggregationMode.DECODE
        m.enable_staging = True
        m._staging_unsafe_reason = None
        m._staging_outstanding = {}
        m._staging_handler = None
        m._staging_ctx = SimpleNamespace(
            room_bootstrap={},
            room_receivers={},
            allocator=SimpleNamespace(
                lock=threading.Lock(), allocations={}, alloc_order=[]
            ),
        )
        receiver = SimpleNamespace(require_staging=False)
        m.register_staging_room_bootstrap(1, [], receiver)
        self.assertIsNone(m.check_staging_role_switch_ready())
        receiver.require_staging = True
        m.register_staging_room_bootstrap(2, [], receiver)
        self.assertIn("rooms", m.check_staging_role_switch_ready())

    def test_teardown_joins_transfer_workers(self):
        m = MooncakeKVManager.__new__(MooncakeKVManager)
        m.disaggregation_mode = DisaggregationMode.PREFILL
        m._stopped = False
        m.enable_trace = False
        m._worker_threads = []
        m.transfer_queues = [_FQ() for _ in range(3)]
        m.executors = [concurrent.futures.ThreadPoolExecutor(1) for _ in range(3)]
        m.server_socket = MagicMock()
        m._zmq_ctx = MagicMock()
        m._socket_lock = threading.Lock()
        m._socket_cache = {}
        m._monitor_cache = {}
        m.transport = MagicMock()
        m.request_status = MagicMock(spec=PPConsensusStore)
        # Built from KVArgs' own annotations: teardown walks several ptr/len
        # pairs, and hardcoding them here goes stale every time one is added.
        from sglang.srt.disaggregation.base.conn import KVArgs

        m.kv_args = SimpleNamespace(**{name: [] for name in KVArgs.__annotations__})
        for i, (q, ex) in enumerate(zip(m.transfer_queues, m.executors)):
            t = threading.Thread(
                target=m.transfer_worker, args=(q, ex, None, i), daemon=True
            )
            t.start()
            m._worker_threads.append(t)
        started = list(m._worker_threads)
        time.sleep(0.05)  # let workers park in FastQueue.get()
        for t in started:
            self.assertTrue(t.is_alive())

        MooncakeKVManager.teardown(m)

        for t in started:
            self.assertFalse(t.is_alive(), "transfer worker survived teardown (leak)")
        self.assertEqual(m._worker_threads, [])
        self.assertEqual(m.transfer_queues, [])
        self.assertEqual(m.executors, [])
        m.request_status.close.assert_called_once_with()

        # Prefill has staging buffers but no decode-side staging handler.
        m.enable_staging = True
        m._staging_unsafe_reason = None
        m._staging_outstanding = {}
        buffer, socket = MagicMock(), MagicMock()
        m._staging_ctx = SimpleNamespace(
            buffers=[buffer], prefetch_sockets={"peer": socket}
        )
        from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport

        m.engine = MagicMock()
        m.transport = MooncakeTransport(engine=m.engine)
        m.kv_args.gpu_id = 0
        m._staging_keys = {}
        m._role_staging_ptrs = []
        m.engine.batch_deregister.return_value = 0
        m._role_switch_enabled = True
        m._register_staging_memory(123, 64)
        device_module = MagicMock()
        order = MagicMock()
        order.attach_mock(buffer._gather_stream.synchronize, "synchronize")
        order.attach_mock(m.engine.batch_deregister, "deregister")
        order.attach_mock(device_module.empty_cache, "empty_cache")
        with (
            patch(
                "sglang.srt.disaggregation.mooncake.conn.get_device",
                return_value=SimpleNamespace(device="cuda"),
            ),
            patch(
                "sglang.srt.disaggregation.mooncake.conn.torch.get_device_module",
                return_value=device_module,
            ),
        ):
            m.teardown()
        self.assertEqual(
            order.mock_calls,
            [call.synchronize(), call.deregister([123]), call.empty_cache()],
        )
        buffer._gather_stream.synchronize.assert_called_once_with()
        socket.close.assert_called_once_with(linger=0)
        m.engine.batch_deregister.assert_called_once_with([123])
        self.assertIsNone(m._staging_ctx)
        self.assertEqual(m._role_staging_ptrs, [])
        self.assertEqual(m._staging_keys, {})
        self.assertEqual(m.transport._registrations, {})

        # A failed deregistration must retain the storage behind the live MR.
        ctx = SimpleNamespace(buffers=[buffer], prefetch_sockets={})
        m._staging_ctx = ctx
        m._register_staging_memory(456, 64)
        m.engine.batch_deregister.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "deregistration failed"):
            m._release_staging_for_role_switch()
        self.assertIs(m._staging_ctx, ctx)
        self.assertEqual(m._role_staging_ptrs, [456])
        self.assertEqual(m.transport._registrations[m._staging_keys[456]], (456, 64))
        m.engine.batch_deregister.side_effect = RuntimeError("deregistration failed")
        with self.assertRaisesRegex(RuntimeError, "deregistration failed"):
            m._release_staging_for_role_switch()
        self.assertIs(m._staging_ctx, ctx)
        self.assertEqual(m.transport._registrations[m._staging_keys[456]], (456, 64))


@unittest.skipUnless(_HAS_MOONCAKE, "mooncake not importable in this environment")
class TestMooncakeBootstrapThreadRobustness(unittest.TestCase):
    """The prefill bootstrap loop moved from a blocking recv_multipart() to a
    500ms poll + _stopped check (so teardown, i.e. a runtime role switch, can
    stop it). That loop runs on every mooncake PD instance, so pin the
    contract with real ZMQ traffic driven through the ABORT -> ABORT_ACK
    path: no message loss while idle or bursting, and prompt exit once
    _stopped is set. Unlike mori, the loop has no try/except around recv: a
    recv error terminates the thread (see test_recv_error_kills_thread).
    """

    class _FlakySocket(zmq.Socket):
        """Real PULL socket whose next recv can be forced to fail once,
        emulating a transient ZMQ error between poll() and recv()."""

        fail_next_recv = False

        def recv_multipart(self, *args, **kwargs):
            if type(self).fail_next_recv:
                type(self).fail_next_recv = False
                raise RuntimeError("transient recv failure")
            return super().recv_multipart(*args, **kwargs)

    def setUp(self):
        self._FlakySocket.fail_next_recv = False
        self._ctx = zmq.Context()
        sock = self._FlakySocket(self._ctx, zmq.PULL)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        m = MooncakeKVManager.__new__(MooncakeKVManager)
        m._stopped = False
        m._worker_threads = []
        m.server_socket = sock
        # The receive path is gated on this flag: role switch must be on for
        # the poll-with-timeout loop these tests exercise.
        m.server_args = SimpleNamespace(enable_pd_role_switch=True)
        # Read by the receive loop; off keeps these tests on the plain ACK path.
        m.enable_deferred_decode_kv_release = False
        # ABORT for an unknown room takes the "ignoring" branch and still
        # ACKs, giving a side-effect-free probe of the receive loop.
        m.request_status = {}
        m._socket_send_locks = {}

        def _connect(endpoint, is_ipv6=False):
            m._socket_send_locks.setdefault(endpoint, threading.Lock())
            return m._connect.return_value

        m._connect = MagicMock(side_effect=_connect)
        self.m = m
        self._push = self._ctx.socket(zmq.PUSH)
        self._push.connect(f"tcp://127.0.0.1:{port}")

    def tearDown(self):
        self.m._stopped = True
        for t in self.m._worker_threads:
            t.join(timeout=3.0)
        self._push.close(linger=0)
        self.m.server_socket.close(linger=0)
        self._ctx.destroy(linger=0)

    def _start(self):
        MooncakeKVManager.start_prefill_thread(self.m)
        (thread,) = self.m._worker_threads
        return thread

    def _send_abort(self, room):
        self._push.send_multipart(
            [b"ABORT", str(room).encode("ascii"), b"127.0.0.1", b"9999"]
        )

    def _wait_acks(self, n, timeout=10.0):
        send = self.m._connect.return_value.send_multipart
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if send.call_count >= n:
                return
            time.sleep(0.02)
        self.fail(f"expected {n} ABORT_ACKs, got {send.call_count}")

    def test_messages_processed_across_idle_poll_timeouts(self):
        self._start()
        self._send_abort(1)
        self._wait_acks(1)
        # Idle past a full poll timeout, then traffic must still flow: the
        # empty-poll -> continue path must not disturb the socket.
        time.sleep(0.8)
        self._send_abort(2)
        self._wait_acks(2)

    def test_no_message_loss_under_burst(self):
        self._start()
        n = 200
        for i in range(n):
            self._send_abort(i)
        # Two-step poll+recv must consume every queued message exactly once.
        self._wait_acks(n)

    def test_recv_error_kills_thread(self):
        # No try/except guards recv() in the mooncake loop (unlike mori): a
        # recv error terminates the thread and the loop stops processing.
        # Pin that contract so adding error handling stays a deliberate,
        # reviewed change rather than a silent behavior shift.
        thread = self._start()
        self._FlakySocket.fail_next_recv = True
        self._send_abort(3)
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive(), "bootstrap thread survived recv error")
        self.assertFalse(self._FlakySocket.fail_next_recv)  # fault consumed

    def test_exits_promptly_when_stopped_while_idle(self):
        thread = self._start()
        self.m._stopped = True
        # Poll timeout is 500ms, so the flag must be observed within ~1 cycle
        # (this is what keeps teardown / role switch from hanging).
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive(), "bootstrap thread leaked past stop")


class TestDPRoleSwitch(unittest.IsolatedAsyncioTestCase):
    async def test_all_workers_must_be_ready_before_switching(self):
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                await self._check_preflight(dp_size, attn_dp_size)

    async def test_insufficient_headroom_prevents_switching_all_workers(self):
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                await self._check_preflight(
                    dp_size, attn_dp_size, insufficient_memory=True
                )

    async def _check_preflight(self, dp_size, attn_dp_size, insufficient_memory=False):
        from sglang.srt.managers import tokenizer_control_mixin as control

        fixture = TestHandlePdRoleSwitch()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.addCleanup(fixture.doCleanups)
        schedulers = [fixture._scheduler(DisaggregationMode.PREFILL) for _ in range(2)]
        available_memory = [2.0, 2.0]
        for scheduler in schedulers:
            scheduler.device = "cuda"
            scheduler.tp_worker.get_decode_cuda_graph_bs.return_value = (
                [] if insufficient_memory else [1]
            )
            scheduler.init_disaggregation.side_effect = lambda s=scheduler: setattr(
                s,
                "disaggregation_mode",
                DisaggregationMode(rc.get_disagg().disaggregation_mode),
            )

        async def fanout(req):
            results = []
            for index, scheduler in enumerate(schedulers):
                rc.get_context().set_server_args(scheduler.server_args)
                rc.get_context().override(
                    "test.role", disaggregation_mode=scheduler.disaggregation_mode.value
                )
                with patch.object(
                    role_switch,
                    "get_available_gpu_memory",
                    return_value=available_memory[index],
                ):
                    results.append(role_switch.handle_pd_role_switch(scheduler, req))
            if req.prepare_only:
                for scheduler in schedulers:
                    scheduler.init_disaggregation.assert_not_called()
            return results

        manager = SimpleNamespace(
            server_args=SimpleNamespace(enable_pd_role_switch=True),
            auto_create_handle_loop=MagicMock(),
            pd_role_switch_communicator=AsyncMock(side_effect=fanout),
            record_config_updates=MagicMock(),
            disaggregation_mode=DisaggregationMode.PREFILL,
        )
        req = PdRoleSwitchReqInput(
            new_role="decode",
            decode_cuda_graph_memory_gb=1.0 if insufficient_memory else None,
        )
        with patch.object(
            control,
            "get_parallel",
            return_value=SimpleNamespace(
                dp_size=dp_size,
                attn_dp_size=attn_dp_size,
                num_dp_ranks=dp_size * attn_dp_size,
            ),
        ):
            if insufficient_memory:
                available_memory[1] = 0.5
            else:
                schedulers[1].is_fully_idle.return_value = False
            out = await control.TokenizerControlMixin.pd_role_switch(manager, req)
            self.assertFalse(out.success)
            self.assertTrue(out.safe_to_restore)
            self.assertIn(
                "insufficient" if insufficient_memory else "not idle", out.message
            )
            manager.pd_role_switch_communicator.assert_awaited_once()
            self.assertTrue(
                manager.pd_role_switch_communicator.call_args.args[0].prepare_only
            )
            manager.record_config_updates.assert_not_called()
            for scheduler in schedulers:
                scheduler.init_disaggregation.assert_not_called()
                scheduler.teardown_disaggregation.assert_not_called()
                self.assertEqual(
                    scheduler.disaggregation_mode, DisaggregationMode.PREFILL
                )

            available_memory[1] = 2.0
            schedulers[1].is_fully_idle.return_value = True
            out = await control.TokenizerControlMixin.pd_role_switch(manager, req)
            self.assertTrue(out.success)
            self.assertEqual(manager.disaggregation_mode, DisaggregationMode.DECODE)
            for scheduler in schedulers:
                scheduler.init_disaggregation.assert_called_once()
                self.assertEqual(
                    scheduler.disaggregation_mode, DisaggregationMode.DECODE
                )


class TestStartupDecodeGraphReuse(unittest.TestCase):
    def test_switch_reuses_startup_graph_or_captures_when_missing(self):
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.model_executor import model_runner as mr

        for graph in (SimpleNamespace(capture_bs=[1, 2, 4]), None):
            with self.subTest(captured_at_startup=graph is not None):
                rc.reset_context()
                try:
                    rc.get_context().set_server_args(ServerArgs(model_path="dummy"))
                    runner = mr.ModelRunner.__new__(mr.ModelRunner)
                    runner.model = MagicMock()
                    runner.decode_cuda_graph_captured = False
                    runner.decode_cuda_graph_capture_bs = []
                    runner.init_decode_cuda_graph = MagicMock()
                    capture = SimpleNamespace(
                        eager_runner=MagicMock(),
                        prefill=SimpleNamespace(runner=None),
                        decode=SimpleNamespace(runner=graph),
                        memory_usage=None,
                        time_usage=None,
                    )
                    with (
                        patch.object(mr, "capture_cuda_graphs", return_value=capture),
                        patch.object(mr, "prebuild_deepep_v2_buffer"),
                    ):
                        runner.init_cuda_graphs()
                    worker = SimpleNamespace(model_runner=runner)
                    self.assertEqual(
                        TpModelWorker.get_decode_cuda_graph_bs(worker),
                        [1, 2, 4] if graph is not None else [],
                    )
                    runner.ensure_decode_cuda_graphs()
                    if graph is not None:
                        runner.init_decode_cuda_graph.assert_not_called()
                        self.assertIs(runner.decode_cuda_graph_runner, graph)
                    else:
                        runner.init_decode_cuda_graph.assert_called_once_with()
                finally:
                    rc.reset_context()


if __name__ == "__main__":
    unittest.main()
