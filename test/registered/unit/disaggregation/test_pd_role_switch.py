import concurrent.futures
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.srt import runtime_context as rc  # noqa: E402
from sglang.srt.disaggregation import role_switch  # noqa: E402
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    PdRoleSwitchReqInput,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _switch_role(scheduler, role, **options):
    return Scheduler.handle_pd_role_switch(
        scheduler, PdRoleSwitchReqInput(new_role=role, **options)
    )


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
        s.gc_controller = MagicMock()
        s._event_loop_should_restart = False
        s._pd_role_switch_in_progress = False
        s._pd_role_switch_unhealthy = False
        s.tp_worker = MagicMock()
        return s

    def test_rejected_when_not_idle(self):
        s = self._scheduler(DisaggregationMode.PREFILL, idle=False)
        out = _switch_role(s, "decode")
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
        out = _switch_role(s, "prefill")
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_missing(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.tp_worker.get_decode_cuda_graph_bs.return_value = []
        out = _switch_role(s, "decode")

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("decode_cuda_graph_memory_gb is required", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_insufficient(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.tp_worker.get_decode_cuda_graph_bs.return_value = []
        with patch.object(role_switch, "get_available_gpu_memory", return_value=0.5):
            out = _switch_role(s, "decode", decode_cuda_graph_memory_gb=1.0)

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("insufficient decode CUDA graph headroom", out.message)
        s.teardown_disaggregation.assert_not_called()
        self.assertEqual(rc.get_disagg().disaggregation_mode, "prefill")

    def test_rejected_when_switch_in_progress(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_in_progress = True
        out = _switch_role(s, "decode")
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("in progress", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_unhealthy(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_unhealthy = True
        out = _switch_role(s, "decode")
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rebuild_failure_marks_unhealthy_and_notifies(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        # Rebuild of the new role fails after the old role was torn down.
        s.init_disaggregation = MagicMock(side_effect=RuntimeError("boom"))

        out = _switch_role(s, "decode")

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
        # The override stands: every reader sees the new role.
        self.assertEqual(s.disaggregation_mode, DisaggregationMode.DECODE)
        # A subsequent switch is rejected because the instance is unhealthy.
        out2 = _switch_role(s, "prefill")
        self.assertFalse(out2.success)
        self.assertIn("unhealthy", out2.message)

    def test_teardown_failure_marks_unhealthy(self):
        """Teardown, the role flip and rebuild are one atomic step: a failure
        during teardown (not only rebuild) must also mark the instance unhealthy
        and must not proceed to rebuild."""
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.teardown_disaggregation.side_effect = RuntimeError("boom")

        out = _switch_role(s, "decode")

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
        self.assertEqual(s.disaggregation_mode, DisaggregationMode.PREFILL)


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

    def setUp(self):
        patcher = patch(
            "sglang.srt.disaggregation.mooncake.conn.get_parallel",
            return_value=SimpleNamespace(
                enable_dsa_cache_layer_split=False,
                enable_cp_tp_group_sharing=False,
            ),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _manager(self):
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
        m._tp_up_scratch = MagicMock()
        m.request_status = MagicMock(spec=PPConsensusStore)
        # Built from KVArgs' own annotations: teardown walks several ptr/len
        # pairs, and hardcoding them here goes stale every time one is added.
        from sglang.srt.disaggregation.base.conn import KVArgs

        m.kv_args = SimpleNamespace(**{name: [] for name in KVArgs.__annotations__})
        return m

    def test_teardown_joins_transfer_workers(self):
        m = self._manager()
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
        # The gather scratch is registered with the engine, not the transport.
        m._tp_up_scratch.close.assert_called_once_with()

    def test_teardown_pins_the_gather_scratch_of_a_worker_that_outlives_the_join(self):
        """A worker still running after the join may read its gather scratch, so it
        stays registered and allocated after the manager is discarded."""
        from sglang.srt.disaggregation.mooncake import tp_up_gather

        class _ShortJoinThread(threading.Thread):
            # Shortens teardown's 3 s join; the worker is held either way.
            def join(self, timeout=None):
                super().join(timeout=0.05)

        def _buffer(size, device, gpu_id, custom_mem_pool=None):
            return MagicMock(
                get_ptr=MagicMock(return_value=0x1000),
                get_size=MagicMock(return_value=size),
            )

        m = self._manager()
        engine = MagicMock()
        engine.try_register.return_value = True
        pool = tp_up_gather.GatherScratchPool(engine=engine, gpu_id=0)
        m._tp_up_scratch = pool
        holding, release = threading.Event(), threading.Event()
        seen = {}

        def worker():
            # Hold the scratch mid-send across teardown, then ask for a larger one.
            seen["scratch"] = pool.get(64)
            holding.set()
            release.wait(10)
            seen["pinned"] = any(
                s is seen["scratch"] for s in tp_up_gather._PINNED_SCRATCH
            )
            try:
                pool.get(tp_up_gather.STATE_SCRATCH_MIN_BYTES * 2)
            except RuntimeError as e:
                seen["regrow"] = e

        pinned = len(tp_up_gather._PINNED_SCRATCH)
        t = _ShortJoinThread(target=worker, daemon=True)
        with (
            patch(
                "sglang.srt.disaggregation.common.staging_handler._get_custom_mem_pool",
                return_value=(None, None),
            ),
            patch(
                "sglang.srt.disaggregation.common.staging_buffer.StagingBuffer",
                side_effect=_buffer,
            ),
        ):
            try:
                t.start()
                self.assertTrue(holding.wait(10))
                m._worker_threads = [t]
                MooncakeKVManager.teardown(m)
                self.assertTrue(t.is_alive())
                release.set()
                threading.Thread.join(t, timeout=10)
                self.assertFalse(t.is_alive())
                self.assertTrue(seen["pinned"])
                self.assertRegex(str(seen["regrow"]), "torn down")
                engine.batch_deregister.assert_not_called()
                engine.try_register.assert_called_once()
            finally:
                release.set()
                del tp_up_gather._PINNED_SCRATCH[pinned:]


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
        # The workers share this process's context, so each one's role is kept
        # here and published before its handler runs.
        roles = [DisaggregationMode.PREFILL.value] * len(schedulers)

        async def fanout(req):
            results = []
            for index, scheduler in enumerate(schedulers):
                rc.get_context().set_server_args(scheduler.server_args)
                rc.get_context().override("test.role", disaggregation_mode=roles[index])
                with patch.object(
                    role_switch,
                    "get_available_gpu_memory",
                    return_value=available_memory[index],
                ):
                    results.append(role_switch.handle_pd_role_switch(scheduler, req))
                roles[index] = rc.get_disagg().disaggregation_mode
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
            self.assertEqual(roles, ["prefill"] * len(schedulers))

            available_memory[1] = 2.0
            schedulers[1].is_fully_idle.return_value = True
            out = await control.TokenizerControlMixin.pd_role_switch(manager, req)
            self.assertTrue(out.success)
            self.assertEqual(manager.disaggregation_mode, DisaggregationMode.DECODE)
            for scheduler in schedulers:
                scheduler.init_disaggregation.assert_called_once()
            self.assertEqual(roles, ["decode"] * len(schedulers))


class _RoleSwitchTarget:
    """Minimal harness holding real prefix-cache and KV pools for role_switch."""

    def __init__(self, server_args, *, disable_radix_cache: bool, pool_size: int = 256):
        import torch

        from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.tree_slots import tree_slots_of

        self.server_args = server_args
        self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=pool_size,
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.req_to_token_pool = ReqToTokenPool(
            size=4,
            row_width=pool_size,
            device="cpu",
            enable_memory_saver=False,
        )
        self.tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=disable_radix_cache,
                tree_core_backend="python",
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        self.disable_radix_cache = disable_radix_cache
        self._configured_disable_radix_cache = disable_radix_cache
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_decode_prealloc_queue = None
        self.disagg_decode_transfer_queue = None
        self._pd_role_switch_unhealthy = False
        self._pd_role_switch_in_progress = False
        self._event_loop_should_restart = False
        self.tp_worker = SimpleNamespace(
            get_decode_cuda_graph_bs=lambda: [1],
            ensure_decode_cuda_graphs=lambda _bs=None: None,
        )
        self.gc_controller = SimpleNamespace(on_cache_reset=lambda: None)

    @property
    def disaggregation_mode(self) -> DisaggregationMode:
        return DisaggregationMode(rc.get_disagg().disaggregation_mode)

    def is_fully_idle(self) -> bool:
        return True

    def request_lists(self):
        return {}

    def init_disaggregation(self) -> None:
        pass

    def emit_graph_memory_usage(self) -> None:
        pass


def _run_request_to_finish(target: _RoleSwitchTarget, rid: str, prompt_ids):
    """Run one request through prealloc -> init_next_round_input -> release."""
    from array import array

    from sglang.srt.disaggregation.decode import _bind_root_prefix
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.req_types import FINISH_LENGTH
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
    from sglang.srt.sampling.sampling_params import SamplingParams

    pool = target.req_to_token_pool
    allocator = target.token_to_kv_pool_allocator
    cache = target.tree_cache

    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", prompt_ids),
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    kv_storage_of(pool, allocator).acquire([req])
    fill_len = len(prompt_ids)
    # Mirror DecodePreallocQueue.pop_preallocated when decode radix cache is off:
    # allocate fresh slots for the entire prompt without prefix locking.
    slots = allocator.alloc(fill_len + 1)
    pool.write((req.kv.req_pool_idx, slice(0, fill_len + 1)), slots)
    req.kv.allocate_prealloc(fill_len + 1)
    req.kv.commit_prealloc(fill_len)

    # Mirror Scheduler._get_new_prebuilt_batch in decode mode (decode.py).
    if rc.get_disagg().disaggregation_decode_enable_radix_cache:
        if req.last_node is None:
            _bind_root_prefix(req, cache)
        tree_cache = None
    else:
        tree_cache = cache
    req.init_next_round_input(tree_cache)
    req.kv.commit_decode(1)
    req.output_ids.append(9999)
    req.finished_reason = FINISH_LENGTH(length=len(req.output_ids))
    release_kv_cache(req, cache, checkpoint=True)


class TestPdRoleSwitchPrefixCacheSync(unittest.IsolatedAsyncioTestCase):
    """A prefill-launched worker flipped to decode without
    --disaggregation-decode-enable-radix-cache must disable its prefix tree so
    decode requests sharing a prefix do not leak preallocated KV slots, and
    must restore prefix caching on a return flip to prefill while preserving
    a startup-disabled tree as a lower bound."""

    def setUp(self):
        rc.reset_context()
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

    def tearDown(self):
        rc.reset_context()

    def _make_target(self, mode: str, **sa_kwargs) -> _RoleSwitchTarget:
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        sa = ServerArgs(
            model_path="dummy",
            disaggregation_mode=mode,
            disaggregation_transfer_backend="mooncake",
            enable_pd_role_switch=True,
            moe_a2a_backend="none",
            **sa_kwargs,
        )
        handle_pd_disaggregation(sa)
        rc.get_context().set_server_args(sa)
        return _RoleSwitchTarget(
            sa, disable_radix_cache=rc.get_memory().disable_radix_cache
        )

    def test_prefill_to_decode_switch_prevents_shared_prefix_kv_leak(self):
        target = self._make_target("prefill")
        free_before = target.token_to_kv_pool_allocator.available_size()

        out = role_switch.handle_pd_role_switch(
            target, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertTrue(out.success)

        # Two decode requests sharing a 6-token prefix must release all slots
        # without leaving evictable entries or leaking the shared prefix.
        shared_prefix = [10, 11, 12, 13, 14, 15]
        _run_request_to_finish(target, "r1", shared_prefix + [20, 21, 22, 23])
        _run_request_to_finish(target, "r2", shared_prefix + [30, 31, 32, 33])

        self.assertEqual(target.tree_cache.evictable_size(), 0)
        self.assertEqual(
            target.token_to_kv_pool_allocator.available_size(), free_before
        )
        self.assertTrue(target.disable_radix_cache)
        self.assertTrue(target.tree_cache.disable)
        self.assertTrue(rc.get_memory().disable_radix_cache)

    def test_prefill_decode_prefill_roundtrip_restores_prefix_cache(self):
        from array import array

        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
        from sglang.srt.mem_cache.radix_cache import RadixKey

        target = self._make_target("prefill")
        out_d = role_switch.handle_pd_role_switch(
            target, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertTrue(out_d.success)
        self.assertTrue(target.tree_cache.disable)

        out_p = role_switch.handle_pd_role_switch(
            target, PdRoleSwitchReqInput(new_role="prefill")
        )
        self.assertTrue(out_p.success)
        self.assertFalse(target.disable_radix_cache)
        self.assertFalse(target.tree_cache.disable)
        self.assertFalse(rc.get_memory().disable_radix_cache)

        # Prefill prefix caching works again after returning from decode.
        prompt = [100, 101, 102, 103, 104, 105]
        _run_request_to_finish(target, "p1", prompt)
        matched = target.tree_cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", prompt)))
        )
        self.assertEqual(matched.device_prefix_len, len(prompt))

    def test_decode_launch_flip_to_prefill_keeps_disabled_prefix_cache(self):
        target = self._make_target("decode")
        self.assertTrue(target.tree_cache.disable)

        out = role_switch.handle_pd_role_switch(
            target, PdRoleSwitchReqInput(new_role="prefill")
        )
        self.assertTrue(out.success)
        self.assertTrue(target.disable_radix_cache)
        self.assertTrue(target.tree_cache.disable)
        self.assertTrue(rc.get_memory().disable_radix_cache)

    def test_explicit_decode_radix_cache_stays_enabled_and_validates_on_prefill(self):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        target = self._make_target(
            "prefill", disaggregation_decode_enable_radix_cache=True
        )
        out = role_switch.handle_pd_role_switch(
            target, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertTrue(out.success)
        self.assertFalse(target.disable_radix_cache)
        self.assertFalse(target.tree_cache.disable)
        self.assertFalse(rc.get_memory().disable_radix_cache)

        # Prefill launch with --enable-pd-role-switch + decode radix cache must
        # still enforce decode radix cache incompatibilities at startup.
        bad_sa = ServerArgs(
            model_path="dummy",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            enable_pd_role_switch=True,
            moe_a2a_backend="none",
            disaggregation_decode_enable_radix_cache=True,
            enable_hisparse=True,
        )
        with self.assertRaisesRegex(ValueError, "enable-hisparse"):
            handle_pd_disaggregation(bad_sa)

        # Aggregated (null) mode does not run PD role switching, so the decode
        # radix cache guard must not reject it.
        null_sa = ServerArgs(
            model_path="dummy",
            disaggregation_mode="null",
            enable_pd_role_switch=True,
            moe_a2a_backend="none",
            disaggregation_decode_enable_radix_cache=True,
            enable_hisparse=True,
        )
        handle_pd_disaggregation(null_sa)

    async def test_tokenizer_manager_role_switch_syncs_disable_radix_cache(self):
        from sglang.srt.managers import tokenizer_control_mixin as control
        from sglang.srt.managers.io_struct import PdRoleSwitchReqOutput

        target = self._make_target("prefill")

        # Mutate the shared runtime_context inside fanout (mirroring in-process
        # execution) and return a normalized lowercase role to verify both
        # baseline latching before fanout and case-insensitive role handling.
        async def fanout(req):
            normalized = (req.new_role or "").lower()
            role_switch.sync_prefix_cache_for_role(target, normalized)
            return [
                PdRoleSwitchReqOutput(
                    success=True,
                    message="ok",
                    old_role=rc.get_disagg().disaggregation_mode,
                    new_role=normalized,
                )
            ]

        recorded = []

        def record_updates(source, **fields):
            recorded.append(fields)
            rc.get_context().override(source, **fields)

        manager = SimpleNamespace(
            server_args=target.server_args,
            auto_create_handle_loop=lambda: None,
            pd_role_switch_communicator=fanout,
            record_config_updates=record_updates,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        out_d = await control.TokenizerControlMixin.pd_role_switch(
            manager, PdRoleSwitchReqInput(new_role="DECODE")
        )
        self.assertTrue(out_d.success)
        self.assertEqual(manager.disaggregation_mode, DisaggregationMode.DECODE)
        self.assertTrue(rc.get_memory().disable_radix_cache)

        out_p = await control.TokenizerControlMixin.pd_role_switch(
            manager, PdRoleSwitchReqInput(new_role="PREFILL")
        )
        self.assertTrue(out_p.success)
        self.assertEqual(manager.disaggregation_mode, DisaggregationMode.PREFILL)
        self.assertFalse(rc.get_memory().disable_radix_cache)
        self.assertEqual(
            recorded,
            [
                {"disaggregation_mode": "decode", "disable_radix_cache": True},
                {"disaggregation_mode": "prefill", "disable_radix_cache": False},
            ],
        )


if __name__ == "__main__":
    unittest.main()
