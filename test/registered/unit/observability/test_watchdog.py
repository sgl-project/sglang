"""Unit tests for WatchdogRaw idle-to-busy reset and PP proxy wait handling."""

import signal
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler_components.invariant_checker import (  # noqa: E402
    create_scheduler_watchdog,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.utils.watchdog import WatchdogRaw, _WatchdogReal  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _StopLoop(Exception):
    pass


def _fast_watchdog_sleep(real_sleep):
    return lambda s: real_sleep(0.001) if s == 5 else real_sleep(s)


def _make_pp_scheduler(batch):
    scheduler = object.__new__(SchedulerPPMixin)
    scheduler.is_initializing = False
    scheduler.forward_ct = 0
    scheduler.watchdog_heartbeats = 0
    scheduler.cur_batch_for_debug = SimpleNamespace(
        batch_size=lambda: 1, reqs=["stale"], forward_mode=ForwardMode.EXTEND
    )
    scheduler.pp_loop_size = 2
    scheduler.running_mbs = [None, None]
    scheduler.last_mbs = [None, None]
    scheduler.mbs = [None, None]
    scheduler.mb_metadata = [None, None]
    scheduler.running_batch = None
    scheduler.last_batch = None
    scheduler.send_req_work = None
    scheduler.launch_event = None
    scheduler.last_rank_comm_queue = []
    scheduler.enable_unified_cache_external_linker = False
    scheduler.enable_staging = False
    scheduler.chunked_req = None
    scheduler.forward_stream = None
    scheduler.disagg_decode_transfer_queue = SimpleNamespace(staging_handler=None)
    scheduler.pp_group = SimpleNamespace(
        is_first_rank=False, is_last_rank=True, cpu_group=None
    )
    scheduler.pause_state = SimpleNamespace(may_launch=lambda: True)
    scheduler.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda b: b
    )
    scheduler.invariant_checker = SimpleNamespace(
        _check_all_pools=lambda *args, **kwargs: (True, [])
    )
    scheduler.pool_stats_observer = SimpleNamespace(get_pool_stats=lambda: None)
    scheduler.dump_requests_before_crash = MagicMock()

    scheduler.init_pp_loop_state = MagicMock()
    scheduler.increment_scheduler_iterations = MagicMock()
    scheduler._pp_mark_capacity_digest = MagicMock()
    scheduler._pp_ingest_requests = MagicMock(return_value=[])
    scheduler._pp_check_capacity_digest = MagicMock()
    scheduler._pp_commit_comm_work = MagicMock()
    scheduler._pp_commit_proxy_send_work = MagicMock()
    scheduler._pp_pd_early_send_enabled = MagicMock(return_value=False)
    scheduler.process_bootstrapped_queue = MagicMock()
    scheduler.process_pending_chunked_abort = MagicMock()
    scheduler.process_prefill_chunk = MagicMock()
    scheduler._process_hicache_events = MagicMock()
    scheduler._pp_pd_get_retract_ids = MagicMock(return_value=[])
    scheduler._pp_pd_get_prealloc_ids = MagicMock(return_value=[])
    scheduler._pp_pd_get_decode_transferred_ids = MagicMock(return_value=[])
    scheduler._flush_staging_scatters = MagicMock()

    plan = SimpleNamespace(running_batch=None, batch_to_run=batch)
    scheduler.get_next_batch_to_run = MagicMock(return_value=plan)
    scheduler.get_new_batch_prefill = MagicMock(return_value=plan)
    scheduler.get_next_disagg_decode_batch_to_run = MagicMock(return_value=plan)
    return scheduler


class TestWatchdogRaw(CustomTestCase):
    def test_idle_gap_resets_deadline_and_still_catches_real_stall(self):
        timeout = 0.15
        active = [False]
        counter = [0]
        fired = threading.Event()
        signals = []
        real_sleep = time.sleep

        parent = MagicMock()
        parent.send_signal.side_effect = lambda sig: (signals.append(sig), fired.set())

        with (
            patch("sglang.srt.utils.watchdog.pyspy_dump_schedulers"),
            patch("sglang.srt.utils.watchdog.psutil.Process") as process,
            patch(
                "sglang.srt.utils.watchdog.time.sleep",
                _fast_watchdog_sleep(real_sleep),
            ),
        ):
            process.return_value.parent.return_value = parent
            try:
                WatchdogRaw(
                    debug_name="test-idle-reset",
                    get_counter=lambda: (counter[0], 0),
                    is_active=lambda: active[0],
                    watchdog_timeout=timeout,
                )

                # Idle past watchdog_timeout; deadline must refresh upon becoming active.
                real_sleep(timeout * 2.4)
                active[0] = True
                real_sleep(timeout * 0.2)
                counter[0] += 1
                self.assertFalse(fired.wait(timeout * 0.35))

                # Real stall after becoming active must still trigger SIGQUIT.
                active[0] = False
                real_sleep(timeout * 2.0)
                active[0] = True
                self.assertTrue(fired.wait(5.0))
            finally:
                active[0] = False

        self.assertEqual(signals[0], signal.SIGQUIT)

    def test_disable_context_resets_deadline_on_exit(self):
        timeout = 0.15
        fired = threading.Event()
        real_sleep = time.sleep
        parent = MagicMock()
        parent.send_signal.side_effect = lambda sig: fired.set()

        with (
            patch("sglang.srt.utils.watchdog.pyspy_dump_schedulers"),
            patch("sglang.srt.utils.watchdog.psutil.Process") as process,
            patch(
                "sglang.srt.utils.watchdog.time.sleep",
                _fast_watchdog_sleep(real_sleep),
            ),
        ):
            process.return_value.parent.return_value = parent
            wd = _WatchdogReal(debug_name="test-disable", watchdog_timeout=timeout)
            try:
                with wd.disable():
                    real_sleep(timeout * 2.4)

                real_sleep(timeout * 0.2)
                wd.feed()
                self.assertFalse(fired.wait(timeout * 0.35))

                # Verify monitoring remains intact once active stays high past timeout.
                self.assertTrue(fired.wait(5.0))
            finally:
                wd._active = False


class TestPPWatchdogRecv(CustomTestCase):
    def _run_loop_with_watchdog(self, scheduler, loop_name, watchdog_timeout):
        loop = getattr(SchedulerPPMixin, loop_name)
        wrapped = getattr(loop, "__wrapped__", loop)
        with (
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.torch.distributed.all_gather_object",
                return_value=None,
            ),
            patch(
                "sglang.srt.managers.scheduler_pp_mixin._pp_exchange_outputs_before_forward",
                return_value=False,
            ),
            published_topology(
                role="scheduler",
                ranks={"world_rank": 1},
                pp_size=2,
            ),
        ):
            wd = create_scheduler_watchdog(scheduler, watchdog_timeout=watchdog_timeout)
            try:
                with self.assertRaises(_StopLoop):
                    wrapped(scheduler)
            finally:
                scheduler.cur_batch_for_debug = None
                del wd

    def test_pp_event_loops_clear_cur_batch_during_proxy_recv(self):
        timeout = 0.15
        real_sleep = time.sleep

        for loop_name in (
            "event_loop_pp",
            "event_loop_pp_disagg_prefill",
            "event_loop_pp_disagg_decode",
        ):
            with self.subTest(loop_name=loop_name):
                batch = SimpleNamespace(
                    batch_size=lambda: 1,
                    reqs=["req-0"],
                    forward_mode=ForwardMode.EXTEND,
                )
                scheduler = _make_pp_scheduler(batch)
                seen = []
                fired = threading.Event()
                parent = MagicMock()
                parent.send_signal.side_effect = lambda sig: fired.set()

                def fake_recv():
                    seen.append(("recv", scheduler.cur_batch_for_debug))
                    real_sleep(timeout * 2.4)
                    return SimpleNamespace(tensors={})

                def fake_launch(mb_id, cur_batch, *args):
                    seen.append(("launch", scheduler.cur_batch_for_debug))
                    real_sleep(timeout * 0.2)
                    scheduler.forward_ct += 1
                    raise _StopLoop()

                scheduler._pp_recv_proxy_tensors = fake_recv
                scheduler._pp_launch_batch = fake_launch

                with (
                    patch("sglang.srt.utils.watchdog.pyspy_dump_schedulers"),
                    patch("sglang.srt.utils.watchdog.psutil.Process") as process,
                    patch(
                        "sglang.srt.utils.watchdog.time.sleep",
                        _fast_watchdog_sleep(real_sleep),
                    ),
                ):
                    process.return_value.parent.return_value = parent
                    self._run_loop_with_watchdog(scheduler, loop_name, timeout)
                    self.assertFalse(fired.wait(timeout * 0.35))

                self.assertEqual(seen, [("recv", None), ("launch", batch)])

    def test_pp_watchdog_still_catches_stall_after_proxy_recv(self):
        timeout = 0.15
        real_sleep = time.sleep
        batch = SimpleNamespace(
            batch_size=lambda: 1,
            reqs=["req-0"],
            forward_mode=ForwardMode.EXTEND,
        )
        scheduler = _make_pp_scheduler(batch)
        fired = threading.Event()
        parent = MagicMock()
        parent.send_signal.side_effect = lambda sig: fired.set()

        def fake_recv():
            real_sleep(timeout * 2.4)
            return SimpleNamespace(tensors={})

        def fake_launch(*args):
            self.assertTrue(fired.wait(5.0))
            raise _StopLoop()

        scheduler._pp_recv_proxy_tensors = fake_recv
        scheduler._pp_launch_batch = fake_launch

        with (
            patch("sglang.srt.utils.watchdog.pyspy_dump_schedulers"),
            patch("sglang.srt.utils.watchdog.psutil.Process") as process,
            patch(
                "sglang.srt.utils.watchdog.time.sleep",
                _fast_watchdog_sleep(real_sleep),
            ),
        ):
            process.return_value.parent.return_value = parent
            self._run_loop_with_watchdog(scheduler, "event_loop_pp", timeout)

        scheduler.dump_requests_before_crash.assert_called_once()

    def test_pp_steady_state_proxy_recv_keeps_watchdog_active(self):
        timeout = 0.15
        real_sleep = time.sleep

        for loop_name in (
            "event_loop_pp",
            "event_loop_pp_disagg_prefill",
            "event_loop_pp_disagg_decode",
        ):
            with self.subTest(loop_name=loop_name):
                batch = SimpleNamespace(
                    batch_size=lambda: 1,
                    reqs=["req-0"],
                    forward_mode=ForwardMode.EXTEND,
                )
                scheduler = _make_pp_scheduler(batch)
                scheduler.forward_ct = 1
                scheduler.cur_batch_for_debug = None
                seen = []
                fired = threading.Event()
                parent = MagicMock()
                parent.send_signal.side_effect = lambda sig: fired.set()

                def fake_recv():
                    seen.append(("recv", scheduler.cur_batch_for_debug))
                    self.assertTrue(fired.wait(5.0))
                    raise _StopLoop()

                scheduler._pp_recv_proxy_tensors = fake_recv
                scheduler._pp_launch_batch = MagicMock()

                with (
                    patch("sglang.srt.utils.watchdog.pyspy_dump_schedulers"),
                    patch("sglang.srt.utils.watchdog.psutil.Process") as process,
                    patch(
                        "sglang.srt.utils.watchdog.time.sleep",
                        _fast_watchdog_sleep(real_sleep),
                    ),
                ):
                    process.return_value.parent.return_value = parent
                    self._run_loop_with_watchdog(scheduler, loop_name, timeout)

                self.assertEqual(seen, [("recv", batch)])
                scheduler.dump_requests_before_crash.assert_called_once()


if __name__ == "__main__":
    unittest.main()
