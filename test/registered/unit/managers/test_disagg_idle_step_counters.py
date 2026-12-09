"""Prefill busy time (excluding bootstrap-only waits) and decode timing samples across idle gaps and pauses."""

import importlib.util
import sys
import unittest
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from parameterized import parameterized

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import (
    metrics_reporter as metrics_reporter_module,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.prefill_busy_clock import (
    PrefillBusyClock,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.srt.runtime_context import get_context, get_disagg, get_memory, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    published_topology,
)

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

LAUNCH_TIMESTAMPS = (0.0, 0.125, 1.0, 1.125)
# Prefill busy time is charged launch -> result, so the result clock matters too.
RESULT_TIMESTAMPS = tuple(ts + 0.1 for ts in LAUNCH_TIMESTAMPS)
PP_MODULE = "sglang.srt.managers.scheduler_pp_mixin"
SECOND_NS = 1_000_000_000


class _BeforeModelForward(Exception):
    pass


# The scheduler truncates once per recorded step, not once over the total.
def total_us(intervals):
    return sum(int(interval * 1e6) for interval in intervals)


def load_mlx_scheduler_module():
    # Run the real Python loop on CPU without importing a Metal runtime. Use a
    # private module name so this cannot replace the installed MLX scheduler.
    path = (
        Path(scheduler_module.__file__).parents[1]
        / "hardware_backend/mlx/scheduler_mixin.py"
    )
    spec = importlib.util.spec_from_file_location("_idle_counter_mlx_scheduler", path)
    module = importlib.util.module_from_spec(spec)
    core = ModuleType("mlx.core")
    mlx = ModuleType("mlx")
    mlx.core = core
    with patch.dict(sys.modules, {spec.name: module, "mlx": mlx, "mlx.core": core}):
        spec.loader.exec_module(module)
    return module


class _Request(SimpleNamespace):
    # Requests are tracked by identity.
    __hash__ = object.__hash__


class _SchedulerFake(SimpleNamespace):
    disaggregation_mode = Scheduler.disaggregation_mode


class _ControllableClock:
    """Deterministic monotonic clock with zero sleeps."""

    def __init__(self, start_ns: int = 0) -> None:
        self.now_ns = start_ns

    def set_s(self, seconds: float) -> None:
        self.now_ns = int(round(seconds * SECOND_NS))

    def advance_s(self, delta_s: float) -> None:
        self.now_ns += int(round(delta_s * SECOND_NS))

    def monotonic_ns(self) -> int:
        return self.now_ns

    def monotonic(self) -> float:
        return self.now_ns / SECOND_NS


class TestSchedulerIdleStepCounters(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology(role="scheduler"))

    @parameterized.expand(
        [
            (
                "unified_normal",
                Scheduler.event_loop_normal,
                ForwardMode.EXTEND,
            ),
            (
                "unified_overlap",
                Scheduler.event_loop_overlap,
                ForwardMode.EXTEND,
            ),
            (
                "prefill_normal",
                Scheduler.event_loop_normal_disagg_prefill,
                ForwardMode.EXTEND,
            ),
            (
                "prefill_overlap",
                Scheduler.event_loop_overlap_disagg_prefill,
                ForwardMode.EXTEND,
            ),
            (
                "prefill_polling",
                Scheduler.event_loop_overlap_disagg_prefill,
                ForwardMode.EXTEND,
            ),
            (
                "decode_normal",
                Scheduler.event_loop_normal_disagg_decode,
                ForwardMode.DECODE,
            ),
            (
                "decode_overlap",
                Scheduler.event_loop_overlap_disagg_decode,
                ForwardMode.DECODE,
            ),
        ]
    )
    def test_disagg_idle_gap(self, name, event_loop, mode):
        # One no-batch iteration flushes an overlap result without on_idle;
        # two iterations also exercise the fully idle branch.
        for idle_iterations in (0, 1, 2):
            with self.subTest(idle_iterations=idle_iterations):
                batches = self.make_batches(mode)
                schedule = batches[:2] + [None] * idle_iterations + batches[2:] + [None]
                poll_pending_copy = name == "prefill_polling"
                if poll_pending_copy and idle_iterations:
                    # Keep work unavailable through the extra unfinished-copy pass.
                    schedule.insert(2, None)
                scheduler = self.make_scheduler(schedule)
                if name.startswith("unified_"):
                    get_context().override("test", disaggregation_mode="null")
                    scheduler.tick_elastic_scale = Mock()
                    scheduler.enable_unified_memory = False
                    scheduler.future_map = None
                elif name.startswith("decode_"):
                    get_context().override("test", disaggregation_mode="decode")
                if poll_pending_copy:
                    # Each pending copy adds one intake pass before completing.
                    scheduler.request_receiver.recv_requests.side_effect = [[]] * (
                        len(schedule) + len(batches)
                    ) + [StopIteration]
                with (
                    envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.override(
                        poll_pending_copy
                    )
                ):
                    self.run_and_check(
                        scheduler,
                        event_loop,
                        mode,
                        idle_iterations > 0,
                        poll_pending_copy,
                    )

    def test_polling_admission_miss_during_copy_wait_preserves_busy_interval(self):
        batches = self.make_batches(ForwardMode.EXTEND)
        # New input after a miss can launch while the second copy is unfinished.
        schedule = batches[:2] + [None] + batches[2:] + [None]
        scheduler = self.make_scheduler(schedule)
        inputs = [[]] * (len(schedule) + len(batches))
        inputs[4] = [object()]
        scheduler.request_receiver.recv_requests.side_effect = inputs + [StopIteration]
        with envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.override(True):
            self.run_and_check(
                scheduler,
                Scheduler.event_loop_overlap_disagg_prefill,
                ForwardMode.EXTEND,
                after_idle=False,
                poll_pending_copy=True,
            )

    def test_processed_tokens_count_each_prefill_once(self):
        # The aging counter must not grow when a prefill batch is reused for
        # decode with a stale extend_num_tokens.
        scheduler = self.make_scheduler([])
        batch = self.make_batch(ForwardMode.EXTEND)
        self.launch_batch(scheduler, batch, 0.0)
        # As prepare_for_decode does: switch the mode, keep extend_num_tokens.
        batch.forward_mode = ForwardMode.DECODE
        for launch_ts in (0.1, 0.2, 0.3):
            self.launch_batch(scheduler, batch, launch_ts)
        self.assertEqual(scheduler.processed_tokens_counter, 1024)

    def test_a_prefill_is_not_charged_for_an_overlapping_earlier_one(self):
        # An overlapped launch can precede the previous prefill's result; the
        # span already charged to that prefill must not be charged twice.
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="null")
        prefill = self.make_batch(ForwardMode.EXTEND)
        decode = self.make_batch(ForwardMode.DECODE, extend_num_tokens=None)
        next_prefill = self.make_batch(ForwardMode.EXTEND)
        # Both later batches launch while the first prefill is still in flight.
        self.launch_batch(scheduler, prefill, 0.0)
        self.launch_batch(scheduler, decode, 0.5)
        self.launch_batch(scheduler, next_prefill, 0.6)

        self.record_result(scheduler, prefill, 1.0)
        self.record_result(scheduler, decode, 1.1)
        self.record_result(scheduler, next_prefill, 1.5)

        # 0.6 -> 1.0 already belongs to the first prefill, so the second one is
        # charged from that result rather than from its own launch.
        self.assertEqual(scheduler.total_prefill_busy_us, total_us([1.0, 0.5]))
        self.assertEqual(scheduler.total_prefill_uncached_tokens, 2 * 1024)
        # The decode broke contiguity, so it contributes no timing sample.
        self.assertEqual(scheduler.decode_moment_totals[0], 0)

    def test_long_prefill_step_is_charged_but_long_decode_cadence_is_not(self):
        # A long-context chunk can outlast STEP_MAX_US and is still busy time.
        long_step = scheduler_module.STEP_MAX_US / 1e6 + 1.5
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="null")
        for i in range(2):
            prefill = self.make_batch(ForwardMode.EXTEND)
            self.launch_batch(scheduler, prefill, i * long_step)
            self.record_result(scheduler, prefill, (i + 1) * long_step)

        self.assertEqual(scheduler.total_prefill_busy_us, total_us([long_step] * 2))
        self.assertEqual(scheduler.total_prefill_uncached_tokens, 2 * 1024)

        # A decode or verify launch gap that long is a stall, not a cadence sample.
        for start, mode in ((10, ForwardMode.DECODE), (20, ForwardMode.TARGET_VERIFY)):
            for i in range(2):
                batch = self.make_batch(mode, extend_num_tokens=None)
                self.launch_batch(scheduler, batch, start + i * long_step)
                self.record_result(scheduler, batch, start + i * long_step + 0.1)
        self.assertEqual(scheduler.decode_moment_totals[0], 0)

    def test_pause_between_prefills_is_not_charged(self):
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="null")
        first, second = (self.make_batch(ForwardMode.EXTEND) for _ in range(2))
        self.launch_batch(scheduler, first, 0.0)
        self.record_result(scheduler, first, 0.125)
        self.pause_and_resume(scheduler, 0.125, 10.0)
        self.launch_batch(scheduler, second, 10.0)
        self.record_result(scheduler, second, 10.125)

        self.assertEqual(scheduler.total_prefill_busy_us, total_us([0.125, 0.125]))
        self.assertEqual(scheduler.total_prefill_uncached_tokens, 2 * 1024)

    def test_result_held_across_a_pause_excludes_the_pause(self):
        # An overlapped prefill launched before the pause has its result processed after resume.
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="null")
        batch = self.make_batch(ForwardMode.EXTEND)
        self.launch_batch(scheduler, batch, 0.0)
        self.pause_and_resume(scheduler, 0.05, 10.0)
        self.record_result(scheduler, batch, 10.125)

        self.assertEqual(scheduler.total_prefill_busy_us, int((10.125 - 9.95) * 1e6))

    def test_result_processed_during_an_open_pause_excludes_it(self):
        # A retract after an in-place pause processes the held result before resume.
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="null")
        first, second = (self.make_batch(ForwardMode.EXTEND) for _ in range(2))
        self.launch_batch(scheduler, first, 0.0)
        self.pause(scheduler, 0.125)
        self.record_result(scheduler, first, 10.125)
        self.assertEqual(scheduler.total_prefill_busy_us, total_us([0.125]))

        self.resume(scheduler, 11.0)
        self.launch_batch(scheduler, second, 11.0)
        self.record_result(scheduler, second, 11.125)
        self.assertEqual(scheduler.total_prefill_busy_us, total_us([0.125, 0.125]))

    def test_many_pauses_inside_one_step_are_all_excluded(self):
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="null")
        batch = self.make_batch(ForwardMode.EXTEND)
        self.launch_batch(scheduler, batch, 0.0)
        for i in range(100):
            self.pause_and_resume(scheduler, 1.0 + i * 0.125, 1.0625 + i * 0.125)
        self.record_result(scheduler, batch, 14.0)

        self.assertEqual(scheduler.total_prefill_busy_us, total_us([14.0 - 6.25]))
        # Every window ended before this step's end, so none is kept.
        self.assertEqual(scheduler.pause_state.consume_paused_time(0.0, 14.0), 0.0)

    def test_pause_inside_an_idle_gap_is_not_subtracted_from_the_next_prefill(self):
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="null")
        first, second = (self.make_batch(ForwardMode.EXTEND) for _ in range(2))
        self.launch_batch(scheduler, first, 0.0)
        self.record_result(scheduler, first, 0.125)
        self.pause_and_resume(scheduler, 0.25, 0.5)
        scheduler._sched_idled = True
        self.launch_batch(scheduler, second, 1.0)
        self.record_result(scheduler, second, 1.125)

        self.assertEqual(scheduler.total_prefill_busy_us, total_us([0.125, 0.125]))

    def test_repeated_pause_keeps_one_window_from_the_first_start(self):
        scheduler = self.make_scheduler([])
        self.pause(scheduler, 1.0)
        self.pause(scheduler, 2.0)
        self.resume(scheduler, 3.0)
        # One window, [1.0, 3.0].
        self.assertEqual(scheduler.pause_state.consume_paused_time(0.0, 1.5), 0.5)
        self.assertEqual(scheduler.pause_state.consume_paused_time(0.0, 4.0), 2.0)

    def test_pd_prefill_steps_count_tokens_but_not_step_time_and_skip_health_checks(
        self,
    ):
        scheduler = self.make_scheduler([])
        clk = _ControllableClock(0)
        with self._patch_clock(clk):
            for launch_ts, result_ts in ((0.0, 5.0), (6.0, 6.0)):
                clk.set_s(launch_ts)
                batch = self.make_batch(ForwardMode.EXTEND, launch_ts=launch_ts)
                self.launch_batch(scheduler, batch, launch_ts)
                clk.set_s(result_ts)
                self.record_result(scheduler, batch, result_ts)
            scheduler.prefill_busy_clock.mark_idle()
            busy_after_user_steps = scheduler._get_total_prefill_busy_us()

            # A health-check probe advances neither tokens nor prefill busy time.
            clk.set_s(10.0)
            probe = self.make_batch(ForwardMode.EXTEND, launch_ts=10.0)
            probe.reqs[0].rid = f"{HEALTH_CHECK_RID_PREFIX}_probe"
            self.launch_batch(scheduler, probe, 10.0)
            clk.set_s(12.0)
            self.record_result(scheduler, probe, 12.0)
            self.assertEqual(
                scheduler._get_total_prefill_busy_us(), busy_after_user_steps
            )

        self.assertEqual(scheduler.total_prefill_busy_us, 0)
        self.assertEqual(scheduler.total_prefill_uncached_tokens, 2 * 1024)

    @parameterized.expand(
        [
            ("pd_prefill", DisaggregationMode.PREFILL, 2_000_000),
            ("unified", DisaggregationMode.NULL, 7),
            ("pd_decode", DisaggregationMode.DECODE, 7),
        ]
    )
    def test_load_snapshot_carries_the_busy_clock_only_on_pd_prefill(
        self, name, mode, expected
    ):
        scheduler = _SchedulerFake(
            server_args=None,
            max_total_num_tokens=1000,
            kv_shard_widening=1,
            max_running_requests=10,
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (0, 0.0)
                )
            ),
            tp_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            tree_cache=SimpleNamespace(
                waiting_storage_span=lambda handle: None,
                storage_metrics_collector=None,
            ),
            policy=SimpleNamespace(waiting_queue_prefix_matched=lambda queue: True),
            metrics_reporter=SimpleNamespace(
                recent_cache_hit_rate=0.0,
                stats=SchedulerStats(),
                spec_total_num_accept_tokens=0,
                spec_total_num_forward_ct=0,
            ),
            running_batch=SimpleNamespace(reqs=[]),
            waiting_queue=[],
            chunked_req=None,
            request_lists=lambda: {kind: [] for kind in ListKind},
            disagg_decode_prealloc_queue=SimpleNamespace(
                queue=SimpleNamespace(items=lambda: ()),
                host_pool_blocked=False,
                transfer_queue=SimpleNamespace(num_host_staged_landed=0),
            ),
            rust_server=None,
            request_receiver=SimpleNamespace(
                received=SimpleNamespace(reqs=0, tokens=0)
            ),
        )
        scheduler._get_prefill_busy_clock = MethodType(
            Scheduler._get_prefill_busy_clock, scheduler
        )
        scheduler._get_total_prefill_busy_us = MethodType(
            Scheduler._get_total_prefill_busy_us, scheduler
        )
        with (
            published_topology(role="scheduler"),
            get_disagg().override(disaggregation_mode=mode.value),
        ):
            with patch(
                "sglang.srt.managers.scheduler_components.prefill_busy_clock.time.monotonic_ns",
                return_value=0,
            ):
                Scheduler.init_load_inquirer(scheduler)
            scheduler.total_prefill_busy_us = 7
            with patch(
                "sglang.srt.managers.scheduler_components.prefill_busy_clock.time.monotonic_ns",
                return_value=SECOND_NS,
            ):
                scheduler.prefill_busy_clock.mark_busy(SECOND_NS)
            with patch(
                "sglang.srt.managers.scheduler_components.prefill_busy_clock.time.monotonic_ns",
                return_value=3 * SECOND_NS,
            ):
                snapshot = scheduler.load_inquirer.get_loads()

        self.assertEqual(snapshot.total_prefill_busy_us, expected)

    def test_pd_prefill_snapshot_publishes_after_gpu_sync_and_closes_on_empty_transfer(
        self,
    ):
        """process_batch_result on PD prefill must publish LoadSnapshot/LoadStat
        after GPU synchronization (copy_done.synchronize()), token crediting,
        PD_SENDING insertion, and empty-transfer clock sync."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.tree_cache = SimpleNamespace(flush_pending_backups=Mock())
        scheduler.metrics_reporter.log_batch_result_stats = Mock()
        scheduler.metrics_reporter.update_device_timer = Mock()
        scheduler.enable_fpm = False
        scheduler._maybe_clear_mm_inputs = Mock()
        scheduler._on_step_processed = Mock()
        published = []
        scheduler.publish_load_snapshot = Mock(
            side_effect=lambda force: SimpleNamespace(
                tokens=scheduler.total_prefill_uncached_tokens,
                busy_us=scheduler._get_total_prefill_busy_us(),
                inflight_reqs=len(scheduler.disagg_prefill_transfer_queue),
                clock_open=scheduler.prefill_busy_clock.is_open_or_paused,
            )
        )
        scheduler.load_publisher = SimpleNamespace(
            publish_load_stat=Mock(
                side_effect=lambda provider, force, snapshot: published.append(snapshot)
            )
        )

        r1 = _Request(rid="sync_1", owner_list=None, finished=Mock(return_value=False))
        r2 = _Request(
            rid="sync_abort", owner_list=None, finished=Mock(return_value=False)
        )
        b1 = ScheduleBatch(
            reqs=[r1],
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            extend_num_tokens=16384,
        )
        b2 = ScheduleBatch(
            reqs=[r2],
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            extend_num_tokens=4096,
        )

        with (
            self._patch_clock(clk),
            patch.object(scheduler_module, "flush_trace_batch"),
        ):
            # 1. Asynchronous launch at 1.000s, GPU forward sync takes 500ms inside
            # process_batch_result_disagg_prefill and moves r1 to PD_SENDING.
            clk.set_s(1.0)
            move([r1], scheduler.prefill_launched_reqs)
            self.launch_batch(scheduler, b1, 1.0)
            clk.set_s(1.001)

            def sync_and_enqueue_transfer(batch, result):
                clk.set_s(1.5)
                move(batch.reqs, scheduler.disagg_prefill_transfer_queue)

            scheduler.process_batch_result_disagg_prefill = sync_and_enqueue_transfer
            Scheduler.process_batch_result(scheduler, b1, GenerationBatchResult())

            self.assertEqual(len(published), 1)
            self.assertEqual(published[0].tokens, 16384)
            self.assertEqual(published[0].busy_us, 500_000)
            self.assertEqual(published[0].inflight_reqs, 1)
            self.assertTrue(published[0].clock_open)

            # Drain r1 transfer at 1.6s, then wait idle until 2.0s.
            clk.set_s(1.6)
            scheduler.disagg_prefill_transfer_queue._leave([r1])
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 600_000)

            # 2. Launch b2 at 2.0s; GPU forward sync takes 500ms (2.5s), and b2
            # yields back to PD_BOOTSTRAP leaving PD_SENDING empty. The published
            # snapshot already reflects 1_100_000 us AND a closed clock!
            clk.set_s(2.0)
            move([r2], scheduler.prefill_launched_reqs)
            self.launch_batch(scheduler, b2, 2.0)
            clk.set_s(2.001)

            def sync_and_fallback_to_bootstrap(batch, result):
                clk.set_s(2.5)
                move(batch.reqs, scheduler.disagg_prefill_bootstrap_queue.queue)

            scheduler.process_batch_result_disagg_prefill = (
                sync_and_fallback_to_bootstrap
            )
            Scheduler.process_batch_result(scheduler, b2, GenerationBatchResult())

            self.assertEqual(len(published), 3)
            self.assertEqual(published[1].busy_us, 600_000)
            self.assertFalse(published[1].clock_open)
            self.assertEqual(published[2].tokens, 16384 + 4096)
            self.assertEqual(published[2].busy_us, 1_100_000)
            self.assertEqual(published[2].inflight_reqs, 0)
            self.assertFalse(published[2].clock_open)

            clk.set_s(10.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_100_000)

    @parameterized.expand(
        [
            ("normal", Scheduler.event_loop_normal_disagg_prefill),
            ("overlap", Scheduler.event_loop_overlap_disagg_prefill),
        ]
    )
    def test_pd_prefill_bootstrap_only_wait_does_not_advance_busy_counter(
        self, name, event_loop
    ):
        """Requests sitting in PD_BOOTSTRAP / PD_ROOM_WAITERS waiting on decode
        room keep is_fully_idle() False, yet must add 0 to total_prefill_busy_us."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        published_busy = []
        scheduler.publish_load_snapshot = Mock(
            side_effect=lambda force: SimpleNamespace(
                total_prefill_busy_us=scheduler._get_total_prefill_busy_us()
            )
        )
        scheduler.load_publisher = SimpleNamespace(
            publish_load_stat=Mock(
                side_effect=lambda provider, force, snapshot: published_busy.append(
                    snapshot.total_prefill_busy_us
                )
            )
        )

        boot_req = _Request(
            rid="boot_only", owner_list=None, finished=Mock(return_value=False)
        )
        room_req = _Request(
            rid="room_only", owner_list=None, finished=Mock(return_value=False)
        )

        # Pass 0 at 1s: arrival lands in PD_BOOTSTRAP + PD_ROOM_WAITERS.
        # Pass 1 at 10s, Pass 2 at 25s, Pass 3 at 40s (stops loop): pure decode backpressure.
        pass_times_s = [1.0, 10.0, 25.0, 40.0]
        pass_idx = {"i": 0}

        def recv_requests(local_reqs=None):
            idx = pass_idx["i"]
            clk.set_s(pass_times_s[idx])
            pass_idx["i"] += 1
            if idx == 0:
                return [boot_req, room_req]
            if idx == 3:
                scheduler.gracefully_exit = True
            return []

        def process_input_requests(reqs):
            for req in reqs:
                if req is boot_req:
                    move([req], scheduler.disagg_prefill_bootstrap_queue.queue)
                else:
                    move(
                        [(req, 8)],
                        scheduler.disagg_prefill_bootstrap_queue.room_waiters,
                    )

        scheduler.request_receiver.recv_requests = recv_requests
        scheduler.process_input_requests = process_input_requests

        with self._patch_clock(clk):
            event_loop(scheduler)
            # Also verify a DP-attention IDLE collective batch and a health-check
            # probe during bootstrap-only wait do not open the clock.
            clk.set_s(45.0)
            idle_batch = ScheduleBatch(reqs=[], forward_mode=ForwardMode.IDLE)
            self.launch_batch(scheduler, idle_batch, 45.0)
            probe_batch = self.make_batch(ForwardMode.EXTEND, launch_ts=46.0)
            probe_batch.reqs[0].rid = f"{HEALTH_CHECK_RID_PREFIX}_probe"
            clk.set_s(46.0)
            self.launch_batch(scheduler, probe_batch, 46.0)
            clk.set_s(60.0)
            self.assertFalse(scheduler.is_fully_idle())
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 0)

        self.assertTrue(len(published_busy) >= 2)
        self.assertEqual(published_busy, [0] * len(published_busy))

    def test_pd_prefill_hicache_buffer_mode_prefetch_counts_active_io_not_parked_bootstrap_staging(
        self,
    ):
        """In buffer-only HiCache mode, an active L3 ongoing_prefetch counts as
        prefill I/O, but once staged in buffer_pipeline while its request still
        waits in PD_BOOTSTRAP, decode backpressure must not inflate busy time."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        enter_scope(
            self,
            get_memory().override(hicache_host_memory_mode="buffer_only"),
        )
        scheduler.enable_hierarchical_cache = True
        scheduler.enable_hicache_storage = True
        bp = SimpleNamespace(
            pending_hit_allocs=deque(),
            staged_prefetches={},
            anchor_locks=set(),
            ongoing_buffer_load_back=set(),
            pending_write_queue=deque(),
            inflight_backup_node_ids=(),
            ongoing_write_through=set(),
            ongoing_backup=set(),
        )
        bp.is_idle = lambda: (
            not (
                bp.pending_hit_allocs
                or bp.staged_prefetches
                or bp.ongoing_buffer_load_back
                or bp.pending_write_queue
                or bp.inflight_backup_node_ids
                or bp.ongoing_write_through
                or bp.ongoing_backup
                or bp.anchor_locks
            )
        )
        tc = SimpleNamespace(
            enable_storage=True,
            ongoing_write_through={},
            ongoing_load_back={},
            ongoing_prefetch={},
            ongoing_backup={},
            buffer_pipeline=bp,
            wait_fenced_writes=Mock(),
        )
        scheduler.tree_cache = tc

        req = _Request(
            rid="hicache_boot", owner_list=None, finished=Mock(return_value=False)
        )
        with self._patch_clock(clk):
            # Arrival at 1.0s starts active L3 fetch while entering PD_BOOTSTRAP.
            clk.set_s(1.0)
            scheduler.request_receiver.recv_requests = Mock(return_value=[req])
            scheduler.process_input_requests = lambda reqs: (
                move(reqs, scheduler.disagg_prefill_bootstrap_queue.queue),
                tc.ongoing_prefetch.__setitem__("handle_2", object()),
            )
            scheduler.ingest_requests()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 0)

            # At 1.2s, L3 query for handle_2 finishes and parks in pending_hit_allocs
            # while STILL remaining registered in tc.ongoing_prefetch (plus a distinct
            # already-staged handle_staged and a stale aborted handle_aborted).
            clk.set_s(1.2)
            bp.staged_prefetches["handle_staged"] = object()
            bp.pending_hit_allocs.append(SimpleNamespace(handle="handle_2"))
            bp.pending_hit_allocs.append(SimpleNamespace(handle="handle_aborted"))
            bp.anchor_locks.add("node_1")
            scheduler.on_idle()
            self.assertFalse(scheduler.is_fully_idle())
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 200_000)

            # 30s of pure decode backpressure (1.2s -> 31.2s) adds 0 busy time.
            clk.set_s(31.2)
            scheduler.on_idle()
            self.assertFalse(scheduler.is_fully_idle())
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 200_000)

            # Coexistence: handle_3 starts active L3 fetch at 32.0s alongside parked
            # handle_2 -> counts until handle_3 parks at 32.5s, then stays flat.
            clk.set_s(32.0)
            tc.ongoing_prefetch["handle_3"] = object()
            scheduler.on_idle()
            clk.set_s(32.5)
            bp.pending_hit_allocs.append(SimpleNamespace(handle="handle_3"))
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 700_000)
            clk.set_s(40.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 700_000)

    def test_pd_prefill_hicache_fenced_write_acks_count_until_event_completes(self):
        """When HiCache stream-fenced write-backs are enabled (storage off,
        buffer_pipeline=None), pending _fenced_write_acks keep the clock open
        non-blockingly until finish_event.query() reports True."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_hierarchical_cache = True
        scheduler.enable_hicache_storage = False
        fenced_done = {"v": False}
        tc = SimpleNamespace(
            enable_storage=False,
            buffer_pipeline=None,
            ongoing_write_through={},
            ongoing_load_back={},
            _fenced_write_acks=deque(
                [
                    SimpleNamespace(
                        finish_event=SimpleNamespace(query=lambda: fenced_done["v"])
                    )
                ]
            ),
            wait_fenced_writes=Mock(),
        )
        scheduler.tree_cache = tc
        boot_req = _Request(
            rid="boot_fenced", owner_list=None, finished=Mock(return_value=False)
        )
        move([boot_req], scheduler.disagg_prefill_bootstrap_queue.queue)

        with self._patch_clock(clk):
            clk.set_s(10.0)
            scheduler.on_idle()
            clk.set_s(10.3)
            fenced_done["v"] = True
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 300_000)
            clk.set_s(25.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 300_000)

    def test_pd_prefill_mixed_bootstrap_and_runnable_work_counts_only_non_bootstrap_span(
        self,
    ):
        """With r1 + r2 in PD_BOOTSTRAP: initial decode wait is 0; r1 bootstrapping
        into waiting_queue, running chunked prefill across a between-step stall, and
        completing KV transfer counts in full; once r1 retires while r2 remains in
        PD_BOOTSTRAP, the clock closes immediately."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        sender_r1 = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Bootstrapping),
            init=Mock(),
            pop_decode_prefix_len=Mock(return_value=0),
            clear=Mock(),
            get_transfer_metric=Mock(return_value=None),
        )
        sender_r2 = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Bootstrapping),
            init=Mock(),
            pop_decode_prefix_len=Mock(return_value=0),
        )
        r1 = self._make_pd_req("r1", sender_r1)
        r2 = self._make_pd_req("r2", sender_r2)
        move([r1, r2], scheduler.disagg_prefill_bootstrap_queue.queue)

        bq = self._bind_real_bootstrap_queue(scheduler)

        with (
            self._patch_clock(clk),
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                side_effect=lambda senders, *_: [s.poll() for s in senders],
            ),
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                side_effect=lambda senders, *_: ([s.poll() for s in senders], set()),
            ),
        ):
            # 0.0s -> 5.0s: both r1 and r2 wait in PD_BOOTSTRAP.
            for t in (0.0, 2.5, 5.0):
                clk.set_s(t)
                self.assertEqual(bq.move_bootstrapped(scheduler.waiting_queue), [])
                scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 0)

            # 5.0s: decode reserves room for r1 only; r2 stays in PD_BOOTSTRAP.
            clk.set_s(5.0)
            sender_r1.poll.return_value = KVPoll.WaitingForInput
            moved = bq.move_bootstrapped(scheduler.waiting_queue)
            self.assertEqual(moved, [r1])
            self.assertEqual(list(scheduler.waiting_queue), [r1])
            self.assertEqual(list(bq.queue), [r2])

            # 5.0s -> 5.2s: head queue wait in waiting_queue (e.g. coalescing / KV pressure).
            clk.set_s(5.2)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 200_000)

            # 5.2s -> 5.5s: chunk 1 forward; 5.5s -> 6.0s: between-step stall in CHUNKED.
            move([r1], scheduler.chunked_reqs)
            b1 = ScheduleBatch(
                reqs=[r1],
                forward_mode=ForwardMode.EXTEND,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                extend_num_tokens=512,
            )
            self.launch_batch(scheduler, b1, 5.2)
            clk.set_s(5.5)
            self.record_result(scheduler, b1, 5.5)
            clk.set_s(6.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

            # 6.0s -> 6.3s: chunk 2 forward moves r1 to PD_SENDING (transfer tail).
            move([r1], scheduler.prefill_launched_reqs)
            b2 = ScheduleBatch(
                reqs=[r1],
                forward_mode=ForwardMode.EXTEND,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                extend_num_tokens=512,
            )
            self.launch_batch(scheduler, b2, 6.0)
            clk.set_s(6.3)
            self.record_result(scheduler, b2, 6.3)
            move([r1], scheduler.disagg_prefill_transfer_queue)

            # 6.3s -> 6.4s: active KV transfer in PD_SENDING keeps clock open.
            clk.set_s(6.4)
            sender_r1.poll.return_value = KVPoll.Transferring
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_400_000)

            # 6.5s: r1 transfer succeeds while r2 is STILL stuck in PD_BOOTSTRAP!
            clk.set_s(6.5)
            sender_r1.poll.return_value = KVPoll.Success
            done = scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(done, [r1])
            self.assertEqual(list(bq.queue), [r2])

            # 6.5s -> 20.0s: only r2 remains in PD_BOOTSTRAP; clock stays closed at 1.5s!
            clk.set_s(20.0)
            scheduler.on_idle()
            self.assertFalse(scheduler.is_fully_idle())
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_500_000)
            self.assertEqual(scheduler.total_prefill_uncached_tokens, 1024)

    def test_pd_prefill_tail_transfer_and_optimistic_fallback_to_bootstrap(self):
        """Parked/sending tail requests in PD_SENDING hold prefill KV and count
        until retired or yielded back to PD_BOOTSTRAP on exhausted optimistic
        attempts, at which point the clock closes immediately."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        bq = self._bind_real_bootstrap_queue(scheduler)
        sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Bootstrapping),
            init=Mock(),
            pop_decode_prefix_len=Mock(return_value=0),
            clear=Mock(),
        )
        req = self._make_pd_req("opt_1", sender)
        req.pending_bootstrap = True
        req.prefill_attempt_count = 1
        move([req], scheduler.disagg_prefill_transfer_queue)

        # Simulate optimistic_release_and_requeue falling back to PD_BOOTSTRAP at 2.0s.
        scheduler.req_to_token_pool = SimpleNamespace(available_size=lambda: 0)
        scheduler.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: 0, free=Mock()
        )
        peer_boot = self._make_pd_req("boot_peer", SimpleNamespace())
        move([peer_boot], bq.queue)
        scheduler.optimistic_release_and_requeue = lambda r: move([r], bq.queue)

        with (
            self._patch_clock(clk),
            get_disagg().override(
                optimistic_prefill_attempts=1,
                disaggregation_decode_allocation_policy="early",
            ),
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                side_effect=lambda senders, *_: ([s.poll() for s in senders], set()),
            ),
        ):
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()
            clk.set_s(2.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)
            # Yield moves req from PD_SENDING back to PD_BOOTSTRAP; clock closes at 2.0s.
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(len(scheduler.disagg_prefill_transfer_queue), 0)
            self.assertEqual(len(bq.queue), 2)

            clk.set_s(15.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

    def test_pd_prefill_grammar_and_async_shm_head_open_clock_on_ingest(self):
        """Requests entering GRAMMAR, async SHM materialization, or UOCR windows
        open the clock, whereas requests entering only PD_BOOTSTRAP do not."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        boot_req = _Request(
            rid="boot", owner_list=None, finished=Mock(return_value=False)
        )
        gram_req = _Request(
            rid="gram", owner_list=None, finished=Mock(return_value=False)
        )
        shm_pending = {"v": False}
        scheduler.request_receiver.has_pending = lambda: shm_pending["v"]

        uocr_active = {"v": False}
        observed_ignore_waiting = []

        def blocks_flush(*, ignore_waiting: bool) -> bool:
            observed_ignore_waiting.append(ignore_waiting)
            return uocr_active["v"]

        scheduler.uocr_runtime = SimpleNamespace(
            released=[],
            blocks_flush=blocks_flush,
            request_lists=lambda: {},
        )

        with self._patch_clock(clk):
            # 1.0s: request enters PD_BOOTSTRAP only -> clock stays 0.
            clk.set_s(1.0)
            scheduler.request_receiver.recv_requests = Mock(return_value=[boot_req])
            scheduler.process_input_requests = lambda reqs: move(
                reqs, scheduler.disagg_prefill_bootstrap_queue.queue
            )
            scheduler.ingest_requests()
            clk.set_s(2.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 0)

            # 2.0s: UocrRequestReceiver starts async SHM materialization inside
            # recv_requests() (takes 0.3s, sets has_pending()=True, returns []).
            # Clock opens at recv_start_ns (2.0s) and closes at 3.0s once drained.
            def recv_async_shm(local_reqs=None):
                clk.set_s(2.3)
                shm_pending["v"] = True
                return []

            scheduler.request_receiver.recv_requests = recv_async_shm
            scheduler.process_input_requests = lambda reqs: None
            scheduler.ingest_requests()
            clk.set_s(3.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)
            shm_pending["v"] = False
            scheduler.on_idle()

            # 4.0s -> 4.5s: signature-strict uocr_runtime.blocks_flush(*, ignore_waiting).
            clk.set_s(4.0)
            uocr_active["v"] = True
            scheduler.on_idle()
            clk.set_s(4.5)
            uocr_active["v"] = False
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_500_000)
            self.assertTrue(observed_ignore_waiting)
            self.assertTrue(all(flag is False for flag in observed_ignore_waiting))

            # 5.0s -> 6.5s: request enters GRAMMAR -> clock opens at recv_start_ns (5.0s).
            clk.set_s(5.0)
            scheduler.request_receiver.recv_requests = Mock(return_value=[gram_req])
            scheduler.process_input_requests = lambda reqs: move(
                reqs, scheduler.grammar_manager.grammar_queue
            )
            scheduler.ingest_requests()
            clk.set_s(6.5)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 3_000_000)

            # Unified and decode roles never query request_receiver.has_pending()
            # on empty intake polls.
            has_pending_mock = Mock(return_value=True)
            scheduler.request_receiver.has_pending = has_pending_mock
            scheduler.request_receiver.recv_requests = Mock(return_value=[])
            for non_prefill_role in ("null", "decode"):
                get_context().override("test", disaggregation_mode=non_prefill_role)
                scheduler.ingest_requests()
            has_pending_mock.assert_not_called()

    def test_pd_prefill_dp_idle_steps_and_empty_transfer_completions_close_open_clock(
        self,
    ):
        """Under attention-DP, an idle/bootstrap-only rank running ForwardMode.IDLE
        collective steps never enters on_idle(); _on_step_launch and
        process_batch_result must close an open clock when non-bootstrap work ends
        while preserving genuine overlapped in-flight prefill batches."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.batch_result_processor = SimpleNamespace(
            process_batch_result_idle=Mock()
        )
        scheduler._on_step_processed = Mock()
        scheduler._maybe_clear_mm_inputs = Mock()
        scheduler.metrics_reporter.log_batch_result_stats = Mock()
        scheduler.metrics_reporter.update_device_timer = Mock()
        scheduler.enable_fpm = False
        scheduler.tree_cache = SimpleNamespace(flush_pending_backups=Mock())
        published = []
        scheduler.publish_load_snapshot = Mock(
            side_effect=lambda force: SimpleNamespace(
                total_prefill_busy_us=scheduler._get_total_prefill_busy_us()
            )
        )
        scheduler.load_publisher = SimpleNamespace(
            publish_load_stat=Mock(
                side_effect=lambda provider, force, snapshot: published.append(
                    snapshot.total_prefill_busy_us
                )
            )
        )

        req = _Request(
            rid="dp_req",
            owner_list=None,
            finished=Mock(return_value=False),
            inflight_steps=0,
        )

        with (
            self._patch_clock(clk),
            patch.object(scheduler_module, "flush_trace_batch"),
        ):
            # 0.0s -> 1.0s: GRAMMAR opens clock; at 1.0s req moves to PD_BOOTSTRAP.
            clk.set_s(0.0)
            move([req], scheduler.grammar_manager.grammar_queue)
            scheduler._sync_pd_prefill_busy_clock()
            clk.set_s(1.0)
            move([req], scheduler.disagg_prefill_bootstrap_queue.queue)

            # 1.0s & 5.0s: DP IDLE batches launch and force-publish without on_idle();
            # clock closes at 1.0s and stays flat at 1_000_000 us.
            for t_launch, t_res in ((1.0, 2.0), (5.0, 6.0)):
                idle_batch = ScheduleBatch(reqs=[], forward_mode=ForwardMode.IDLE)
                clk.set_s(t_launch)
                self.launch_batch(scheduler, idle_batch, t_launch)
                clk.set_s(t_res)
                Scheduler.process_batch_result(
                    scheduler, idle_batch, GenerationBatchResult()
                )
            self.assertEqual(published, [1_000_000, 1_000_000])

            # 10.0s -> 12.0s: an overlapped EXTEND batch in result_queue keeps the
            # clock open across an intervening DP IDLE step at 11.0s.
            clk.set_s(10.0)
            move([req], scheduler.prefill_launched_reqs)
            extend_batch = ScheduleBatch(
                reqs=[req],
                forward_mode=ForwardMode.EXTEND,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                extend_num_tokens=512,
            )
            self.launch_batch(scheduler, extend_batch, 10.0)
            scheduler.result_queue.append((extend_batch, GenerationBatchResult()))

            clk.set_s(11.0)
            idle_mid = ScheduleBatch(reqs=[], forward_mode=ForwardMode.IDLE)
            self.launch_batch(scheduler, idle_mid, 11.0)
            Scheduler.process_batch_result(scheduler, idle_mid, GenerationBatchResult())
            self.assertEqual(published[-1], 2_000_000)

            # 12.0s: extend_batch finishes via optimistic fallback to PD_BOOTSTRAP
            # (leaving disagg_prefill_transfer_queue empty); process_batch_result
            # closes the clock immediately at 12.0s!
            clk.set_s(12.0)
            scheduler.result_queue.popleft()
            scheduler.process_batch_result_disagg_prefill = lambda b, r: move(
                [req], scheduler.disagg_prefill_bootstrap_queue.queue
            )
            Scheduler.process_batch_result(
                scheduler, extend_batch, GenerationBatchResult()
            )
            self.assertEqual(published[-1], 3_000_000)

            # 20.0s: subsequent DP IDLE step publishes flat 3_000_000 us.
            clk.set_s(20.0)
            idle_after = ScheduleBatch(reqs=[], forward_mode=ForwardMode.IDLE)
            self.launch_batch(scheduler, idle_after, 20.0)
            Scheduler.process_batch_result(
                scheduler, idle_after, GenerationBatchResult()
            )
            self.assertEqual(published[-1], 3_000_000)

            # 25.0s -> 25.4s: active HiCache write-through keeps clock open at IDLE
            # launch (25.0s), then finishes at 25.4s before process_batch_result runs;
            # the published IDLE snapshot captures the closed clock (3_400_000 us).
            scheduler.enable_hierarchical_cache = True
            scheduler.tree_cache = SimpleNamespace(
                enable_storage=False,
                ongoing_write_through={"n1": object()},
                ongoing_load_back={},
                _fenced_write_acks=deque(),
                flush_pending_backups=Mock(),
            )
            clk.set_s(25.0)
            idle_hicache = ScheduleBatch(reqs=[], forward_mode=ForwardMode.IDLE)
            self.launch_batch(scheduler, idle_hicache, 25.0)

            def finish_hicache_during_idle_sync(batch, result):
                clk.set_s(25.4)
                scheduler.tree_cache.ongoing_write_through.clear()

            scheduler.batch_result_processor.process_batch_result_idle = (
                finish_hicache_during_idle_sync
            )
            Scheduler.process_batch_result(
                scheduler, idle_hicache, GenerationBatchResult()
            )
            self.assertEqual(published[-1], 3_400_000)
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
            clk.set_s(35.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 3_400_000)

    def test_pd_prefill_pp_consensus_poll_duration_is_counted_on_first_admission(self):
        """move_bootstrapped_and_resolve_parked_pp opens the clock at the start of
        the cross-stage consensus poll rather than after the poll returns."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        enter_scope(self, get_parallel().override(pp_size=2, pp_rank=0))
        scheduler.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
        bq = self._bind_real_bootstrap_queue(scheduler)
        bq.pp_size = 2
        bq.pp_poll_send_window = Mock()

        sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.WaitingForInput),
            init=Mock(),
            pop_decode_prefix_len=Mock(return_value=0),
        )
        req = self._make_pd_req("pp_req", sender)
        move([req], bq.queue)

        def fake_pp_sections(sections, *args):
            # Simulate 250ms spent inside the cross-stage PP consensus poll.
            clk.advance_s(0.25)
            return ([KVPoll.WaitingForInput], [], [])

        with (
            self._patch_clock(clk),
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_prefill_pp_sections",
                side_effect=fake_pp_sections,
            ),
        ):
            clk.set_s(10.0)
            moved = scheduler.move_bootstrapped_and_resolve_parked_pp(
                scheduler.waiting_queue
            )
            self.assertEqual(moved, [req])
            clk.set_s(11.0)
            # Full [10.0s -> 11.0s] (including the 0.25s poll) is counted.
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

    def test_pd_prefill_pp_early_send_transfer_retirement_closes_clock_immediately(
        self,
    ):
        """With #50958 PP early last-chunk send, an early-sent transfer can poll
        Success on the very micro-step _pp_process_batch_result moved it to
        PD_SENDING (while mbs[next_mb_id] still references the processed batch
        with inflight_steps == 0 and PD_BOOTSTRAP holds waiters). Applying
        deferred frees and retiring must close prefill_busy_clock immediately."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        enter_scope(self, get_parallel().override(pp_size=2, pp_rank=0))
        scheduler.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
        scheduler.pp_transfer_poll_send_window = Mock()
        scheduler.disagg_prefill_early_send_on = True
        scheduler.disagg_prefill_early_sent_rids = {"pp_early"}
        applied_frees = []
        scheduler.tree_cache = SimpleNamespace(
            apply_deferred_frees=lambda frees: applied_frees.extend(frees),
            flush_pending_backups=Mock(),
        )

        sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Success),
            clear=Mock(),
            get_transfer_metric=Mock(return_value=None),
        )
        r_early = self._make_pd_req("pp_early", sender)
        r_early.pending_bootstrap = False
        r_early.inflight_steps = 0
        scheduler.disagg_prefill_deferred_frees = {r_early: ["deferred_kv_free"]}

        r_boot = self._make_pd_req("pp_boot_waiter", SimpleNamespace())
        move([r_boot], scheduler.disagg_prefill_bootstrap_queue.queue)

        processed_mb = ScheduleBatch(
            reqs=[r_early],
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            extend_num_tokens=512,
        )
        scheduler.running_mbs = [ScheduleBatch(reqs=[]), ScheduleBatch(reqs=[])]
        # mbs[0] still holds processed_mb until the next ring pass overwrites it.
        scheduler.mbs = [processed_mb, None]

        with (
            self._patch_clock(clk),
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release_pp",
                return_value=([KVPoll.Success], set()),
            ),
        ):
            clk.set_s(1.0)
            move([r_early], scheduler.disagg_prefill_transfer_queue)
            scheduler._sync_pd_prefill_busy_clock()
            # send_kv skips duplicate last-chunk send for an early-sent rid.
            scheduler.send_kv(r_early, end_idx=len(r_early.origin_input_ids))
            self.assertNotIn("pp_early", scheduler.disagg_prefill_early_sent_rids)

            clk.set_s(2.0)
            done = scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(done, [r_early])
            self.assertEqual(applied_frees, ["deferred_kv_free"])
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)

            # Across [2.0s -> 15.0s] with r_boot in PD_BOOTSTRAP and stale mbs[0],
            # busy counter stays flat at 1_000_000 us.
            clk.set_s(15.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

    @parameterized.expand([("in_place",), ("retract",), ("pp_retract",)])
    def test_pd_prefill_pause_and_resume_during_active_and_bootstrap_only_windows(
        self, mode
    ):
        """Pausing closes the clock; resuming reopens it when non-bootstrap work
        remains, and keeps it closed when only PD_BOOTSTRAP requests exist."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_overlap_mlx = False
        scheduler.decode_offload_manager = None
        scheduler.hisparse_coordinator = None
        scheduler.dllm_config = None
        scheduler.kv_events_publisher = Mock()
        scheduler.metrics_reporter.current_scheduler_metrics_enabled = False
        if mode == "pp_retract":
            enter_scope(self, get_parallel().override(pp_size=2, pp_rank=0))
            scheduler._pp_retract_microbatches = Mock()
            scheduler.running_mbs = []
            scheduler.mbs = []

        active_req = _Request(
            rid="active", owner_list=None, finished=Mock(return_value=False)
        )
        boot_req = _Request(
            rid="boot", owner_list=None, finished=Mock(return_value=False)
        )
        move([active_req], scheduler.waiting_queue)
        move([boot_req], scheduler.disagg_prefill_bootstrap_queue.queue)

        pause_mode = "retract" if mode == "pp_retract" else mode
        with self._patch_clock(clk):
            # Active prefill work [0s -> 1s], paused [1s -> 5s], resumed [5s -> 6s].
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()
            self.pause(scheduler, 1.0, mode=pause_mode, clk=clk)
            clk.set_s(3.0)
            scheduler.prefill_busy_clock.mark_busy(3 * SECOND_NS)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)
            self.resume(scheduler, 5.0, clk=clk)
            clk.set_s(6.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

            # Drain active work at 6.0s so only boot_req in PD_BOOTSTRAP remains.
            scheduler.waiting_queue._leave([active_req])
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

            # Pause [7s -> 12s] and resume during bootstrap-only wait: stays closed!
            self.pause(scheduler, 7.0, mode=pause_mode, clk=clk)
            self.resume(scheduler, 12.0, clk=clk)
            clk.set_s(20.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

            # Bootstrapping boot_req at 21.0s -> 22.0s resumes counting cleanly.
            clk.set_s(21.0)
            move([boot_req], scheduler.waiting_queue)
            scheduler._sync_pd_prefill_busy_clock()
            clk.set_s(22.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 3_000_000)

    def test_unified_and_pd_prefill_role_carry_preserves_continuity(self):
        """Carry busy_us cleanly across NULL -> PREFILL -> NULL without leaking
        bootstrap-only waits or stale unified _prev_prefill_end_ts state."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        boot_req = _Request(
            rid="boot", owner_list=None, finished=Mock(return_value=False)
        )

        with self._patch_clock(clk):
            # 1. Start in unified (NULL) mode: one 0.25s prefill step.
            get_context().override("test", disaggregation_mode="null")
            b_uni_1 = self.make_batch(ForwardMode.EXTEND, launch_ts=0.0)
            clk.set_s(0.0)
            self.launch_batch(scheduler, b_uni_1, 0.0)
            clk.set_s(0.25)
            self.record_result(scheduler, b_uni_1, 0.25)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 250_000)

            # 2. Switch NULL -> PREFILL at 1.0s: carries 250_000 us.
            clk.set_s(1.0)
            busy_us = scheduler._get_total_prefill_busy_us()
            get_context().override("test", disaggregation_mode="prefill")
            scheduler._carry_prefill_busy_us(busy_us)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 250_000)

            # Bootstrap-only wait [1.0s -> 10.0s] stays flat at 250_000 us.
            move([boot_req], scheduler.disagg_prefill_bootstrap_queue.queue)
            clk.set_s(10.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 250_000)

            # Active prefill work [10.0s -> 10.75s] reaches 1_000_000 us.
            move([boot_req], scheduler.waiting_queue)
            scheduler._sync_pd_prefill_busy_clock()
            clk.set_s(10.75)
            scheduler.waiting_queue._leave([boot_req])
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

            # 3. Switch PREFILL -> NULL at 15.0s, then run a 0.125s unified prefill
            # at [20.0s -> 20.125s] without bridging back to 0.25s!
            clk.set_s(15.0)
            busy_us = scheduler._get_total_prefill_busy_us()
            get_context().override("test", disaggregation_mode="null")
            scheduler._carry_prefill_busy_us(busy_us)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

            b_uni_2 = self.make_batch(ForwardMode.EXTEND, launch_ts=20.0)
            clk.set_s(20.0)
            self.launch_batch(scheduler, b_uni_2, 20.0)
            clk.set_s(20.125)
            self.record_result(scheduler, b_uni_2, 20.125)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_125_000)

    def test_on_idle_closes_the_clock_before_the_idle_sleep(self):
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        with self._patch_clock(clk):
            scheduler.prefill_busy_clock.mark_busy(0)
            clk.set_s(100.0)
            # Simulate a 30s sleep followed by a CRIU restore onto a host at 10s
            # before maybe_sleep_on_idle returns.
            scheduler.maybe_sleep_on_idle = Mock(side_effect=lambda: clk.set_s(10.0))
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 100_000_000)
            # Post-restore span [11s -> 14s] counts in full because on_idle
            # rebased _last_close_ns after maybe_sleep_on_idle returned.
            clk.set_s(11.0)
            scheduler.prefill_busy_clock.mark_busy(11 * SECOND_NS)
            clk.set_s(14.0)
            scheduler.prefill_busy_clock.mark_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 103_000_000)

    def _patch_clock(self, clk: _ControllableClock):
        from contextlib import ExitStack

        stack = ExitStack()
        stack.enter_context(
            patch.object(metrics_reporter_module, "ENABLE_METRICS_DEVICE_TIMER", False)
        )
        stack.enter_context(patch("time.monotonic_ns", side_effect=clk.monotonic_ns))
        stack.enter_context(patch("time.monotonic", side_effect=clk.monotonic))
        stack.enter_context(patch("time.sleep", side_effect=lambda _s: None))
        return stack

    def make_reporter(self):
        reporter = SimpleNamespace(
            scheduler=SimpleNamespace(enable_fpm=False),
            enable_metrics=False,
            current_scheduler_metrics_enabled=False,
            _maybe_log_idle_metrics=Mock(),
        )
        for name in (
            "record_scheduler_active",
            "record_scheduler_idle",
            "_record_scheduler_time",
        ):
            method = getattr(SchedulerMetricsReporter, name)
            setattr(reporter, name, MethodType(method, reporter))
        return reporter

    def make_disagg_prefill_state_scheduler(self):
        scheduler = Scheduler.__new__(Scheduler)
        get_context().override("test", disaggregation_mode="prefill")
        scheduler.prefill_busy_clock = PrefillBusyClock()
        scheduler.total_prefill_busy_us = 0
        scheduler.total_prefill_uncached_tokens = 0
        scheduler.decode_moment_totals = [0.0] * 6
        scheduler._prev_step = None
        scheduler._prev_prefill_end_ts = None
        scheduler._sched_idled = False
        scheduler.forward_ct = 0
        scheduler.processed_tokens_counter = 0
        scheduler.gracefully_exit = False
        scheduler.pause_state = PauseState()
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.is_generation = True
        scheduler.dllm_config = None
        scheduler.uocr_runtime = None
        scheduler.hisparse_coordinator = None
        scheduler.decode_offload_manager = None
        scheduler.disagg_decode_prealloc_queue = None
        scheduler.disagg_decode_transfer_queue = None
        scheduler.scheduler_stage_metrics = None
        scheduler.metrics_reporter = self.make_reporter()
        scheduler.dp_attn_adapter = SimpleNamespace(
            drop_sync_wait_carry=Mock(),
            maybe_prepare_mlp_sync_batch=lambda batch: batch,
            shutdown_vote_pending=lambda: False,
        )
        scheduler.deferred_responses = SimpleNamespace(
            stream_released=Mock(),
            has_pending=Mock(return_value=False),
            request_lists=lambda: {
                ListKind.DEFERRED: IndexedReqList(ListKind.DEFERRED)
            },
        )
        scheduler.maybe_send_health_check_signal = Mock()
        scheduler._last_stall_publish_ts = float("-inf")
        scheduler.publish_load_snapshot = Mock(return_value=None)
        scheduler.load_publisher = SimpleNamespace(publish_load_stat=Mock())
        scheduler.load_inquirer = SimpleNamespace(get_loads=Mock())
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_hicache_storage = False
        scheduler.enable_lmcache = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.enable_unified_memory = False
        scheduler.enable_staging = False
        scheduler.enable_continuous_input_polling = False
        scheduler.request_receiver = SimpleNamespace(
            recv_requests=Mock(return_value=[]),
            has_pending=Mock(return_value=False),
            wait_for_progress=Mock(),
        )
        scheduler._poll_timeout_aborts = Mock(return_value=[])
        scheduler.invariant_checker = Mock()
        scheduler.gc_controller = Mock()
        scheduler.kv_events_publisher = Mock()
        scheduler.new_token_ratio_tracker = Mock()
        scheduler.maybe_sleep_on_idle = Mock()
        scheduler.scripted_scheduler_hook = SimpleNamespace(
            on_run_batch=Mock(side_effect=_BeforeModelForward)
        )
        scheduler.profiler_manager = SimpleNamespace(_profile_batch_predicate=Mock())
        scheduler.running_batch = ScheduleBatch(reqs=[])
        scheduler.last_batch = None
        scheduler.result_queue = deque()
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.grammar_manager = SimpleNamespace(
            grammar_queue=IndexedReqList(ListKind.GRAMMAR)
        )
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler._pending_chunked_abort_req = None
        scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
        scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=IndexedReqList(ListKind.PD_BOOTSTRAP),
            room_waiters=IndexedReqList(
                ListKind.PD_ROOM_WAITERS, req_of=lambda waiter: waiter[0]
            ),
            move_bootstrapped=Mock(return_value=[]),
        )
        scheduler.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )
        scheduler.get_next_disagg_prefill_batch_to_run = Mock(
            side_effect=lambda running_batch, last_batch, **kw: SimpleNamespace(
                running_batch=running_batch, batch_to_run=None
            )
        )
        scheduler.dp_tp_group = SimpleNamespace(world_size=1)
        scheduler.attn_cp_cpu_group = None
        scheduler.attn_tp_cpu_group = None
        scheduler.tp_size = 1
        scheduler.transfer_backend = None
        scheduler.output_streamer = SimpleNamespace(stream_output=Mock())
        scheduler._release_mm_inputs = Mock()
        scheduler.request_retirer = SimpleNamespace(
            release=lambda req, checkpoint=False: (
                req.owner_list._leave([req]) if req.owner_list is not None else None
            )
        )
        scheduler.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: 8,
            alloc=lambda: 0,
            free=Mock(),
        )
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        return scheduler

    def _bind_real_bootstrap_queue(self, scheduler):
        bq = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        bq.scheduler = scheduler
        bq.scheduler_stage_metrics = None
        bq.pp_size = 1
        bq.pp_rank = 0
        bq.queue = scheduler.disagg_prefill_bootstrap_queue.queue
        bq.room_waiters = scheduler.disagg_prefill_bootstrap_queue.room_waiters
        bq.req_to_metadata_buffer_idx_allocator = (
            scheduler.req_to_metadata_buffer_idx_allocator
        )
        bq.kv_manager = SimpleNamespace(deferred_bootstrap=None)
        scheduler.disagg_prefill_bootstrap_queue = bq
        return bq

    def _make_pd_req(self, rid: str, sender):
        time_stats = SimpleNamespace(
            set_bootstrap_done_time=Mock(),
            set_wait_queue_entry_time=Mock(),
            set_prefill_kv_transfer_finish_time=Mock(),
            set_completion_time=Mock(),
            compute_and_observe_kv_transfer_metrics=Mock(return_value=None),
        )
        state = {"finished": False}
        return _Request(
            rid=rid,
            owner_list=None,
            bootstrap_room=hash(rid) & 0xFFFF,
            bootstrap_host="127.0.0.1",
            disagg_kv_sender=sender,
            pending_bootstrap=True,
            kv_sent_on_transfer_info=False,
            is_retracted=False,
            prefill_attempt_count=0,
            metadata_buffer_index=-1,
            origin_input_ids=[1, 2, 3, 4],
            start_send_idx=0,
            disagg_decode_prefix_len=0,
            return_routed_experts=False,
            return_logprob=False,
            finished_reason=None,
            inflight_steps=0,
            time_stats=time_stats,
            finish_outside_step=lambda reason: state.__setitem__("finished", True),
            finished=lambda: state["finished"],
        )

    def pause(self, scheduler, paused_at, mode="in_place", clk=None):
        if clk is not None:
            clk.set_s(paused_at)
            Scheduler.pause_generation(scheduler, PauseGenerationReqInput(mode=mode))
            return
        with (
            patch(
                "sglang.srt.managers.scheduler_components.pause_state.time.monotonic",
                return_value=paused_at,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.prefill_busy_clock.time.monotonic_ns",
                return_value=int(paused_at * SECOND_NS),
            ),
        ):
            Scheduler.pause_generation(scheduler, PauseGenerationReqInput(mode=mode))

    def resume(self, scheduler, resumed_at, clk=None):
        if clk is not None:
            clk.set_s(resumed_at)
            Scheduler.continue_generation(
                scheduler, ContinueGenerationReqInput(torch_empty_cache=False)
            )
            return
        with (
            patch(
                "sglang.srt.managers.scheduler_components.pause_state.time.monotonic",
                return_value=resumed_at,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.prefill_busy_clock.time.monotonic_ns",
                return_value=int(resumed_at * SECOND_NS),
            ),
        ):
            Scheduler.continue_generation(
                scheduler, ContinueGenerationReqInput(torch_empty_cache=False)
            )

    def pause_and_resume(self, scheduler, paused_at, resumed_at):
        self.pause(scheduler, paused_at)
        self.resume(scheduler, resumed_at)

    def make_batch(self, mode, *, launch_ts=None, extend_num_tokens=1024):
        return ScheduleBatch(
            reqs=[
                _Request(
                    rid="request", finished=Mock(return_value=False), inflight_steps=0
                )
            ],
            forward_mode=mode,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            launch_ts=launch_ts,
            extend_num_tokens=extend_num_tokens,
        )

    def make_batches(self, mode):
        return [
            self.make_batch(mode, launch_ts=launch_ts)
            for launch_ts in LAUNCH_TIMESTAMPS
        ]

    def run_and_check(
        self, scheduler, event_loop, mode, after_idle, poll_pending_copy=False
    ):
        observed_idle_flags = []
        observed_iters = []
        copy_events = []

        def run_batch(batch, pp_proxy_tensors=None):
            # Exercise the real timestamp, iteration, and flag handoff.
            self.launch_batch(
                scheduler, batch, batch.launch_ts, pp_proxy_tensors=pp_proxy_tensors
            )
            copy_done = Mock(
                query=Mock(
                    return_value=True,
                    side_effect=[False, True] if poll_pending_copy else None,
                )
            )
            copy_events.append(copy_done)
            return GenerationBatchResult(copy_done=copy_done)

        def process_batch_result(batch, result):
            observed_idle_flags.append(batch.after_idle_gap)
            observed_iters.append(batch.forward_iter)
            self.record_result(
                scheduler,
                batch,
                RESULT_TIMESTAMPS[batch.forward_iter - 1],
                result=result,
            )

        scheduler.run_batch = run_batch
        scheduler.process_batch_result = process_batch_result
        with (
            get_parallel().override(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0),
            self.assertRaises(StopIteration),
        ):
            event_loop(scheduler)

        if poll_pending_copy:
            self.assertTrue(all(event.query.call_count > 1 for event in copy_events))
        self.assertEqual(observed_idle_flags, [False, False, after_idle, False])
        self.assertEqual(scheduler.forward_ct, 4)
        self.assertEqual(observed_iters, [1, 2, 3, 4])
        if (
            mode == ForwardMode.EXTEND
            and scheduler.disaggregation_mode == DisaggregationMode.PREFILL
        ):
            # PD prefill busy time is the busy clock; steps only credit tokens.
            self.assertEqual(scheduler.total_prefill_busy_us, 0)
            self.assertEqual(
                scheduler.total_prefill_uncached_tokens,
                len(LAUNCH_TIMESTAMPS) * 1024,
            )
        elif mode == ForwardMode.EXTEND:
            # A prefill is charged from the previous prefill's result, or from
            # its own launch when none applies -- the first one, or after a gap.
            expected_intervals = [
                RESULT_TIMESTAMPS[0] - LAUNCH_TIMESTAMPS[0],
                RESULT_TIMESTAMPS[1] - RESULT_TIMESTAMPS[0],
                RESULT_TIMESTAMPS[2]
                - (LAUNCH_TIMESTAMPS[2] if after_idle else RESULT_TIMESTAMPS[1]),
                RESULT_TIMESTAMPS[3] - RESULT_TIMESTAMPS[2],
            ]
            self.assertEqual(
                scheduler.total_prefill_busy_us, total_us(expected_intervals)
            )
            # Every prefill contributes its tokens; only the span is gap-aware.
            self.assertEqual(
                scheduler.total_prefill_uncached_tokens,
                len(LAUNCH_TIMESTAMPS) * 1024,
            )
        else:
            # Decode keeps launch-to-launch cadence and drops non-contiguous steps.
            expected_intervals = [
                LAUNCH_TIMESTAMPS[1] - LAUNCH_TIMESTAMPS[0],
                LAUNCH_TIMESTAMPS[3] - LAUNCH_TIMESTAMPS[2],
            ]
            if not after_idle:
                expected_intervals.append(LAUNCH_TIMESTAMPS[2] - LAUNCH_TIMESTAMPS[1])
            self.assertEqual(scheduler.decode_moment_totals[0], len(expected_intervals))
            self.assertEqual(
                scheduler.decode_moment_totals[2], total_us(expected_intervals)
            )

    def launch_batch(self, scheduler, batch, launch_ts, *, pp_proxy_tensors=None):
        # Only model execution is stopped, at the scripted pre-forward hook.
        with patch(
            "sglang.srt.managers.scheduler.time.monotonic", return_value=launch_ts
        ):
            with self.assertRaises(_BeforeModelForward):
                Scheduler.run_batch(scheduler, batch, pp_proxy_tensors)

    def record_result(self, scheduler, batch, result_ts, *, result=None):
        # Prefill accounting reads the clock again when the result lands.
        with patch(
            "sglang.srt.managers.scheduler.time.monotonic", return_value=result_ts
        ):
            scheduler._record_step_counters(
                batch, GenerationBatchResult() if result is None else result
            )

    def make_scheduler(self, schedule):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_unified_cache_external_linker = False
        scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
        scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        scheduler.tp_size = get_parallel().tp_size
        scheduler.dp_tp_group = SimpleNamespace(
            world_size=get_parallel().attn_tp_size
            if get_parallel().attn_dp_enabled
            else get_parallel().tp_size
        )
        scheduler.gracefully_exit = False
        scheduler.pause_state = PauseState()
        scheduler._sched_idled = False
        scheduler._prev_step = None
        scheduler._prev_prefill_end_ts = None
        scheduler.forward_ct = 0
        scheduler.processed_tokens_counter = 0
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.enable_continuous_input_polling = False
        scheduler.is_generation = True
        scheduler.dllm_config = None
        get_context().override("test", disaggregation_mode="prefill")
        scheduler._poll_timeout_aborts = Mock(return_value=[])
        scheduler.scheduler_stage_metrics = None
        scheduler.prefill_busy_clock = PrefillBusyClock()
        scheduler.metrics_reporter = SimpleNamespace(record_scheduler_active=Mock())
        scheduler.invariant_checker = Mock()
        scheduler.scripted_scheduler_hook = SimpleNamespace(
            on_run_batch=Mock(side_effect=_BeforeModelForward)
        )
        scheduler.profiler_manager = SimpleNamespace(_profile_batch_predicate=Mock())
        scheduler.total_prefill_busy_us = 0
        scheduler.total_prefill_uncached_tokens = 0
        scheduler.decode_moment_totals = [0.0] * 6
        scheduler.running_batch = ScheduleBatch(reqs=[])
        scheduler.last_batch = None
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler._pending_chunked_abort_req = None
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.disagg_prefill_transfer_queue = []
        scheduler.disagg_decode_transfer_queue = SimpleNamespace(
            queue=[], staging_handler=None
        )
        scheduler.enable_staging = False
        scheduler.request_receiver = SimpleNamespace(
            recv_requests=Mock(side_effect=[[]] * len(schedule) + [StopIteration])
        )
        scheduler.process_input_requests = Mock()
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            move_bootstrapped=Mock(return_value=[])
        )
        scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
            prefetch_prefill_dp_rank_queries=Mock(), queue=[]
        )
        scheduler.process_decode_queue = Mock(return_value=False)
        scheduler.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )
        scheduled_batches = iter(schedule)
        # Intake ends the test; extra admission attempts simply find no work.
        next_plan = Mock(
            side_effect=lambda *args, **kwargs: SimpleNamespace(
                running_batch=scheduler.running_batch,
                batch_to_run=next(scheduled_batches, None),
            )
        )
        scheduler.get_next_disagg_prefill_batch_to_run = next_plan
        scheduler.get_next_disagg_decode_batch_to_run = next_plan
        scheduler.get_next_batch_to_run = next_plan
        scheduler.get_new_batch_prefill = next_plan
        scheduler.should_process_last_batch_early = Mock(return_value=False)
        scheduler._war_barrier_is_coarse = Mock(return_value=True)
        scheduler._apply_war_barrier = Mock()
        scheduler.process_disagg_prefill_transfer_queue = Mock()
        scheduler.on_idle = Mock()
        return scheduler

    def prepare_pp_scheduler(self, scheduler):
        enter_scope(self, get_parallel().override(pp_size=2, pp_rank=0))
        scheduler.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)
        scheduler.token_to_kv_pool_allocator = None
        scheduler.forward_stream_ctx = nullcontext()
        scheduler.forward_stream = Mock()
        scheduler.schedule_stream = Mock()
        scheduler.device_module = SimpleNamespace(Event=Mock, current_stream=Mock())
        scheduler._pp_recv_proxy_tensors = Mock(return_value=None)
        scheduler._pp_commit_comm_work = Mock()
        scheduler._pp_prepare_tensor_dict = Mock(return_value={})
        scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = Mock(
            return_value=(None, GenerationBatchResult(), Mock())
        )
        scheduler._pp_pd_get_retract_ids = Mock(return_value=None)
        scheduler._pp_pd_get_prealloc_ids = Mock(return_value=None)
        scheduler._pp_pd_get_decode_transferred_ids = Mock(return_value=None)
        scheduler._pp_pd_send_consensus_bootstrapped_ids = Mock(return_value=([], None))
        scheduler._pp_pd_send_consensus_release_ids = Mock(return_value=([], None))
        scheduler.process_prefill_chunk = Mock()
        scheduler._process_hicache_events = Mock()
        scheduler.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch
        )
        scheduler.disagg_prefill_transfer_queue = []
        scheduler.disagg_decode_transfer_queue = SimpleNamespace(
            queue=[], staging_handler=None
        )


class TestPrefillBusyClock(CustomTestCase):
    def test_head_tail_and_long_spans_count_but_idle_does_not(self):
        clock = PrefillBusyClock()
        clock._mark_busy(0, 0)
        clock._mark_busy(int(0.05 * SECOND_NS), int(0.05 * SECOND_NS))
        self.assertEqual(clock._read_us(int(1.5 * SECOND_NS)), 1_500_000)
        clock._mark_idle(3 * SECOND_NS)
        self.assertEqual(clock._read_us(10 * SECOND_NS), 3_000_000)
        clock._mark_busy(10 * SECOND_NS, 10 * SECOND_NS)
        clock._mark_idle(13 * SECOND_NS)
        self.assertEqual(clock._read_us(20 * SECOND_NS), 6_000_000)

    def test_a_backdated_receive_does_not_reopen_closed_time(self):
        clock = PrefillBusyClock()
        clock._mark_busy(0, 0)
        clock._mark_idle(5 * SECOND_NS)
        clock._mark_busy(4 * SECOND_NS, 5 * SECOND_NS)
        clock._mark_idle(6 * SECOND_NS)
        self.assertEqual(clock._read_us(6 * SECOND_NS), 6_000_000)

    def test_resume_without_busy_work_stays_closed_and_fences_paused_window(self):
        clock = PrefillBusyClock()
        clock._mark_busy(0, 0)
        clock._pause(SECOND_NS)
        # Resuming while only bootstrap waiters exist keeps the clock closed,
        # and a receive stamped inside the pause window cannot leak pre-resume time.
        clock._resume(5 * SECOND_NS, busy=False)
        self.assertEqual(clock._read_us(int(5.5 * SECOND_NS)), 1_000_000)
        clock._mark_busy(4 * SECOND_NS, int(5.5 * SECOND_NS))
        self.assertEqual(clock._read_us(6 * SECOND_NS), 2_000_000)

    def test_restart_drops_counted_time_and_keeps_a_pause(self):
        clock = PrefillBusyClock()
        clock._mark_busy(0, 0)
        clock._pause(SECOND_NS)
        clock._restart(7, 2 * SECOND_NS)
        clock._mark_busy(3 * SECOND_NS, 3 * SECOND_NS)
        self.assertEqual(clock._read_us(4 * SECOND_NS), 7)
        clock._resume(5 * SECOND_NS, busy=True)
        self.assertEqual(clock._read_us(6 * SECOND_NS), 1_000_007)

    def test_a_receive_from_before_a_restart_counts_from_the_restart(self):
        clock = PrefillBusyClock()
        clock._restart(7, 2 * SECOND_NS)
        clock._mark_busy(SECOND_NS, 2 * SECOND_NS)
        self.assertEqual(clock._read_us(3 * SECOND_NS), 1_000_007)

    def test_reads_never_decrease_and_survive_idle_read_clock_rollback(self):
        clk = _ControllableClock(0)
        clock = PrefillBusyClock()
        with patch(
            "sglang.srt.managers.scheduler_components.prefill_busy_clock.time.monotonic_ns",
            side_effect=clk.monotonic_ns,
        ):
            clk.set_s(0.0)
            clock.mark_busy(0)
            clk.set_s(1.0)
            reads = [clock.read_us()]
            clk.set_s(100.0)
            clock.mark_idle()
            reads.append(clock.read_us())
            # CRIU restore onto a host at 10s followed by an idle read_us()
            # (without another mark_idle) rebases _last_close_ns so [11s -> 14s]
            # counts in full.
            clk.set_s(10.0)
            reads.append(clock.read_us())
            clk.set_s(11.0)
            clock.mark_busy(11 * SECOND_NS)
            clk.set_s(14.0)
            clock.mark_idle()
            reads.append(clock.read_us())
        self.assertEqual(reads, [1_000_000, 100_000_000, 100_000_000, 103_000_000])

    def test_open_span_clock_rollback_across_read_and_mark_busy_preserves_banked_time(
        self,
    ):
        clk = _ControllableClock(0)
        with patch(
            "sglang.srt.managers.scheduler_components.prefill_busy_clock.time.monotonic_ns",
            side_effect=clk.monotonic_ns,
        ):
            # Sequence A: open@0s -> read@100s -> rollback -> mark_busy@10s -> pause@15s.
            clock_a = PrefillBusyClock()
            clk.set_s(0.0)
            clock_a.mark_busy(0)
            clk.set_s(100.0)
            self.assertEqual(clock_a.read_us(), 100_000_000)
            clk.set_s(10.0)
            clock_a.mark_busy()
            clk.set_s(15.0)
            clock_a.pause()
            self.assertEqual(clock_a.read_us(), 105_000_000)

            # Sequence B: open@0s -> read@100s -> rollback -> read@10s -> close@15s,
            # plus a stale pre-rollback event_ns after close clamps to post-restore now.
            clock_b = PrefillBusyClock()
            clk.set_s(0.0)
            clock_b.mark_busy(0)
            clk.set_s(100.0)
            self.assertEqual(clock_b.read_us(), 100_000_000)
            clk.set_s(10.0)
            self.assertEqual(clock_b.read_us(), 100_000_000)
            clk.set_s(15.0)
            clock_b.mark_idle()
            self.assertEqual(clock_b.read_us(), 105_000_000)
            clk.set_s(16.0)
            clock_b.mark_busy(99 * SECOND_NS)
            clk.set_s(18.0)
            self.assertEqual(clock_b.read_us(), 107_000_000)

            # Sequence C: close@2s -> idle read@100s -> restore@10s -> stale event_ns=5s.
            clock_c = PrefillBusyClock()
            clk.set_s(0.0)
            clock_c.mark_busy(0)
            clk.set_s(2.0)
            clock_c.mark_idle()
            clk.set_s(100.0)
            self.assertEqual(clock_c.read_us(), 2_000_000)
            clk.set_s(10.0)
            clock_c.mark_busy(5 * SECOND_NS)
            self.assertEqual(clock_c.read_us(), 2_000_000)
            clk.set_s(12.0)
            clock_c.mark_idle()
            self.assertEqual(clock_c.read_us(), 4_000_000)


class TestPrefillOverlapShutdownVote(CustomTestCase):
    """On shutdown the overlap prefill loop launches nothing new, yet still runs
    the one batch selection whose MLP-sync gather carries a group-local
    ShutdownReq to the other attention-DP ranks."""

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology(role="scheduler"))

    def _selections_after_shutdown(self, vote_pending: bool) -> int:
        scheduler = TestSchedulerIdleStepCounters.make_scheduler(self, [None])

        def honor_shutdown(**kwargs):
            scheduler.gracefully_exit = True
            return True

        scheduler.ingest_requests = Mock(side_effect=honor_shutdown)
        scheduler.dp_attn_adapter = SimpleNamespace(
            shutdown_vote_pending=lambda: vote_pending
        )
        Scheduler.event_loop_overlap_disagg_prefill(scheduler)
        return scheduler.get_next_disagg_prefill_batch_to_run.call_count

    def test_unsent_vote_still_reaches_the_gather(self):
        self.assertEqual(self._selections_after_shutdown(vote_pending=True), 1)

    def test_no_new_selection_without_a_vote_to_send(self):
        self.assertEqual(self._selections_after_shutdown(vote_pending=False), 0)


if __name__ == "__main__":
    unittest.main()
