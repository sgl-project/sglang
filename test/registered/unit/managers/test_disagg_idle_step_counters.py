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

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    ResumeMemoryOccupationReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import (
    metrics_reporter as metrics_reporter_module,
)
from sglang.srt.managers.scheduler_components.inflight_steps import (
    InflightStep,
    InflightSteps,
)
from sglang.srt.managers.scheduler_components.kv_release_gate import KVReleaseGate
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
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import leaving_retirer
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
        self.assertEqual(
            scheduler.total_prefill_attention_pairs, 2 * (1024 * 1025 // 2)
        )
        self.assertEqual(scheduler.total_prefill_steps, 2)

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
            get_max_running_requests=lambda: 10,
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (0, 0.0)
                )
            ),
            tp_worker=None,
            draft_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            tree_cache=SimpleNamespace(
                waiting_storage_span=lambda handle: None,
                storage_metrics_collector=None,
            ),
            schedule_planner=SimpleNamespace(
                waiting_queue_prefix_matched=lambda queue: True
            ),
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
            disagg_prefill_bootstrap_queue=SimpleNamespace(num_reserved_reqs=0),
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
            prefix_lens=[0],
            extend_lens=[16384],
        )
        b2 = ScheduleBatch(
            reqs=[r2],
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            extend_num_tokens=4096,
            prefix_lens=[0],
            extend_lens=[4096],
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
            leaving_retirer().release(r1)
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
            queued_backups={},
            ongoing_write_through={},
            ongoing_load_back={},
            ongoing_prefetch={},
            ongoing_backup={},
            buffer_pipeline=bp,
            wait_fenced_writes=Mock(),
        )
        tc.transfers_in_flight = lambda: bool(
            tc.queued_backups
            or tc.ongoing_write_through
            or tc.ongoing_load_back
            or tc.ongoing_backup
            or tc.ongoing_prefetch
            or not bp.is_idle()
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

            # Reserved PD_BOOTSTRAP owner (#59068): once req already holds its
            # decode reservation (pending_bootstrap=False) while its parked hit
            # waits for host bounce allocation, the allocation wait counts!
            req.cache_request_handle = "handle_2"
            req.pending_bootstrap = False
            clk.set_s(41.0)
            scheduler.on_idle()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)
            clk.set_s(41.5)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_200_000)

            # PP HiCache prefetch tickets (HybridCacheController.submit_prefetch +
            # pp_prefetch_command_thread_func + prefetch_sync_thread_func +
            # bind_pp_prefetch_decision + has_active_pp_prefetch_tickets):
            # count active storage query + queued read I/O in O(1) without
            # scanning skipped decisions or completed tickets held for decode,
            # exclude completed/consumed/cancelled/skipped/health-check tickets,
            # and cover PP>0 pre-broadcast TICKETED decisions.
            import threading
            from array import array
            from queue import Queue
            from types import MethodType

            import torch

            from sglang.srt.managers.cache_controller import PrefetchAck
            from sglang.srt.managers.scheduler_components.prefill_busy_clock import (
                track_pd_prefill_sync_work,
            )
            from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
            from sglang.srt.mem_cache.hicache_storage import (
                HiCacheStorageConfig,
                PoolName,
            )
            from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
                HybridCacheController,
                PPPrefetchDecision,
            )
            from sglang.srt.mem_cache.radix_cache import RadixKey
            from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

            class _CountingDict(dict):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.iter_visits = 0

                def __iter__(self):
                    for k in super().__iter__():
                        self.iter_visits += 1
                        yield k

                def items(self):
                    self.iter_visits += len(self)
                    return super().items()

                def values(self):
                    self.iter_visits += len(self)
                    return super().values()

                def keys(self):
                    self.iter_visits += len(self)
                    return super().keys()

            class _CountingSet(set):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.iter_visits = 0

                def __iter__(self):
                    for item in super().__iter__():
                        self.iter_visits += 1
                        yield item

            clk_pp = _ControllableClock(0)
            sched_pp = self.make_disagg_prefill_state_scheduler()
            sched_pp.running_mbs = []
            sched_pp.mbs = []
            self._bind_real_bootstrap_queue(sched_pp)
            sched_pp.enable_hierarchical_cache = True
            sched_pp.enable_hicache_storage = True
            sched_pp.enable_unified_cache_external_linker = False
            sched_pp.enable_lmcache = False
            pp_req = _Request(
                rid="pp_ticket_req",
                owner_list=None,
                finished=Mock(return_value=False),
            )
            move([pp_req], sched_pp.disagg_prefill_bootstrap_queue.queue)

            pp_states = _CountingDict()
            pp_decisions = _CountingDict()
            active_rids = _CountingSet()
            cc = SimpleNamespace(
                page_size=4,
                prefetch_threshold=4,
                storage_config=HiCacheStorageConfig(
                    tp_rank=0,
                    tp_size=1,
                    pp_rank=0,
                    pp_size=4,
                    attn_cp_rank=0,
                    attn_cp_size=1,
                    is_mla_model=False,
                    enable_storage_metrics=False,
                    is_page_first_layout=False,
                    model_name=None,
                ),
                pp_prefetch_command_group="command",
                pp_prefetch_states=pp_states,
                pp_prefetch_decisions=pp_decisions,
                _active_pp_prefetch_rids=active_rids,
                pp_prefetch_state_lock=threading.Lock(),
                pp_prefetch_command_queue=Queue(),
                prefetch_buffer=Queue(),
                prefetch_sync_queue=Queue(),
                ack_prefetch_queue=Queue(),
                storage_stop_event=threading.Event(),
                prefetch_tokens_occupied=0,
                mem_pool_host=SimpleNamespace(
                    available_size=lambda pool=None: 1 << 20,
                    alloc=lambda size, pool=None: torch.arange(size),
                    free=Mock(),
                    get_pool=lambda _name: SimpleNamespace(page_size=4),
                ),
                storage_backend=SimpleNamespace(consumes_kv_hints=lambda: False),
                _reduce_prefetch_ack=Mock(),
            )
            for name in (
                "_sync_active_pp_prefetch_rid",
                "bind_pp_prefetch_decision",
                "has_active_pp_prefetch_tickets",
                "submit_prefetch",
                "_allocate_pp_prefetch_buffers",
                "_free_pp_prefetch_state",
                "take_ready_pp_prefetch",
                "release_pp_prefetch",
                "pp_prefetch_command_thread_func",
                "prefetch_sync_thread_func",
            ):
                setattr(cc, name, MethodType(getattr(HybridCacheController, name), cc))
            cc._sync_prefetch_hit_query = lambda _op, hit_count: hit_count

            def _complete_pp_acks(*acks):
                for ack in acks:
                    cc.prefetch_sync_queue.put(ack)
                remaining = [True] * len(acks) + [False]
                it = iter(remaining)
                cc._sync_thread_should_run = lambda: next(it, False)
                cc.prefetch_sync_thread_func()

            query_busy_states = []

            def _pp_query(operation):
                sched_pp._sync_pd_prefill_busy_clock()
                query_busy_states.append(sched_pp._has_pd_prefill_busy_work())
                clk_pp.advance_s(0.25)
                sched_pp._sync_pd_prefill_busy_clock()
                operation.query_pool_hit_pages = {PoolName.KV: 2}
                return ["h0", "h1"], 8

            cc._storage_hit_query = _pp_query

            sched_pp.tree_cache = SimpleNamespace(
                enable_storage=True,
                queued_backups={},
                ongoing_write_through={},
                ongoing_load_back={},
                ongoing_backup={},
                ongoing_prefetch={},
                transfers_in_flight=lambda: False,
                cache_controller=cc,
                buffer_pipeline=SimpleNamespace(
                    ongoing_buffer_load_back=set(),
                    pending_write_queue=deque(),
                    inflight_backup_node_ids=(),
                    ongoing_write_through=set(),
                    ongoing_backup=set(),
                    pending_hit_allocs=deque(),
                ),
            )
            sched_pp.tree_cache.bind_prefetch_ticket = MethodType(
                UnifiedRadixCache.bind_prefetch_ticket, sched_pp.tree_cache
            )
            with (
                get_parallel().override(pp_size=4, pp_rank=0),
                self._patch_clock(clk_pp),
                patch.object(torch.distributed, "get_rank", return_value=0),
                patch.object(
                    torch.distributed,
                    "get_process_group_ranks",
                    return_value=[0, 1, 2, 3],
                ),
                patch(
                    f"{HybridCacheController.__module__}.broadcast_pyobj",
                    side_effect=lambda objects, *_a, **_kw: objects,
                ),
            ):
                clk_pp.set_s(1.0)
                submission = cc.submit_prefetch(
                    CacheRequestHandle("pp_ticket_req", 0),
                    RadixKey(array("q", range(8))),
                    "ab" * 32,
                    None,
                    [0, 1, 2, 3],
                    None,
                )
                self.assertTrue(submission.decision)
                self.assertEqual(len(sched_pp.tree_cache.ongoing_prefetch), 0)
                sched_pp._sync_pd_prefill_busy_clock(open_at_ns=clk_pp.now_ns)
                self.assertTrue(sched_pp._has_pd_prefill_busy_work())

                # Run production pp_prefetch_command_thread_func: 250 ms query +
                # 8-token host allocation + queued read onto prefetch_buffer.
                cc.pp_prefetch_command_queue.put(None)
                cc.pp_prefetch_command_thread_func()
                self.assertEqual(query_busy_states, [True])
                self.assertEqual(cc.prefetch_buffer.qsize(), 1)
                queued_op = cc.prefetch_buffer.get_nowait()
                self.assertEqual(len(queued_op.host_indices), 8)
                self.assertTrue(sched_pp._has_pd_prefill_busy_work())

                # 150 ms queued storage read before completion ACK sets ready_event.
                clk_pp.advance_s(0.15)
                sched_pp._sync_pd_prefill_busy_clock()
                self.assertEqual(sched_pp._get_total_prefill_busy_us(), 400_000)

                # Production prefetch_sync_thread_func completes the ticket;
                # completed hit sits waiting solely for decode room.
                _complete_pp_acks(
                    PrefetchAck(
                        rid="pp_ticket_req",
                        operation=queued_op,
                        completed_tokens=8,
                        completed_req=True,
                    )
                )
                sched_pp._sync_pd_prefill_busy_clock()
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(sched_pp._get_total_prefill_busy_us(), 400_000)

                # 30 s of pure decode backpressure adds 0 busy time.
                clk_pp.advance_s(30.0)
                sched_pp.on_idle()
                self.assertEqual(sched_pp._get_total_prefill_busy_us(), 400_000)

                # Backlog scaling regression: 256 SKIPPED decisions + 256
                # completed PP tickets held for unreserved PD_BOOTSTRAP must
                # incur ZERO dict scans across 64 skipped arrivals through
                # Scheduler._bind_pp_arrival_prefetch and repeated on_idle().
                for i in range(256):
                    skip_req = _Request(
                        rid=f"skip_backlog_{i}",
                        owner_list=None,
                        finished=Mock(return_value=False),
                    )
                    move([skip_req], sched_pp.disagg_prefill_bootstrap_queue.queue)
                    sched_pp.tree_cache.bind_prefetch_ticket(skip_req.rid, False)
                cc._storage_hit_query = lambda op: (
                    setattr(op, "query_pool_hit_pages", {PoolName.KV: 2})
                    or ["h0", "h1"],
                    8,
                )
                done_acks = []
                for i in range(256):
                    rid = f"done_backlog_{i}"
                    done_req = _Request(
                        rid=rid,
                        owner_list=None,
                        finished=Mock(return_value=False),
                    )
                    move([done_req], sched_pp.disagg_prefill_bootstrap_queue.queue)
                    sub = cc.submit_prefetch(
                        CacheRequestHandle(rid, 0),
                        RadixKey(array("q", range(8))),
                        "ab" * 32,
                        None,
                        [0, 1, 2, 3],
                        None,
                    )
                    done_acks.append(
                        PrefetchAck(
                            rid=rid,
                            operation=sub.operation,
                            completed_tokens=8,
                            completed_req=True,
                        )
                    )
                cc.pp_prefetch_command_queue.put(None)
                cc.pp_prefetch_command_thread_func()
                while not cc.prefetch_buffer.empty():
                    cc.prefetch_buffer.get_nowait()
                _complete_pp_acks(*done_acks)
                sched_pp._sync_pd_prefill_busy_clock()
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(len(cc._active_pp_prefetch_rids), 0)

                pp_states.iter_visits = 0
                pp_decisions.iter_visits = 0
                base_us = sched_pp._get_total_prefill_busy_us()

                def _miss_prefetch(req):
                    with track_pd_prefill_sync_work(sched_pp, req):
                        clk_pp.advance_s(0.001)
                    return None

                sched_pp._prefetch_kvcache = _miss_prefetch
                for i in range(64):
                    arr_req = _Request(
                        rid=f"skip_arrival_{i}",
                        owner_list=None,
                        finished=Mock(return_value=False),
                    )
                    recv_stub = SimpleNamespace(pp_prefetch_ticketed=None)
                    Scheduler._bind_pp_arrival_prefetch(sched_pp, arr_req, recv_stub)
                    self.assertFalse(recv_stub.pp_prefetch_ticketed)
                    move([arr_req], sched_pp.disagg_prefill_bootstrap_queue.queue)
                for _ in range(10):
                    clk_pp.advance_s(0.05)
                    sched_pp.on_idle()

                self.assertEqual(pp_decisions.iter_visits, 0)
                self.assertEqual(pp_states.iter_visits, 0)
                self.assertEqual(
                    sched_pp._get_total_prefill_busy_us(), base_us + 64_000
                )

                # One active ticket alongside the 320 skipped + 257 completed
                # backlog flips busy to True and back to False with 0 scans.
                active_sub = cc.submit_prefetch(
                    CacheRequestHandle("active_over_backlog", 0),
                    RadixKey(array("q", range(8))),
                    "ab" * 32,
                    None,
                    [0, 1, 2, 3],
                    None,
                )
                self.assertTrue(sched_pp._has_pd_prefill_busy_work())
                _complete_pp_acks(
                    PrefetchAck(
                        rid="active_over_backlog",
                        operation=active_sub.operation,
                        completed_tokens=8,
                        completed_req=True,
                    )
                )
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(pp_decisions.iter_visits, 0)
                self.assertEqual(pp_states.iter_visits, 0)

                # Consumed ticket and health-check tickets do not count.
                self.assertIsNotNone(cc.take_ready_pp_prefetch("pp_ticket_req"))
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())

                # Burst-drain regression (O(1) cardinality, zero set iteration):
                # draining N-1 tickets from a burst (both via PP>0 FIFO release
                # and via PP0 production ACK completion) leaving one surviving
                # active ticket must keep has_active_pp_prefetch_tickets() O(1)
                # without walking set tombstones or scanning either dict.
                for i in range(1024):
                    sched_pp.tree_cache.bind_prefetch_ticket(f"burst_r1_{i}", True)
                for i in range(1023):
                    self.assertTrue(cc.release_pp_prefetch(f"burst_r1_{i}"))
                active_rids.iter_visits = 0
                for _ in range(16):
                    self.assertTrue(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(active_rids.iter_visits, 0)
                self.assertTrue(cc.release_pp_prefetch("burst_r1_1023"))
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(len(active_rids), 0)

                burst_r0_acks = []
                for i in range(1024):
                    rid = f"burst_r0_{i}"
                    sub = cc.submit_prefetch(
                        CacheRequestHandle(rid, 0),
                        RadixKey(array("q", range(8))),
                        "ab" * 32,
                        None,
                        [0, 1, 2, 3],
                        None,
                    )
                    burst_r0_acks.append(
                        PrefetchAck(
                            rid=rid,
                            operation=sub.operation,
                            completed_tokens=8,
                            completed_req=True,
                        )
                    )
                _complete_pp_acks(*burst_r0_acks[:-1])
                active_rids.iter_visits = 0
                for _ in range(16):
                    self.assertTrue(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(active_rids.iter_visits, 0)
                _complete_pp_acks(burst_r0_acks[-1])
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(len(active_rids), 0)

                cc.submit_prefetch(
                    CacheRequestHandle(f"{HEALTH_CHECK_RID_PREFIX}pp_hc", 0),
                    RadixKey(array("q", range(8))),
                    "ab" * 32,
                    None,
                    [0, 1, 2, 3],
                    None,
                )
                sched_pp.tree_cache.bind_prefetch_ticket(
                    f"{HEALTH_CHECK_RID_PREFIX}pp_hc2", True
                )
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())

                # PP>0 ticketed decision awaiting broadcast counts in O(1) until
                # cancelled (or completed once registered in pp_prefetch_states).
                sched_pp.tree_cache.bind_prefetch_ticket("pp_rank1_req", True)
                self.assertTrue(sched_pp._has_pd_prefill_busy_work())
                self.assertTrue(cc.release_pp_prefetch("pp_rank1_req"))
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())
                self.assertIs(
                    cc.pp_prefetch_decisions["pp_rank1_req"],
                    PPPrefetchDecision.CANCELLED,
                )
                sched_pp.tree_cache.bind_prefetch_ticket("pp_rank1_skip", False)
                self.assertFalse(sched_pp._has_pd_prefill_busy_work())
                self.assertEqual(pp_decisions.iter_visits, 0)
                self.assertEqual(pp_states.iter_visits, 0)
                self.assertEqual(active_rids.iter_visits, 0)

    def test_pd_prefill_custom_hicache_backend_uses_transfers_in_flight_without_internal_attrs(
        self,
    ):
        """A custom registered hierarchical-cache backend implementing
        transfers_in_flight() without UnifiedRadixCache's internal
        ongoing_write_through / ongoing_load_back attributes must not raise
        AttributeError on idle or bootstrap-only passes."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_hierarchical_cache = True
        in_flight = {"v": True}
        scheduler.tree_cache = SimpleNamespace(
            transfers_in_flight=lambda: in_flight["v"],
            wait_fenced_writes=Mock(),
        )
        boot_req = _Request(
            rid="boot_custom_hc",
            owner_list=None,
            pending_bootstrap=True,
            finished=Mock(return_value=False),
        )
        move([boot_req], scheduler.disagg_prefill_bootstrap_queue.queue)

        with self._patch_clock(clk):
            clk.set_s(1.0)
            scheduler.on_idle()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)
            clk.set_s(1.4)
            in_flight["v"] = False
            scheduler.on_idle()
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 400_000)
            clk.set_s(5.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 400_000)

    def test_pd_prefill_bootstrap_reserved_without_metadata_buffer_counts_and_excludes_health_check(
        self,
    ):
        """When move_bootstrapped() polls WaitingForInput while prefill has no
        free metadata buffer, num_reserved_reqs increments and pending_bootstrap
        stays True: has_pd_prefill_busy_work() must treat that user request as
        busy (including when the last PD_SENDING transfer retires) while still
        excluding reserved health-check probes and closing once aborted."""
        from sglang.srt.managers.scheduler_components.prefill_busy_clock import (
            has_pd_prefill_busy_work,
        )

        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        bq = self._bind_real_bootstrap_queue(scheduler)
        free_buffers = {"n": 0}
        scheduler.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: free_buffers["n"],
            alloc=lambda: 0,
            free=Mock(),
        )
        bq.req_to_metadata_buffer_idx_allocator = (
            scheduler.req_to_metadata_buffer_idx_allocator
        )

        # Case 1: Only a health-check probe hits WaitingForInput with 0 buffers -> 0 us.
        hc_sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.WaitingForInput),
            init=Mock(),
            pop_decode_prefix_len=Mock(return_value=0),
        )
        hc_req = self._make_pd_req(f"{HEALTH_CHECK_RID_PREFIX}_res", hc_sender)
        move([hc_req], bq.queue)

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
            clk.set_s(1.0)
            self.assertEqual(bq.move_bootstrapped(scheduler.waiting_queue), [])
            self.assertEqual(bq.num_reserved_reqs, 1)
            self.assertTrue(hc_req.pending_bootstrap)
            self.assertFalse(has_pd_prefill_busy_work(scheduler))
            clk.set_s(3.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 0)
            leaving_retirer().release(hc_req)

            # Case 2: A user request in PD_BOOTSTRAP polls WaitingForInput with
            # 0 free buffers while a PD_SENDING transfer finishes -> clock stays
            # open across transfer retirement because the user req is reserved!
            tx_sender = SimpleNamespace(
                poll=Mock(return_value=KVPoll.Success),
                clear=Mock(),
                get_transfer_metric=Mock(return_value=None),
            )
            tx_req = self._make_pd_req("tx_fin", tx_sender)
            tx_req.pending_bootstrap = False
            move([tx_req], scheduler.disagg_prefill_transfer_queue)

            user_sender = SimpleNamespace(
                poll=Mock(return_value=KVPoll.WaitingForInput),
                init=Mock(),
                pop_decode_prefix_len=Mock(return_value=0),
            )
            user_req = self._make_pd_req("res_user", user_sender)
            move([user_req], bq.queue)

            clk.set_s(4.0)
            scheduler._sync_pd_prefill_busy_clock()
            admitted = bq.move_bootstrapped(scheduler.waiting_queue)
            self.assertEqual(admitted, [])
            self.assertEqual(bq.num_reserved_reqs, 1)
            self.assertTrue(user_req.pending_bootstrap)
            self.assertTrue(has_pd_prefill_busy_work(scheduler))

            # Retiring the final PD_SENDING request must NOT close the clock!
            clk.set_s(4.5)
            self.assertEqual(
                scheduler.process_disagg_prefill_transfer_queue(), [tx_req]
            )
            self.assertEqual(len(scheduler.disagg_prefill_transfer_queue), 0)
            self.assertTrue(has_pd_prefill_busy_work(scheduler))
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)

            # Across [4.5s -> 5.0s], waiting on prefill metadata buffer counts!
            clk.set_s(5.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

            # Aborting/removing user_req from PD_BOOTSTRAP closes immediately
            # and cleans up both _reserved_rids and get_by_rid() via on_leave.
            leaving_retirer().release(user_req)
            self.assertEqual(bq._reserved_rids, set())
            self.assertIsNone(bq.queue.get_by_rid(user_req.rid))
            scheduler.on_idle()
            self.assertFalse(has_pd_prefill_busy_work(scheduler))
            clk.set_s(9.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

    def test_pd_prefill_sync_external_linker_lookup_miss_banks_lookup_and_stays_flat_in_bootstrap(
        self,
    ):
        """A synchronous external-cache lookup miss during intake on an idle PD
        prefill worker must bank the lookup duration at its execution boundary
        and keep the counter flat during the subsequent PD_BOOTSTRAP decode wait
        (while excluding health-check probes)."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_unified_cache_external_linker = True
        scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
        scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        scheduler.external_corpus_manager = None
        scheduler.model_config = SimpleNamespace(num_key_value_heads=8)
        scheduler.enable_priority_scheduling = False
        scheduler.abort_on_priority_when_disabled = False
        scheduler.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], scheduler.disagg_prefill_bootstrap_queue.queue
        )

        def sync_lookup_miss(req):
            # Simulate 300 ms blocked inside cache_linker.lookup() returning a miss
            # without inserting any entry into linker.prefetches.
            clk.advance_s(0.3)
            return None

        linker = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
            prefetch=Mock(side_effect=sync_lookup_miss),
        )
        scheduler.tree_cache = SimpleNamespace(linker=linker)

        user_req = self._make_pd_req("sync_miss_user", SimpleNamespace())
        hc_req = self._make_pd_req(
            f"{HEALTH_CHECK_RID_PREFIX}_sync_miss", SimpleNamespace()
        )
        scheduler._process_input_request = lambda req: scheduler._add_request_to_queue(
            req
        )

        with self._patch_clock(clk):
            # 1.0s: idle worker receives user_req; lookup blocks [1.0s -> 1.3s]
            # and misses; req enters PD_BOOTSTRAP.
            clk.set_s(1.0)
            scheduler.request_receiver.recv_requests = Mock(return_value=[user_req])
            scheduler.ingest_requests()
            self.assertEqual(
                list(scheduler.disagg_prefill_bootstrap_queue.queue), [user_req]
            )
            self.assertEqual(linker.prefetch.call_count, 1)
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 300_000)

            # [1.3s -> 15.0s]: subsequent decode wait in PD_BOOTSTRAP stays flat!
            clk.set_s(15.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 300_000)

            # Health-check probe lookup miss adds 0 us.
            scheduler.request_receiver.recv_requests = Mock(return_value=[hc_req])
            scheduler.ingest_requests()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 300_000)

            # Batched ingress lookup miss (_flush_linker_ingress_batch) also banks
            # lookup duration and stays flat while waiting in PD_BOOTSTRAP.
            batched_req = self._make_pd_req("batch_miss_user", SimpleNamespace())
            linker.finish_ingress_matches = Mock(
                side_effect=lambda plans: clk.advance_s(0.2)
            )
            scheduler._publish_pp_linker_boundary = Mock()
            scheduler._finish_generate_request = lambda req: move(
                [req], scheduler.disagg_prefill_bootstrap_queue.queue
            )
            clk.set_s(20.0)
            scheduler._linker_ingress_pending = [(batched_req, batched_req, object())]
            scheduler._flush_linker_ingress_batch()
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 500_000)
            clk.set_s(30.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 500_000)

            # Non-batched PP rank 0 layer-wise arrival match (_bind_pp_linker_arrival
            # -> req.init_next_round_input -> cache_linker.lookup) also banks the
            # lookup miss and stays flat during subsequent PD_BOOTSTRAP decode wait.
            pp_req = self._make_pd_req("pp0_layerwise_miss", SimpleNamespace())
            pp_req.external_cache_hit_length = None
            pp_req.external_cache_store_start = None
            pp_req.init_next_round_input = Mock(
                side_effect=lambda _tc, **_kw: clk.advance_s(0.3)
            )
            pp_recv = SimpleNamespace(
                external_cache_hit_length=None,
                external_cache_store_start=None,
            )
            with get_parallel().override(pp_size=2, pp_rank=0):
                scheduler.running_mbs = [ScheduleBatch(reqs=[]), ScheduleBatch(reqs=[])]
                scheduler.mbs = [None, None]
                clk.set_s(40.0)
                self.assertFalse(
                    scheduler._bind_pp_linker_arrival(
                        pp_req, pp_recv, batch_ingress=False
                    )
                )
                move([pp_req], scheduler.disagg_prefill_bootstrap_queue.queue)
                self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
                self.assertEqual(scheduler._get_total_prefill_busy_us(), 800_000)
                clk.set_s(50.0)
                scheduler.on_idle()
                self.assertEqual(scheduler._get_total_prefill_busy_us(), 800_000)

    def test_pd_prefill_same_pass_grammar_then_sync_lookup_preserves_intake_start(
        self,
    ):
        """When an idle PD prefill worker receives [TokenizedGenerateReqInput(grammar),
        TokenizedGenerateReqInput(lookup)] in one ingest_requests() pass (neither
        classified as a control input), entering track_pd_prefill_sync_work() for
        the second request must preserve recv_start_ns for the earlier pending
        grammar work rather than discarding [recv_start_ns -> lookup_start]."""
        from array import array

        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_unified_cache_external_linker = True
        scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
        scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        scheduler.external_corpus_manager = None
        scheduler.model_config = SimpleNamespace(num_key_value_heads=8)
        scheduler.enable_priority_scheduling = False
        scheduler.abort_on_priority_when_disabled = False
        scheduler.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], scheduler.disagg_prefill_bootstrap_queue.queue
        )

        linker = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
            prefetch=Mock(side_effect=lambda _req: clk.advance_s(0.2)),
        )
        scheduler.tree_cache = SimpleNamespace(linker=linker)

        def make_raw(rid: str) -> TokenizedGenerateReqInput:
            return TokenizedGenerateReqInput(
                rid=rid,
                input_text="",
                input_ids=array("q", [1, 2, 3]),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=1),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
            )

        raw_gram = make_raw("same_pass_gram_first")
        raw_lookup = make_raw("same_pass_lookup_second")
        gram_req = _Request(
            rid="same_pass_gram_first",
            owner_list=None,
            finished=Mock(return_value=False),
        )
        lookup_req = self._make_pd_req("same_pass_lookup_second", SimpleNamespace())

        def dispatch_one(recv_req):
            if recv_req is raw_gram:
                move([gram_req], scheduler.grammar_manager.grammar_queue)
                # 300 ms of pending grammar work elapses before raw_lookup runs.
                clk.advance_s(0.3)
            elif recv_req is raw_lookup:
                scheduler._add_request_to_queue(lookup_req)

        scheduler._process_input_request = dispatch_one

        with self._patch_clock(clk):
            clk.set_s(1.0)
            scheduler.request_receiver.recv_requests = Mock(
                return_value=[raw_gram, raw_lookup]
            )
            scheduler.ingest_requests()
            # Both inputs are tokenized generate requests (not controls): full
            # 300 ms pre-lookup grammar + 200 ms lookup == 500_000 us!
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 500_000)
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)
            clk.set_s(2.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

    def test_pd_prefill_sync_lookup_hit_preserves_receive_interval_and_respects_control_fence(
        self,
    ):
        """A synchronous lookup that starts an active external-linker prefetch
        must open PrefillBusyClock from recv_start_ns (counting receive time
        plus lookup time), while still clamping against any preceding control
        fence in the same intake pass."""
        from array import array

        from sglang.srt.managers.io_struct import FlushCacheReqInput

        def make_raw(rid: str) -> TokenizedGenerateReqInput:
            return TokenizedGenerateReqInput(
                rid=rid,
                input_text="",
                input_ids=array("q", [1, 2, 3]),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=1),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
            )

        # Case 1: 300 ms receive + 200 ms lookup HIT -> 500_000 us.
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_unified_cache_external_linker = True
        scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
        scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        scheduler.external_corpus_manager = None
        scheduler.model_config = SimpleNamespace(num_key_value_heads=8)
        scheduler.enable_priority_scheduling = False
        scheduler.abort_on_priority_when_disabled = False
        scheduler.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], scheduler.disagg_prefill_bootstrap_queue.queue
        )

        linker = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_hit(req):
            clk.advance_s(0.2)
            linker.prefetches[req.rid] = object()

        linker.prefetch = Mock(side_effect=lookup_hit)
        scheduler.tree_cache = SimpleNamespace(linker=linker)

        raw_hit = make_raw("lookup_hit_1")
        hit_req = self._make_pd_req("lookup_hit_1", SimpleNamespace())

        def recv_after_300ms(local_reqs=None):
            clk.advance_s(0.3)
            return [raw_hit]

        scheduler.request_receiver.recv_requests = recv_after_300ms
        scheduler._process_input_request = lambda recv_req: (
            scheduler._add_request_to_queue(hit_req)
        )

        with self._patch_clock(clk):
            clk.set_s(1.0)
            scheduler.ingest_requests()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 500_000)

        # Case 2: Preceding control request fences at 10.4s before 200 ms lookup
        # hit [10.4s -> 10.6s] -> only 200_000 us counted (not pre-fence recv).
        clk2 = _ControllableClock(0)
        sched2 = self.make_disagg_prefill_state_scheduler()
        sched2.enable_unified_cache_external_linker = True
        sched2.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched2.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched2.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched2.external_corpus_manager = None
        sched2.model_config = SimpleNamespace(num_key_value_heads=8)
        sched2.enable_priority_scheduling = False
        sched2.abort_on_priority_when_disabled = False
        sched2.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched2.disagg_prefill_bootstrap_queue.queue
        )
        linker2 = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_hit_2(req):
            clk2.advance_s(0.2)
            linker2.prefetches[req.rid] = object()

        linker2.prefetch = Mock(side_effect=lookup_hit_2)
        sched2.tree_cache = SimpleNamespace(linker=linker2)
        ctrl_req = FlushCacheReqInput()
        raw_hit2 = make_raw("lookup_hit_2")
        hit_req2 = self._make_pd_req("lookup_hit_2", SimpleNamespace())

        def dispatch_ctrl_then_hit(recv_req):
            if recv_req is ctrl_req:
                # Idle control cleanup advances 400 ms and is fenced on exit.
                clk2.advance_s(0.4)
            else:
                sched2._add_request_to_queue(hit_req2)

        sched2.request_receiver.recv_requests = Mock(return_value=[ctrl_req, raw_hit2])
        sched2._process_input_request = dispatch_ctrl_then_hit

        with self._patch_clock(clk2):
            clk2.set_s(10.0)
            sched2.ingest_requests()
            self.assertTrue(sched2.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(sched2._get_total_prefill_busy_us(), 200_000)

        # Case 3: In ONE intake pass without an intervening control fence,
        # 300 ms receive + 10 ms lookup MISS + 200 ms lookup HIT -> 510_000 us!
        clk3 = _ControllableClock(0)
        sched3 = self.make_disagg_prefill_state_scheduler()
        sched3.enable_unified_cache_external_linker = True
        sched3.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched3.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched3.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched3.external_corpus_manager = None
        sched3.model_config = SimpleNamespace(num_key_value_heads=8)
        sched3.enable_priority_scheduling = False
        sched3.abort_on_priority_when_disabled = False
        sched3.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched3.disagg_prefill_bootstrap_queue.queue
        )
        linker3 = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_miss_then_hit(req):
            if req.rid == "same_pass_miss":
                clk3.advance_s(0.01)
                return None
            clk3.advance_s(0.2)
            linker3.prefetches[req.rid] = object()

        linker3.prefetch = Mock(side_effect=lookup_miss_then_hit)
        sched3.tree_cache = SimpleNamespace(linker=linker3)
        raw_m = make_raw("same_pass_miss")
        raw_h = make_raw("same_pass_hit")
        req_m = self._make_pd_req("same_pass_miss", SimpleNamespace())
        req_h = self._make_pd_req("same_pass_hit", SimpleNamespace())

        def recv_pair_after_300ms(local_reqs=None):
            clk3.advance_s(0.3)
            return [raw_m, raw_h]

        sched3.request_receiver.recv_requests = recv_pair_after_300ms
        sched3._process_input_request = lambda recv_req: sched3._add_request_to_queue(
            req_m if recv_req is raw_m else req_h
        )

        with self._patch_clock(clk3):
            clk3.set_s(1.0)
            sched3.ingest_requests()
            self.assertTrue(sched3.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(sched3._get_total_prefill_busy_us(), 510_000)

        # Case 4: Same-pass 10 ms miss before a monotonic clock rollback (100s -> 5s)
        # followed by a 200 ms hit preserves BOTH lookups (210_000 us, not 0 us)!
        clk4 = _ControllableClock(0)
        sched4 = self.make_disagg_prefill_state_scheduler()
        sched4.enable_unified_cache_external_linker = True
        sched4.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched4.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched4.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched4.external_corpus_manager = None
        sched4.model_config = SimpleNamespace(num_key_value_heads=8)
        sched4.enable_priority_scheduling = False
        sched4.abort_on_priority_when_disabled = False
        sched4.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched4.disagg_prefill_bootstrap_queue.queue
        )
        linker4 = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_miss_rollback_then_hit(req):
            if req.rid == "rb_miss":
                clk4.advance_s(0.01)
                return None
            clk4.advance_s(0.2)
            linker4.prefetches[req.rid] = object()

        linker4.prefetch = Mock(side_effect=lookup_miss_rollback_then_hit)
        sched4.tree_cache = SimpleNamespace(linker=linker4)
        raw_rb_m = make_raw("rb_miss")
        raw_rb_h = make_raw("rb_hit")
        req_rb_m = self._make_pd_req("rb_miss", SimpleNamespace())
        req_rb_h = self._make_pd_req("rb_hit", SimpleNamespace())

        def dispatch_with_rollback(recv_req):
            if recv_req is raw_rb_m:
                sched4._add_request_to_queue(req_rb_m)
                # CRIU restore rolls monotonic clock backward before rb_hit!
                clk4.set_s(5.0)
            else:
                sched4._add_request_to_queue(req_rb_h)

        sched4.request_receiver.recv_requests = Mock(return_value=[raw_rb_m, raw_rb_h])
        sched4._process_input_request = dispatch_with_rollback

        with self._patch_clock(clk4):
            clk4.set_s(100.0)
            sched4.ingest_requests()
            self.assertTrue(sched4.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(sched4._get_total_prefill_busy_us(), 210_000)
            clk4.set_s(5.5)
            self.assertEqual(sched4._get_total_prefill_busy_us(), 510_000)

        # Case 5: Rollback during the pre-lookup check (between sample 1 and
        # sample 2), already-open clock rollback across a second hit, and
        # rebased _intake_recv_start_ns on final intake sync after grammar!
        # 5A: 10 ms miss -> rollback during second lookup's pre-lookup check -> 200 ms hit == 210_000 us.
        clk5a = _ControllableClock(0)
        sched5a = self.make_disagg_prefill_state_scheduler()
        sched5a.enable_unified_cache_external_linker = True
        sched5a.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5a.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5a.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5a.external_corpus_manager = None
        sched5a.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5a.enable_priority_scheduling = False
        sched5a.abort_on_priority_when_disabled = False
        sched5a.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5a.disagg_prefill_bootstrap_queue.queue
        )
        linker5a = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_5a(req):
            if req.rid == "rb5a_miss":
                clk5a.advance_s(0.01)
                return None
            clk5a.advance_s(0.2)
            linker5a.prefetches[req.rid] = object()

        linker5a.prefetch = Mock(side_effect=lookup_5a)
        sched5a.tree_cache = SimpleNamespace(linker=linker5a)
        raw_5a_m, raw_5a_h = make_raw("rb5a_miss"), make_raw("rb5a_hit")
        req_5a_m = self._make_pd_req("rb5a_miss", SimpleNamespace())
        req_5a_h = self._make_pd_req("rb5a_hit", SimpleNamespace())
        orig_rl_5a = sched5a.request_lists
        rl_calls = {"n": 0}

        def rl_with_mid_check_rollback():
            rl_calls["n"] += 1
            # Call 3 is the pre-lookup check of rb5a_hit (after calls 1 & 2 for rb5a_miss).
            if rl_calls["n"] == 3:
                clk5a.set_s(5.0)
            return orig_rl_5a()

        sched5a.request_lists = rl_with_mid_check_rollback
        sched5a.request_receiver.recv_requests = Mock(return_value=[raw_5a_m, raw_5a_h])
        sched5a._process_input_request = lambda recv_req: sched5a._add_request_to_queue(
            req_5a_m if recv_req is raw_5a_m else req_5a_h
        )
        with self._patch_clock(clk5a):
            clk5a.set_s(100.0)
            sched5a.ingest_requests()
            self.assertEqual(sched5a._get_total_prefill_busy_us(), 210_000)

        # 5B: Already-open clock (10 ms hit) -> rollback 100s -> 5s -> 200 ms hit == 210_000 us.
        clk5b = _ControllableClock(0)
        sched5b = self.make_disagg_prefill_state_scheduler()
        sched5b.enable_unified_cache_external_linker = True
        sched5b.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5b.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5b.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5b.external_corpus_manager = None
        sched5b.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5b.enable_priority_scheduling = False
        sched5b.abort_on_priority_when_disabled = False
        sched5b.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5b.disagg_prefill_bootstrap_queue.queue
        )
        linker5b = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_5b(req):
            clk5b.advance_s(0.01 if req.rid == "rb5b_h1" else 0.2)
            linker5b.prefetches[req.rid] = object()

        linker5b.prefetch = Mock(side_effect=lookup_5b)
        sched5b.tree_cache = SimpleNamespace(linker=linker5b)
        raw_5b_1, raw_5b_2 = make_raw("rb5b_h1"), make_raw("rb5b_h2")
        req_5b_1 = self._make_pd_req("rb5b_h1", SimpleNamespace())
        req_5b_2 = self._make_pd_req("rb5b_h2", SimpleNamespace())

        def dispatch_5b(recv_req):
            if recv_req is raw_5b_1:
                sched5b._add_request_to_queue(req_5b_1)
                clk5b.set_s(5.0)
            else:
                sched5b._add_request_to_queue(req_5b_2)

        sched5b.request_receiver.recv_requests = Mock(return_value=[raw_5b_1, raw_5b_2])
        sched5b._process_input_request = dispatch_5b
        with self._patch_clock(clk5b):
            clk5b.set_s(100.0)
            sched5b.ingest_requests()
            self.assertEqual(sched5b._get_total_prefill_busy_us(), 210_000)

        # 5C: 10 ms miss -> rollback 100s -> 5s -> 200 ms miss -> 300 ms grammar == 510_000 us.
        clk5c = _ControllableClock(0)
        sched5c = self.make_disagg_prefill_state_scheduler()
        sched5c.enable_unified_cache_external_linker = True
        sched5c.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5c.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5c.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5c.external_corpus_manager = None
        sched5c.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5c.enable_priority_scheduling = False
        sched5c.abort_on_priority_when_disabled = False
        sched5c.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5c.disagg_prefill_bootstrap_queue.queue
        )
        linker5c = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
            prefetch=Mock(
                side_effect=lambda req: clk5c.advance_s(
                    0.01 if req.rid == "rb5c_m1" else 0.2
                )
            ),
        )
        sched5c.tree_cache = SimpleNamespace(linker=linker5c)
        raw_5c_1 = make_raw("rb5c_m1")
        raw_5c_2 = make_raw("rb5c_m2")
        raw_5c_g = make_raw("rb5c_gram")
        req_5c_1 = self._make_pd_req("rb5c_m1", SimpleNamespace())
        req_5c_2 = self._make_pd_req("rb5c_m2", SimpleNamespace())
        gram_5c = _Request(
            rid="rb5c_gram", owner_list=None, finished=Mock(return_value=False)
        )

        def dispatch_5c(recv_req):
            if recv_req is raw_5c_1:
                sched5c._add_request_to_queue(req_5c_1)
                clk5c.set_s(5.0)
            elif recv_req is raw_5c_2:
                sched5c._add_request_to_queue(req_5c_2)
            else:
                move([gram_5c], sched5c.grammar_manager.grammar_queue)
                clk5c.advance_s(0.3)

        sched5c.request_receiver.recv_requests = Mock(
            return_value=[raw_5c_1, raw_5c_2, raw_5c_g]
        )
        sched5c._process_input_request = dispatch_5c
        with self._patch_clock(clk5c):
            clk5c.set_s(100.0)
            sched5c.ingest_requests()
            self.assertEqual(sched5c._get_total_prefill_busy_us(), 510_000)

        # 5D: 10 ms miss -> grammar -> rollback 100s -> 5s during next lookup's
        # grammar-positive pre-check -> 200 ms lookup == 210_000 us.
        clk5d = _ControllableClock(0)
        sched5d = self.make_disagg_prefill_state_scheduler()
        sched5d.enable_unified_cache_external_linker = True
        sched5d.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5d.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5d.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5d.external_corpus_manager = None
        sched5d.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5d.enable_priority_scheduling = False
        sched5d.abort_on_priority_when_disabled = False
        sched5d.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5d.disagg_prefill_bootstrap_queue.queue
        )
        linker5d = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
            prefetch=Mock(
                side_effect=lambda req: clk5d.advance_s(
                    0.01 if req.rid == "rb5d_m1" else 0.2
                )
            ),
        )
        sched5d.tree_cache = SimpleNamespace(linker=linker5d)
        raw_5d_1 = make_raw("rb5d_m1")
        raw_5d_g = make_raw("rb5d_gram")
        raw_5d_2 = make_raw("rb5d_m2")
        req_5d_1 = self._make_pd_req("rb5d_m1", SimpleNamespace())
        req_5d_2 = self._make_pd_req("rb5d_m2", SimpleNamespace())
        gram_5d = _Request(
            rid="rb5d_gram", owner_list=None, finished=Mock(return_value=False)
        )
        orig_rl_5d = sched5d.request_lists
        rl_5d_calls = {"n": 0}

        def rl_5d_with_grammar_check_rollback():
            rl_5d_calls["n"] += 1
            # Call 3 is the pre-lookup check of rb5d_m2 (after rb5d_m1 pre/post).
            if rl_5d_calls["n"] == 3:
                clk5d.set_s(5.0)
            return orig_rl_5d()

        sched5d.request_lists = rl_5d_with_grammar_check_rollback

        def dispatch_5d(recv_req):
            if recv_req is raw_5d_1:
                sched5d._add_request_to_queue(req_5d_1)
            elif recv_req is raw_5d_g:
                move([gram_5d], sched5d.grammar_manager.grammar_queue)
            else:
                sched5d._add_request_to_queue(req_5d_2)

        sched5d.request_receiver.recv_requests = Mock(
            return_value=[raw_5d_1, raw_5d_g, raw_5d_2]
        )
        sched5d._process_input_request = dispatch_5d
        with self._patch_clock(clk5d):
            clk5d.set_s(100.0)
            sched5d.ingest_requests()
            self.assertEqual(sched5d._get_total_prefill_busy_us(), 210_000)

        # 5E: 10 ms miss at 100.010s -> start next pre-check at 101.0s ->
        # partial rollback to 100.200s during that pre-check -> 200 ms hit
        # MUST bank 210_000 us (NOT backdate to 100.0s for 400_000 us).
        clk5e = _ControllableClock(0)
        sched5e = self.make_disagg_prefill_state_scheduler()
        sched5e.enable_unified_cache_external_linker = True
        sched5e.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5e.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5e.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5e.external_corpus_manager = None
        sched5e.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5e.enable_priority_scheduling = False
        sched5e.abort_on_priority_when_disabled = False
        sched5e.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5e.disagg_prefill_bootstrap_queue.queue
        )
        linker5e = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_5e(req):
            if req.rid == "rb5e_m1":
                clk5e.advance_s(0.01)
                return None
            clk5e.advance_s(0.2)
            linker5e.prefetches[req.rid] = object()

        linker5e.prefetch = Mock(side_effect=lookup_5e)
        sched5e.tree_cache = SimpleNamespace(linker=linker5e)
        raw_5e_1, raw_5e_2 = make_raw("rb5e_m1"), make_raw("rb5e_h2")
        req_5e_1 = self._make_pd_req("rb5e_m1", SimpleNamespace())
        req_5e_2 = self._make_pd_req("rb5e_h2", SimpleNamespace())
        orig_rl_5e = sched5e.request_lists
        rl_5e_calls = {"n": 0}

        def rl_5e_with_partial_rollback():
            rl_5e_calls["n"] += 1
            if rl_5e_calls["n"] == 3:
                clk5e.set_s(100.2)
            return orig_rl_5e()

        sched5e.request_lists = rl_5e_with_partial_rollback

        def dispatch_5e(recv_req):
            if recv_req is raw_5e_1:
                sched5e._add_request_to_queue(req_5e_1)
                clk5e.set_s(101.0)
            else:
                sched5e._add_request_to_queue(req_5e_2)

        sched5e.request_receiver.recv_requests = Mock(return_value=[raw_5e_1, raw_5e_2])
        sched5e._process_input_request = dispatch_5e
        with self._patch_clock(clk5e):
            clk5e.set_s(100.0)
            sched5e.ingest_requests()
            self.assertEqual(sched5e._get_total_prefill_busy_us(), 210_000)

        # 5F: 10 ms miss -> rollback 100s -> 5s during control dispatch (control
        # exit fence observes 5s) -> enqueue grammar for 300 ms with no lookup
        # MUST bank 310_000 us (rebasing _intake_recv_start_ns at the fence).
        clk5f = _ControllableClock(0)
        sched5f = self.make_disagg_prefill_state_scheduler()
        sched5f.enable_unified_cache_external_linker = True
        sched5f.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5f.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5f.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5f.external_corpus_manager = None
        sched5f.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5f.enable_priority_scheduling = False
        sched5f.abort_on_priority_when_disabled = False
        sched5f.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5f.disagg_prefill_bootstrap_queue.queue
        )
        linker5f = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
            prefetch=Mock(side_effect=lambda req: clk5f.advance_s(0.01)),
        )
        sched5f.tree_cache = SimpleNamespace(linker=linker5f)
        raw_5f_1 = make_raw("rb5f_m1")
        ctrl_5f = SimpleNamespace(rid="rb5f_ctrl")
        raw_5f_g = make_raw("rb5f_gram")
        req_5f_1 = self._make_pd_req("rb5f_m1", SimpleNamespace())
        gram_5f = _Request(
            rid="rb5f_gram", owner_list=None, finished=Mock(return_value=False)
        )

        def dispatch_5f(recv_req):
            if recv_req is raw_5f_1:
                sched5f._add_request_to_queue(req_5f_1)
            elif recv_req is ctrl_5f:
                clk5f.set_s(5.0)
            else:
                move([gram_5f], sched5f.grammar_manager.grammar_queue)
                clk5f.advance_s(0.3)

        sched5f.request_receiver.recv_requests = Mock(
            return_value=[raw_5f_1, ctrl_5f, raw_5f_g]
        )
        sched5f._process_input_request = dispatch_5f
        with self._patch_clock(clk5f):
            clk5f.set_s(100.0)
            sched5f.ingest_requests()
            self.assertEqual(sched5f._get_total_prefill_busy_us(), 310_000)

        # 5G: Rollback between intake passes (10 ms miss at 100.010s -> rollback
        # to 5.0s BEFORE next ingest_requests() -> enqueue grammar & advance
        # 300 ms) MUST bank 310_000 us.
        clk5g = _ControllableClock(0)
        sched5g = self.make_disagg_prefill_state_scheduler()
        sched5g.enable_unified_cache_external_linker = True
        sched5g.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5g.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5g.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5g.external_corpus_manager = None
        sched5g.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5g.enable_priority_scheduling = False
        sched5g.abort_on_priority_when_disabled = False
        sched5g.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5g.disagg_prefill_bootstrap_queue.queue
        )
        linker5g = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
            prefetch=Mock(side_effect=lambda req: clk5g.advance_s(0.01)),
        )
        sched5g.tree_cache = SimpleNamespace(linker=linker5g)
        raw_5g_1 = make_raw("rb5g_m1")
        raw_5g_g = make_raw("rb5g_gram")
        req_5g_1 = self._make_pd_req("rb5g_m1", SimpleNamespace())
        gram_5g = _Request(
            rid="rb5g_gram", owner_list=None, finished=Mock(return_value=False)
        )
        sched5g._process_input_request = lambda recv_req: (
            sched5g._add_request_to_queue(req_5g_1)
            if recv_req is raw_5g_1
            else (
                move([gram_5g], sched5g.grammar_manager.grammar_queue),
                clk5g.advance_s(0.3),
            )
        )
        with self._patch_clock(clk5g):
            clk5g.set_s(100.0)
            sched5g.request_receiver.recv_requests = Mock(return_value=[raw_5g_1])
            sched5g.ingest_requests()
            self.assertEqual(sched5g._get_total_prefill_busy_us(), 10_000)
            clk5g.set_s(5.0)
            sched5g.request_receiver.recv_requests = Mock(return_value=[raw_5g_g])
            sched5g.ingest_requests()
            self.assertEqual(sched5g._get_total_prefill_busy_us(), 310_000)

        # 5H: Rollback between intake passes + 300 ms receive + 200 ms hit
        # MUST preserve the full 500 ms post-restore span == 510_000 us.
        clk5h = _ControllableClock(0)
        sched5h = self.make_disagg_prefill_state_scheduler()
        sched5h.enable_unified_cache_external_linker = True
        sched5h.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5h.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5h.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5h.external_corpus_manager = None
        sched5h.model_config = SimpleNamespace(num_key_value_heads=8)
        sched5h.enable_priority_scheduling = False
        sched5h.abort_on_priority_when_disabled = False
        sched5h.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
            [req], sched5h.disagg_prefill_bootstrap_queue.queue
        )
        linker5h = SimpleNamespace(
            supports_ingress_batching=False,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
        )

        def lookup_5h(req):
            if req.rid == "rb5h_m1":
                clk5h.advance_s(0.01)
                return None
            clk5h.advance_s(0.2)
            linker5h.prefetches[req.rid] = object()

        linker5h.prefetch = Mock(side_effect=lookup_5h)
        sched5h.tree_cache = SimpleNamespace(linker=linker5h)
        raw_5h_1, raw_5h_2 = make_raw("rb5h_m1"), make_raw("rb5h_h2")
        req_5h_1 = self._make_pd_req("rb5h_m1", SimpleNamespace())
        req_5h_2 = self._make_pd_req("rb5h_h2", SimpleNamespace())
        sched5h._process_input_request = lambda recv_req: sched5h._add_request_to_queue(
            req_5h_1 if recv_req is raw_5h_1 else req_5h_2
        )
        with self._patch_clock(clk5h):
            clk5h.set_s(100.0)
            sched5h.request_receiver.recv_requests = Mock(return_value=[raw_5h_1])
            sched5h.ingest_requests()
            self.assertEqual(sched5h._get_total_prefill_busy_us(), 10_000)
            clk5h.set_s(5.0)

            def slow_recv_5h(local_reqs=None):
                clk5h.advance_s(0.3)
                return [raw_5h_2]

            sched5h.request_receiver.recv_requests = Mock(side_effect=slow_recv_5h)
            sched5h.ingest_requests()
            self.assertEqual(sched5h._get_total_prefill_busy_us(), 510_000)

        # 5I: Rollback inside final has_pd_prefill_busy_work() (both full
        # rollback to 5.0s and partial rollback to 100.2s after 10 ms miss +
        # 990 ms grammar at 101.0s) MUST bank all 1_000_000 us and continue
        # counting from the restored timestamp.
        for rb_target_s in (5.0, 100.2):
            clk5i = _ControllableClock(0)
            sched5i = self.make_disagg_prefill_state_scheduler()
            sched5i.enable_unified_cache_external_linker = True
            sched5i.session_controller = SimpleNamespace(maybe_reap=Mock())
            sched5i.flush_wrapper = SimpleNamespace(check_pending=Mock())
            sched5i.checkpoint_manager = SimpleNamespace(check_pending=Mock())
            sched5i.external_corpus_manager = None
            sched5i.model_config = SimpleNamespace(num_key_value_heads=8)
            sched5i.enable_priority_scheduling = False
            sched5i.abort_on_priority_when_disabled = False
            sched5i.disagg_prefill_bootstrap_queue.add = lambda req, _nkv: move(
                [req], sched5i.disagg_prefill_bootstrap_queue.queue
            )
            linker5i = SimpleNamespace(
                supports_ingress_batching=False,
                prefetches={},
                pending_offloads=[],
                pending_publications=[],
                prefetch=Mock(side_effect=lambda req: clk5i.advance_s(0.01)),
            )
            sched5i.tree_cache = SimpleNamespace(linker=linker5i)
            raw_5i_1 = make_raw("rb5i_m1")
            raw_5i_g = make_raw("rb5i_gram")
            req_5i_1 = self._make_pd_req("rb5i_m1", SimpleNamespace())
            gram_5i = _Request(
                rid="rb5i_gram", owner_list=None, finished=Mock(return_value=False)
            )
            orig_rl_5i = sched5i.request_lists
            rl_5i_calls = {"n": 0}

            def rl_5i_rollback(
                _orig=orig_rl_5i, _calls=rl_5i_calls, _clk=clk5i, _target=rb_target_s
            ):
                _calls["n"] += 1
                # Call 3 is the final _sync_pd_prefill_busy_clock predicate
                # walk (after pre/post lookup checks of rb5i_m1).
                if _calls["n"] == 3:
                    _clk.set_s(_target)
                return _orig()

            sched5i.request_lists = rl_5i_rollback

            def dispatch_5i(
                recv_req,
                _sched=sched5i,
                _r1=raw_5i_1,
                _req1=req_5i_1,
                _gram=gram_5i,
                _clk=clk5i,
            ):
                if recv_req is _r1:
                    _sched._add_request_to_queue(_req1)
                else:
                    move([_gram], _sched.grammar_manager.grammar_queue)
                    _clk.advance_s(0.99)

            sched5i.request_receiver.recv_requests = Mock(
                return_value=[raw_5i_1, raw_5i_g]
            )
            sched5i._process_input_request = dispatch_5i
            with self._patch_clock(clk5i):
                clk5i.set_s(100.0)
                sched5i.ingest_requests()
                self.assertEqual(sched5i._get_total_prefill_busy_us(), 1_000_000)
                clk5i.advance_s(0.25)
                self.assertEqual(sched5i._get_total_prefill_busy_us(), 1_250_000)

        # 5J: Rollback inside recv_requests() (both full 101s -> 5.0s and
        # partial 101s -> 100.2s) followed by 300 ms in pause_state.take_inputs()
        # and a 200 ms qualifying lookup MUST bank 510_000 us.
        for rb_target_s in (5.0, 100.2):
            clk5j = _ControllableClock(0)
            sched5j = self.make_disagg_prefill_state_scheduler()
            sched5j.enable_unified_cache_external_linker = True
            sched5j.session_controller = SimpleNamespace(maybe_reap=Mock())
            sched5j.flush_wrapper = SimpleNamespace(check_pending=Mock())
            sched5j.checkpoint_manager = SimpleNamespace(check_pending=Mock())
            sched5j.external_corpus_manager = None
            sched5j.model_config = SimpleNamespace(num_key_value_heads=8)
            sched5j.enable_priority_scheduling = False
            sched5j.abort_on_priority_when_disabled = False
            sched5j.disagg_prefill_bootstrap_queue.add = lambda req, _nkv, _s=sched5j: (
                move([req], _s.disagg_prefill_bootstrap_queue.queue)
            )
            linker5j = SimpleNamespace(
                supports_ingress_batching=False,
                prefetches={},
                pending_offloads=[],
                pending_publications=[],
            )

            def lookup_5j(req, _clk=clk5j, _linker=linker5j):
                if req.rid == "rb5j_m1":
                    _clk.advance_s(0.01)
                    return None
                _clk.advance_s(0.2)
                _linker.prefetches[req.rid] = object()

            linker5j.prefetch = Mock(side_effect=lookup_5j)
            sched5j.tree_cache = SimpleNamespace(linker=linker5j)
            raw_5j_1, raw_5j_2 = make_raw("rb5j_m1"), make_raw("rb5j_h2")
            req_5j_1 = self._make_pd_req("rb5j_m1", SimpleNamespace())
            req_5j_2 = self._make_pd_req("rb5j_h2", SimpleNamespace())
            sched5j._process_input_request = (
                lambda recv_req, _s=sched5j, _r1=raw_5j_1, _q1=req_5j_1, _q2=req_5j_2: (
                    _s._add_request_to_queue(_q1 if recv_req is _r1 else _q2)
                )
            )
            with self._patch_clock(clk5j):
                clk5j.set_s(100.0)
                sched5j.request_receiver.recv_requests = Mock(return_value=[raw_5j_1])
                sched5j.ingest_requests()
                self.assertEqual(sched5j._get_total_prefill_busy_us(), 10_000)

                clk5j.set_s(101.0)

                def recv_rb_5j(
                    local_reqs=None, _clk=clk5j, _target=rb_target_s, _r2=raw_5j_2
                ):
                    _clk.set_s(_target)
                    return [_r2]

                orig_take = sched5j.pause_state.take_inputs

                def slow_take_5j(
                    reqs, stop_at_pause=False, _orig=orig_take, _clk=clk5j
                ):
                    _clk.advance_s(0.3)
                    return _orig(reqs, stop_at_pause=stop_at_pause)

                sched5j.request_receiver.recv_requests = Mock(side_effect=recv_rb_5j)
                sched5j.pause_state.take_inputs = slow_take_5j
                sched5j.ingest_requests()
                self.assertEqual(sched5j._get_total_prefill_busy_us(), 510_000)

        # 5K: _on_step_launch() with clock open from 100s, entering at 101s,
        # rolling back inside record_scheduler_active() (both to 5.0s and
        # partially to 100.2s), and advancing 250 ms after launch MUST read
        # 1_250_000 us.
        for rb_target_s in (5.0, 100.2):
            clk5k = _ControllableClock(0)
            sched5k = self.make_disagg_prefill_state_scheduler()
            sched5k.forward_ct = 0
            sched5k._sched_idled = False
            sched5k.gc_controller = None
            sched5k.processed_tokens_counter = 0
            sched5k.scripted_scheduler_hook = None
            sched5k.profiler_manager = SimpleNamespace(_profile_batch_predicate=Mock())
            sched5k.token_to_kv_pool_allocator = None
            sched5k.invariant_checker = SimpleNamespace(run=Mock())
            gram_5k = _Request(
                rid="rb5k_gram", owner_list=None, finished=Mock(return_value=False)
            )
            move([gram_5k], sched5k.grammar_manager.grammar_queue)
            launch_batch = SimpleNamespace(
                reqs=[gram_5k],
                is_empty=Mock(return_value=False),
                forward_mode=ForwardMode.EXTEND,
                extend_num_tokens=0,
                add_inflight_step=Mock(),
            )
            sched5k.metrics_reporter = SimpleNamespace(
                record_scheduler_active=Mock(
                    side_effect=lambda _ts, _clk=clk5k, _t=rb_target_s: _clk.set_s(_t)
                )
            )
            with self._patch_clock(clk5k):
                clk5k.set_s(100.0)
                sched5k._sync_pd_prefill_busy_clock(open_at_ns=clk5k.now_ns)
                clk5k.set_s(101.0)
                sched5k._on_step_launch(launch_batch)
                clk5k.advance_s(0.25)
                self.assertEqual(sched5k._get_total_prefill_busy_us(), 1_250_000)

        # 5L: Bootstrap poll rollback (101s -> 5.0s or 100.2s) returning
        # WaitingForInput followed by 300 ms sender.init() and +250 ms MUST
        # credit 550_000 us on BOTH single-stage and PP paths!
        for rb_target_s in (5.0, 100.2):
            # Single-stage move_bootstrapped
            clk5l = _ControllableClock(0)
            sched5l = self.make_disagg_prefill_state_scheduler()
            sched5l.processed_tokens_counter = 0
            bq5l = self._bind_real_bootstrap_queue(sched5l)
            sender5l = SimpleNamespace(
                poll=Mock(return_value=KVPoll.WaitingForInput),
                init=Mock(side_effect=lambda *_a, _clk=clk5l: _clk.advance_s(0.3)),
                pop_decode_prefix_len=Mock(return_value=0),
            )
            req5l = self._make_pd_req("rb5l_ss", sender5l)
            move([req5l], bq5l.queue)

            def fake_poll_ss(*_a, _clk=clk5l, _t=rb_target_s):
                _clk.set_s(_t)
                return [KVPoll.WaitingForInput]

            with (
                self._patch_clock(clk5l),
                patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                    side_effect=fake_poll_ss,
                ),
            ):
                clk5l.set_s(101.0)
                bq5l.move_bootstrapped(sched5l.waiting_queue)
                clk5l.advance_s(0.25)
                self.assertEqual(sched5l._get_total_prefill_busy_us(), 550_000)

            # PP move_bootstrapped_and_resolve_parked_pp
            clk5lp = _ControllableClock(0)
            sched5lp = self.make_disagg_prefill_state_scheduler()
            sched5lp.processed_tokens_counter = 0
            sched5lp._pp_pd_local_result_on = False
            sched5lp.pp_group = None
            bq5lp = self._bind_real_bootstrap_queue(sched5lp)
            bq5lp.pp_rank = 0
            bq5lp.pp_size = 2
            bq5lp.pp_poll_send_window = None
            sender5lp = SimpleNamespace(
                poll=Mock(return_value=KVPoll.WaitingForInput),
                init=Mock(side_effect=lambda *_a, _clk=clk5lp: _clk.advance_s(0.3)),
                pop_decode_prefix_len=Mock(return_value=0),
            )
            req5lp = self._make_pd_req("rb5l_pp", sender5lp)
            move([req5lp], bq5lp.queue)

            def fake_poll_pp(*_a, _clk=clk5lp, _t=rb_target_s, **_kw):
                _clk.set_s(_t)
                return ([KVPoll.WaitingForInput], [], [])

            with (
                self._patch_clock(clk5lp),
                patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_prefill_pp_sections",
                    side_effect=fake_poll_pp,
                ),
            ):
                clk5lp.set_s(101.0)
                sched5lp.move_bootstrapped_and_resolve_parked_pp(sched5lp.waiting_queue)
                clk5lp.advance_s(0.25)
                self.assertEqual(sched5lp._get_total_prefill_busy_us(), 550_000)

        # 5L2: Completed 1 s bootstrap poll (101s -> 102s) returning
        # WaitingForInput followed by rollback inside sender.init() (to 5.0s or
        # 100.2s) and +250 ms MUST preserve the completed poll == 1_250_000 us
        # on BOTH single-stage and PP paths!
        for rb_target_s in (5.0, 100.2):
            # Single-stage move_bootstrapped
            clk5l2 = _ControllableClock(0)
            sched5l2 = self.make_disagg_prefill_state_scheduler()
            sched5l2.processed_tokens_counter = 0
            bq5l2 = self._bind_real_bootstrap_queue(sched5l2)
            sender5l2 = SimpleNamespace(
                poll=Mock(return_value=KVPoll.WaitingForInput),
                init=Mock(
                    side_effect=lambda *_a, _clk=clk5l2, _t=rb_target_s: _clk.set_s(_t)
                ),
                pop_decode_prefix_len=Mock(return_value=0),
            )
            req5l2 = self._make_pd_req("rb5l2_ss", sender5l2)
            move([req5l2], bq5l2.queue)

            def fake_poll_1s_ss(*_a, _clk=clk5l2):
                _clk.set_s(102.0)
                return [KVPoll.WaitingForInput]

            with (
                self._patch_clock(clk5l2),
                patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                    side_effect=fake_poll_1s_ss,
                ),
            ):
                clk5l2.set_s(101.0)
                bq5l2.move_bootstrapped(sched5l2.waiting_queue)
                clk5l2.advance_s(0.25)
                self.assertEqual(sched5l2._get_total_prefill_busy_us(), 1_250_000)

            # PP move_bootstrapped_and_resolve_parked_pp
            clk5l2p = _ControllableClock(0)
            sched5l2p = self.make_disagg_prefill_state_scheduler()
            sched5l2p.processed_tokens_counter = 0
            sched5l2p._pp_pd_local_result_on = False
            sched5l2p.pp_group = None
            bq5l2p = self._bind_real_bootstrap_queue(sched5l2p)
            bq5l2p.pp_rank = 0
            bq5l2p.pp_size = 2
            bq5l2p.pp_poll_send_window = None
            sender5l2p = SimpleNamespace(
                poll=Mock(return_value=KVPoll.WaitingForInput),
                init=Mock(
                    side_effect=lambda *_a, _clk=clk5l2p, _t=rb_target_s: _clk.set_s(_t)
                ),
                pop_decode_prefix_len=Mock(return_value=0),
            )
            req5l2p = self._make_pd_req("rb5l2_pp", sender5l2p)
            move([req5l2p], bq5l2p.queue)

            def fake_poll_1s_pp(*_a, _clk=clk5l2p, **_kw):
                _clk.set_s(102.0)
                return ([KVPoll.WaitingForInput], [], [])

            with (
                self._patch_clock(clk5l2p),
                patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_prefill_pp_sections",
                    side_effect=fake_poll_1s_pp,
                ),
            ):
                clk5l2p.set_s(101.0)
                sched5l2p.move_bootstrapped_and_resolve_parked_pp(
                    sched5l2p.waiting_queue
                )
                clk5l2p.advance_s(0.25)
                self.assertEqual(sched5l2p._get_total_prefill_busy_us(), 1_250_000)

        # 5L4: Optimistic admission ([Bootstrapping, Failed] with
        # optimistic_prefill_attempts=1) where Failed rolls back to 5.0s or
        # 100.2s MUST preserve the completed 1 s poll == 1_250_000 us on BOTH
        # single-stage and PP paths!
        with get_disagg().override(optimistic_prefill_attempts=1):
            for rb_target_s in (5.0, 100.2):
                for is_pp in (False, True):
                    clk5l4 = _ControllableClock(0)
                    sched5l4 = self.make_disagg_prefill_state_scheduler()
                    sched5l4.tree_cache = None
                    sched5l4.processed_tokens_counter = 0
                    sched5l4._pp_pd_local_result_on = False
                    sched5l4.pp_group = None
                    bq5l4 = self._bind_real_bootstrap_queue(sched5l4)
                    if is_pp:
                        bq5l4.pp_rank = 0
                        bq5l4.pp_size = 2
                        bq5l4.pp_poll_send_window = None
                    sched5l4.handle_bootstrap_failure = Mock(
                        side_effect=lambda _r, _clk=clk5l4, _t=rb_target_s: _clk.set_s(
                            _t
                        )
                    )
                    r1 = self._make_pd_req(
                        f"rb5l4_opt_{is_pp}_{rb_target_s}",
                        SimpleNamespace(
                            poll=Mock(return_value=KVPoll.Bootstrapping),
                            init=Mock(),
                            pop_decode_prefix_len=Mock(return_value=0),
                        ),
                    )
                    r2 = self._make_pd_req(
                        f"rb5l4_f_{is_pp}_{rb_target_s}",
                        SimpleNamespace(
                            poll=Mock(return_value=KVPoll.Failed),
                            init=Mock(),
                            pop_decode_prefix_len=Mock(return_value=0),
                        ),
                    )
                    move([r1, r2], bq5l4.queue)

                    if is_pp:
                        with (
                            self._patch_clock(clk5l4),
                            patch(
                                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_prefill_pp_sections",
                                side_effect=lambda *_a, _clk=clk5l4, **_kw: (
                                    _clk.set_s(102.0),
                                    ([KVPoll.Bootstrapping, KVPoll.Failed], [], []),
                                )[1],
                            ),
                        ):
                            clk5l4.set_s(101.0)
                            sched5l4.move_bootstrapped_and_resolve_parked_pp(
                                sched5l4.waiting_queue
                            )
                            clk5l4.advance_s(0.25)
                            self.assertEqual(
                                sched5l4._get_total_prefill_busy_us(), 1_250_000
                            )
                    else:
                        with (
                            self._patch_clock(clk5l4),
                            patch(
                                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                                side_effect=lambda *_a, _clk=clk5l4: (
                                    _clk.set_s(102.0),
                                    [KVPoll.Bootstrapping, KVPoll.Failed],
                                )[1],
                            ),
                        ):
                            clk5l4.set_s(101.0)
                            bq5l4.move_bootstrapped(sched5l4.waiting_queue)
                            clk5l4.advance_s(0.25)
                            self.assertEqual(
                                sched5l4._get_total_prefill_busy_us(), 1_250_000
                            )

        # 5M: Rebase of the PD clock inside take_inputs() MUST NOT alter the
        # original receive timestamp passed to metrics_reporter.record_scheduler_active().
        clk5m = _ControllableClock(0)
        sched5m = self.make_disagg_prefill_state_scheduler()
        sched5m.session_controller = SimpleNamespace(maybe_reap=Mock())
        sched5m.flush_wrapper = SimpleNamespace(check_pending=Mock())
        sched5m.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        sched5m.external_corpus_manager = None
        sched5m.enable_priority_scheduling = False
        sched5m.abort_on_priority_when_disabled = False
        recorded_active_ts = []
        sched5m.metrics_reporter = SimpleNamespace(
            record_scheduler_active=Mock(
                side_effect=lambda ts: recorded_active_ts.append(ts)
            )
        )
        raw_5m = make_raw("rb5m_gram")
        gram_5m = _Request(
            rid="rb5m_gram", owner_list=None, finished=Mock(return_value=False)
        )
        sched5m._process_input_request = lambda _r: (
            move([gram_5m], sched5m.grammar_manager.grammar_queue),
            clk5m.advance_s(0.3),
        )

        def recv_5m(local_reqs=None):
            clk5m.set_s(102.0)
            return [raw_5m]

        orig_take_5m = sched5m.pause_state.take_inputs

        def rb_take_5m(reqs, stop_at_pause=False):
            clk5m.set_s(101.2)
            return orig_take_5m(reqs, stop_at_pause=stop_at_pause)

        sched5m.request_receiver.recv_requests = Mock(side_effect=recv_5m)
        sched5m.pause_state.take_inputs = rb_take_5m
        with self._patch_clock(clk5m):
            clk5m.set_s(101.0)
            sched5m.ingest_requests()
            self.assertEqual(recorded_active_ts, [int(101.0 * 1e9)])
            self.assertEqual(sched5m._get_total_prefill_busy_us(), 300_000)

    def test_pd_prefill_sync_lookup_misses_avoid_scanning_unreserved_bootstrap_queue_and_post_lookup_scan(
        self,
    ):
        """Under decode backpressure with only unreserved PD_BOOTSTRAP waiters
        (both with external-linker misses AND with HiCache buffer_only parked
        hits in pending_hit_allocs), a burst of synchronous lookup misses must
        neither scan the unreserved bootstrap queue nor charge post-lookup
        accounting time to the clock."""
        from sglang.srt.managers.scheduler_components.prefill_busy_clock import (
            track_pd_prefill_sync_work,
        )
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

        class _CountingBootstrapList(IndexedReqList):
            def __init__(self):
                super().__init__(ListKind.PD_BOOTSTRAP, index_by_rid=True)
                self.iter_visits = 0

            def __iter__(self):
                for item in super().__iter__():
                    self.iter_visits += 1
                    yield item

        # Subcase A: External linker lookup misses with 64 unreserved waiters.
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        counting_bq = _CountingBootstrapList()
        scheduler.disagg_prefill_bootstrap_queue.queue = counting_bq
        scheduler.disagg_prefill_bootstrap_queue._reserved_rids = set()
        scheduler.enable_unified_cache_external_linker = True
        scheduler.tree_cache = SimpleNamespace(
            linker=SimpleNamespace(
                prefetches={},
                pending_offloads=[],
                pending_publications=[],
            )
        )

        # Wrap request_lists so any post-lookup predicate walk advances the
        # clock by 50 ms — verifying end_ns is captured BEFORE the walk.
        orig_request_lists = scheduler.request_lists

        def timed_request_lists():
            clk.advance_s(0.05)
            return orig_request_lists()

        scheduler.request_lists = timed_request_lists

        with self._patch_clock(clk):
            clk.set_s(1.0)
            for i in range(64):
                req = self._make_pd_req(f"miss_{i}", SimpleNamespace())
                with track_pd_prefill_sync_work(scheduler, req):
                    # Each miss spends exactly 10 ms in the lookup.
                    clk.advance_s(0.01)
                move([req], counting_bq)

        # Zero unreserved PD_BOOTSTRAP entries scanned across all 64 misses,
        # and exactly 64 * 10 ms = 640_000 us charged (0 us from 50 ms scans)!
        self.assertEqual(counting_bq.iter_visits, 0)
        self.assertEqual(scheduler._get_total_prefill_busy_us(), 640_000)

        # Subcase B: Production UnifiedRadixCache + BufferModePipeline lifecycle
        # tracking in buffer_only mode: 0 PD_BOOTSTRAP scans, 0 pending_hit_allocs
        # scans, and 0 ongoing_prefetch iterations across 64 lookup misses,
        # repeated move_bootstrapped() + on_idle() cycles (including a reserved
        # health check waiting on a metadata buffer), mixed parked+active polls,
        # stale-aborted + replacement retries, double-parked retries, FIFO drain,
        # finalize_bootstrap() reservations, and independent reserved arrivals.
        import gc
        import weakref
        from types import MethodType

        from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        class _CountingDeque(deque):
            def __init__(self, items=()):
                super().__init__(items)
                self.iter_visits = 0

            def __iter__(self):
                for item in super().__iter__():
                    self.iter_visits += 1
                    yield item

        class _CountingIterDict(dict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.iter_calls = 0

            def __iter__(self):
                self.iter_calls += 1
                return super().__iter__()

            def __reversed__(self):
                self.iter_calls += 1
                return super().__reversed__()

        class _ParkedOp:
            def __init__(self, handle):
                self.handle = handle

        clk_hc = _ControllableClock(0)
        sched_hc = self.make_disagg_prefill_state_scheduler()
        enter_scope(self, get_memory().override(hicache_host_memory_mode="buffer_only"))
        counting_bq_hc = _CountingBootstrapList()
        sched_hc.disagg_prefill_bootstrap_queue.queue = counting_bq_hc
        bq_hc = self._bind_real_bootstrap_queue(sched_hc)
        sched_hc.enable_hierarchical_cache = True
        sched_hc.enable_hicache_storage = True
        ongoing_map = _CountingIterDict()
        counting_parked = _CountingDeque()
        tc_hc = SimpleNamespace(
            enable_storage=True,
            queued_backups={},
            ongoing_write_through={},
            ongoing_load_back={},
            ongoing_backup={},
            ongoing_prefetch=ongoing_map,
            _live_parked_prefetch_handles=set(),
            transfers_in_flight=lambda: bool(ongoing_map),
        )
        bp = SimpleNamespace(
            _cache=tc_hc,
            pending_hit_allocs=counting_parked,
            _parked_hit_ops={},
            ongoing_buffer_load_back=set(),
            pending_write_queue=deque(),
            inflight_backup_node_ids=(),
            ongoing_write_through=set(),
            ongoing_backup=set(),
        )
        tc_hc.buffer_pipeline = bp
        for fn in (
            "_clear_live_parked_prefetches",
            "_sync_parked_prefetch_state",
            "has_active_buffer_prefetch",
        ):
            setattr(tc_hc, fn, MethodType(getattr(UnifiedRadixCache, fn), tc_hc))
        for fn in ("park_hit_alloc", "pop_parked_hit_alloc"):
            setattr(bp, fn, MethodType(getattr(BufferModePipeline, fn), bp))
        sched_hc.tree_cache = tc_hc

        parked_reqs = []
        parked_ops = []
        for j in range(64):
            h = CacheRequestHandle(f"parked_{j}", 0)
            sender = SimpleNamespace(
                poll=Mock(return_value=KVPoll.Bootstrapping),
                init=Mock(),
                pop_decode_prefix_len=Mock(return_value=0),
            )
            r = self._make_pd_req(f"parked_{j}", sender)
            r.cache_request_handle = h
            op = _ParkedOp(h)
            parked_reqs.append(r)
            parked_ops.append(op)
            ongoing_map[h] = SimpleNamespace(operation=op)
            tc_hc._sync_parked_prefetch_state(h)
            bp.park_hit_alloc(op)
        move(parked_reqs, counting_bq_hc)

        with self._patch_clock(clk_hc):
            clk_hc.set_s(1.0)
            for i in range(64):
                req = self._make_pd_req(f"hc_miss_{i}", SimpleNamespace())
                req.cache_request_handle = CacheRequestHandle(f"hc_miss_{i}", 0)
                with track_pd_prefill_sync_work(sched_hc, req):
                    clk_hc.advance_s(0.01)
                move([req], counting_bq_hc)
            self.assertEqual(counting_bq_hc.iter_visits, 0)
            self.assertEqual(counting_parked.iter_visits, 0)
            self.assertEqual(ongoing_map.iter_calls, 0)
            self.assertEqual(sched_hc._get_total_prefill_busy_us(), 640_000)

            # Repeated move_bootstrapped() + on_idle() cycles, including with a
            # reserved health check waiting for a metadata buffer, incur 0
            # parked-entry visits and 0 busy-time growth!
            hc_req = self._make_pd_req(
                f"{HEALTH_CHECK_RID_PREFIX}_parked_test", SimpleNamespace()
            )
            move([hc_req], counting_bq_hc)
            orig_alloc = bq_hc.req_to_metadata_buffer_idx_allocator
            bq_hc.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
                available_size=lambda: 0
            )
            polls_with_hc = [KVPoll.Bootstrapping] * (len(counting_bq_hc) - 1) + [
                KVPoll.WaitingForInput
            ]
            for _ in range(10):
                clk_hc.advance_s(0.05)
                bq_hc.move_bootstrapped(sched_hc.waiting_queue, polls=polls_with_hc)
                sched_hc.on_idle()
            self.assertEqual(bq_hc._reserved_rids, set())
            self.assertEqual(counting_parked.iter_visits, 0)
            self.assertEqual(ongoing_map.iter_calls, 0)
            self.assertEqual(sched_hc._get_total_prefill_busy_us(), 640_000)
            bq_hc.req_to_metadata_buffer_idx_allocator = orig_alloc
            leaving_retirer().release(hc_req)
            counting_bq_hc.iter_visits = 0

            # Adding an active prefetch alongside the parked backlog reports
            # True in O(1) with 0 scans across repeated polls.
            active_h = CacheRequestHandle("active_new", 0)
            ongoing_map[active_h] = SimpleNamespace(operation=_ParkedOp(active_h))
            tc_hc._sync_parked_prefetch_state(active_h)
            for _ in range(10):
                self.assertTrue(sched_hc._has_pd_prefill_busy_work())
            self.assertEqual(counting_parked.iter_visits, 0)
            self.assertEqual(ongoing_map.iter_calls, 0)
            ongoing_map.pop(active_h)
            tc_hc._sync_parked_prefetch_state(active_h)
            self.assertFalse(sched_hc._has_pd_prefill_busy_work())

            # Stale aborted op in pending_hit_allocs + retry reusing the same
            # handle counts as active while querying, parks cleanly, and popping
            # the earlier stale head preserves the newer parked op's tracking.
            retry_h = parked_ops[0].handle
            ongoing_map.pop(retry_h)
            tc_hc._sync_parked_prefetch_state(retry_h)
            retry_op2 = _ParkedOp(retry_h)
            ongoing_map[retry_h] = SimpleNamespace(operation=retry_op2)
            tc_hc._sync_parked_prefetch_state(retry_h)
            self.assertTrue(sched_hc._has_pd_prefill_busy_work())
            bp.park_hit_alloc(retry_op2)
            self.assertFalse(sched_hc._has_pd_prefill_busy_work())
            self.assertIs(bp.pop_parked_hit_alloc(), parked_ops[0])
            self.assertFalse(sched_hc._has_pd_prefill_busy_work())

            # An early-return busy condition (e.g. pending_write_queue) reports
            # True immediately and clears back to False with 0 scans.
            bp.pending_write_queue.append(object())
            self.assertTrue(sched_hc._has_pd_prefill_busy_work())
            bp.pending_write_queue.clear()
            self.assertFalse(sched_hc._has_pd_prefill_busy_work())

            # Production reservation transition (finalize_bootstrap while req
            # remains in PD_BOOTSTRAP) reports True with 0 queue/parked scans.
            self.assertTrue(bq_hc.finalize_bootstrap(parked_reqs[1]))
            self.assertTrue(sched_hc._has_pd_prefill_busy_work())
            self.assertEqual(counting_bq_hc.iter_visits, 0)
            self.assertEqual(counting_parked.iter_visits, 0)

            # Request A arriving already reserved (pending_bootstrap=False) stays
            # tracked when unrelated request B joins pending, finalizes in the
            # queue, and leaves!
            sender_ab = SimpleNamespace(
                init=Mock(), pop_decode_prefix_len=Mock(return_value=0)
            )
            req_a = self._make_pd_req("already_reserved_A", sender_ab)
            req_b = self._make_pd_req("pending_then_finalized_B", sender_ab)
            req_a.pending_bootstrap = False
            req_b.pending_bootstrap = True
            leaving_retirer().release(parked_reqs[1])
            self.assertFalse(sched_hc._has_pd_prefill_busy_work())
            move([req_a, req_b], counting_bq_hc)
            self.assertTrue(sched_hc._has_pd_prefill_busy_work())
            self.assertTrue(bq_hc.finalize_bootstrap(req_b))
            leaving_retirer().release(req_b)
            self.assertEqual(counting_bq_hc._pending_false_rids, {"already_reserved_A"})
            self.assertTrue(sched_hc._has_pd_prefill_busy_work())
            leaving_retirer().release(req_a)
            self.assertEqual(counting_bq_hc._pending_false_rids, set())
            self.assertFalse(sched_hc._has_pd_prefill_busy_work())

            # Partial drain of a burst of metadata-buffer-waiting reservations
            # (leaving 1 live survivor in _reserved_rids) checks set truthiness
            # in O(1) without iterating _reserved_rids tombstones.
            class _CountingReservedSet(set):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.iter_calls = 0

                def __iter__(self):
                    self.iter_calls += 1
                    return super().__iter__()

            sched_res = self.make_disagg_prefill_state_scheduler()
            sched_res.tree_cache = None
            bq_res = self._bind_real_bootstrap_queue(sched_res)
            bq_res.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
                available_size=lambda: 0
            )
            burst_reqs = [
                self._make_pd_req(f"meta_res_{k}", SimpleNamespace())
                for k in range(256)
            ]
            move(burst_reqs, bq_res.queue)
            bq_res.move_bootstrapped(
                sched_res.waiting_queue, [KVPoll.WaitingForInput] * 256
            )
            self.assertEqual(len(bq_res._reserved_rids), 256)
            counted_res = _CountingReservedSet(bq_res._reserved_rids)
            bq_res._reserved_rids = counted_res
            for req_d in burst_reqs[:-1]:
                leaving_retirer().release(req_d)
            self.assertEqual(len(bq_res._reserved_rids), 1)
            for _ in range(16):
                self.assertTrue(sched_res._has_pd_prefill_busy_work())
            self.assertEqual(counted_res.iter_calls, 0)
            leaving_retirer().release(burst_reqs[-1])
            self.assertEqual(len(bq_res._reserved_rids), 0)
            self.assertFalse(sched_res._has_pd_prefill_busy_work())

            # FIFO drain down to 1 surviving parked hit + full drain keeps 0
            # scans and drops all strong references to drained operations.
            op_ref = weakref.ref(parked_ops[2])
            for op in parked_ops[1:]:
                ongoing_map.pop(op.handle, None)
                tc_hc._sync_parked_prefetch_state(op.handle)
                bp.pop_parked_hit_alloc()
            for _ in range(10):
                self.assertFalse(sched_hc._has_pd_prefill_busy_work())
            self.assertEqual(counting_parked.iter_visits, 0)
            self.assertEqual(ongoing_map.iter_calls, 0)
            ongoing_map.pop(retry_h, None)
            tc_hc._sync_parked_prefetch_state(retry_h)
            bp.pop_parked_hit_alloc()
            parked_ops.clear()
            del retry_op2
            gc.collect()
            self.assertIsNone(op_ref())
            self.assertFalse(sched_hc._has_pd_prefill_busy_work())

            # Subcase B2: Exact uncached fallback for minimal mock caches
            # without has_active_buffer_prefetch() catches arbitrary middle-entry
            # operation replacements immediately and avoids iterating
            # ongoing_prefetch on both FIFO-drained and reverse-drained dicts.
            sched_fb = self.make_disagg_prefill_state_scheduler()
            sched_fb.enable_hierarchical_cache = True
            sched_fb.enable_hicache_storage = True
            bq_fb = self._bind_real_bootstrap_queue(sched_fb)
            fb_handles = [CacheRequestHandle(f"fb_{i}", 0) for i in range(5)]
            fb_ops = [_ParkedOp(h) for h in fb_handles]
            fb_ongoing = _CountingIterDict(
                (op.handle, SimpleNamespace(operation=op)) for op in fb_ops
            )
            sched_fb.tree_cache = SimpleNamespace(
                enable_storage=True,
                ongoing_prefetch=fb_ongoing,
                buffer_pipeline=SimpleNamespace(
                    pending_hit_allocs=deque(fb_ops),
                    ongoing_buffer_load_back=set(),
                    pending_write_queue=deque(),
                    inflight_backup_node_ids=(),
                    ongoing_write_through=set(),
                    ongoing_backup=set(),
                ),
            )
            self.assertFalse(sched_fb._has_pd_prefill_busy_work())
            fb_ongoing[fb_handles[2]] = SimpleNamespace(
                operation=_ParkedOp(fb_handles[2])
            )
            self.assertTrue(sched_fb._has_pd_prefill_busy_work())
            self.assertEqual(fb_ongoing.iter_calls, 0)

            for drain_mode in ("fifo", "reverse"):
                drained_ongoing = _CountingIterDict()
                drained_handles = [
                    CacheRequestHandle(f"dr_{drain_mode}_{i}", 0) for i in range(1024)
                ]
                drained_ops = [_ParkedOp(h) for h in drained_handles]
                for op in drained_ops:
                    drained_ongoing[op.handle] = SimpleNamespace(operation=op)
                if drain_mode == "fifo":
                    for h in drained_handles[:-1]:
                        drained_ongoing.pop(h)
                    kept_ops = drained_ops[-1:]
                else:
                    for h in reversed(drained_handles[3:]):
                        drained_ongoing.pop(h)
                    kept_ops = drained_ops[:3]
                sched_fb.tree_cache = SimpleNamespace(
                    enable_storage=True,
                    ongoing_prefetch=drained_ongoing,
                    buffer_pipeline=SimpleNamespace(
                        pending_hit_allocs=deque(kept_ops),
                        ongoing_buffer_load_back=set(),
                        pending_write_queue=deque(),
                        inflight_backup_node_ids=(),
                        ongoing_write_through=set(),
                        ongoing_backup=set(),
                    ),
                )
                for _ in range(10):
                    self.assertFalse(sched_fb._has_pd_prefill_busy_work())
                self.assertEqual(drained_ongoing.iter_calls, 0)
            del bq_fb

            # Subcase C: Bootstrap backpressure must check admission eligibility
            # only once per waiting request (zero pre-scan doubling).
            sched_bp = self.make_disagg_prefill_state_scheduler()
            sched_bp.tree_cache = None
            bq_bp = self._bind_real_bootstrap_queue(sched_bp)
            elig_calls = {"n": 0}
            orig_elig = bq_bp.can_prefill_before_bootstrap

            def counted_elig(req):
                elig_calls["n"] += 1
                return orig_elig(req)

            bq_bp.can_prefill_before_bootstrap = counted_elig
            bp_reqs = [
                self._make_pd_req(f"bp_{k}", SimpleNamespace(poll=Mock()))
                for k in range(64)
            ]
            move(bp_reqs, bq_bp.queue)
            with (
                get_disagg().override(optimistic_prefill_attempts=0),
                patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                    return_value=[KVPoll.Bootstrapping] * 64,
                ),
            ):
                self.assertEqual(bq_bp.move_bootstrapped(sched_bp.waiting_queue), [])
            self.assertEqual(elig_calls["n"], 64)

    def test_pd_prefill_batched_pp0_ingress_prep_and_flush_both_bank_and_stay_flat_in_bootstrap(
        self,
    ):
        """On PP rank 0 with batched linker ingress, prepare_ingress_match()
        per request AND finish_ingress_matches() at flush both bank their
        synchronous durations and keep the clock flat in PD_BOOTSTRAP."""
        from array import array

        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_unified_cache_external_linker = True
        scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
        scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        scheduler.external_corpus_manager = None
        scheduler.running_mbs = [ScheduleBatch(reqs=[]), ScheduleBatch(reqs=[])]
        scheduler.mbs = [None, None]

        linker = SimpleNamespace(
            supports_ingress_batching=True,
            prefetches={},
            pending_offloads=[],
            pending_publications=[],
            prepare_ingress_match=Mock(side_effect=lambda _req: clk.advance_s(0.05)),
            finish_ingress_matches=Mock(side_effect=lambda _plans: clk.advance_s(0.01)),
            hit_markers={},
        )
        scheduler.tree_cache = SimpleNamespace(linker=linker)
        scheduler._publish_pp_linker_boundary = Mock()
        scheduler._finish_generate_request = lambda req: move(
            [req], scheduler.disagg_prefill_bootstrap_queue.queue
        )

        def make_raw(rid: str) -> TokenizedGenerateReqInput:
            return TokenizedGenerateReqInput(
                rid=rid,
                input_text="",
                input_ids=array("q", [1, 2, 3]),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=1),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
            )

        raw1, raw2 = make_raw("pp0_batch_1"), make_raw("pp0_batch_2")
        req1 = self._make_pd_req("pp0_batch_1", SimpleNamespace())
        req2 = self._make_pd_req("pp0_batch_2", SimpleNamespace())
        req_map = {raw1.rid: req1, raw2.rid: req2}

        scheduler._process_input_request = lambda recv_req: (
            scheduler._bind_pp_linker_arrival(
                req_map[recv_req.rid], recv_req, batch_ingress=True
            )
        )
        scheduler.request_receiver.recv_requests = Mock(return_value=[raw1, raw2])

        with (
            self._patch_clock(clk),
            get_parallel().override(pp_size=2, pp_rank=0),
        ):
            clk.set_s(1.0)
            scheduler.ingest_requests()
            # Two 50 ms prepare_ingress_match calls + 10 ms finish_ingress_matches == 110_000 us!
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 110_000)
            self.assertEqual(
                list(scheduler.disagg_prefill_bootstrap_queue.queue), [req1, req2]
            )
            # Subsequent decode wait in PD_BOOTSTRAP stays flat.
            clk.set_s(15.0)
            scheduler.on_idle()
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 110_000)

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
            queued_backups={},
            ongoing_write_through={},
            ongoing_load_back={},
            _fenced_write_acks=deque(
                [
                    SimpleNamespace(
                        finish_event=SimpleNamespace(query=lambda: fenced_done["v"])
                    )
                ]
            ),
            transfers_in_flight=lambda: False,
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

            # 10.0s -> 12.0s: an overlapped EXTEND batch in inflight_steps keeps
            # the clock open across an intervening DP IDLE step at 11.0s.
            clk.set_s(10.0)
            move([req], scheduler.prefill_launched_reqs)
            extend_batch = ScheduleBatch(
                reqs=[req],
                forward_mode=ForwardMode.EXTEND,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                extend_num_tokens=512,
                prefix_lens=[0],
                extend_lens=[512],
            )
            self.launch_batch(scheduler, extend_batch, 10.0)
            scheduler.inflight_steps.push(
                InflightStep(extend_batch, GenerationBatchResult())
            )

            clk.set_s(11.0)
            idle_mid = ScheduleBatch(reqs=[], forward_mode=ForwardMode.IDLE)
            self.launch_batch(scheduler, idle_mid, 11.0)
            Scheduler.process_batch_result(scheduler, idle_mid, GenerationBatchResult())
            self.assertEqual(published[-1], 2_000_000)

            # 12.0s: extend_batch finishes via optimistic fallback to PD_BOOTSTRAP
            # (leaving disagg_prefill_transfer_queue empty); process_batch_result
            # closes the clock immediately at 12.0s!
            clk.set_s(12.0)
            scheduler.inflight_steps.popleft()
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

        def fake_pp_sections(sections, *args, **kwargs):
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

    def test_pd_prefill_kv_restore_fences_busy_clock_before_releasing_held_grammar_req(
        self,
    ):
        """When an unpaused scheduler restores KV memory occupation in the same
        ingest_requests pass that releases a held request into GRAMMAR, the KV
        restore interval [recv_start_ns -> restore_end_ns] must not be charged
        as prefill busy time."""
        from array import array

        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        offload_tags = {GPU_MEMORY_TYPE_KV_CACHE}
        scheduler.kv_release_gate = KVReleaseGate(offload_tags=offload_tags)
        scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
        scheduler._flush_linker_ingress_batch = Mock()
        scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        scheduler.external_corpus_manager = None

        raw_req = TokenizedGenerateReqInput(
            rid="held_gram",
            input_text="",
            input_ids=array("q", [1, 2, 3]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        gram_req = _Request(
            rid="held_gram", owner_list=None, finished=Mock(return_value=False)
        )
        resume_req = ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])

        def dispatch_one(recv_req):
            if recv_req is resume_req:
                # Simulate 3.0s spent restoring KV allocation & RDMA buffers.
                clk.set_s(4.0)
                offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)
            elif recv_req is raw_req:
                clk.set_s(4.1)
                move([gram_req], scheduler.grammar_manager.grammar_queue)

        scheduler._process_input_request = dispatch_one

        with self._patch_clock(clk):
            # 0.2s -> 0.9s: raw_req arrives while KV is released -> held in gate, 0 us.
            clk.set_s(0.2)
            scheduler.request_receiver.recv_requests = Mock(return_value=[raw_req])
            scheduler.ingest_requests()
            self.assertTrue(scheduler.kv_release_gate.holds_inputs())
            clk.set_s(0.9)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 0)

            # 1.0s: resume_req arrives (recv_start_ns = 1.0s), restores KV until 4.0s,
            # and releases raw_req into GRAMMAR at 4.1s. Only time after 4.0s counts!
            clk.set_s(1.0)
            scheduler.request_receiver.recv_requests = Mock(return_value=[resume_req])
            scheduler.ingest_requests()
            self.assertFalse(scheduler.kv_release_gate.holds_inputs())
            self.assertEqual(list(scheduler.grammar_manager.grammar_queue), [gram_req])
            clk.set_s(5.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

    def test_pd_prefill_pp_transfer_stall_publishes_rate_limited_snapshots_until_drained(
        self,
    ):
        """In event_loop_pp_disagg_prefill, a non-empty PD_SENDING tail skips
        on_idle(); the loop must still publish rate-limited LoadSnapshots /
        LoadStats so routers see advancing busy time across the stall."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        enter_scope(self, get_parallel().override(pp_size=2, pp_rank=0))
        scheduler.pp_group = SimpleNamespace(
            is_first_rank=True, is_last_rank=False, cpu_group=object()
        )
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        scheduler._pp_checked_allocator = None
        scheduler._pp_capacity_digest = None
        scheduler._pp_reqs_awaiting_verdict = ()
        scheduler._pp_flush_probe = False
        scheduler._pp_checkpoint_probe = False
        scheduler.device = "cpu"
        scheduler.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[]), num_hidden_layers=4
        )
        scheduler._pp_pd_early_send_enabled = lambda: False
        scheduler._pp_pd_local_result_enabled = lambda: False
        scheduler._pp_ingest_requests = Mock(return_value=[])
        scheduler._pp_commit_comm_work = Mock()
        scheduler._pp_commit_proxy_send_work = Mock()
        scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = Mock(
            return_value=(None, None, None)
        )
        scheduler._pp_send_reqs_to_next_stage = Mock(return_value=[])
        scheduler.process_bootstrapped_queue = Mock()
        scheduler.process_pending_chunked_abort = Mock()
        scheduler.process_prefill_chunk = Mock()
        scheduler._process_hicache_events = Mock()
        scheduler.get_new_batch_prefill = Mock(
            side_effect=lambda running_batch: SimpleNamespace(
                batch_to_run=None, running_batch=running_batch
            )
        )
        scheduler.increment_scheduler_iterations = Mock()

        published = []
        scheduler.publish_load_snapshot = Mock(
            side_effect=lambda force: SimpleNamespace(
                busy_us=scheduler._get_total_prefill_busy_us(),
                clock_open=scheduler.prefill_busy_clock.is_open_or_paused,
            )
        )
        scheduler.load_publisher = SimpleNamespace(
            publish_load_stat=Mock(
                side_effect=lambda provider, force, snapshot: published.append(
                    (snapshot.busy_us, snapshot.clock_open)
                )
            )
        )

        sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Transferring),
            clear=Mock(),
            get_transfer_metric=Mock(return_value=None),
        )
        req = self._make_pd_req("pp_stall", sender)
        req.pending_bootstrap = False
        move([req], scheduler.disagg_prefill_transfer_queue)

        refresh_s = scheduler_module.LOAD_STALL_REFRESH_S
        ring_times_s = [1.0, 1.0 + refresh_s * 0.25, 1.0 + refresh_s + 0.5, 4.0]
        poll_calls = {"n": 0}

        class _DonePPStall(Exception):
            pass

        def pp_transfer_poll(*args):
            # Called once per micro-batch (pp_loop_size == 2 -> 2 calls per ring pass).
            ring_idx = poll_calls["n"] // 2
            mb_idx = poll_calls["n"] % 2
            poll_calls["n"] += 1
            if mb_idx == 1:
                clk.set_s(ring_times_s[ring_idx])
            if ring_idx == 3 and mb_idx == 1:
                return ([KVPoll.Success], set())
            return ([KVPoll.Transferring], set())

        orig_on_idle = scheduler.on_idle
        on_idle_calls = {"n": 0}

        def stop_after_drain_idle():
            on_idle_calls["n"] += 1
            orig_on_idle()
            raise _DonePPStall

        scheduler.on_idle = stop_after_drain_idle

        with (
            self._patch_clock(clk),
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda out, val, group=None: out.__setitem__(
                    slice(None), [(False, False)] * len(out)
                ),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release_pp",
                side_effect=pp_transfer_poll,
            ),
        ):
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()
            with self.assertRaises(_DonePPStall):
                scheduler.event_loop_pp_disagg_prefill()

        # on_idle() ran only once (on ring pass 4 when PD_SENDING drained), while
        # two rate-limited stall snapshots were published during the stall!
        self.assertEqual(on_idle_calls["n"], 1)
        expected_second_us = int(round((1.0 + refresh_s + 0.5) * 1e6))
        self.assertEqual(
            published,
            [
                (1_000_000, True),
                (expected_second_us, True),
                (4_000_000, False),
            ],
        )

    def test_pd_prefill_kv_restore_closes_open_shm_span_before_restore_and_fences_held_req(
        self,
    ):
        """If async SHM materialization opened the busy clock while KV was
        released and then returns its completed request together with a resume
        control, the open span must close *before* KV restoration runs so neither
        finished-SHM nor ongoing-SHM restore intervals charge allocation/RDMA
        registration time."""
        from array import array

        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        for shm_still_pending_during_restore in (False, True):
            with self.subTest(
                shm_still_pending_during_restore=shm_still_pending_during_restore
            ):
                clk = _ControllableClock(0)
                scheduler = self.make_disagg_prefill_state_scheduler()
                offload_tags = {GPU_MEMORY_TYPE_KV_CACHE}
                scheduler.kv_release_gate = KVReleaseGate(offload_tags=offload_tags)
                scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
                scheduler._flush_linker_ingress_batch = Mock()
                scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
                scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
                scheduler.external_corpus_manager = None

                with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
                    updater = SchedulerWeightUpdaterManager(
                        tp_worker=SimpleNamespace(),
                        draft_worker=None,
                        memory_saver_adapter=SimpleNamespace(
                            enabled=False,
                            resume=Mock(side_effect=lambda _tag: clk.set_s(4.0)),
                        ),
                        flush_cache=scheduler.flush_cache,
                        is_fully_idle=scheduler.is_fully_idle,
                        scheduler=scheduler,
                        offload_tags=offload_tags,
                    )
                scheduler.disagg_prefill_bootstrap_queue.resume_memory_occupation = (
                    Mock(side_effect=lambda: clk.set_s(4.2))
                )

                raw_req = TokenizedGenerateReqInput(
                    rid="shm_held_gram",
                    input_text="",
                    input_ids=array("q", [1, 2, 3]),
                    input_embeds=None,
                    mm_inputs=None,
                    token_type_ids=None,
                    sampling_params=SamplingParams(max_new_tokens=1),
                    return_logprob=False,
                    logprob_start_len=-1,
                    top_logprobs_num=0,
                    token_ids_logprob=None,
                    stream=False,
                )
                gram_req = _Request(
                    rid="shm_held_gram",
                    owner_list=None,
                    finished=Mock(return_value=False),
                )
                resume_req = ResumeMemoryOccupationReqInput(
                    tags=[GPU_MEMORY_TYPE_KV_CACHE]
                )

                def dispatch_one(recv_req):
                    if recv_req is resume_req:
                        updater.resume_memory_occupation(recv_req)
                    elif recv_req is raw_req:
                        clk.set_s(4.3)
                        move([gram_req], scheduler.grammar_manager.grammar_queue)

                scheduler._process_input_request = dispatch_one

                with self._patch_clock(clk):
                    # 1.0s -> 1.2s: async SHM materializes while KV is released (200 ms).
                    clk.set_s(1.0)
                    scheduler.request_receiver.recv_requests = Mock(return_value=[])
                    scheduler.request_receiver.has_pending = lambda: True
                    scheduler.ingest_requests()
                    self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)

                    # 1.2s: SHM yields raw_req alongside resume_req; KV restore runs
                    # [1.2s -> 4.2s] (3.0s) and must not be charged!
                    clk.set_s(1.2)
                    scheduler.request_receiver.recv_requests = Mock(
                        return_value=[raw_req, resume_req]
                    )
                    scheduler.request_receiver.has_pending = lambda: (
                        shm_still_pending_during_restore
                    )
                    scheduler.ingest_requests()
                    self.assertFalse(scheduler.kv_release_gate.holds_inputs())
                    self.assertEqual(
                        list(scheduler.grammar_manager.grammar_queue), [gram_req]
                    )
                    # At 4.3s: 0.2s pre-restore SHM + 0.0s KV restore + 0.1s post-restore
                    # grammar ([4.2s -> 4.3s]) == 300_000 us; at 5.2s == 1_200_000 us.
                    self.assertEqual(scheduler._get_total_prefill_busy_us(), 300_000)
                    clk.set_s(5.2)
                    self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_200_000)

    def test_pd_prefill_pp_checkpoint_restore_dispatches_held_req_on_empty_recv_and_opens_clock(
        self,
    ):
        """In PP, _pp_finish_checkpoint restores KV at the end of a micro-batch;
        on the next micro-batch, ingest_requests() can see recv_requests() == []
        while kv_release_gate.admit([]) dispatches previously held inputs. The
        post-intake sync must still open PrefillBusyClock for non-bootstrap work
        and keep it closed for bootstrap-only work."""
        from array import array

        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        for target_kind in ("grammar", "bootstrap"):
            with self.subTest(target_kind=target_kind):
                clk = _ControllableClock(0)
                scheduler = self.make_disagg_prefill_state_scheduler()
                offload_tags = {GPU_MEMORY_TYPE_KV_CACHE}
                scheduler.kv_release_gate = KVReleaseGate(offload_tags=offload_tags)
                scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
                scheduler._flush_linker_ingress_batch = Mock()
                scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
                scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
                scheduler.external_corpus_manager = None

                with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
                    updater = SchedulerWeightUpdaterManager(
                        tp_worker=SimpleNamespace(),
                        draft_worker=None,
                        memory_saver_adapter=SimpleNamespace(
                            enabled=False,
                            resume=Mock(side_effect=lambda _tag: clk.set_s(2.0)),
                        ),
                        flush_cache=scheduler.flush_cache,
                        is_fully_idle=scheduler.is_fully_idle,
                        scheduler=scheduler,
                        offload_tags=offload_tags,
                    )
                scheduler.disagg_prefill_bootstrap_queue.resume_memory_occupation = (
                    Mock()
                )

                raw_req = TokenizedGenerateReqInput(
                    rid=f"pp_held_{target_kind}",
                    input_text="",
                    input_ids=array("q", [1, 2, 3]),
                    input_embeds=None,
                    mm_inputs=None,
                    token_type_ids=None,
                    sampling_params=SamplingParams(max_new_tokens=1),
                    return_logprob=False,
                    logprob_start_len=-1,
                    top_logprobs_num=0,
                    token_ids_logprob=None,
                    stream=False,
                )
                admitted_req = _Request(
                    rid=raw_req.rid,
                    owner_list=None,
                    finished=Mock(return_value=False),
                )

                def dispatch_one(recv_req):
                    if recv_req is raw_req:
                        dst = (
                            scheduler.grammar_manager.grammar_queue
                            if target_kind == "grammar"
                            else scheduler.disagg_prefill_bootstrap_queue.queue
                        )
                        move([admitted_req], dst)

                scheduler._process_input_request = dispatch_one

                with self._patch_clock(clk):
                    # Micro-batch 0: request arrives while KV is released -> held in gate.
                    clk.set_s(0.5)
                    scheduler.request_receiver.recv_requests = Mock(
                        return_value=[raw_req]
                    )
                    scheduler.ingest_requests()
                    self.assertTrue(scheduler.kv_release_gate.holds_inputs())

                    # End of micro-batch 0 (_pp_finish_checkpoint): KV restored [1.0s -> 2.0s].
                    clk.set_s(1.0)
                    updater.resume_memory_occupation(
                        ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                    )
                    self.assertFalse(scheduler.kv_release_gate.closed)
                    self.assertTrue(scheduler.kv_release_gate.holds_inputs())
                    self.assertEqual(scheduler._get_total_prefill_busy_us(), 0)

                    # Micro-batch 1: recv_requests() == [], gate.admit([]) dispatches raw_req!
                    clk.set_s(2.1)
                    scheduler.request_receiver.recv_requests = Mock(return_value=[])
                    scheduler.ingest_requests()
                    self.assertFalse(scheduler.kv_release_gate.holds_inputs())

                    clk.set_s(2.6)
                    expected_us = 500_000 if target_kind == "grammar" else 0
                    self.assertEqual(
                        scheduler._get_total_prefill_busy_us(), expected_us
                    )

    def test_pd_prefill_stall_load_publish_rebases_across_monotonic_clock_rollback(
        self,
    ):
        """After a CRIU checkpoint restore rolls time.monotonic() backward, both
        Scheduler._maybe_publish_stall_load and SchedulerLoadPublisher.publish_load_stat
        must immediately refresh and rebase their rate-limit timestamps rather than
        suppressing updates until the old pre-restore timestamp is reached."""
        import msgspec

        from sglang.srt.managers.load_snapshot import LoadSnapshot
        from sglang.srt.managers.scheduler_components.load_publisher import (
            LOAD_PUBLISH_HEARTBEAT_S,
            LoadStat,
            SchedulerLoadPublisher,
        )

        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Transferring),
            clear=Mock(),
            get_transfer_metric=Mock(return_value=None),
        )
        req = self._make_pd_req("rollback_stall", sender)
        req.pending_bootstrap = False
        move([req], scheduler.disagg_prefill_transfer_queue)

        sent_frames = []
        fake_socket = SimpleNamespace(
            send_multipart=Mock(side_effect=lambda frames: sent_frames.append(frames))
        )
        with (
            patch(
                "sglang.srt.managers.scheduler_components.load_publisher._open_pub_socket",
                return_value=fake_socket,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.load_publisher.is_kv_publisher_rank",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.load_publisher.atexit.register"
            ),
        ):
            pub = SchedulerLoadPublisher(
                kv_events_config='{"publisher":"zmq","endpoint":"tcp://*:5557"}',
                load_publish_endpoint="auto",
            )

        snapshots = []

        def make_snapshot(force=False):
            snap = LoadSnapshot(
                num_running_reqs=0,
                num_waiting_reqs=0,
                num_used_tokens=16,
                max_total_num_tokens=1024,
                num_waiting_uncached_tokens=0,
                num_total_tokens=16,
                max_running_requests=32,
                total_prefill_uncached_tokens=64,
                total_prefill_busy_us=scheduler._get_total_prefill_busy_us(),
            )
            snapshots.append(snap.total_prefill_busy_us)
            return snap

        scheduler.publish_load_snapshot = make_snapshot
        scheduler.load_inquirer = SimpleNamespace(get_loads=make_snapshot)
        scheduler.load_publisher = pub

        refresh_s = scheduler_module.LOAD_STALL_REFRESH_S
        with self._patch_clock(clk):
            # Pre-checkpoint stall publication at t = 1000.0s (after 1.0s busy).
            clk.set_s(999.0)
            scheduler._sync_pd_prefill_busy_clock()
            clk.set_s(1000.0)
            scheduler._maybe_publish_stall_load()
            self.assertEqual(snapshots, [1_000_000])
            self.assertEqual(len(sent_frames), 1)

            # CRIU restore onto a host whose monotonic clock reads 10.00s:
            # first stall poll at 10.00s immediately refreshes and rebases!
            clk.set_s(10.00)
            scheduler._maybe_publish_stall_load()
            # Within 50ms (10.00 + 0.25 * refresh_s), stall publish is rate-limited.
            clk.set_s(10.00 + refresh_s * 0.25)
            scheduler._maybe_publish_stall_load()
            # At 10.00 + refresh_s + 0.01s, a second post-restore snapshot fires!
            second_ts = 10.00 + refresh_s + 0.01
            clk.set_s(second_ts)
            scheduler._maybe_publish_stall_load()

            # Also verify unchanged-stat heartbeat in SchedulerLoadPublisher
            # rebases when monotonic clock rolls backward again (10s -> 2.0s).
            clk.set_s(second_ts + LOAD_PUBLISH_HEARTBEAT_S + 0.1)
            scheduler._close_pd_prefill_busy_clock()
            idle_snap = make_snapshot()
            snapshots.pop()
            pub.publish_load_stat(make_snapshot, force=True, snapshot=idle_snap)
            count_before_hb_rollback = len(sent_frames)
            clk.set_s(2.0)
            pub.publish_load_stat(make_snapshot, force=True, snapshot=idle_snap)
            self.assertEqual(len(sent_frames), count_before_hb_rollback + 1)

        expected_post_restore_us = 1_000_000 + int(round((refresh_s + 0.01) * 1e6))
        self.assertEqual(snapshots, [1_000_000, 1_000_000, expected_post_restore_us])
        decoded_busy = [
            msgspec.msgpack.decode(frames[2], type=LoadStat).total_prefill_busy_us
            for frames in sent_frames[:3]
        ]
        self.assertEqual(decoded_busy, [1_000_000, 1_000_000, expected_post_restore_us])

    def test_pd_prefill_external_linker_pending_publication_counts_across_on_idle_until_done(
        self,
    ):
        """A peer-sharing external linker keeps entries in pending_publications
        until a MIN all-reduce across attention ranks retires them and unlocks
        the radix nodes:
        1. Even when rank 0's local entry is a no-op (future=None) while a peer
           rank's future is still running, rank 0 must stay out of
           maybe_sleep_on_idle() and keep PrefillBusyClock open across on_idle().
        2. If pending work clears during on_idle() housekeeping (between the
           initial clock sync and the pre-sleep check), on_idle() must close the
           clock *before* the forced idle publish and maybe_sleep_on_idle() so
           idle sleep is never charged."""
        from collections import deque
        from concurrent.futures import Future

        from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
            UnifiedCacheLinkerWrapper,
        )

        # Part 1: Rank 0 has a no-op publication (future=None) while Rank 1 has
        # an unfinished future; consensus MIN all-reduce governs retirement.
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_unified_cache_external_linker = True
        peer_future = Future()
        self.assertTrue(peer_future.set_running_or_notify_cancel())

        class _PeerLinker(UnifiedCacheLinkerWrapper):
            def __init__(self, entries):
                self.prefetches = {}
                self.pending_offloads = []
                self.pending_publications = deque(entries)
                self.cache = SimpleNamespace(dec_lock_ref=Mock())

        rank0_linker = _PeerLinker([("node-0", "lock-0", None)])
        rank1_linker = _PeerLinker([("node-0", "lock-0", peer_future)])

        def poll_consensus_publications():
            pub_done = min(
                rank0_linker._completed_publications(),
                rank1_linker._completed_publications(),
            )
            rank0_linker._finish_publications(pub_done)
            rank1_linker._finish_publications(pub_done)

        scheduler.tree_cache = SimpleNamespace(linker=rank0_linker)
        scheduler.maybe_sleep_on_idle = Mock(side_effect=lambda: clk.set_s(3.0))

        published = []
        scheduler.publish_load_snapshot = Mock(
            side_effect=lambda force: SimpleNamespace(
                busy_us=scheduler._get_total_prefill_busy_us(),
                clock_open=scheduler.prefill_busy_clock.is_open_or_paused,
            )
        )
        scheduler.load_publisher = SimpleNamespace(
            publish_load_stat=Mock(
                side_effect=lambda provider, force, snapshot: published.append(
                    (snapshot.busy_us, snapshot.clock_open)
                )
            )
        )

        sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Success),
            clear=Mock(),
            get_transfer_metric=Mock(return_value=None),
        )
        req = self._make_pd_req("pub_tail", sender)
        req.pending_bootstrap = False
        move([req], scheduler.disagg_prefill_transfer_queue)

        refresh_s = scheduler_module.LOAD_STALL_REFRESH_S
        with (
            self._patch_clock(clk),
            patch("torch.distributed.get_world_size", return_value=1),
        ):
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()

            # At 1.0s, PD_SENDING drains; rank 0 has future=None while rank 1 is pending.
            clk.set_s(1.0)
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(len(scheduler.disagg_prefill_transfer_queue), 0)
            self.assertTrue(scheduler.is_fully_idle())
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)

            # Consensus MIN(1, 0) == 0 -> pending_publications stays non-empty on rank 0;
            # on_idle() does NOT enter maybe_sleep_on_idle() and publishes stall updates.
            poll_consensus_publications()
            self.assertEqual(len(rank0_linker.pending_publications), 1)
            scheduler.on_idle()
            clk.set_s(1.0 + refresh_s * 0.25)
            poll_consensus_publications()
            scheduler.on_idle()
            second_ts = 1.0 + refresh_s + 0.05
            clk.set_s(second_ts)
            poll_consensus_publications()
            scheduler.on_idle()
            scheduler.maybe_sleep_on_idle.assert_not_called()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)

            # Part 2: Peer completes and consensus drains *during* on_idle()
            # housekeeping (after on_idle's initial _sync_pd_prefill_busy_clock
            # saw pending_publications non-empty), followed by a 1.0s sleep
            # [2.0s -> 3.0s] inside maybe_sleep_on_idle().
            clk.set_s(2.0)
            peer_future.set_result(None)
            scheduler.kv_events_publisher = SimpleNamespace(
                publish_kv_events=Mock(side_effect=poll_consensus_publications)
            )
            scheduler.on_idle()
            scheduler.maybe_sleep_on_idle.assert_called_once_with()
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
            # Zero microseconds of the [2.0s -> 3.0s] idle sleep were charged!
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

            clk.set_s(5.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

        expected_second_us = int(round(second_ts * 1e6))
        self.assertEqual(
            published,
            [
                (1_000_000, True),
                (expected_second_us, True),
                (2_000_000, False),
            ],
        )

    def test_ingest_requests_without_disaggregation_mode_attr_relays_unified_stage(
        self,
    ):
        """Lightweight stage doubles (such as Stage(SchedulerPPMixin) in
        test_unified_stage_capacity_multiprocess) borrow Scheduler.ingest_requests
        without defining disaggregation_mode; intake must treat them as unified
        and return received requests without raising AttributeError."""
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin

        dispatched = []

        class _UnifiedStage(SchedulerPPMixin):
            ingest_requests = Scheduler.ingest_requests

            def __init__(self):
                self.uocr_runtime = None
                self.recv_skipper = None
                self.pause_state = SimpleNamespace(
                    holds_inputs=lambda: False,
                    take_inputs=lambda reqs, stop_at_pause: list(reqs),
                )
                self.request_receiver = SimpleNamespace(
                    recv_requests=lambda local_reqs: [("r0", 16)]
                )
                self.metrics_reporter = SimpleNamespace(
                    record_scheduler_active=lambda start: None
                )

            def _poll_timeout_aborts(self):
                return []

            def process_input_requests(self, reqs):
                dispatched.extend(reqs)

        stage = _UnifiedStage()
        self.assertFalse(hasattr(stage, "disaggregation_mode"))
        self.assertEqual(stage.ingest_requests(), [("r0", 16)])
        self.assertEqual(dispatched, [("r0", 16)])

    def test_pd_prefill_flush_cache_fences_open_publication_before_empty_cache_and_blocks_backdating(
        self,
    ):
        """When a peer publication is the sole remaining work, is_fully_idle()
        permits flush_cache(): tree_cache.reset() retires the publication, and
        neither pool/allocator cleanup (current_platform.empty_cache()) nor a
        subsequent request in the same ingest_requests() batch may charge the
        flush cleanup duration."""
        from array import array
        from collections import deque

        from sglang.srt.managers.io_struct import FlushCacheReqInput
        from sglang.srt.managers.scheduler_components.flush_wrapper import (
            SchedulerFlushWrapper,
        )

        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_unified_cache_external_linker = True
        pending_publications = deque([("node-0", "lock-0", None)])
        scheduler.tree_cache = SimpleNamespace(
            linker=SimpleNamespace(
                prefetches={},
                pending_offloads=[],
                pending_publications=pending_publications,
                supports_ingress_batching=False,
            ),
            reset=Mock(side_effect=pending_publications.clear),
        )
        scheduler.req_to_token_pool = SimpleNamespace(
            clear=Mock(), reset_aux_cache_allocator=Mock()
        )
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(clear=Mock())
        scheduler.grammar_manager.clear = Mock()
        scheduler.metrics_reporter.reset_metrics = Mock()
        scheduler.metrics_reporter.is_stats_logging_rank = False
        scheduler.draft_worker = None
        scheduler.session_controller = SimpleNamespace(
            maybe_reap=Mock(), on_cache_reset=Mock()
        )
        scheduler._flush_linker_ingress_batch = Mock()
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        scheduler.external_corpus_manager = None
        scheduler.send_control_output = Mock()
        scheduler.flush_wrapper = SchedulerFlushWrapper(
            flush_cache=scheduler.flush_cache,
            is_fully_idle=scheduler.is_fully_idle,
            send_output=scheduler.send_control_output,
        )

        flush_req = FlushCacheReqInput()
        raw_req = TokenizedGenerateReqInput(
            rid="post_flush_gram",
            input_text="",
            input_ids=array("q", [1, 2, 3]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        gram_req = _Request(
            rid="post_flush_gram", owner_list=None, finished=Mock(return_value=False)
        )

        def dispatch_one(recv_req):
            if recv_req is flush_req:
                out = scheduler.flush_wrapper.handle(recv_req)
                self.assertTrue(out.success)
            elif recv_req is raw_req:
                move([gram_req], scheduler.grammar_manager.grammar_queue)

        scheduler._process_input_request = dispatch_one

        with (
            self._patch_clock(clk),
            patch.object(
                scheduler_module.current_platform,
                "empty_cache",
                side_effect=lambda: clk.set_s(3.5),
            ),
            patch.object(scheduler_module, "clear_mm_embedding_cache", Mock()),
        ):
            # [0.0s -> 1.0s]: pending publication counts 1.0s of prefill busy time.
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()

            # At 1.0s, [flush_req, raw_req] arrives in one batch; empty_cache()
            # takes 2.5s ([1.0s -> 3.5s]) and raw_req enters GRAMMAR at 3.5s.
            clk.set_s(1.0)
            scheduler.request_receiver.recv_requests = Mock(
                return_value=[flush_req, raw_req]
            )
            scheduler.ingest_requests()
            self.assertEqual(len(pending_publications), 0)
            self.assertEqual(list(scheduler.grammar_manager.grammar_queue), [gram_req])
            # Zero microseconds of [1.0s -> 3.5s] flush/empty_cache cleanup charged!
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_000_000)

            clk.set_s(4.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_500_000)

    def test_pd_prefill_flexkv_inflight_store_counts_from_transfer_retirement_until_ack(
        self,
    ):
        """With --enable-flexkv, retiring the final PD_SENDING request can
        launch an async FlexKV store holding a radix-node lock in
        _inflight_store_nodes: PrefillBusyClock must stay open and on_idle()
        must poll on the stall cadence until check_hicache_events() acknowledges
        the store."""
        import threading

        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

        flexkv_stubs = {}
        for mod_name in (
            "flexkv",
            "flexkv.common",
            "flexkv.common.request",
            "flexkv.common.storage",
            "flexkv.integration",
            "flexkv.integration.config",
            "flexkv.kvmanager",
            "flexkv.server",
            "flexkv.server.client",
            "flexkv.transfer",
            "flexkv.transfer.layerwise",
            "flexkv.transfer_manager",
        ):
            m = ModuleType(mod_name)
            m.__path__ = []
            flexkv_stubs[mod_name] = m
        flexkv_stubs["flexkv.common.request"].KVResponseStatus = object
        flexkv_stubs["flexkv.common.storage"].KVCacheLayout = object
        flexkv_stubs["flexkv.common.storage"].KVCacheLayoutType = object
        flexkv_stubs["flexkv.integration.config"].FlexKVConfig = object
        flexkv_stubs["flexkv.kvmanager"].KVManager = object
        flexkv_stubs["flexkv.server.client"].KVTPClient = object
        flexkv_stubs[
            "flexkv.transfer.layerwise"
        ].build_layerwise_eventfd_socket_path = Mock()
        flexkv_stubs["flexkv.transfer_manager"].TransferManagerOnRemote = object

        with patch.dict(sys.modules, flexkv_stubs):
            for stale in (
                "sglang.srt.mem_cache.storage.flexkv.flexkv_connector",
                "sglang.srt.mem_cache.storage.flexkv.flexkv_radix_cache",
            ):
                sys.modules.pop(stale, None)
            from sglang.srt.mem_cache.storage.flexkv.flexkv_radix_cache import (
                FlexKVRadixCache,
            )

        enter_scope(self, get_memory().override(enable_flexkv=True))
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()

        handle = CacheRequestHandle("flexkv_tail", 0)
        source_node = SimpleNamespace(id="src-node")
        completed_stores = []

        class _TestFlexKV(FlexKVRadixCache):
            def __init__(self):
                self._inflight_store_nodes = {}
                self._node_lock = threading.Lock()
                self.dec_lock_ref = Mock()
                self.flexkv_connector = SimpleNamespace(
                    check_completed_stores=lambda: list(completed_stores),
                    drain_launched_loads=Mock(),
                )

        cache = _TestFlexKV()
        scheduler.tree_cache = cache
        scheduler._process_hicache_events = Scheduler._process_hicache_events.__get__(
            scheduler
        )
        scheduler.maybe_sleep_on_idle = Mock()

        published = []
        scheduler.publish_load_snapshot = Mock(
            side_effect=lambda force: SimpleNamespace(
                busy_us=scheduler._get_total_prefill_busy_us(),
                clock_open=scheduler.prefill_busy_clock.is_open_or_paused,
            )
        )
        scheduler.load_publisher = SimpleNamespace(
            publish_load_stat=Mock(
                side_effect=lambda provider, force, snapshot: published.append(
                    (snapshot.busy_us, snapshot.clock_open)
                )
            )
        )

        sender = SimpleNamespace(
            poll=Mock(return_value=KVPoll.Success),
            clear=Mock(),
            get_transfer_metric=Mock(return_value=None),
        )
        req = self._make_pd_req("flexkv_tail", sender)
        req.pending_bootstrap = False

        orig_release = scheduler.request_retirer.release

        def release_with_flexkv_store(r, **kwargs):
            orig_release(r, **kwargs)
            # Simulate FlexKVRadixCache.checkpoint registering an async store.
            with cache._node_lock:
                cache._inflight_store_nodes[handle] = source_node

        scheduler.request_retirer.release = release_with_flexkv_store
        move([req], scheduler.disagg_prefill_transfer_queue)

        refresh_s = scheduler_module.LOAD_STALL_REFRESH_S
        with (
            self._patch_clock(clk),
            patch("torch.distributed.get_world_size", return_value=1),
        ):
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()

            # At 1.0s, PD_SENDING drains and launches the async FlexKV store.
            clk.set_s(1.0)
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(len(scheduler.disagg_prefill_transfer_queue), 0)
            self.assertTrue(cache.has_pending_cache_operations())
            self.assertTrue(scheduler.is_fully_idle())
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)

            # Across [1.0s -> second_ts], on_idle() keeps the clock open and polls!
            scheduler._process_hicache_events()
            scheduler.on_idle()
            clk.set_s(1.0 + refresh_s * 0.25)
            scheduler._process_hicache_events()
            scheduler.on_idle()
            second_ts = 1.0 + refresh_s + 0.05
            clk.set_s(second_ts)
            scheduler._process_hicache_events()
            scheduler.on_idle()
            scheduler.maybe_sleep_on_idle.assert_not_called()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)

            # At 2.2s, the FlexKV store completes and check_hicache_events() drains it.
            clk.set_s(2.2)
            completed_stores.append(handle)
            scheduler._process_hicache_events()
            self.assertFalse(cache.has_pending_cache_operations())
            cache.dec_lock_ref.assert_called_once_with(source_node)
            scheduler.on_idle()
            scheduler.maybe_sleep_on_idle.assert_called_once_with()
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)

            clk.set_s(5.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_200_000)

            # Unified engine with radix_cache_backend="flexkv" and enable_flexkv=False
            # must NOT trigger check_hicache_events() in _process_hicache_events().
            unified = SimpleNamespace(
                disaggregation_mode=DisaggregationMode.NULL,
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=False,
                enable_lmcache=False,
                enable_hicache_storage=False,
                tree_cache=SimpleNamespace(check_hicache_events=Mock()),
            )
            with get_memory().override(
                enable_flexkv=False, radix_cache_backend="flexkv"
            ):
                Scheduler._process_hicache_events(unified)
            unified.tree_cache.check_hicache_events.assert_not_called()

        expected_second_us = int(round(second_ts * 1e6))
        self.assertEqual(
            published,
            [
                (1_000_000, True),
                (expected_second_us, True),
                (2_200_000, False),
            ],
        )

        # Fallback case (--enable-flexkv with a backend implementing
        # check_hicache_events() but not has_pending_cache_operations):
        # _process_hicache_events() must preserve event draining while idle
        # clock sync skips the missing busy-query capability without error.
        fallback_scheduler = self.make_disagg_prefill_state_scheduler()
        fallback_scheduler.tree_cache = SimpleNamespace(check_hicache_events=Mock())
        fallback_scheduler._process_hicache_events = (
            Scheduler._process_hicache_events.__get__(fallback_scheduler)
        )
        fallback_scheduler.maybe_sleep_on_idle = Mock()
        with self._patch_clock(clk):
            clk.set_s(6.0)
            fallback_scheduler._process_hicache_events()
            fallback_scheduler.tree_cache.check_hicache_events.assert_called_once_with()
            fallback_scheduler.on_idle()
            fallback_scheduler.maybe_sleep_on_idle.assert_called_once_with()
            self.assertEqual(fallback_scheduler._get_total_prefill_busy_us(), 0)

    def test_pd_prefill_same_pass_grammar_then_pause_banks_pre_pause_work(self):
        """When an idle scheduler receives [grammar_req, PauseGenerationReqInput]
        in the same ingest_requests() pass, pre-control clock synchronization
        must open PrefillBusyClock at recv_start_ns before pause_generation
        closes it, banking the real pre-pause interval instead of losing it."""
        from array import array

        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.session_controller = SimpleNamespace(maybe_reap=Mock())
        scheduler._flush_linker_ingress_batch = Mock()
        scheduler.flush_wrapper = SimpleNamespace(check_pending=Mock())
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=Mock())
        scheduler.external_corpus_manager = None

        raw_req = TokenizedGenerateReqInput(
            rid="same_pass_gram",
            input_text="",
            input_ids=array("q", [1, 2, 3]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        gram_req = _Request(
            rid="same_pass_gram", owner_list=None, finished=Mock(return_value=False)
        )
        pause_req = PauseGenerationReqInput(mode="in_place")

        def dispatch_one(recv_req):
            if recv_req is raw_req:
                move([gram_req], scheduler.grammar_manager.grammar_queue)
                # 2.0s of pending grammar work elapses before pause_req runs.
                clk.set_s(2.0)
            elif recv_req is pause_req:
                Scheduler.pause_generation(scheduler, recv_req)

        scheduler._process_input_request = dispatch_one

        with self._patch_clock(clk):
            clk.set_s(0.0)
            scheduler.request_receiver.recv_requests = Mock(
                return_value=[raw_req, pause_req]
            )
            scheduler.ingest_requests()
            self.assertTrue(scheduler.pause_state.paused)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

            # While paused [2.0s -> 10.0s], busy time stays flat at 2_000_000 us.
            clk.set_s(10.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_000_000)

            # Resuming at 10.0s with gram_req still in GRAMMAR counts from 10.0s.
            Scheduler.continue_generation(scheduler, ContinueGenerationReqInput())
            clk.set_s(10.5)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 2_500_000)

    def test_pd_prefill_hicache_queued_backups_keep_busy_clock_open_until_flushed(
        self,
    ):
        """With write-through HiCache queuing backups off the request-finish
        path into tree_cache.queued_backups (#40363), retiring the final
        PD_SENDING request must keep PrefillBusyClock open while queued_backups
        is non-empty until flush_pending_backups drains it."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        scheduler.enable_hierarchical_cache = True
        scheduler.tree_cache = SimpleNamespace(
            queued_backups={"node-1": None},
            ongoing_write_through={},
            ongoing_load_back={},
            _fenced_write_acks=[],
            enable_storage=False,
            transfers_in_flight=lambda: bool(scheduler.tree_cache.queued_backups),
            wait_fenced_writes=Mock(),
        )
        with self._patch_clock(clk):
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)
            self.assertFalse(scheduler.is_fully_idle())

            clk.set_s(1.2)
            scheduler.on_idle()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_200_000)

            # Once queued_backups drains, the clock closes and stops advancing.
            clk.set_s(1.5)
            scheduler.tree_cache.queued_backups.clear()
            scheduler.on_idle()
            self.assertFalse(scheduler.prefill_busy_clock.is_open_or_paused)
            clk.set_s(4.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 1_500_000)

    def test_pd_prefill_dllm_waiting_list_counts_as_busy_work(self):
        """ListKind.DLLM (dllm_manager.waiting_queue) counts as non-bootstrap
        prefill busy work, matching Scheduler.is_fully_idle() (#58734)."""
        clk = _ControllableClock(0)
        scheduler = self.make_disagg_prefill_state_scheduler()
        dllm_queue = IndexedReqList(ListKind.DLLM)
        scheduler.dllm_config = SimpleNamespace()
        scheduler.dllm_manager = SimpleNamespace(waiting_queue=dllm_queue)
        req = _Request(
            rid="dllm_incoming",
            owner_list=None,
            kv=SimpleNamespace(holds_kv=False),
        )
        move([req], dllm_queue)
        with self._patch_clock(clk):
            clk.set_s(0.0)
            scheduler._sync_pd_prefill_busy_clock()
            self.assertTrue(scheduler.prefill_busy_clock.is_open_or_paused)
            clk.set_s(0.8)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 800_000)
            leaving_retirer().release(req)
            scheduler._sync_pd_prefill_busy_clock()
            clk.set_s(3.0)
            self.assertEqual(scheduler._get_total_prefill_busy_us(), 800_000)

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
            leaving_retirer().release(active_req)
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
            leaving_retirer().release(boot_req)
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
        scheduler = self.make_scheduler([])
        get_context().override("test", disaggregation_mode="prefill")
        scheduler.prefill_busy_clock = PrefillBusyClock()
        scheduler.total_prefill_busy_us = 0
        scheduler.total_prefill_uncached_tokens = 0
        scheduler.total_prefill_attention_pairs = 0
        scheduler.total_prefill_steps = 0
        scheduler.decode_moment_totals = [0.0] * 6
        scheduler._prev_step = None
        scheduler._prev_prefill_end_ts = None
        scheduler._sched_idled = False
        scheduler.forward_ct = 0
        scheduler.processed_tokens_counter = 0
        scheduler.gracefully_exit = False
        scheduler.pause_state = PauseState()
        scheduler.kv_release_gate = None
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
        scheduler.inflight_steps = InflightSteps()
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
            num_reserved_reqs=0,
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
        scheduler.request_retirer = leaving_retirer()
        scheduler.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: 8,
            alloc=lambda: 0,
            free=Mock(),
        )
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        # Restore the real Scheduler methods overwritten with Mocks by make_scheduler.
        scheduler.process_input_requests = Scheduler.process_input_requests.__get__(
            scheduler
        )
        scheduler.process_disagg_prefill_transfer_queue = (
            Scheduler.process_disagg_prefill_transfer_queue.__get__(scheduler)
        )
        scheduler.on_idle = Scheduler.on_idle.__get__(scheduler)
        return scheduler

    def _bind_real_bootstrap_queue(self, scheduler):
        class _TestBootstrapQueue(PrefillBootstrapQueue):
            def __init__(self, sched):
                self.scheduler = sched
                self.scheduler_stage_metrics = None
                self.pp_size = 1
                self.pp_rank = 0
                self.num_reserved_reqs = 0
                self._reserved_rids = set()
                existing_q = sched.disagg_prefill_bootstrap_queue.queue
                if type(existing_q) is IndexedReqList and len(existing_q) == 0:
                    self.queue = IndexedReqList(
                        ListKind.PD_BOOTSTRAP,
                        on_leave=self._on_bootstrap_leave,
                        index_by_rid=True,
                    )
                else:
                    self.queue = existing_q
                    self.queue.set_on_leave(self._on_bootstrap_leave)
                self.room_waiters = sched.disagg_prefill_bootstrap_queue.room_waiters
                self.req_to_metadata_buffer_idx_allocator = (
                    sched.req_to_metadata_buffer_idx_allocator
                )
                self.kv_manager = SimpleNamespace(deferred_bootstrap=None)

        bq = _TestBootstrapQueue(scheduler)
        scheduler.disagg_prefill_bootstrap_queue = bq
        return bq

    def _make_pd_req(self, rid: str, sender):
        time_stats = SimpleNamespace(
            set_bootstrap_done_time=Mock(),
            set_prefill_bootstrap_queue_entry_time=Mock(),
            set_wait_queue_entry_time=Mock(),
            set_prefill_kv_transfer_finish_time=Mock(),
            set_completion_time=Mock(),
            compute_and_observe_kv_transfer_metrics=Mock(return_value=None),
        )
        state = {"finished": False}
        return _Request(
            rid=rid,
            owner_list=None,
            priority=None,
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
            finished_len=0,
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
            prefix_lens=[0] if extend_num_tokens is not None else None,
            extend_lens=[extend_num_tokens] if extend_num_tokens is not None else None,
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
            # PD prefill busy time is the busy clock; steps credit tokens and step count.
            self.assertEqual(scheduler.total_prefill_busy_us, 0)
            self.assertEqual(
                scheduler.total_prefill_uncached_tokens,
                len(LAUNCH_TIMESTAMPS) * 1024,
            )
            self.assertEqual(scheduler.total_prefill_steps, len(LAUNCH_TIMESTAMPS))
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
        if (
            batch.forward_mode.is_extend_without_speculative()
            and (batch.prefix_lens is None or batch.extend_lens is None)
            and batch.reqs
        ):
            n = len(batch.reqs)
            toks = batch.extend_num_tokens or 0
            batch.prefix_lens = [0] * n
            batch.extend_lens = [toks // n] * n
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
        scheduler.kv_release_gate = None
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
        scheduler.gc_controller = None
        scheduler.total_prefill_busy_us = 0
        scheduler.total_prefill_uncached_tokens = 0
        scheduler.total_prefill_attention_pairs = 0
        scheduler.total_prefill_steps = 0
        scheduler.decode_moment_totals = [0.0] * 6
        scheduler.running_batch = ScheduleBatch(reqs=[])
        scheduler.last_batch = None
        scheduler.inflight_steps = InflightSteps()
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

            # Sequence D: backdated open(90s) observed at 100s followed immediately
            # by monotonic rollback to 5s banks the observed [90s -> 100s] span.
            clock_d = PrefillBusyClock()
            clk.set_s(100.0)
            clock_d.mark_busy(90 * SECOND_NS)
            clk.set_s(5.0)
            self.assertEqual(clock_d.read_us(), 10_000_000)
            clk.set_s(8.0)
            self.assertEqual(clock_d.read_us(), 13_000_000)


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


class TestDecodeGangMoments(CustomTestCase):
    """DP gather slot 0 adds the gang's batch at its launch cadence on every
    step it launches (its own decode, or the idle batch it runs while the
    others decode), from the third launch in a row that carried a gang batch:
    the cadence times the step one or two launches back. A launch without
    one, or after an idle gap, restarts the run."""

    def test_gang_steps_are_sampled_from_the_third_in_a_row(self):
        scheduler = SimpleNamespace(
            decode_moment_gang_totals=[0.0] * 5,
            _prev_gang_launch=None,
            _gang_decode_run=0,
        )
        # Launches 31,250 us apart: (gang batch, after an idle gap).
        steps = (
            (12, False),
            (12, False),
            (12, False),
            (16, False),
            (None, False),
            (20, False),
            (20, False),
            (24, False),
            (24, True),
        )
        for i, (gang_reqs, after_idle_gap) in enumerate(steps):
            batch = SimpleNamespace(
                forward_iter=i + 1,
                launch_ts=10.0 + i * 0.03125,
                after_idle_gap=after_idle_gap,
                dp_gang_decode_reqs=gang_reqs,
            )
            Scheduler._record_gang_step(scheduler, batch)
        # Launches 3, 4 and 8 (gang batches 12, 16 and 24) are sampled.
        self.assertEqual(
            scheduler.decode_moment_gang_totals,
            [3.0, 52.0, 93_750.0, 976.0, 1_625_000.0],
        )


if __name__ == "__main__":
    unittest.main()
