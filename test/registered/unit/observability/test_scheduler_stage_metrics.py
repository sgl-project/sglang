import unittest
from unittest.mock import Mock, patch

from sglang.srt.observability.engine_breakdown import (
    BREAKDOWN_CATEGORIES,
    BREAKDOWN_OTHER,
    BREAKDOWN_RESUME,
    BREAKDOWN_WRAPUP,
    EngineBreakdownClock,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    FORWARD_OVERLAP_FULL,
    FORWARD_OVERLAP_NONE,
    FORWARD_OVERLAP_PARTIAL,
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_PROCESS_QUEUE,
    SCHEDULER_STAGE_RUN_BATCH,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.utils.device_timer import DeviceTimer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerStageMetricsRecorder(CustomTestCase):
    def test_nested_stages_are_exclusive(self):
        # Each exclusive span uses its own endpoints, including the resumed parent.
        active = iter([False, False, True, True, False, False])
        recorder = SchedulerStageMetricsRecorder(
            enabled=True, query_forward_active=lambda: next(active)
        )
        recorder.start(wall_ns=0)

        with patch(
            "sglang.srt.observability.scheduler_stage_metrics.time.monotonic_ns",
            side_effect=[10, 30, 50, 80],
        ):
            outer = recorder.enter(SCHEDULER_STAGE_GET_NEXT_BATCH)
            inner = recorder.enter(SCHEDULER_STAGE_PROCESS_QUEUE)
            recorder.exit(inner)
            recorder.exit(outer)

        wall_ns = recorder.drain(wall_ns=100)

        self.assertEqual(
            wall_ns,
            {
                ("other", FORWARD_OVERLAP_NONE): 30,
                ("get_next_batch_to_run", FORWARD_OVERLAP_PARTIAL): 50,
                ("process_queue", FORWARD_OVERLAP_FULL): 20,
            },
        )
        self.assertEqual(sum(wall_ns.values()), 100)

    def test_backwards_clock_span_is_dropped(self):
        """A monotonic clock reset after restore must not drain negative wall time."""
        recorder = SchedulerStageMetricsRecorder(enabled=True)
        recorder.start(wall_ns=0)

        with patch(
            "sglang.srt.observability.scheduler_stage_metrics.time.monotonic_ns",
            side_effect=[100, 10],
        ):
            previous_stage = recorder.enter(SCHEDULER_STAGE_RUN_BATCH)
            recorder.exit(previous_stage)

        self.assertEqual(
            recorder.drain(wall_ns=30), {("other", FORWARD_OVERLAP_NONE): 120}
        )

    def test_decorator_restores_stage_after_exception(self):
        recorder = SchedulerStageMetricsRecorder(enabled=True)
        recorder.start(wall_ns=0)

        class SchedulerLike:
            scheduler_stage_metrics = recorder

            @scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
            def fail(self):
                raise RuntimeError("boom")

        with (
            patch(
                "sglang.srt.observability.scheduler_stage_metrics.time.monotonic_ns",
                side_effect=[10, 40],
            ),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            SchedulerLike().fail()

        wall_ns = recorder.drain(wall_ns=50)
        self.assertEqual(
            wall_ns,
            {
                ("other", FORWARD_OVERLAP_NONE): 20,
                ("run_batch", FORWARD_OVERLAP_NONE): 30,
            },
        )

    def test_nested_same_stage_does_not_double_count(self):
        recorder = SchedulerStageMetricsRecorder(enabled=True)
        recorder.start(wall_ns=0)

        with patch(
            "sglang.srt.observability.scheduler_stage_metrics.time.monotonic_ns",
            side_effect=[10, 40],
        ):
            with recorder.record(SCHEDULER_STAGE_RUN_BATCH):
                with recorder.record(SCHEDULER_STAGE_RUN_BATCH):
                    pass

        wall_ns = recorder.drain(wall_ns=50)
        self.assertEqual(
            wall_ns,
            {
                ("other", FORWARD_OVERLAP_NONE): 20,
                ("run_batch", FORWARD_OVERLAP_NONE): 30,
            },
        )

    def test_forward_query_distinguishes_queued_active_and_completed_intervals(self):
        samples = []
        timer = DeviceTimer(lambda **sample: samples.append(sample))
        start, end, next_start, next_end = (
            Mock(query=Mock(return_value=False)) for _ in range(4)
        )
        start.elapsed_time.return_value = 2.0
        next_start.elapsed_time.return_value = 3.0
        with patch(
            "sglang.srt.utils.device_timer.torch.get_device_module"
        ) as get_device_module:
            get_device_module.return_value.Event.side_effect = [
                start,
                end,
                next_start,
                next_end,
            ]
            self.assertFalse(timer.is_active())
            with timer.wrap(metadata={"category": "extend"}):
                self.assertFalse(timer.is_active())  # Queued, not started.
                start.query.return_value = True
                self.assertTrue(timer.is_active())  # End not recorded yet.
            self.assertEqual(samples, [])

            with timer.wrap(metadata={"category": "decode"}):
                # A later queued forward must not hide the earlier active one.
                self.assertTrue(timer.is_active())
                end.query.return_value = True
                self.assertFalse(timer.is_active())
                next_start.query.return_value = True
                self.assertTrue(timer.is_active())
            self.assertEqual(samples, [{"category": "extend", "t": 0.002}])
            next_end.query.return_value = True
            self.assertFalse(timer.is_active())
            timer._report()
            timer._report()
        self.assertEqual(
            samples,
            [
                {"category": "extend", "t": 0.002},
                {"category": "decode", "t": 0.003},
            ],
        )


def _breakdown(**seconds):
    """Settled breakdown by category, zero for the categories not given."""
    return {category: seconds.get(category, 0) for category in BREAKDOWN_CATEGORIES}


class TestEngineBreakdownClock(CustomTestCase):
    def test_forward_takes_the_host_time_it_covers(self):
        clock = EngineBreakdownClock(now_ns=0, is_idle=False)
        clock.mark(BREAKDOWN_RESUME, 0)
        clock.mark(BREAKDOWN_OTHER, 30)
        clock.place_forward(record_ns=35, duration_ns=50)
        clock.mark(BREAKDOWN_WRAPUP, 100)

        settled = clock.drain(now_ns=120, pending_record_ns=None)

        self.assertEqual(
            settled,
            _breakdown(
                resume_from_idle=30, other=20, forward=50, wrapup_before_idle=20
            ),
        )

    def test_idle_follows_the_latch_and_resumes_the_marked_category(self):
        clock = EngineBreakdownClock(now_ns=0, is_idle=True)
        clock.mark(BREAKDOWN_RESUME, 5)
        clock.set_idle(False, 20)
        clock.mark(BREAKDOWN_WRAPUP, 30)
        clock.set_idle(True, 40)

        settled = clock.drain(now_ns=60, pending_record_ns=None)

        self.assertEqual(
            settled, _breakdown(idle=40, resume_from_idle=10, wrapup_before_idle=10)
        )

    def test_idle_from_an_earlier_event_takes_the_later_marks_time(self):
        clock = EngineBreakdownClock(now_ns=0, is_idle=False)
        clock.mark(BREAKDOWN_OTHER, 10)
        clock.mark(BREAKDOWN_WRAPUP, 20)
        clock.mark(BREAKDOWN_RESUME, 25)
        # The latch can start idle at an earlier event, such as the last forward's end.
        clock.set_idle(True, 15)

        settled = clock.drain(now_ns=30, pending_record_ns=None)

        self.assertEqual(settled, _breakdown(wrapup_before_idle=10, other=5, idle=15))

    def test_a_late_mark_takes_effect_from_the_last_change(self):
        clock = EngineBreakdownClock(now_ns=0, is_idle=False)
        clock.mark(BREAKDOWN_OTHER, 30)
        clock.mark(BREAKDOWN_RESUME, 20)
        self.assertEqual(
            clock.drain(now_ns=50, pending_record_ns=None),
            _breakdown(wrapup_before_idle=30, resume_from_idle=20),
        )
        # Settled time keeps its category.
        clock.mark(BREAKDOWN_OTHER, 40)
        self.assertEqual(
            clock.drain(now_ns=60, pending_record_ns=None), _breakdown(other=10)
        )

    def test_settling_waits_for_unplaced_forwards(self):
        clock = EngineBreakdownClock(now_ns=0, is_idle=False)
        clock.mark(BREAKDOWN_OTHER, 0)
        # A forward recorded at 20 may still cover anything after it.
        self.assertEqual(
            clock.drain(now_ns=50, pending_record_ns=20), _breakdown(other=20)
        )
        clock.place_forward(record_ns=20, duration_ns=40)
        self.assertEqual(
            clock.drain(now_ns=80, pending_record_ns=None),
            _breakdown(other=20, forward=40),
        )

    def test_forwards_start_at_their_record_or_after_the_previous_forward(self):
        clock = EngineBreakdownClock(now_ns=0, is_idle=False)
        clock.mark(BREAKDOWN_OTHER, 0)
        # Placed at [10, 30), [30, 50) and [60, 70).
        clock.place_forward(record_ns=10, duration_ns=20)
        clock.place_forward(record_ns=15, duration_ns=20)
        clock.place_forward(record_ns=60, duration_ns=10)
        clock.mark(BREAKDOWN_WRAPUP, 40)

        settled = clock.drain(now_ns=80, pending_record_ns=None)

        self.assertEqual(
            settled, _breakdown(forward=50, other=10, wrapup_before_idle=20)
        )

    def test_a_restart_keeps_the_marked_category(self):
        clock = EngineBreakdownClock(now_ns=100, is_idle=False)
        clock.mark(BREAKDOWN_RESUME, 110)
        # A restore moved the monotonic clock back to 5.
        clock.restart(5, is_idle=False)

        settled = clock.drain(now_ns=10, pending_record_ns=None)

        self.assertEqual(settled, _breakdown(resume_from_idle=5))

    def test_drain_keeps_only_unsettled_state(self):
        clock = EngineBreakdownClock(0, is_idle=False)
        for at_ns in range(10, 100, 10):
            clock.mark(BREAKDOWN_RESUME if at_ns % 20 else BREAKDOWN_WRAPUP, at_ns)
        clock.place_forward(20, 30)
        clock.drain(95, None)
        # Only the segment open at the settle point remains.
        self.assertEqual(len(clock._segments), 1)
        self.assertEqual(len(clock._forwards), 0)


class TestDeviceTimerHostTimes(CustomTestCase):
    def test_intervals_carry_their_record_time(self):
        events = []
        # Recording an event takes host time.
        now = [100]

        class _Event:
            def __init__(self, enable_timing=False):
                self.done = False
                events.append(self)

            def record(self, stream=None):
                now[0] += 50

            def query(self):
                return self.done

            def elapsed_time(self, end):
                return 2.0

        reported = []
        timer = DeviceTimer(
            interval_listener=lambda interval, elapsed: reported.append(
                (interval.record_ns, elapsed)
            )
        )
        device = Mock(Event=_Event)
        with (
            patch(
                "sglang.srt.utils.device_timer.torch.get_device_module",
                return_value=device,
            ),
            patch(
                "sglang.srt.utils.device_timer.time.monotonic_ns",
                side_effect=lambda: now[0],
            ),
        ):
            with timer.wrap(metadata={}):
                pass
            self.assertEqual(timer.oldest_pending_record_ns(), 100)
            events[1].done = True
            timer._report()

        self.assertEqual(reported, [(100, 0.002)])
        self.assertIsNone(timer.oldest_pending_record_ns())


if __name__ == "__main__":
    unittest.main()
