"""Unit tests for --prefill-long-chunk-seconds (the continuing-chunk cap in
srt/managers/schedule_policy.py) and --prefill-pace-min-forward-seconds
(GraphLaunchPacer in srt/model_executor/runner_backend/cuda_graph_dedup_mixin.py,
armed per forward by Scheduler.run_batch). The CUDA runtime is a fake: these
cases check host-side ordering, not GPU work.
"""

import logging
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import (
    SchedulePolicy,
    modelled_prefill_seconds,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.runner_backend import cuda_graph_dedup_mixin as dedup
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PAGE = 64


def _policy(long_chunk_seconds):
    return SchedulePolicy(
        policy="fcfs",
        tree_cache=RadixCache.create_simulated(),
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
        long_chunk_seconds=long_chunk_seconds,
    )


def _chunked_req(computed):
    req = Req("long", "", array("q", [1] * (computed + 1)), SamplingParams())
    req.prefix_len = computed
    return req


def _continuing_limit(policy, computed, budget):
    return policy.continuing_chunk_limit(
        _chunked_req(computed),
        [],
        budget,
        PAGE,
        processed_tokens=0,
        join_slots=0,
        kv_admits=lambda reqs: True,
    )


class TestLongChunkLimit(CustomTestCase):
    def setUp(self):
        # prepare_server_args reconfigures the root logger.
        root = logging.getLogger()
        saved = (list(root.handlers), root.level)

        def restore():
            root.handlers = saved[0]
            root.setLevel(saved[1])

        self.addCleanup(restore)

    def test_caps_chunks_once_enough_is_computed(self):
        """At 0.1 s and 65536 computed tokens a token costs 8.8e-6 + 1.03e-10 x
        65536 s, so a chunk is 6430 tokens, 6400 page-aligned; below 65536
        computed tokens there is no cap."""
        policy = _policy(0.1)
        self.assertEqual(_continuing_limit(policy, 65536, budget=16384), 6400)
        self.assertIsNone(_continuing_limit(policy, 65535, budget=16384))

    def test_cap_never_drops_below_sixteen_pages(self):
        # 1M computed tokens leave 894 tokens for 0.1 s, under the 16-page floor.
        policy = _policy(0.1)
        self.assertEqual(_continuing_limit(policy, 1_000_000, budget=16384), 16 * PAGE)

    def test_no_cap_when_it_would_not_shorten_the_chunk(self):
        self.assertIsNone(_continuing_limit(_policy(0.1), 65536, budget=6400))
        self.assertIsNone(_continuing_limit(_policy(None), 1_000_000, budget=16384))

    def test_combines_with_the_room_left_for_waiting_requests(self):
        """The tighter of the cap and the limit that keeps room for waiting
        requests wins."""
        policy = _policy(0.1)
        for limit, expected in ((2048, 2048), (8192, 6400), (None, 6400)):
            with self.subTest(limit=limit):
                with patch.object(
                    policy, "_room_for_waiting_limit", return_value=limit
                ):
                    self.assertEqual(
                        _continuing_limit(policy, 65536, budget=16384), expected
                    )

    def test_flags_parse(self):
        server_args = prepare_server_args(
            [
                "--model-path",
                "dummy",
                "--prefill-long-chunk-seconds",
                "0.25",
                "--prefill-pace-min-forward-seconds",
                "0.05",
            ]
        )
        self.assertEqual(server_args.prefill_long_chunk_seconds, 0.25)
        self.assertEqual(server_args.prefill_pace_min_forward_seconds, 0.05)
        server_args = prepare_server_args(["--model-path", "dummy"])
        self.assertIsNone(server_args.prefill_long_chunk_seconds)
        self.assertIsNone(server_args.prefill_pace_min_forward_seconds)


class _FakeCudaRuntime:
    """Graph launches and events on per-stream queues; the fake GPU finishes the
    oldest unfinished launch of every stream each time the host sleeps."""

    NOT_READY = 600
    FAILURE = 700

    def __init__(self):
        self.cudaError_t = SimpleNamespace(
            cudaSuccess=0, cudaErrorNotReady=self.NOT_READY
        )
        self.cudaEventDisableTiming = 2
        self.launches = {}  # stream -> number launched
        self.in_flight_at_launch = {}  # stream -> unfinished launches before each
        self.done = {}  # stream -> number finished
        self.event_at = {}  # event -> (stream, launches before it)
        self.events_created = 0
        self.sleeps = 0
        self.fail_record = False
        self.fail_query = False

    def cudaGraphLaunch(self, graph_exec, stream):
        self.in_flight_at_launch.setdefault(stream, []).append(self.in_flight(stream))
        self.launches[stream] = self.launches.get(stream, 0) + 1
        return (0,)

    def cudaEventCreateWithFlags(self, flags):
        self.events_created += 1
        return (0, self.events_created)

    def cudaEventRecord(self, event, stream):
        if self.fail_record:
            return (self.FAILURE,)
        self.event_at[event] = (stream, self.launches.get(stream, 0))
        return (0,)

    def cudaEventQuery(self, event):
        if self.fail_query:
            return (self.FAILURE,)
        stream, needed = self.event_at[event]
        return (0,) if self.done.get(stream, 0) >= needed else (self.NOT_READY,)

    def sleep(self, _seconds):
        self.sleeps += 1
        for stream, launched in self.launches.items():
            self.done[stream] = min(launched, self.done.get(stream, 0) + 1)

    def in_flight(self, stream):
        return self.launches.get(stream, 0) - self.done.get(stream, 0)


def _check(result):
    if result[0] != 0:
        raise RuntimeError(f"CUDA error {result[0]}")
    return result[1] if len(result) == 2 else None


class TestGraphLaunchPacer(CustomTestCase):
    def setUp(self):
        self.cuda = _FakeCudaRuntime()
        self.pacer = dedup.GraphLaunchPacer()
        self.pacer.enabled = True
        for target, value in (
            ("cuda_rt", self.cuda),
            ("checkCudaErrors", _check),
            ("GRAPH_LAUNCH_PACER", self.pacer),
        ):
            patcher = patch.object(dedup, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(dedup, "time", SimpleNamespace(sleep=self.cuda.sleep))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.registry = dedup.DedupedCudaGraphRegistry()
        group = dedup.GraphExecGroup(graph_exec=11, current_raw_graph=1, uploaded=True)
        self.graph = dedup.DedupedCudaGraph(
            raw_graph=1, original_graph=None, registry=self.registry, group=group
        )

    def _replay(self, stream, times=1):
        for _ in range(times):
            self.registry.replay(self.graph, stream)

    def test_launches_in_flight_stay_bounded_per_stream(self):
        """Each launch past the sixth on a stream waits, before it is issued,
        for the oldest one to finish, and no longer; the events of finished
        launches are reused, so only six per stream are created."""
        max_inflight = self.pacer.max_inflight
        self.assertEqual(max_inflight, 6)
        self._replay(stream=1, times=max_inflight)
        # Another stream has its own window.
        self._replay(stream=2, times=max_inflight)
        self.assertEqual(self.cuda.sleeps, 0)
        self._replay(stream=1, times=2 * max_inflight)
        self.assertEqual(
            self.cuda.in_flight_at_launch[1],
            list(range(max_inflight)) + [max_inflight - 1] * (2 * max_inflight),
        )
        self.assertEqual(self.cuda.events_created, 2 * max_inflight)

    def test_inactive_or_disabled_pacer_leaves_launches_alone(self):
        for enabled, active in ((True, False), (False, True)):
            with self.subTest(enabled=enabled, active=active):
                self.pacer.enabled, self.pacer.active = enabled, active
                self._replay(stream=3, times=20)
                self.assertEqual(self.cuda.launches[3], 20)
                self.cuda.launches[3] = self.cuda.done[3] = 0
                self.assertEqual(self.cuda.events_created, 0)
                self.assertEqual(self.cuda.sleeps, 0)

    def _fail_one_launch(self, failure):
        # Fill the window so the next launch queries its oldest event.
        self._replay(stream=1, times=self.pacer.max_inflight)
        setattr(self.cuda, failure, True)
        created = self.cuda.events_created
        with self.assertLogs(dedup.logger, level=logging.ERROR) as logs:
            self._replay(stream=1)
        (message,) = logs.output
        self.assertIn("pacing failed, disabled", message)
        self.assertFalse(self.pacer.enabled)
        self.assertEqual(self.cuda.launches[1], self.pacer.max_inflight + 1)
        # The failed launch records no event after a failed wait either.
        self.assertEqual(self.cuda.events_created, created)
        # Unpaced from now on: no event work and no waiting.
        sleeps = self.cuda.sleeps
        self._replay(stream=1, times=10)
        self.assertEqual(self.cuda.launches[1], self.pacer.max_inflight + 11)
        self.assertEqual(
            (self.cuda.events_created, self.cuda.sleeps), (created, sleeps)
        )

    def test_a_failed_event_record_disables_pacing_and_still_launches(self):
        self._fail_one_launch("fail_record")

    def test_a_failed_event_query_disables_pacing_and_still_launches(self):
        self._fail_one_launch("fail_query")


class _Stop(Exception):
    pass


class TestSchedulerArmsThePacer(CustomTestCase):
    def setUp(self):
        self.pacer = dedup.GraphLaunchPacer()
        patcher = patch.object(scheduler_module, "GRAPH_LAUNCH_PACER", self.pacer)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.pacer.active = None

    def _publish(self, **fields):
        override = rc.get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    def _run_batch(self, extend_lens, seq_lens):
        """Run Scheduler.run_batch up to its launch hook; returns pacer.active."""

        def launch(batch):
            raise _Stop

        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            _modelled_forward_seconds=Scheduler._modelled_forward_seconds,
            _on_step_launch=launch,
        )
        batch = SimpleNamespace(
            extend_lens=extend_lens,
            seq_lens_cpu=None if seq_lens is None else torch.tensor(seq_lens),
        )
        with self.assertRaises(_Stop):
            Scheduler.run_batch(scheduler, batch)
        return self.pacer.active

    def test_paces_only_forwards_modelled_at_least_the_threshold(self):
        """8192 new tokens after 65536 cached are modelled at about 0.134 s;
        every forward re-arms the pacer, so a short one after it runs unpaced."""
        self._publish(prefill_pace_min_forward_seconds=0.1)
        long = ([8192], [8192 + 65536])
        for short in (
            ([8192], [8192]),
            # A decode batch or inconsistent lengths model as no prefill.
            ([], None),
            ([8192, 8192], [73728]),
        ):
            with self.subTest(short=short):
                self.assertTrue(self._run_batch(*long))
                self.assertFalse(self._run_batch(*short))
        # Every row counts: each of these two alone models under 0.1 s.
        self.assertTrue(self._run_batch([4096, 4096], [69632, 69632]))

    def test_a_forward_modelled_at_exactly_the_threshold_is_paced(self):
        self._publish(
            prefill_pace_min_forward_seconds=modelled_prefill_seconds([8192], [73728])
        )
        self.assertTrue(self._run_batch([8192], [73728]))

    def test_unset_threshold_leaves_the_pacer_alone(self):
        self._publish(prefill_pace_min_forward_seconds=None)
        self.assertIsNone(self._run_batch([8192], [8192 + 65536]))

    def test_policy_init_wires_each_flag(self):
        for long_chunk, pace in ((None, None), (0.1, None), (None, 0.1)):
            with self.subTest(long_chunk=long_chunk, pace=pace):
                self._publish(
                    prefill_long_chunk_seconds=long_chunk,
                    prefill_pace_min_forward_seconds=pace,
                )
                scheduler = SimpleNamespace(
                    schedule_policy="fcfs",
                    tree_cache=RadixCache.create_simulated(),
                    enable_hierarchical_cache=False,
                    enable_priority_scheduling=False,
                    schedule_low_priority_values_first=False,
                    dllm_config=None,
                    chunked_prefill_size=8192,
                    forward_ct=0,
                    waiting_queue=SimpleNamespace(set_on_leave=lambda fn: None),
                )
                Scheduler.init_schedule_policy(scheduler)
                self.assertEqual(self.pacer.enabled, pace is not None)
                self.assertEqual(
                    _continuing_limit(scheduler.policy, 65536, budget=16384),
                    None if long_chunk is None else 6400,
                )


if __name__ == "__main__":
    unittest.main()
