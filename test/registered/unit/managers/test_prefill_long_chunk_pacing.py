"""Unit tests for --prefill-long-chunk-tokens (the continuing-chunk cap in
srt/managers/schedule_policy.py), the prefill cost in token equivalents both
flags use, and --prefill-pace-min-forward-tokens (GraphLaunchPacer in
srt/model_executor/runner_backend/cuda_graph_dedup_mixin.py). The CUDA runtime
is a fake: these cases check host-side ordering, not GPU work.
"""

import logging
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.managers.scheduler_components.prefill_cost import PrefillCost
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.runner_backend import cuda_graph_dedup_mixin as dedup
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PAGE = 64
# A token after 65536 computed ones costs 1 + 1e-5 x 65536 = 1.65536.
COST = PrefillCost(full_context_ratio=1e-5)


def _policy(long_chunk_tokens):
    return SchedulePolicy(
        policy="fcfs",
        tree_cache=RadixCache.create_simulated(),
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
        long_chunk_tokens=long_chunk_tokens,
        prefill_cost=COST,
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
    def test_caps_chunks_once_enough_is_computed(self):
        """10000 token equivalents at 65536 computed tokens are 6040 tokens,
        6016 page-aligned; below 65536 computed tokens there is no cap."""
        policy = _policy(10000)
        self.assertEqual(_continuing_limit(policy, 65536, budget=16384), 6016)
        self.assertIsNone(_continuing_limit(policy, 65535, budget=16384))

    def test_cap_never_drops_below_sixteen_pages(self):
        # 1M computed tokens leave 909 tokens, under the 16-page floor.
        policy = _policy(10000)
        self.assertEqual(_continuing_limit(policy, 1_000_000, budget=16384), 16 * PAGE)

    def test_no_cap_when_it_would_not_shorten_the_chunk(self):
        self.assertIsNone(_continuing_limit(_policy(10000), 65536, budget=6016))
        self.assertIsNone(_continuing_limit(_policy(None), 1_000_000, budget=16384))

    def test_combines_with_the_room_left_for_waiting_requests(self):
        """The tighter of the cap and the limit that keeps room for waiting
        requests wins."""
        policy = _policy(10000)
        for limit, expected in ((2048, 2048), (8192, 6016), (None, 6016)):
            with self.subTest(limit=limit):
                with patch.object(
                    policy, "_room_for_waiting_limit", return_value=limit
                ):
                    self.assertEqual(
                        _continuing_limit(policy, 65536, budget=16384), expected
                    )


def _model_config(
    *, layers=4, window_layers=(), window=None, heads=4, mlp=None, **hf_fields
):
    return SimpleNamespace(
        hf_text_config=SimpleNamespace(**hf_fields),
        hidden_size=64,
        num_attention_heads=heads,
        get_total_num_kv_heads=lambda: 2,
        head_dim=16,
        v_head_dim=16,
        num_hidden_layers=layers,
        num_attention_layers=layers,
        swa_attention_layer_ids=list(window_layers) or None,
        sliding_window_size=window,
    )


class TestPrefillCost(CustomTestCase):
    def test_experts_count_only_where_a_token_runs(self):
        """Two active experts of width 64 cost what a dense MLP of width 128
        does, however many experts the model holds."""
        dense = PrefillCost.from_model_config(_model_config(intermediate_size=128))
        moe = PrefillCost.from_model_config(
            _model_config(
                intermediate_size=4096,
                num_experts_per_tok=2,
                moe_intermediate_size=64,
                num_local_experts=256,
            )
        )
        self.assertGreater(dense.full_context_ratio, 0)
        self.assertEqual(moe, dense)

    def test_sliding_window_layers_stop_growing_at_the_window(self):
        full = PrefillCost.from_model_config(_model_config(intermediate_size=128))
        half = PrefillCost.from_model_config(
            _model_config(intermediate_size=128, window_layers=(1, 3), window=1000)
        )
        self.assertAlmostEqual(half.full_context_ratio, full.full_context_ratio / 2)
        self.assertAlmostEqual(half.window_context_ratio, full.full_context_ratio / 2)
        self.assertAlmostEqual(half.token(1000), full.token(1000))
        self.assertAlmostEqual(
            half.token(5000) - half.token(1000),
            (full.token(5000) - full.token(1000)) / 2,
        )

    def test_without_attention_a_forward_costs_its_new_tokens(self):
        cost = PrefillCost.from_model_config(
            _model_config(heads=0, intermediate_size=128)
        )
        self.assertEqual(cost, PrefillCost())
        self.assertEqual(cost.forward([3, 5], [10_000, 20]), 8)

    def test_a_forward_charges_each_row_at_its_sequence_length(self):
        cost = PrefillCost(
            full_context_ratio=1e-3, window_context_ratio=1e-2, sliding_window=100
        )
        # 10 x (1 + 1 + 1) + 4 x (1 + 0.05 + 0.5)
        self.assertAlmostEqual(cost.forward([10, 4], [1000, 50]), 36.2)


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
        for target, value in (("cuda_rt", self.cuda), ("checkCudaErrors", _check)):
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

    def _replay(self, stream, times=1, paced=True):
        for _ in range(times):
            self.graph.replay(stream, pacer=self.pacer if paced else None)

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

    def test_unpaced_launches_are_left_alone(self):
        self._replay(stream=3, times=20, paced=False)
        self.assertEqual(self.cuda.launches[3], 20)
        self.assertEqual((self.cuda.events_created, self.cuda.sleeps), (0, 0))

    def _fail_one_launch(self, failure):
        # Fill the window so the next launch queries its oldest event.
        self._replay(stream=1, times=self.pacer.max_inflight)
        setattr(self.cuda, failure, True)
        created = self.cuda.events_created
        with self.assertLogs(dedup.logger, level=logging.ERROR) as logs:
            self._replay(stream=1)
        (message,) = logs.output
        self.assertIn("pacing failed, disabled", message)
        self.assertTrue(self.pacer.failed)
        self.assertEqual(self.cuda.launches[1], self.pacer.max_inflight + 1)
        # The failed launch records no event after a failed wait either.
        self.assertEqual(self.cuda.events_created, created)

    def test_a_failed_event_record_disables_pacing_and_still_launches(self):
        self._fail_one_launch("fail_record")

    def test_a_failed_event_query_disables_pacing_and_still_launches(self):
        self._fail_one_launch("fail_query")


def _forward(extend_lens, seq_lens, extend=True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: extend),
        extend_seq_lens_cpu=extend_lens,
        seq_lens_cpu=None if seq_lens is None else torch.tensor(seq_lens),
    )


class TestPrefillLaunchPacing(CustomTestCase):
    def setUp(self):
        self.pacing = dedup.PrefillLaunchPacing(
            min_forward_tokens=10000, prefill_cost=COST, pacer=dedup.GraphLaunchPacer()
        )

    def test_paces_only_forwards_of_at_least_the_threshold(self):
        """8192 new tokens after 65536 cached cost 8192 x 1.73728 = 14232 token
        equivalents; the same tokens with no context cost 8192."""
        long = self.pacing.pacer_for(_forward([8192], [8192 + 65536]))
        self.assertIs(long, self.pacing.pacer)
        for short in (
            _forward([8192], [8192]),
            # A decode forward, or one without CPU lengths, is not prefill.
            _forward([8192], [73728], extend=False),
            _forward(None, None),
        ):
            with self.subTest(short=short):
                self.assertIsNone(self.pacing.pacer_for(short))
        # Every row counts: each of these two alone is under the threshold.
        self.assertIsNotNone(
            self.pacing.pacer_for(_forward([4096, 4096], [69632, 69632]))
        )

    def test_a_forward_at_exactly_the_threshold_is_paced(self):
        pacing = dedup.PrefillLaunchPacing(
            min_forward_tokens=int(COST.forward([8000], [100000])),
            prefill_cost=COST,
            pacer=dedup.GraphLaunchPacer(),
        )
        self.assertIsNotNone(pacing.pacer_for(_forward([8000], [100000])))

    def test_a_failed_pacer_paces_nothing_more(self):
        self.pacing.pacer.failed = True
        self.assertIsNone(self.pacing.pacer_for(_forward([8192], [73728])))


class _Segment:
    def __init__(self):
        self.calls = []

    def replay(self, **kwargs):
        self.calls.append(kwargs)


class TestBreakableGraphHandsThePacerToItsSegments(CustomTestCase):
    def setUp(self):
        device = SimpleNamespace(current_stream=lambda: None)
        patcher = patch.object(bcg, "get_device_module", lambda: device)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _replay(self, deduped, pacer):
        graph = bcg.BreakableCUDAGraph(deduped_cuda_graph=deduped)
        graph._segments = [_Segment(), _Segment()]
        graph.replay(pacer=pacer)
        return [seg.calls for seg in graph._segments]

    def test_only_deduplicated_segments_are_paced(self):
        pacer = dedup.GraphLaunchPacer()
        self.assertEqual(
            self._replay(deduped=object(), pacer=pacer), [[{"pacer": pacer}]] * 2
        )
        # Plain torch graphs take no pacer.
        self.assertEqual(self._replay(deduped=None, pacer=pacer), [[{}]] * 2)
        self.assertEqual(self._replay(deduped=object(), pacer=None), [[{}]] * 2)


if __name__ == "__main__":
    unittest.main()
