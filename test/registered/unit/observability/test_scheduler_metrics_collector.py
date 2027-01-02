from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

from sglang.srt.observability.metrics_collector import (
    SchedulerMetricsCollector,
    bucket_decode_reqs,
    bucket_prefill_tokens,
)
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase


class _FakeMetricChild:
    def __init__(self, parent, labels):
        self._parent = parent
        self._labels = labels

    def observe(self, value):
        self._parent.observations.append((self._labels, value))

    def set(self, value):
        self._parent.sets.append((self._labels, value))

    def inc(self, value=1):
        self._parent.incs.append((self._labels, value))


class _FakeMetric:
    def __init__(self, name, documentation="", labelnames=None, **kwargs):
        self.name = name
        self.documentation = documentation
        self.labelnames = list(labelnames or [])
        self.kwargs = kwargs
        self.observations = []
        self.sets = []
        self.incs = []

    def labels(self, **labels):
        return _FakeMetricChild(self, labels)


class _FakeSchedulerMetricsCollector(SchedulerMetricsCollector):
    _counter_cls = _FakeMetric
    _gauge_cls = _FakeMetric
    _histogram_cls = _FakeMetric
    _summary_cls = _FakeMetric


class _FakeGaugeHistogram:
    def __init__(self, name, documentation="", labelnames=None, **kwargs):
        self.name = name
        self.documentation = documentation
        self.labelnames = list(labelnames or [])
        self.kwargs = kwargs
        self.observations = []

    def set_by_current_observations(self, labels, observations):
        self.observations.append((labels, observations))


def _make_collector():
    with patch(
        "sglang.srt.observability.metrics_collector.GaugeHistogram",
        _FakeGaugeHistogram,
    ):
        return _FakeSchedulerMetricsCollector(
            labels={
                "model_name": "test-model",
                "engine_type": "server",
                "tp_rank": 0,
                "pp_rank": 0,
                "moe_ep_rank": 0,
            },
            server_args=_published_server_args(),
        )


def _published_server_args():
    """Install a real config so the collector's runtime-context reads resolve.

    The collector reads several config namespaces (``exec``, ``schedule``, ...)
    through the runtime context rather than off the passed ``server_args``, and
    those bags fail closed until something publishes them.
    """
    override = get_context().override_server_args(
        prefill_delayer_max_delay_passes=200,
        prefill_delayer_forward_passes_buckets=None,
        prefill_delayer_wait_seconds_buckets=None,
    )
    return override.install()


class TestSchedulerMetricsCollector(CustomTestCase):
    def test_prefill_token_buckets(self):
        cases = [
            (-1, "0"),
            (0, "0"),
            (1, "1_1k"),
            (1023, "1_1k"),
            (1024, "1k_4k"),
            (4095, "1k_4k"),
            (4096, "4k_16k"),
            (16383, "4k_16k"),
            (16384, "16k_64k"),
            (65535, "16k_64k"),
            (65536, "64k_plus"),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(bucket_prefill_tokens(value), expected)

    def test_decode_request_buckets(self):
        cases = [
            (-1, "0"),
            (0, "0"),
            (1, "1"),
            (2, "2_4"),
            (4, "2_4"),
            (5, "5_8"),
            (8, "5_8"),
            (9, "9_16"),
            (16, "9_16"),
            (17, "17_32"),
            (32, "17_32"),
            (33, "33_plus"),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(bucket_decode_reqs(value), expected)

    def test_prefill_only_does_not_observe_decode_step_latency(self):
        collector = _make_collector()

        collector.observe_forward_pass_interference(
            duration_seconds=0.123,
            phase="prefill_only",
            prefill_tokens=2048,
            decode_reqs=0,
        )

        self.assertEqual(len(collector.forward_pass_duration_seconds.observations), 1)
        labels, value = collector.forward_pass_duration_seconds.observations[0]
        self.assertEqual(value, 0.123)
        self.assertEqual(labels["phase"], "prefill_only")
        self.assertEqual(labels["prefill_tokens_bucket"], "1k_4k")
        self.assertEqual(labels["decode_reqs_bucket"], "0")
        self.assertEqual(len(collector.decode_step_latency_seconds.observations), 0)

    def test_prefill_only_with_waiting_decodes_observes_prefill_blocking(self):
        collector = _make_collector()

        collector.observe_forward_pass_interference(
            duration_seconds=0.089,
            phase="prefill_only",
            prefill_tokens=3118,
            decode_reqs=0,
            waiting_decode_reqs=4,
        )

        # The forward-pass series still describes the work scheduled.
        labels, _ = collector.forward_pass_duration_seconds.observations[0]
        self.assertEqual(labels["phase"], "prefill_only")
        self.assertEqual(labels["decode_reqs_bucket"], "0")
        # The decode side records the wait.
        self.assertEqual(len(collector.decode_step_latency_seconds.observations), 1)
        labels, value = collector.decode_step_latency_seconds.observations[0]
        self.assertEqual(value, 0.089)
        self.assertEqual(labels["phase"], "prefill_blocking")
        self.assertEqual(labels["co_scheduled_prefill_bucket"], "1k_4k")
        self.assertEqual(labels["decode_reqs_bucket"], "2_4")

    def test_mixed_observes_decode_step_with_prefill_bucket(self):
        collector = _make_collector()

        collector.observe_forward_pass_interference(
            duration_seconds=0.250,
            phase="mixed",
            prefill_tokens=20000,
            decode_reqs=6,
        )

        self.assertEqual(len(collector.forward_pass_duration_seconds.observations), 1)
        self.assertEqual(len(collector.decode_step_latency_seconds.observations), 1)
        labels, value = collector.decode_step_latency_seconds.observations[0]
        self.assertEqual(value, 0.250)
        self.assertEqual(labels["phase"], "mixed")
        self.assertEqual(labels["co_scheduled_prefill_bucket"], "16k_64k")
        self.assertEqual(labels["decode_reqs_bucket"], "5_8")

    def test_schedule_to_result_latency_is_a_separate_series(self):
        collector = _make_collector()

        collector.observe_schedule_to_result_latency(
            duration_seconds=0.400,
            phase="mixed",
            prefill_tokens=20000,
            decode_reqs=6,
        )

        self.assertEqual(
            len(collector.schedule_to_result_latency_seconds.observations), 1
        )
        labels, value = collector.schedule_to_result_latency_seconds.observations[0]
        self.assertEqual(value, 0.400)
        self.assertEqual(labels["phase"], "mixed")
        self.assertEqual(labels["prefill_tokens_bucket"], "16k_64k")
        self.assertEqual(labels["decode_reqs_bucket"], "5_8")
        # The engine-step interval must not leak into the forward-pass series.
        self.assertEqual(len(collector.forward_pass_duration_seconds.observations), 0)
        self.assertEqual(len(collector.decode_step_latency_seconds.observations), 0)

    def test_forward_pass_observation_does_not_touch_schedule_to_result(self):
        collector = _make_collector()

        collector.observe_forward_pass_interference(
            duration_seconds=0.010,
            phase="mixed",
            prefill_tokens=20000,
            decode_reqs=6,
        )

        self.assertEqual(
            len(collector.schedule_to_result_latency_seconds.observations), 0
        )

    def test_decode_only_observes_zero_prefill_bucket(self):
        collector = _make_collector()

        collector.observe_forward_pass_interference(
            duration_seconds=0.010,
            phase="decode_only",
            prefill_tokens=0,
            decode_reqs=1,
        )

        labels, value = collector.decode_step_latency_seconds.observations[0]
        self.assertEqual(value, 0.010)
        self.assertEqual(labels["phase"], "decode_only")
        self.assertEqual(labels["co_scheduled_prefill_bucket"], "0")
        self.assertEqual(labels["decode_reqs_bucket"], "1")


if __name__ == "__main__":
    unittest.main()
