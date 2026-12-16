"""Check the first Prometheus scrape before and after KV pressure."""

import unittest
from functools import partial
from unittest.mock import patch

import prometheus_client

from sglang.srt.arg_groups.fields.schedule import Schedule
from sglang.srt.observability import metrics_collector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCachePressureCounters(CustomTestCase):
    def test_zero_before_first_retraction_and_eviction(self):
        registry = prometheus_client.CollectorRegistry()
        labels = {"model_name": "test", "moe_ep_rank": 1}
        cache_labels = {"cache_type": "radix", "tp_rank": "0"}
        with (
            patch.object(metrics_collector, "get_schedule", return_value=Schedule()),
            patch.multiple(
                prometheus_client,
                **{
                    kind: partial(getattr(prometheus_client, kind), registry=registry)
                    for kind in ("Counter", "Gauge", "Histogram", "Summary")
                },
            ),
        ):
            scheduler = metrics_collector.SchedulerMetricsCollector(
                labels=labels, server_args=None
            )
            cache = metrics_collector.RadixCacheMetricsCollector(labels=cache_labels)

        rank = {key: str(value) for key, value in labels.items()}
        expected = [
            ("sglang:num_retracted_requests_total", rank, 1),
            ("sglang:num_retracted_input_tokens_total", rank, 17),
            ("sglang:num_retracted_output_tokens_total", rank, 3),
            ("sglang:num_retraction_aborted_requests_total", rank, 2),
            ("sglang:evicted_tokens_total", cache_labels, 32),
        ]
        for name, tags, _ in expected:
            self.assertEqual(registry.get_sample_value(name, tags), 0, name)

        scheduler.increment_retracted_reqs(1, 17, 3)
        scheduler.increment_retraction_aborts(2)
        cache.increment_eviction_num_tokens(32)
        for name, tags, value in expected:
            self.assertEqual(registry.get_sample_value(name, tags), value, name)


if __name__ == "__main__":
    unittest.main()
