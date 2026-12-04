"""Unit tests for per-position speculative acceptance rate metrics."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import math
import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import prometheus_client
import torch
from prometheus_client import generate_latest
from prometheus_client.parser import text_string_to_metric_families

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.observability.metrics_collector import (
    SchedulerMetricsCollector,
    SchedulerStats,
)
from sglang.test.test_utils import CustomTestCase


def _make_collector(registry, labels=None):
    with (
        mock.patch("sglang.srt.observability.metrics_collector.GaugeHistogram"),
        mock.patch(
            "sglang.srt.observability.metrics_collector.get_schedule",
            return_value=SimpleNamespace(
                prefill_delayer_max_delay_passes=10,
                prefill_delayer_forward_passes_buckets=None,
                prefill_delayer_wait_seconds_buckets=None,
            ),
        ),
        mock.patch(
            "prometheus_client.Gauge",
            partial(prometheus_client.Gauge, registry=registry),
        ),
        mock.patch(
            "prometheus_client.Counter",
            partial(prometheus_client.Counter, registry=registry),
        ),
        mock.patch(
            "prometheus_client.Histogram",
            partial(prometheus_client.Histogram, registry=registry),
        ),
    ):
        return SchedulerMetricsCollector(
            labels=labels or {"model_name": "test", "moe_ep_rank": 1},
            server_args=None,
        )


def _make_reporter(collector, *, decode_log_interval=1, metrics_enabled=True):
    reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
    reporter.enable_metrics = metrics_enabled
    reporter.current_scheduler_metrics_enabled = metrics_enabled
    reporter.is_stats_logging_rank = False
    reporter.enable_mfu_metrics = False
    reporter.scheduler_status_logger = None
    reporter.metrics_collector = collector
    reporter.stats = SchedulerStats()
    reporter.forward_ct_decode = 0
    reporter.decode_log_interval = decode_log_interval
    reporter.last_decode_stats_tic = 0.0
    reporter.num_generated_tokens = 0
    reporter.num_retracted_reqs = 0
    reporter.num_paused_reqs = 0
    reporter.fwd_occupancy = 0.0
    reporter._graph_backend_label = "cuda graph"
    reporter.spec_num_accept_tokens = 0
    reporter.spec_num_correct_drafts = 0
    reporter.spec_num_forward_ct = 0
    reporter.spec_total_num_accept_tokens = 0
    reporter.spec_total_num_forward_ct = 0
    reporter.spec_num_block_accept_tokens = 0
    reporter.spec_num_cap_tokens = 0
    reporter._spec_pos_accepted = []
    reporter._spec_pos_proposed = []
    reporter._calculate_utilization = lambda: None
    reporter._update_lora_metrics = lambda: None
    reporter._log_hicache_stats = lambda: None
    reporter.shortest_prefill_load_scaling = None
    reporter.scheduler = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.NULL,
        enable_priority_scheduling=False,
        waiting_queue=[],
        draft_worker=None,
        spec_algorithm=SimpleNamespace(
            is_none=lambda: False,
            is_dspark=lambda: False,
        ),
        request_lists=lambda: {kind: [] for kind in ListKind},
        pool_stats_observer=SimpleNamespace(
            get_pool_stats=lambda: SimpleNamespace(
                get_decode_usage_msg_parts=lambda: [],
                update_scheduler_stats=lambda stats: None,
            ),
            streaming_session_count=lambda: 0,
            session_held_tokens=lambda: 0,
        ),
        kv_events_publisher=SimpleNamespace(
            emit_kv_metrics=lambda: None,
            publish_kv_events=lambda: None,
        ),
    )
    return reporter


def _run_decode_report(reporter, *, num_draft_tokens, num_steps):
    batch = SimpleNamespace(
        reqs=[],
        seq_lens_cpu=None,
        forward_iter=1,
        dp_cooperation_info=None,
    )
    spec_cfg = SimpleNamespace(
        speculative_num_draft_tokens=num_draft_tokens,
        speculative_num_steps=num_steps,
    )
    with (
        mock.patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
            False,
        ),
        mock.patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.RECORD_STEP_TIME",
            False,
        ),
        mock.patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.get_disagg",
            return_value=SimpleNamespace(
                language_only=False,
                encoder_transfer_backend="",
            ),
        ),
        mock.patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.get_spec",
            return_value=spec_cfg,
        ),
    ):
        reporter.report_decode_stats(can_run_cuda_graph=True, running_batch=batch)


def _scrape_position_rates(registry):
    text = generate_latest(registry).decode()
    rates = {}
    for family in text_string_to_metric_families(text):
        if family.name == "sglang:spec_accept_rate_per_position":
            for sample in family.samples:
                rates[sample.labels["position"]] = sample.value
    return rates


class TestSpecAcceptRatePerPosition(CustomTestCase):
    def test_mixed_batch_rates_and_accept_length_identity(self):
        registry = prometheus_client.CollectorRegistry()
        collector = _make_collector(registry)
        reporter = _make_reporter(collector, decode_log_interval=1)

        correct_drafts = [0, 2, 4]
        reporter.update_spec_metrics(
            bs=len(correct_drafts),
            num_correct_drafts=sum(correct_drafts),
            num_accept_tokens=sum(correct_drafts) + len(correct_drafts),
            num_correct_drafts_per_req=correct_drafts,
            num_draft_positions=4,
        )
        reporter.forward_ct_decode = 1
        _run_decode_report(reporter, num_draft_tokens=5, num_steps=4)

        rates = _scrape_position_rates(registry)
        self.assertEqual(set(rates.keys()), {"1", "2", "3", "4"})
        self.assertAlmostEqual(rates["1"], 2 / 3)
        self.assertAlmostEqual(rates["2"], 2 / 3)
        self.assertAlmostEqual(rates["3"], 1 / 3)
        self.assertAlmostEqual(rates["4"], 1 / 3)
        # Fixed-K chain decoding identity: 1 + sum_p rate(p) == spec_accept_length.
        self.assertAlmostEqual(
            1.0 + sum(rates.values()), reporter.stats.spec_accept_length
        )
        self.assertAlmostEqual(sum(rates.values()) / 4, reporter.stats.spec_accept_rate)

    def test_adaptive_k_uses_per_position_denominators_and_resets_per_interval(self):
        registry = prometheus_client.CollectorRegistry()
        collector = _make_collector(registry)
        reporter = _make_reporter(collector, decode_log_interval=2)

        # Step 1 proposes 4 positions; step 2 drops to 2 positions in the same window.
        reporter.update_spec_metrics(
            bs=2,
            num_correct_drafts=6,
            num_accept_tokens=8,
            num_correct_drafts_per_req=[4, 2],
            num_draft_positions=4,
        )
        reporter.update_spec_metrics(
            bs=2,
            num_correct_drafts=1,
            num_accept_tokens=3,
            num_correct_drafts_per_req=[1, 0],
            num_draft_positions=2,
        )
        reporter.forward_ct_decode = 2
        _run_decode_report(reporter, num_draft_tokens=3, num_steps=2)

        rates = _scrape_position_rates(registry)
        self.assertAlmostEqual(rates["1"], 3 / 4)
        self.assertAlmostEqual(rates["2"], 2 / 4)
        # Positions 3 and 4 only had opportunities in step 1 (2 requests, not 4).
        self.assertAlmostEqual(rates["3"], 1 / 2)
        self.assertAlmostEqual(rates["4"], 1 / 2)

        # Next interval starts from zeroed accumulators.
        reporter.update_spec_metrics(
            bs=1,
            num_correct_drafts=2,
            num_accept_tokens=3,
            num_correct_drafts_per_req=[2],
            num_draft_positions=2,
        )
        reporter.forward_ct_decode = 4
        _run_decode_report(reporter, num_draft_tokens=3, num_steps=2)

        self.assertEqual(reporter.stats.spec_accept_rate_per_position, {1: 1.0, 2: 1.0})
        rates_after_drop = _scrape_position_rates(registry)
        self.assertAlmostEqual(rates_after_drop["1"], 1.0)
        self.assertAlmostEqual(rates_after_drop["2"], 1.0)
        self.assertTrue(math.isnan(rates_after_drop["3"]))
        self.assertTrue(math.isnan(rates_after_drop["4"]))

        # An interval with no speculative forwards clears active positions to NaN.
        collector.log_stats(SchedulerStats())
        rates_idle = _scrape_position_rates(registry)
        for pos in ("1", "2", "3", "4"):
            self.assertTrue(math.isnan(rates_idle[pos]))

    def test_tree_verify_uses_accept_index_depth_not_draft_tokens(self):
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            _get_spec_num_draft_positions,
        )

        tree_result = GenerationBatchResult(
            speculative_num_draft_tokens=16,
            accept_index=torch.zeros((2, 6), dtype=torch.int32),
        )
        self.assertEqual(_get_spec_num_draft_positions(tree_result), 5)

        step_zero_result = GenerationBatchResult(
            speculative_num_draft_tokens=1,
            accept_index=torch.zeros((2, 1), dtype=torch.int32),
        )
        self.assertEqual(_get_spec_num_draft_positions(step_zero_result), 0)

        chain_without_index = GenerationBatchResult(speculative_num_draft_tokens=5)
        self.assertEqual(_get_spec_num_draft_positions(chain_without_index), 4)

        idle_empty_index = GenerationBatchResult(
            speculative_num_draft_tokens=5,
            accept_index=torch.empty((0,), dtype=torch.int32),
        )
        self.assertEqual(_get_spec_num_draft_positions(idle_empty_index), 4)

    def test_disabled_metrics_non_spec_and_custom_position_label(self):
        # When scheduler metrics are disabled, update_spec_metrics skips position accumulation.
        reporter = _make_reporter(collector=None, metrics_enabled=False)
        reporter.update_spec_metrics(
            bs=2,
            num_correct_drafts=3,
            num_accept_tokens=5,
            num_correct_drafts_per_req=[2, 1],
            num_draft_positions=3,
        )
        self.assertEqual(reporter._spec_pos_accepted, [])
        self.assertEqual(reporter._spec_pos_proposed, [])

        # Non-speculative stats emit no per-position series.
        registry = prometheus_client.CollectorRegistry()
        collector = _make_collector(registry)
        collector.log_stats(SchedulerStats())
        self.assertEqual(_scrape_position_rates(registry), {})

        # A custom metric label named "position" must not break startup.
        custom_registry = prometheus_client.CollectorRegistry()
        custom_collector = _make_collector(
            custom_registry,
            labels={"model_name": "test", "moe_ep_rank": 1, "position": "custom"},
        )
        custom_stats = SchedulerStats(spec_accept_rate_per_position={1: 0.75})
        custom_collector.log_stats(custom_stats)
        self.assertEqual(_scrape_position_rates(custom_registry), {"1": 0.75})


if __name__ == "__main__":
    unittest.main()
