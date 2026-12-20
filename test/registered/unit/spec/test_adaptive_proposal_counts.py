import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.scheduler_components.batch_result_processor import (
    _record_spec_verify,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.speculative.spec_decoding_metrics import populate_spec_info
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestProposalCounts(unittest.TestCase):
    def test_adaptive_width_and_target_only(self):
        req = SimpleNamespace(
            spec_num_correct_drafts=0,
            spec_num_proposed_drafts=0,
            spec_target_only_ct=0,
            spec_verify_ct=0,
            update_spec_correct_drafts_histogram=Mock(),
        )
        for width, correct in [(2, 1), (8, 6), (1, 0)]:
            result = GenerationBatchResult(speculative_num_draft_tokens=width)
            _record_spec_verify(
                req,
                correct,
                None,
                None,
                num_proposed_drafts=result.proposals_per_request,
                has_draft_proposals=width > 1,
            )
        meta = {}
        populate_spec_info(
            meta,
            num_draft_tokens=4,
            completion_tokens=10,
            verify_ct=req.spec_verify_ct,
            num_correct_drafts=req.spec_num_correct_drafts,
            num_proposed_drafts=req.spec_num_proposed_drafts,
            num_cap_tokens=None,
            num_block_accept_tokens=None,
            correct_drafts_histogram=None,
            cap_lens_histogram=None,
            target_only_ct=req.spec_target_only_ct,
        )
        self.assertEqual(meta["spec_num_proposed_drafts"], 8)
        self.assertEqual(meta["spec_accept_rate"], 7 / 8)
        self.assertEqual(meta["spec_target_only_ct"], 1)
        self.assertEqual(meta["spec_accept_length"], 10 / 3)

    def test_interval_weights_each_verify_by_batch_size(self):
        reporter = SimpleNamespace(
            spec_num_accept_tokens=0,
            spec_num_correct_drafts=0,
            spec_num_proposed_drafts=0,
            spec_num_forward_ct=0,
            spec_num_block_accept_tokens=0,
            spec_num_cap_tokens=0,
        )
        for bs, width, accepted in [(2, 2, 1), (1, 8, 6)]:
            result = GenerationBatchResult(speculative_num_draft_tokens=width)
            SchedulerMetricsReporter.update_spec_metrics(
                reporter,
                bs,
                num_correct_drafts=accepted,
                num_accept_tokens=accepted + bs,
                num_proposed_drafts=bs * result.proposals_per_request,
            )
        self.assertEqual(reporter.spec_num_proposed_drafts, 9)
        self.assertEqual(reporter.spec_num_correct_drafts, 7)
        self.assertEqual(reporter.spec_num_forward_ct, 3)
