"""Unit tests for the ``step[...]`` span name — no server, no model loading."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.profile_utils import build_step_span_name

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _draft_decode_batch():
    """Draft-decode forward batch with only the fields the step span reads."""
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        batch_size=2,
        seq_lens_cpu=torch.tensor([10, 20]),
        spec_info=SimpleNamespace(num_tokens_per_req=1),
    )


class TestMultiForwardGraphSpan(CustomTestCase):
    """One draft-decode graph replay runs every inner draft forward."""

    def test_num_forwards_adds_the_step_count(self):
        self.assertEqual(
            build_step_span_name(
                _draft_decode_batch(),
                detailed_annotations=False,
                is_draft_worker=True,
                num_forwards=3,
            ),
            "step[DRAFT bs=2 steps=3]",
        )

    def test_aggregates_stay_those_of_a_single_forward(self):
        self.assertEqual(
            build_step_span_name(
                _draft_decode_batch(),
                detailed_annotations=True,
                is_draft_worker=True,
                num_forwards=3,
            ),
            "step[DRAFT bs=2 steps=3 g_sq=2 g_sqsq=2 g_sqsk=30 g_sk=30]",
        )

    def test_no_step_count_without_num_forwards(self):
        self.assertEqual(
            build_step_span_name(
                _draft_decode_batch(), detailed_annotations=False, is_draft_worker=True
            ),
            "step[DRAFT bs=2]",
        )


if __name__ == "__main__":
    unittest.main()
