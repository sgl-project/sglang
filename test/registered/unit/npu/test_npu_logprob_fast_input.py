"""Real-device regression tests for transfer_to_npu's Tensor.is_cuda alias."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logprob_processor import (
    InputLogprobProcessor,
    compute_row_log_normalizer,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


def _forward(logits, fast):
    proc = InputLogprobProcessor(vocab_size=logits.shape[1])
    proc.enable_logprobs_chunk = False
    proc.enable_fast_input_logprobs = fast
    rows = logits.shape[0]
    metadata = SimpleNamespace(
        sample_indices_cpu=[rows - 1],
        input_logprob_indices_cpu=list(range(rows)),
        extend_return_top_logprob=True,
        extend_token_ids_logprob=True,
        top_logprobs_nums=[2],
        input_candidate_selectors=None,
        extend_logprob_pruned_lens_cpu=[rows],
        extend_input_logprob_token_ids_gpu=torch.zeros(
            rows, dtype=torch.int64, device=logits.device
        ),
        token_ids_logprobs=[[0, 3]],
    )
    result, _ = proc.forward(
        pruned_states=logits,
        sample_indices=torch.tensor(metadata.sample_indices_cpu, device=logits.device),
        input_logprob_indices=torch.arange(rows, device=logits.device),
        token_to_seq_idx=[0] * rows,
        lm_head=None,
        get_logits_fn=lambda states, *args, **kwargs: states,
        logits_metadata=metadata,
    )
    return result


class TestNPUFastInputLogprobs(CustomTestCase):
    def setUp(self):
        super().setUp()
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            self.skipTest("requires torch_npu")
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")
        from torch_npu.contrib import transfer_to_npu  # noqa: F401

    def test_npu_normalizer_avoids_triton_dispatch(self):
        logits = torch.randn((8, 1024), device="npu", dtype=torch.float16)
        self.assertEqual(logits.device.type, "npu")
        self.assertTrue(logits.is_cuda)
        with patch(
            "sglang.srt.layers.logsumexp.row_logsumexp",
            side_effect=AssertionError("row_logsumexp selected on NPU"),
        ) as row_logsumexp:
            row_max, row_log_sum = compute_row_log_normalizer(logits)
        row_logsumexp.assert_not_called()

        logits_fp32 = logits.float()
        ref_max = logits_fp32.amax(dim=-1)
        ref_log_sum = torch.logsumexp(logits_fp32 - ref_max[:, None], dim=-1)
        torch.testing.assert_close(row_max, ref_max)
        torch.testing.assert_close(row_log_sum, ref_log_sum)

    def test_npu_forward_skips_graph_pool_borrow(self):
        logits = torch.randn((6, 11), device="npu", dtype=torch.float32)
        with patch.object(
            InputLogprobProcessor, "_can_borrow_logprob_memory", return_value=False
        ) as can_borrow:
            _forward(logits, fast=False)
        can_borrow.assert_not_called()

    def test_npu_forward_avoids_fused_topk(self):
        # Small distinct integers stay exact in fp16, including the top-2 cutoff.
        logits = torch.tensor(
            [[0, 3, 1, 2], [2, 0, 4, 1], [5, 1, 0, 2]], dtype=torch.float16
        )
        with patch(
            "sglang.srt.layers.logsumexp.row_logsumexp_topk",
            side_effect=AssertionError("fused row_logsumexp_topk selected on NPU"),
        ) as fused_topk:
            got = _forward(logits.npu(), fast=True)
        fused_topk.assert_not_called()
        ref = _forward(logits, fast=True)
        torch.testing.assert_close(
            got.token_logprobs.float().cpu(),
            ref.token_logprobs.float(),
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            got.top_logprobs_val,
            ref.top_logprobs_val,
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            got.top_logprobs_idx, ref.top_logprobs_idx, rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
