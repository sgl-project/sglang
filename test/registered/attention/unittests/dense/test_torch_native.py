import unittest

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest import case_checks, dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    make_dense_cases,
    run_dense_attention_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=13, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=16, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, suite="base-b-test-1-gpu-large-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestTorchNativeDenseAttentionBackendCorrectness(CustomTestCase):
    CASES = make_dense_cases("torch_native")
    RUNNER_EAGER_CASES = (
        DenseAttentionCase(
            name="runner_eager_decode_page_boundary",
            backend="torch_native",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
        DenseAttentionCase(
            name="runner_eager_extend_ragged_page_boundary",
            backend="torch_native",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(0, 8, 16),
            extend_lens=(15, 8, 1),
        ),
        DenseAttentionCase(
            name="runner_eager_gqa_decode_page_boundary",
            backend="torch_native",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=2,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
        DenseAttentionCase(
            name="runner_eager_mqa_decode_bsz1",
            backend="torch_native",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=1,
            page_size=16,
            prefix_lens=(7,),
        ),
    )

    def test_projected_dense_attention_cases(self):
        case_checks.run_cases(self, self.CASES, run_dense_attention_case)

    def test_runner_mode_eager_cases(self):
        case_checks.run_cases(self, self.RUNNER_EAGER_CASES, run_dense_attention_case)

    # Layout-robustness. See dense/test_triton.py for full rationale.
    # torch_native uses PyTorch SDPA on per-token-loc K/V gathered from
    # the cache, so all non-tidy layouts pass.
    LAYOUT_ROBUSTNESS_CASES = dense_cases.layout_cases("torch_native")

    def test_layout_robustness_cases(self):
        case_checks.check_layouts(
            self, self.LAYOUT_ROBUSTNESS_CASES, run_dense_attention_case
        )


if __name__ == "__main__":
    unittest.main()
