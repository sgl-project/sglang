import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest import case_checks, dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    make_dense_cases,
    run_dense_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_dense_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=42, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=75, stage="base-b", runner_config="1-gpu-small-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestFlexDenseAttentionBackendCorrectness(CustomTestCase):
    CASES = make_dense_cases("flex_attention")
    SPLIT_OP_CASES = dense_cases.split_op_cases("flex_attention")

    def test_projected_dense_attention_cases(self):
        case_checks.run_cases(self, self.CASES, run_dense_attention_case)

    def test_logit_softcap(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode):
                run_dense_attention_case(
                    self,
                    DenseAttentionCase(
                        name="gqa_logit_softcap",
                        backend="flex_attention",
                        forward_mode=mode,
                        num_heads=4,
                        num_kv_heads=2,
                        page_size=16,
                        prefix_lens=(0, 15),
                        extend_lens=(5, 2) if mode.is_extend() else (),
                        logit_cap=0.1,
                    ),
                )

    # Layout-robustness. See dense/test_triton.py for full rationale.
    # Flex attention uses PyTorch flex_attention which builds the mask
    # from logical positions, so it's robust to all non-tidy layouts.
    LAYOUT_ROBUSTNESS_CASES = dense_cases.layout_cases("flex_attention")

    def test_layout_robustness_cases(self):
        case_checks.check_layouts(
            self, self.LAYOUT_ROBUSTNESS_CASES, run_dense_attention_case
        )

    def test_runner_mode_split_op_extend_cases(self):
        case_checks.check_split_op(
            self, self.SPLIT_OP_CASES, run_dense_split_op_extend_case
        )


if __name__ == "__main__":
    unittest.main()
