import unittest

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest import case_checks, mla_cases
from sglang.test.kits.attention_unittest.attention_methods.mla_attention import (
    MLAAttentionCase,
    make_mla_cases,
    run_mla_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_mla_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_extend_runner import (
    run_mla_draft_extend_v2_cuda_graph_case,
    run_mla_eagle_draft_extend_v2_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_runner import (
    run_mla_eagle_draft_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    run_mla_eagle_verify_case,
    run_mla_eagle_verify_cuda_graph_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_mla_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=38, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=36, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=45, stage="base-b", runner_config="1-gpu-large-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestTritonMLAAttentionBackendCorrectness(CustomTestCase):
    CASES = make_mla_cases("triton")
    CUDA_GRAPH_CASES = (
        mla_cases.decode(
            "triton", "runner_cuda_graph_decode_page_boundary", prefix_lens=(14, 15, 16)
        ),
    )
    SPLIT_OP_CASES = (
        (
            mla_cases.extend(
                "triton",
                "runner_split_op_mla_extend_ragged_page_boundary",
                prefix_lens=(0, 8, 16),
                extend_lens=(15, 8, 1),
            ),
            32,
        ),
    )
    # Spec verify covers EAGLE chain + tree plus the non-EAGLE chain
    # spec kinds (frozen_kv_mtp, dflash, ngram). FlashInfer MLA and
    # FlashMLA only support EAGLE — their forward_extend reads
    # EAGLE-specific spec_info attrs and trips a CUDA illegal-memory
    # access on the other kinds — so this matrix is Triton-only.
    EAGLE_VERIFY_CASES = mla_cases.triton_verify_cases()
    EAGLE_VERIFY_CUDA_GRAPH_CASES = mla_cases.triton_verify_cases(cuda_graph=True)
    DRAFT_EXTEND_V2_CUDA_GRAPH_CASES = (
        MLAAttentionCase(
            name="runner_cuda_graph_eagle_draft_extend_v2_mla_fixed_tokens",
            backend="triton",
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            num_heads=4,
            page_size=16,
            prefix_lens=(4, 7),
            extend_lens=(3, 3),
        ),
    )
    EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES = (
        MLAAttentionCase(
            name="runner_eagle_draft_extend_v2_mla_cuda_graph_runner_fixed_tokens",
            backend="triton",
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            num_heads=4,
            page_size=16,
            prefix_lens=(4, 7),
            extend_lens=(3, 3),
        ),
    )
    EAGLE_DRAFT_RUNNER_CASES = (
        (
            mla_cases.decode(
                "triton",
                "runner_eagle_draft_decode_mla_cuda_graph_chain",
                prefix_lens=(4, 7),
            ),
            1,
            3,
        ),
        (
            mla_cases.decode(
                "triton",
                "runner_eagle_draft_decode_mla_cuda_graph_tree",
                prefix_lens=(4, 7),
                page_size=1,
            ),
            2,
            4,
        ),
    )

    def test_tiny_deepseek_mla_attention_cases(self):
        case_checks.run_cases(self, self.CASES, run_mla_attention_case)

    # Layout-robustness. See dense/test_triton.py for the full
    # rationale. shuffled_pages is the default for all tests via
    # build_mla_attention_fixture; this method opts into the more
    # aggressive interleaved_pages + non_monotonic_extend layouts on a
    # representative MLA extend + decode case. MLA Triton handles all
    # non-tidy layouts cleanly.
    LAYOUT_ROBUSTNESS_CASES = mla_cases.layout_cases("triton")

    def test_layout_robustness_cases(self):
        case_checks.check_layouts(
            self, self.LAYOUT_ROBUSTNESS_CASES, run_mla_attention_case
        )

    def test_runner_mode_cuda_graph_decode_cases(self):
        case_checks.run_cases(
            self, self.CUDA_GRAPH_CASES, run_mla_cuda_graph_decode_case
        )

    def test_runner_mode_split_op_extend_cases(self):
        case_checks.check_split_op(
            self, self.SPLIT_OP_CASES, run_mla_split_op_extend_case
        )

    def test_runner_mode_eagle_verify_cases(self):
        case_checks.check_spec_verify(
            self, self.EAGLE_VERIFY_CASES, run_mla_eagle_verify_case
        )

    def test_runner_mode_eagle_verify_cuda_graph_cases(self):
        case_checks.check_spec_verify(
            self,
            self.EAGLE_VERIFY_CUDA_GRAPH_CASES,
            run_mla_eagle_verify_cuda_graph_case,
        )

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_cases(self):
        case_checks.check_draft_extend(
            self,
            self.DRAFT_EXTEND_V2_CUDA_GRAPH_CASES,
            run_mla_draft_extend_v2_cuda_graph_case,
        )

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_runner_cases(self):
        case_checks.run_cases(
            self,
            self.EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES,
            run_mla_eagle_draft_extend_v2_cuda_graph_runner_case,
        )

    def test_runner_mode_eagle_draft_cuda_graph_runner_cases(self):
        case_checks.check_eagle_draft(
            self,
            self.EAGLE_DRAFT_RUNNER_CASES,
            run_mla_eagle_draft_cuda_graph_runner_case,
        )


if __name__ == "__main__":
    unittest.main()
