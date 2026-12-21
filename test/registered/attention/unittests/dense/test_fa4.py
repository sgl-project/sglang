import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest import dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    make_dense_cases,
)
from sglang.test.kits.attention_unittest.flash_attention import FlashAttentionMixin
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=53, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=39, stage="base-b", runner_config="1-gpu-large")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestFA4DenseAttentionBackendCorrectness(FlashAttentionMixin, CustomTestCase):
    # FlashAttention kernels are most stable in this harness with FA-friendly dims.
    HEAD_DIM = 64
    HIDDEN_SIZE = 256

    CASES = make_dense_cases("fa4")
    CUDA_GRAPH_CASES = (
        dense_cases.decode(
            "fa4",
            "runner_cuda_graph_fa4_mha_decode_page_boundary",
            prefix_lens=(14, 15, 16),
        ),
    )
    DRAFT_EXTEND_V2_CUDA_GRAPH_CASES = (
        dense_cases.draft_extend(
            "fa4", "runner_cuda_graph_fa4_eagle_draft_extend_v2_fixed_tokens"
        ),
    )
    SPEC_VERIFY_CHAIN_CASES = dense_cases.fa_verify_chain_cases("fa4")
    SPEC_VERIFY_CHAIN_CUDA_GRAPH_CASES = dense_cases.fa_verify_chain_cases(
        "fa4", cuda_graph=True
    )
    EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES = (
        dense_cases.draft_extend(
            "fa4", "runner_fa4_eagle_draft_extend_v2_cuda_graph_runner_fixed_tokens"
        ),
    )
    EAGLE_DRAFT_RUNNER_CASES = (
        (
            dense_cases.decode(
                "fa4",
                "runner_fa4_eagle_draft_decode_cuda_graph_chain",
                prefix_lens=(4, 7),
            ),
            1,
            3,
        ),
    )
    FROZEN_KV_MTP_RUNNER_CASES = (
        dense_cases.decode(
            "fa4", "runner_fa4_frozen_kv_mtp_decode_cuda_graph", prefix_lens=(4, 7)
        ),
    )
    SPLIT_OP_CASES = dense_cases.split_op_cases("fa4")

    LAYOUT_ROBUSTNESS_CASES = dense_cases.layout_cases("fa4")
    LAYOUT_KNOWN_FAILURES = {
        ("layout_extend_two_request_ragged", "non_monotonic_extend"): (
            "FA4 inherits FA3's prefill metadata assumption that "
            "out_cache_loc is monotonic within an extend."
        ),
    }


if __name__ == "__main__":
    unittest.main()
