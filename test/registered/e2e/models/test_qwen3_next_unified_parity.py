"""Qwen3-Next speculative verify on the unified memory pool keeps the static
pools' GSM8K accuracy and acceptance length: MTP with the Triton and the
FlashInfer verify kernels, the ReplaySSM spec ring, and pipeline-parallel
speculative decoding. Verify writes its per-step scratch into request entries
on the unified pool; a writer at the wrong entry shows up as lost accuracy or
acceptance here."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_parity_kit import UnifiedPoolParityMixin
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=2400, stage="weekly", runner_config="4-gpu-b200")

QWEN3_NEXT_MODEL = "Qwen/Qwen3-Next-80B-A3B-Instruct"

MTP_ARGS = [
    "--trust-remote-code",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
    "--mem-fraction-static",
    "0.8",
    "--chunked-prefill-size",
    "2048",
]


class TestQwen3NextMTPTritonVerifyUnifiedParity(UnifiedPoolParityMixin, CustomTestCase):
    model = QWEN3_NEXT_MODEL
    other_args = MTP_ARGS + ["--tp", "4", "--linear-attn-verify-backend", "triton"]


class TestQwen3NextMTPFlashInferVerifyUnifiedParity(
    UnifiedPoolParityMixin, CustomTestCase
):
    model = QWEN3_NEXT_MODEL
    # FlashInfer verify on SM100 takes a bf16 SSM state.
    other_args = MTP_ARGS + [
        "--tp",
        "4",
        "--linear-attn-verify-backend",
        "flashinfer",
        "--mamba-ssm-dtype",
        "bfloat16",
    ]


class TestQwen3NextReplaySSMSpecUnifiedParity(UnifiedPoolParityMixin, CustomTestCase):
    model = QWEN3_NEXT_MODEL
    other_args = MTP_ARGS + ["--tp", "4", "--enable-linear-replayssm-spec"]


class TestQwen3NextPPSpecUnifiedParity(UnifiedPoolParityMixin, CustomTestCase):
    model = QWEN3_NEXT_MODEL
    other_args = MTP_ARGS + ["--tp", "2", "--pp-size", "2"]
    env = {"SGLANG_ENABLE_PP_SPEC": "1"}


if __name__ == "__main__":
    unittest.main()
