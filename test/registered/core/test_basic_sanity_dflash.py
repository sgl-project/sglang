"""Stage-a basic sanity with DFLASH spec decoding enabled. Mirrors
test_basic_sanity.py / test_basic_sanity_eagle3.py with the DFLASH path active
(overlap scheduling on by default)."""

import unittest

from sglang.srt.speculative.dflash_utils import is_dflash_sampling_verify_available
from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.kits.basic_api_contract_kit import BasicAPIContractMixin
from sglang.test.kits.basic_decode_correctness_kit import BasicDecodeCorrectnessMixin
from sglang.test.kits.basic_scheduler_stress_kit import BasicSchedulerStressMixin
from sglang.test.kits.eval_accuracy_kit import MMLUSanityMixin
from sglang.test.kits.fwd_occupancy_kit import FwdOccupancyMixin
from sglang.test.kits.sampling_penalty_kit import PenalizedEOSMixin
from sglang.test.kits.spec_server_kits import SpecSamplingMaskKit
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_DFLASH,
    DEFAULT_TARGET_MODEL_DFLASH,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=106, stage="base-a", runner_config="1-gpu-small")
# backend-specific: SAIL DFLASH verification kernels, decode graphs, and sampling masks.
register_ppu_ci(est_time=450, suite="extra-test-1-gpu-ppu")


class TestBasicSanityDFlash(
    BasicAPIContractMixin,
    BasicDecodeCorrectnessMixin,
    BasicSchedulerStressMixin,
    FwdOccupancyMixin,
    MMLUSanityMixin,
    PenalizedEOSMixin,
    SpecSamplingMaskKit,
    CustomTestCase,
):
    served_model_name = DEFAULT_TARGET_MODEL_DFLASH
    fwd_occupancy_threshold = 97.5
    fwd_occupancy_max_new_tokens = 4096
    # DFLASH accepts a full block per verify, so its acc length runs well above
    # EAGLE3's; keep a safe lower bound here.
    fwd_occupancy_acc_length_threshold: float = 2.0

    model = DEFAULT_TARGET_MODEL_DFLASH
    mmlu_accept_length_thres = 2.8

    attention_backend = "triton"
    draft_attention_backend = "triton"

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--attention-backend",
            cls.attention_backend,
            "--speculative-draft-attention-backend",
            cls.draft_attention_backend,
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            DEFAULT_DRAFT_MODEL_DFLASH,
            "--cuda-graph-max-bs-decode",
            "4",
            "--mem-fraction-static",
            "0.7",
            "--enable-metrics",
            "--cuda-graph-backend-prefill=disabled",
        ]
        # The default draft has no selector or LiLiCorr head, so without the kernel
        # DFLASH can only verify greedily.
        if not is_dflash_sampling_verify_available():
            other_args.append("--speculative-dflash-allow-greedy-verification")
        cls.process = popen_launch_server(
            DEFAULT_TARGET_MODEL_DFLASH,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env={
                "SGLANG_ENABLE_METRICS_DEVICE_TIMER": "1",
                # The DFlash draft derives a shorter context than the target.
                "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
            },
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)


if __name__ == "__main__":
    unittest.main()
