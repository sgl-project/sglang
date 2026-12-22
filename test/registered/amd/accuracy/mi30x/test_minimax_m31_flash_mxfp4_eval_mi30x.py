"""Nightly GSM8K accuracy gate for MiniMax-M3.1-Flash Quark MXFP4 on gfx942, TP2 + DSpark.

The gfx942 (MI300X/MI325X) counterpart of the mi35x cell (#46944); #50797 enables
the model on gfx942 but it had no accuracy gate. Measured GSM8K 0.952-0.967 on 2x
MI325X, so the gate uses the standard 0.93 M3.1 threshold.

Registry: nightly-test-2-gpu-amd-mi30x-minimax-m31-flash-mxfp4 suite
"""

import unittest

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_amd_ci(
    est_time=1800,
    suite="nightly-test-2-gpu-amd-mi30x-minimax-m31-flash-mxfp4",
    nightly=True,
)


class TestMiniMaxM31FlashMXFP4MI30x(GSM8KMixin, DefaultServerBase):
    model = "amd/MiniMax-M3.1-Flash-Quark-MXFP4"
    # Allow a cold checkpoint download plus weight load.
    timeout = 3600
    server_env = {"SGLANG_USE_AITER": "1"}
    other_args = [
        "--trust-remote-code",
        "--reasoning-parser",
        "minimax-m3",
        "--tool-call-parser",
        "minimax-m3",
        "--tp",
        "2",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-use-block-verification",
        "--cuda-graph-backend-prefill",
        "breakable",
        "--fp8-gemm-backend",
        "aiter",
        # The mi35x cell uses 32768; its prefill CUDA graphs need ~39 GB per GPU,
        # which does not fit next to TP2 weights and KV cache on a 192 GB MI300X.
        "--chunked-prefill-size",
        "8192",
        "--max-running-requests",
        "128",
        "--cuda-graph-max-bs-decode",
        "128",
        "--mem-fraction-static",
        "0.8",
        "--tokenizer-worker-num",
        "8",
    ]

    gsm8k_backend = "sgl_eval"
    gsm8k_num_examples = 1319
    gsm8k_num_threads = 64
    gsm8k_max_tokens = 8192
    gsm8k_temperature = 1.0
    gsm8k_top_p = 0.95
    # Measured 0.952-0.967 on 2x MI325X; 0.93 matches the other M3.1 gates.
    gsm8k_score_threshold = 0.93
    # Measured 4.10-4.21; same bound as the mi35x cell.
    gsm8k_accept_length_thres = 3.8


if __name__ == "__main__":
    unittest.main()
