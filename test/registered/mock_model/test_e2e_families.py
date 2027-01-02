"""Each static pool family the canary serves runs clean under ``--kv-canary
raise``: its bands are allocated, stamped, sealed and verified on every forward,
including the CUDA-graph decode, with dummy weights and the token oracle."""

from __future__ import annotations

import unittest

from sglang.test.ci.ci_register import declare_models, register_cuda_ci
from sglang.test.mock_model.utils import (
    MOCK_HYBRID_LINEAR_MLA_MODEL_PATH,
    MOCK_HYBRID_LINEAR_MODEL_PATH,
    MOCK_MLA_MODEL_ARGS,
    MOCK_MLA_MODEL_PATH,
    run_mock_model_bench_server_traffic,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="extra-a", runner_config="1-gpu-small")
# Dummy weights only. Prefetching the real checkpoints can fill the runner disk.
declare_models(
    skip_models=[
        MOCK_MLA_MODEL_PATH,
        MOCK_HYBRID_LINEAR_MLA_MODEL_PATH,
        MOCK_HYBRID_LINEAR_MODEL_PATH,
    ]
)

# Size these small pools for 32 × (6144 input + 1024 output) tokens plus
# headroom. Model defaults can allocate millions of slots and a huge request table.
_FAMILY_ARGS = (
    "--kv-canary-real-data",
    "all",
    "--context-length",
    "16384",
    "--max-total-tokens",
    "262144",
    "--max-running-requests",
    "32",
)


class TestE2EFamilies(CustomTestCase):
    def test_mla_pool_runs_clean(self) -> None:
        """One label band over the MLA pool's latent rows."""
        result = run_mock_model_bench_server_traffic(
            model_path=MOCK_MLA_MODEL_PATH,
            extra_server_args=[*MOCK_MLA_MODEL_ARGS, *_FAMILY_ARGS],
        )
        result.assert_canary_checked()

    def test_hybrid_linear_pool_runs_clean(self) -> None:
        """One band over the full-attention layers' latent rows; the recurrent
        state beside them is not labelled."""
        result = run_mock_model_bench_server_traffic(
            model_path=MOCK_HYBRID_LINEAR_MLA_MODEL_PATH,
            extra_server_args=["--trust-remote-code", *_FAMILY_ARGS],
        )
        result.assert_canary_checked()

    def test_a_forward_that_rewrites_its_input_ids_runs_clean(self) -> None:
        """Qwen3.5's multimodal embedding rewrites placeholder ids in place
        during the forward; the tail seals against the ids the head stamped."""
        result = run_mock_model_bench_server_traffic(
            model_path=MOCK_HYBRID_LINEAR_MODEL_PATH,
            extra_server_args=_FAMILY_ARGS,
        )
        result.assert_canary_checked()


if __name__ == "__main__":
    unittest.main()
