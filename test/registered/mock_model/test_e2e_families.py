"""Each static pool family the canary serves runs clean under ``--kv-canary
raise``: its bands are allocated, stamped, sealed and verified on every forward,
including the CUDA-graph decode, with dummy weights and the token oracle."""

from __future__ import annotations

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mock_model.utils import (
    MOCK_HYBRID_LINEAR_MLA_MODEL_PATH,
    MOCK_HYBRID_LINEAR_MODEL_PATH,
    MOCK_MLA_MODEL_ARGS,
    MOCK_MLA_MODEL_PATH,
    run_mock_model_bench_server_traffic,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="extra-a", runner_config="1-gpu-small")

# Fingerprint every byte of the rows the labels cover.
_ALL_REAL_DATA = ("--kv-canary-real-data", "all")


class TestE2EFamilies(CustomTestCase):
    def test_mla_pool_runs_clean(self) -> None:
        """One label band over the MLA pool's latent rows."""
        run_mock_model_bench_server_traffic(
            model_path=MOCK_MLA_MODEL_PATH,
            extra_server_args=[*MOCK_MLA_MODEL_ARGS, *_ALL_REAL_DATA],
        )

    def test_hybrid_linear_pool_runs_clean(self) -> None:
        """One band over the full-attention layers' latent rows; the recurrent
        state beside them is not labelled."""
        run_mock_model_bench_server_traffic(
            model_path=MOCK_HYBRID_LINEAR_MLA_MODEL_PATH,
            extra_server_args=[
                "--trust-remote-code",
                # The model's 1M context makes the request table 4,097 rows
                # of 1M slots (16 GiB), which static sizing leaves to the
                # memory fraction's slack (about 13 GiB on an H200).
                "--context-length",
                "16384",
                *_ALL_REAL_DATA,
            ],
        )

    def test_a_forward_that_rewrites_its_input_ids_runs_clean(self) -> None:
        """Qwen3.5's multimodal embedding rewrites placeholder ids in place
        during the forward; the tail seals against the ids the head stamped."""
        run_mock_model_bench_server_traffic(
            model_path=MOCK_HYBRID_LINEAR_MODEL_PATH,
            extra_server_args=list(_ALL_REAL_DATA),
        )


if __name__ == "__main__":
    unittest.main()
