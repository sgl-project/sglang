"""Each static pool family the canary serves runs clean under ``--kv-canary
raise``: its bands are allocated, stamped, sealed and verified on every forward,
including the CUDA-graph decode, with dummy weights and the token oracle."""

from __future__ import annotations

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mock_model.utils import (
    MOCK_MLA_MODEL_ARGS,
    MOCK_MLA_MODEL_PATH,
    run_mock_model_bench_server_traffic,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="extra-a", runner_config="1-gpu-small")


class TestE2EFamilies(CustomTestCase):
    def test_mla_pool_runs_clean(self) -> None:
        """One label band over the MLA pool's latent rows, fingerprinted in
        full (``--kv-canary-real-data all``)."""
        run_mock_model_bench_server_traffic(
            model_path=MOCK_MLA_MODEL_PATH,
            extra_server_args=[*MOCK_MLA_MODEL_ARGS, "--kv-canary-real-data", "all"],
        )


if __name__ == "__main__":
    unittest.main()
