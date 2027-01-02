"""Canary cases whose kernels need Blackwell.

Pool families the canary serves: an HND pool, which trtllm_mha reads, and a DSA
pool. Each runs clean under ``--kv-canary raise`` with every covered byte
fingerprinted, with dummy weights and the token oracle; a byte flipped in a DSA
token's rows is reported."""

from __future__ import annotations

import unittest

from sglang.srt.kv_canary.perturb.config import TargetGroupKind
from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import declare_models, register_cuda_ci
from sglang.test.mock_model.perturb_e2e_base import MockModelPerturbE2EBase
from sglang.test.mock_model.utils import (
    MOCK_DSA_MODEL_ARGS,
    MOCK_DSA_MODEL_PATH,
    run_mock_model_bench_server_traffic,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=800, stage="extra-b", runner_config="4-gpu-b200")
# Dummy weights only. Prefetching the real checkpoints can fill the runner disk.
declare_models(skip_models=[MOCK_DSA_MODEL_PATH])

# Fingerprint every byte of the rows the labels cover.
_ALL_REAL_DATA = ("--kv-canary-real-data", "all")


@unittest.skipUnless(is_sm100_supported(), "trtllm_mha and DSA need SM100 kernels")
class TestE2EFamiliesB200(CustomTestCase):
    def test_hnd_pool_runs_clean(self) -> None:
        """A token's K is one segment per head of its page."""
        result = run_mock_model_bench_server_traffic(
            extra_server_args=[
                "--attention-backend",
                "trtllm_mha",
                *_ALL_REAL_DATA,
            ],
            extra_env={"SGLANG_USE_HND_KVCACHE": "1"},
        )
        result.assert_canary_checked()

    def test_dsa_pool_runs_clean(self) -> None:
        """A token's latent row and its index key, folded into one fingerprint."""
        result = run_mock_model_bench_server_traffic(
            model_path=MOCK_DSA_MODEL_PATH,
            extra_server_args=[*MOCK_DSA_MODEL_ARGS, *_ALL_REAL_DATA],
        )
        result.assert_canary_checked()


@unittest.skipUnless(is_sm100_supported(), "DSA needs SM100 kernels")
class TestPerturbRealKvUsedDsa(MockModelPerturbE2EBase):
    """A byte flipped in a cached DSA token's latent row or index key is
    reported when the token is read again."""

    model_path = MOCK_DSA_MODEL_PATH
    extra_server_args = ("--skip-server-warmup", *MOCK_DSA_MODEL_ARGS, *_ALL_REAL_DATA)
    extra_env = {
        "SGLANG_KV_CANARY_PERTURB_REAL_KV_USED_PROB": "0.1",
        "SGLANG_KV_CANARY_PERTURB_TARGET_GROUP": str(TargetGroupKind.FULL),
        "SGLANG_KV_CANARY_PERTURB_WARMUP_STEPS": "0",
    }

    def test_a_flipped_byte_is_reported(self) -> None:
        responses = self.send_parallel_requests(n=4, timeout=120.0)
        self.assertEqual([r["status_code"] for r in responses], [200] * 4)
        self.assert_log_contains("kv_canary perturb real_kv_used: group=FULL")
        self.assert_per_forward_violation_reported(
            fail_reason="verify_real_kv_hash", target_group=TargetGroupKind.FULL
        )


if __name__ == "__main__":
    unittest.main()
