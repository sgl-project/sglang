"""Deterministic inference on FlashInfer's batch-invariant attention.

Runs on compute capability 10.x with a FlashInfer that has the kernels; skips elsewhere.
"""

import unittest

from sglang.srt.layers.attention.flashinfer_batch_invariant import (
    flashinfer_unsupported_reason,
)
from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_deterministic_utils import (
    COMMON_SERVER_ARGS,
    TestDeterministicBase,
)

register_cuda_ci(est_time=400, stage="extra-b", runner_config="4-gpu-b200")


class TestFlashinferBatchInvariantDeterministic(TestDeterministicBase):
    @classmethod
    def setUpClass(cls):
        reason = flashinfer_unsupported_reason()
        if reason is None and not is_sm100_supported():
            reason = "the GPU is not compute capability 10.x"
        if reason is not None:
            raise unittest.SkipTest(reason)
        super().setUpClass()

    @classmethod
    def get_server_args(cls):
        return [*COMMON_SERVER_ARGS, "--attention-backend", "flashinfer"]

    @classmethod
    def get_server_env(cls):
        return {"SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION": "1"}

    def test_radix_cache(self):
        self.run_test_mode("radix_cache", n_trials=1)

    def test_prefill_vs_decode(self):
        self.run_test_mode("p_vs_d", n_trials=8)


class TestFlashinferBatchInvariantDefaultBackend(
    TestFlashinferBatchInvariantDeterministic
):
    # Without --attention-backend the backend resolves to flashinfer here.
    @classmethod
    def get_server_args(cls):
        return list(COMMON_SERVER_ARGS)

    def test_radix_cache(self):
        self.skipTest("covered with the explicit backend")


if __name__ == "__main__":
    unittest.main()
