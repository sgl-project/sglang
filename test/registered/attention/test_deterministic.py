"""
Usage:
cd test/srt
python3 -m unittest test_deterministic.TestDeterministic.TESTCASE

Note that there is also `python/sglang/test/test_deterministic.py` as an interactive test. We are converting that
test into unit tests so that's easily reproducible in CI.
"""

import unittest

from sglang.srt.layers.attention.flashinfer_batch_invariant import (
    flashinfer_unsupported_reason,
)
from sglang.srt.utils import is_sm100_supported, is_xpu
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_deterministic_utils import (
    COMMON_SERVER_ARGS,
    TestDeterministicBase,
)
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
    is_in_amd_ci,
)

register_cuda_ci(est_time=400, stage="extra-a", runner_config="1-gpu-large")
register_amd_ci(est_time=278, suite="extra-a-test-1-gpu-large-amd")
register_amd_ci(est_time=278, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)
register_xpu_ci(est_time=207, suite="extra-test-1-gpu-xpu")

_is_xpu = is_xpu()


@unittest.skipIf(_is_xpu, "CUDA runner only")
@unittest.skipIf(is_in_amd_ci(), "Skip for AMD CI.")
class TestFlashinferDeterministic(TestDeterministicBase):
    # Test with flashinfer attention backend
    @classmethod
    def get_server_args(cls):
        args = COMMON_SERVER_ARGS
        args.extend(
            [
                "--attention-backend",
                "flashinfer",
            ]
        )
        return args


@unittest.skipIf(_is_xpu, "CUDA runner only")
@unittest.skipIf(is_in_amd_ci(), "Skip for AMD CI.")
class TestFlashinferBatchInvariantDeterministic(TestDeterministicBase):
    """FlashInfer batch-invariant attention keeps the radix cache, and gives
    prefill and decode the same logprobs."""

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


@unittest.skipIf(_is_xpu, "CUDA runner only")
@unittest.skipIf(is_in_amd_ci(), "Skip for AMD CI.")
class TestFa3Deterministic(TestDeterministicBase):
    # Test with fa3 attention backend
    @classmethod
    def get_server_args(cls):
        args = COMMON_SERVER_ARGS
        args.extend(
            [
                "--attention-backend",
                "fa3",
            ]
        )
        return args


@unittest.skipIf(_is_xpu, "CUDA/AMD runner only")
class TestTritonDeterministic(TestDeterministicBase):
    # Test with triton attention backend
    @classmethod
    def get_server_args(cls):
        args = COMMON_SERVER_ARGS
        args.extend(
            [
                "--attention-backend",
                "triton",
            ]
        )
        return args


@unittest.skipUnless(_is_xpu, "XPU runner only")
class TestIntelXPUDeterministic(TestDeterministicBase):
    # Test with intel_xpu attention backend using smaller model to avoid OOM
    @classmethod
    def get_model(cls):
        # Use smaller model for XPU to avoid OOM
        return DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN

    @classmethod
    def get_server_args(cls):
        args = COMMON_SERVER_ARGS
        args.extend(
            [
                "--attention-backend",
                "intel_xpu",
                "--device",
                "xpu",
                "--mem-fraction-static",
                "0.80",
            ]
        )
        return args


if __name__ == "__main__":
    unittest.main()
