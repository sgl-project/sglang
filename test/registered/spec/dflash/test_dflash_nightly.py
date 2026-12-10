"""DFlash server configurations run nightly with the full contract set."""

import unittest

from test_dflash import DFlashServerContractsMixin, DFlashServerLaunchMixin

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.radix_cache_server_kit import run_radix_attention_test
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=260, stage="nightly", runner_config="1-gpu-small")
register_amd_ci(est_time=200, suite="nightly-test-1-gpu-amd", nightly=True)


class TestDFlashServerNoCudaGraph(
    DFlashServerLaunchMixin, CustomTestCase, DFlashServerContractsMixin
):
    other_launch_args = ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]


class TestDFlashServerOverlapPlanStream(
    DFlashServerLaunchMixin, CustomTestCase, DFlashServerContractsMixin
):
    disable_overlap = False
    overlap_plan_stream = True

    def test_radix_attention(self):
        run_radix_attention_test(self.base_url)
        assert self.process.poll() is None


if __name__ == "__main__":
    unittest.main()
