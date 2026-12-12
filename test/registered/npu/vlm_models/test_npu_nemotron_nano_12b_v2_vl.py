import os
import unittest
from unittest.mock import patch

from sglang.test.ascend.test_ascend_utils import NEMOTRON_NANO_12B_V2_VL_WEIGHTS_PATH
from sglang.test.ascend.vlm_utils import TestVLMModels
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=450, suite="full-test-1-npu-a3", nightly=True)


class TestNemotronNano12BV2VLModels(TestVLMModels):
    """Testcase: Verify that the inference accuracy of the nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16 model on the MMMU dataset is no less than 0.25.

    [Test Category] Model
    [Test Target] nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16
    """

    model = NEMOTRON_NANO_12B_V2_VL_WEIGHTS_PATH
    mmmu_accuracy = 0.25
    other_args = [
        "--trust-remote-code",
        "--enable-multimodal",
        "--mem-fraction-static",
        "0.8",
        "--attention-backend",
        "ascend",
        "--max-mamba-cache-size",
        "128",
        "--tp-size",
        "1",
    ]

    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"ASCEND_USE_FIA": "1"}):
            super().setUpClass()

    def test_vlm_mmmu_benchmark(self):
        self._run_vlm_mmmu_test()


if __name__ == "__main__":
    unittest.main()
