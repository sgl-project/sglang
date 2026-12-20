"""The bf16/fp16 fused-MoE kernel of DeepSeek-V2-Lite (E=64, N=1408) has a tuned
H100 config under Triton 3.9.0.

Without it the kernel uses the default heuristic tile (for E=64: 64x64x32,
GROUP_SIZE_M 8 above 64 tokens), which is about 1.8-2.1x slower at prefill
batch sizes on H100.
"""

import os
import types
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
    fused_moe_triton_config,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

FILE_NAME = "E=64,N=1408,device_name=NVIDIA_H100_80GB_HBM3.json"
FIELDS = {
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "num_warps",
    "num_stages",
}
# The tuner's default batch-size grid (get_default_batch_sizes).
BATCH_SIZES = {
    1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256,
    512, 1024, 1536, 2048, 3072, 4096,
}  # fmt: skip


class TestH100E64N1408Config(CustomTestCase):
    def setUp(self):
        fused_moe_triton_config.get_moe_configs.cache_clear()
        self.addCleanup(fused_moe_triton_config.get_moe_configs.cache_clear)

    def test_tuned_config_is_read_from_triton_3_9_0(self):
        expected_path = os.path.join(
            os.path.dirname(os.path.realpath(fused_moe_triton_config.__file__)),
            "configs",
            "triton_3_9_0",
            FILE_NAME,
        )
        self.assertTrue(os.path.isfile(expected_path), expected_path)

        exec_ctx = types.SimpleNamespace(
            deterministic=types.SimpleNamespace(enable_deterministic_inference=False)
        )
        env = {k: v for k, v in os.environ.items() if k != "SGLANG_MOE_CONFIG_DIR"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(
                fused_moe_triton_config,
                "get_device_name",
                return_value="NVIDIA H100 80GB HBM3",
            ),
            mock.patch.object(
                fused_moe_triton_config, "get_exec", return_value=exec_ctx
            ),
            mock.patch.object(fused_moe_triton_config.triton, "__version__", "3.9.0"),
            self.assertLogs(fused_moe_triton_config.logger, level="INFO") as logs,
        ):
            configs = fused_moe_triton_config.get_moe_configs(64, 1408, None)

        # Read from the exact Triton 3.9.0 file, not via the version fallback.
        self.assertIn(f"Using MoE kernel config from {expected_path}.", logs.output[-1])
        self.assertFalse(any("Fallback" in line for line in logs.output), logs.output)

        self.assertIsNotNone(configs)
        self.assertEqual(set(configs), BATCH_SIZES)
        for batch_size, config in configs.items():
            self.assertEqual(set(config), FIELDS, batch_size)


if __name__ == "__main__":
    unittest.main()
