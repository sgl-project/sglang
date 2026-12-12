"""H200 BF16 MoE Triton JSON config selection unit tests."""

import os
import tempfile
import types
import unittest
import unittest.mock

from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as moe_cfg,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_moe_configs,
    try_get_optimal_moe_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBeamH200MoeConfig(CustomTestCase):
    def setUp(self):
        get_moe_configs.cache_clear()

    def tearDown(self):
        get_moe_configs.cache_clear()

    def test_h200_bf16_moe_json_config_selection(self):
        fake_exec = types.SimpleNamespace(
            deterministic=types.SimpleNamespace(enable_deterministic_inference=False)
        )
        orig_cfg_dir = os.environ.get("SGLANG_MOE_CONFIG_DIR")
        try:
            with (
                unittest.mock.patch.object(moe_cfg, "get_exec", return_value=fake_exec),
                unittest.mock.patch.object(
                    moe_cfg, "get_device_name", return_value="NVIDIA H200"
                ),
            ):
                up_cfgs = get_moe_configs(256, 320, None, down_moe=False)
                down_cfgs = get_moe_configs(256, 320, None, down_moe=True)
                self.assertIsNotNone(up_cfgs)
                self.assertIsNotNone(down_cfgs)
                self.assertEqual(set(up_cfgs.keys()), {128, 896})
                self.assertEqual(set(down_cfgs.keys()), {128, 896})

                expected_up = {
                    128: {
                        "BLOCK_SIZE_M": 16,
                        "BLOCK_SIZE_N": 64,
                        "BLOCK_SIZE_K": 128,
                        "GROUP_SIZE_M": 1,
                        "num_warps": 4,
                        "num_stages": 3,
                    },
                    896: {
                        "BLOCK_SIZE_M": 64,
                        "BLOCK_SIZE_N": 128,
                        "BLOCK_SIZE_K": 64,
                        "GROUP_SIZE_M": 8,
                        "num_warps": 4,
                        "num_stages": 3,
                    },
                }
                expected_down = {
                    128: {
                        "BLOCK_SIZE_M": 16,
                        "BLOCK_SIZE_N": 128,
                        "BLOCK_SIZE_K": 64,
                        "GROUP_SIZE_M": 1,
                        "num_warps": 4,
                        "num_stages": 3,
                    },
                    896: {
                        "BLOCK_SIZE_M": 64,
                        "BLOCK_SIZE_N": 128,
                        "BLOCK_SIZE_K": 64,
                        "GROUP_SIZE_M": 8,
                        "num_warps": 4,
                        "num_stages": 3,
                    },
                }
                self.assertEqual(up_cfgs, expected_up)
                self.assertEqual(down_cfgs, expected_down)
                for cfg in (*up_cfgs.values(), *down_cfgs.values()):
                    self.assertNotIn("SWAP_AB", cfg)

                with tempfile.TemporaryDirectory() as tmpdir:
                    os.makedirs(os.path.join(tmpdir, "configs"), exist_ok=True)
                    os.environ["SGLANG_MOE_CONFIG_DIR"] = tmpdir
                    get_moe_configs.cache_clear()
                    self.assertIsNone(get_moe_configs(256, 320, None))
        finally:
            if orig_cfg_dir is None:
                os.environ.pop("SGLANG_MOE_CONFIG_DIR", None)
            else:
                os.environ["SGLANG_MOE_CONFIG_DIR"] = orig_cfg_dir

    def test_h200_optimal_config_matching_block_m(self):
        fake_exec = types.SimpleNamespace(
            deterministic=types.SimpleNamespace(enable_deterministic_inference=False)
        )
        with (
            unittest.mock.patch.object(moe_cfg, "get_exec", return_value=fake_exec),
            unittest.mock.patch.object(
                moe_cfg, "get_device_name", return_value="NVIDIA H200"
            ),
        ):
            for m in (1, 8, 16, 128, 512, 1024, 4096):
                with self.subTest(m=m):
                    up_cfg, (down_cfg, max_block_m) = try_get_optimal_moe_config(
                        (256, 640, 5120),
                        (256, 5120, 320),
                        8,
                        None,
                        m,
                        return_down_config=True,
                    )
                    self.assertIsNotNone(down_cfg)
                    self.assertEqual(up_cfg["BLOCK_SIZE_M"], down_cfg["BLOCK_SIZE_M"])
                    self.assertEqual(max_block_m, 64)


if __name__ == "__main__":
    unittest.main()
